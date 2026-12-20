//! Ambient occlusion in screen space: a prepass writes each pixel's position (from the eye) and normal, a pass
//! samples the hemisphere over each pixel (radius in meters) for what blocks it and marches a short ray straight up
//! for what covers it (contact shadow: under a car, at a wall's foot), and a depth-aware blur smooths the noise. The
//! shade pass multiplies its ambient (dome and headlight ambient) by the result; direct light is untouched.

use wgpu::util::DeviceExt;

/// How much ambient light each pixel loses to what is near it, as the stage's RenderSettings say.
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Occlusion {
    /// How much of the ambient a fully occluded pixel loses (0: off).
    pub strength: f32,
    /// How far around a pixel occluders count, meters.
    pub radius: f32,
    /// How much of the ambient a pixel loses with something straight above it (0: off).
    pub contact: f32,
    /// How far up that ray looks, meters.
    pub contact_distance: f32,
}

impl Occlusion {
    pub fn on(&self) -> bool {
        self.strength > 0.0 || self.contact > 0.0
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AoUniform {
    pub view_proj: [[f32; 4]; 4],
    pub eye: [f32; 4],
    /// Strength, radius, contact strength, contact distance.
    pub params: [f32; 4],
    /// Width, height, frame number.
    pub size: [f32; 4],
}

const PREPASS: &str = r#"
struct Frame { view_proj: mat4x4<f32>, light_view_proj: mat4x4<f32>, eye: vec4<f32> };
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var<uniform> model: mat4x4<f32>;

struct VOut { @builtin(position) clip: vec4<f32>, @location(0) rel: vec3<f32>, @location(1) normal: vec3<f32> };
struct GOut { @location(0) position: vec4<f32>, @location(1) normal: vec4<f32> };

@vertex fn vs(@location(0) position: vec3<f32>, @location(1) normal: vec3<f32>, @location(3) i0: vec4<f32>, @location(4) i1: vec4<f32>, @location(5) i2: vec4<f32>, @location(6) i3: vec4<f32>, @location(7) n0: vec4<f32>, @location(8) n1: vec4<f32>, @location(9) n2: vec4<f32>) -> VOut {
    var o: VOut;
    let world = model * mat4x4<f32>(i0, i1, i2, i3) * vec4<f32>(position, 1.0);
    o.clip = frame.view_proj * world;
    o.rel = world.xyz - frame.eye.xyz;
    o.normal = (model * vec4<f32>(mat3x3<f32>(n0.xyz, n1.xyz, n2.xyz) * normal, 0.0)).xyz;
    return o;
}

@fragment fn fs(v: VOut, @builtin(front_facing) front: bool) -> GOut {
    var n = normalize(v.normal);
    if (!front) { n = -n; }
    var o: GOut;
    o.position = vec4<f32>(v.rel, 1.0);
    o.normal = vec4<f32>(n, 0.0);
    return o;
}
"#;

const AO: &str = r#"
struct Ao { view_proj: mat4x4<f32>, eye: vec4<f32>, params: vec4<f32>, size: vec4<f32> };
@group(0) @binding(0) var<uniform> ao: Ao;
@group(0) @binding(1) var gpos: texture_2d<f32>;
@group(0) @binding(2) var gnormal: texture_2d<f32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

fn hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(12.9898, 78.233))) * 43758.5453);
}

// The stored position (from the eye) at the pixel a point (from the eye) lands on; w 0 where nothing was drawn.
fn seen(rel: vec3<f32>) -> vec4<f32> {
    let clip = ao.view_proj * vec4<f32>(rel + ao.eye.xyz, 1.0);
    if (clip.w <= 0.0) { return vec4<f32>(0.0); }
    let ndc = clip.xy / clip.w;
    let px = vec2<f32>((ndc.x * 0.5 + 0.5) * ao.size.x, (0.5 - ndc.y * 0.5) * ao.size.y);
    if (px.x < 0.0 || px.y < 0.0 || px.x >= ao.size.x || px.y >= ao.size.y) { return vec4<f32>(0.0); }
    return textureLoad(gpos, vec2<i32>(px), 0);
}

@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let at = textureLoad(gpos, vec2<i32>(p.xy), 0);
    if (at.w < 0.5) { return vec4<f32>(1.0); }
    let n = textureLoad(gnormal, vec2<i32>(p.xy), 0).xyz;
    let origin = at.xyz + n * 0.02;
    let strength = ao.params.x;
    let radius = ao.params.y;
    // A frame around the normal, turned by a random angle per pixel.
    let helper = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.9);
    let t = normalize(cross(helper, n));
    let b = cross(n, t);
    let spin = 6.2831853 * hash(p.xy + vec2<f32>(ao.size.z * 0.37, 0.0));
    var occluded = 0.0;
    let count = 12;
    if (strength > 0.0) {
        for (var i = 0; i < count; i++) {
            let fi = f32(i);
            let u = (fi + 0.5) / f32(count);
            let a = spin + fi * 2.3999632;
            let r = sqrt(u);
            let dir = normalize(t * (cos(a) * r) + b * (sin(a) * r) + n * sqrt(max(1.0 - u, 0.05)));
            let reach = radius * mix(0.15, 1.0, hash(p.xy + vec2<f32>(fi, 7.0)));
            let sample = origin + dir * reach;
            let hit = seen(sample);
            if (hit.w > 0.5) {
                let depth_gap = length(sample) - length(hit.xyz);
                let near = 1.0 - smoothstep(radius * 0.5, radius, length(hit.xyz - at.xyz));
                occluded += select(0.0, near, depth_gap > 0.03);
            }
        }
    }
    var visible = 1.0 - strength * occluded / f32(count);
    // Contact: something straight above this pixel, within the contact distance, covers it.
    let contact = ao.params.z;
    let reach = ao.params.w;
    if (contact > 0.0 && n.z > -0.5) {
        var covered = 0.0;
        let jitter = hash(p.yx + vec2<f32>(ao.size.z, 3.0));
        for (var k = 1; k <= 8; k++) {
            let h = reach * (f32(k) - jitter) / 8.0;
            let up = origin + vec3<f32>(0.0, 0.0, h);
            let hit = seen(up);
            let gap = length(up) - length(hit.xyz);
            if (hit.w > 0.5 && gap > 0.04 && gap < 0.6 + h) {
                covered = max(covered, 1.0 - h / (reach * 1.2));
            }
        }
        visible *= 1.0 - contact * covered;
    }
    return vec4<f32>(clamp(visible, 0.0, 1.0));
}
"#;

const BLUR: &str = r#"
@group(0) @binding(0) var raw: texture_2d<f32>;
@group(0) @binding(1) var gpos: texture_2d<f32>;
@group(0) @binding(2) var gnormal: texture_2d<f32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let here = vec2<i32>(p.xy);
    let size = vec2<i32>(textureDimensions(raw));
    let at = textureLoad(gpos, here, 0);
    if (at.w < 0.5) { return vec4<f32>(1.0); }
    let n = textureLoad(gnormal, here, 0).xyz;
    let d = length(at.xyz);
    var sum = 0.0;
    var weights = 0.0;
    for (var j = -2; j <= 2; j++) {
        for (var i = -2; i <= 2; i++) {
            let q = clamp(here + vec2<i32>(i, j) * 2, vec2<i32>(0), size - vec2<i32>(1));
            let other = textureLoad(gpos, q, 0);
            let w = select(0.0, exp(-abs(length(other.xyz) - d) / (0.02 * d + 0.05)) * max(dot(n, textureLoad(gnormal, q, 0).xyz), 0.0), other.w > 0.5);
            sum += textureLoad(raw, q, 0).r * w;
            weights += w;
        }
    }
    return vec4<f32>(select(1.0, sum / weights, weights > 1e-4));
}
"#;

/// The occlusion passes and their buffers, for one camera's size.
pub struct Ambient {
    pub settings: Occlusion,
    prepass: wgpu::RenderPipeline,
    prepass_bind: wgpu::BindGroup,
    position: wgpu::TextureView,
    normal: wgpu::TextureView,
    depth: wgpu::TextureView,
    raw: wgpu::TextureView,
    pass: wgpu::RenderPipeline,
    pass_bind: wgpu::BindGroup,
    blur: wgpu::RenderPipeline,
    blur_bind: wgpu::BindGroup,
    /// What the shade pass reads: 1 where nothing occludes.
    pub visible: wgpu::TextureView,
    buffer: wgpu::Buffer,
    pub uniform: AoUniform,
    cleared: bool,
}

const POSITION: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const NORMAL: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const VISIBLE: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

fn fullscreen(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(VISIBLE.into())],
        }),
        multiview: None,
        cache: None,
    })
}

fn unfiltered(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn views(
    device: &wgpu::Device,
    bind_layout: &wgpu::BindGroupLayout,
    label: &str,
    entries: &[(u32, wgpu::BindingResource)],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = entries
        .iter()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: resource.clone(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: bind_layout,
        entries: &entries,
    })
}

impl Ambient {
    /// The passes for a `width` x `height` image; `frame_buffer` holds the shade pass's view_proj and eye, `model_layout` its bodies' model matrices.
    pub fn new(
        device: &wgpu::Device,
        settings: Occlusion,
        (width, height): (u32, u32),
        frame_buffer: &wgpu::Buffer,
        model_layout: &wgpu::BindGroupLayout,
        vertex_layouts: &[wgpu::VertexBufferLayout],
        depth_format: wgpu::TextureFormat,
    ) -> Ambient {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let target = |label: &str, format, usage| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let drawn = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let position = target("ao position", POSITION, drawn);
        let normal = target("ao normal", NORMAL, drawn);
        let depth = target(
            "ao depth",
            depth_format,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        );
        let raw = target("ao raw", VISIBLE, drawn);
        let visible = target("ao visible", VISIBLE, drawn);

        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ao prepass frame"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let prepass_bind = views(
            device,
            &frame_layout,
            "ao prepass",
            &[(0, frame_buffer.as_entire_binding())],
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ao prepass"),
            source: wgpu::ShaderSource::Wgsl(PREPASS.into()),
        });
        let prepass_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ao prepass"),
            bind_group_layouts: &[&frame_layout, model_layout],
            push_constant_ranges: &[],
        });
        let prepass = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ao prepass"),
            layout: Some(&prepass_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: vertex_layouts,
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            // Reversed depth, as the shade pass draws.
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Greater,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(POSITION.into()), Some(NORMAL.into())],
            }),
            multiview: None,
            cache: None,
        });

        let uniform = AoUniform {
            view_proj: glam::Mat4::IDENTITY.to_cols_array_2d(),
            eye: [0.0; 4],
            params: [
                settings.strength,
                settings.radius.max(0.01),
                settings.contact,
                settings.contact_distance.max(0.01),
            ],
            size: [width as f32, height as f32, 0.0, 0.0],
        };
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ao"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let pass_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ao"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                unfiltered(1, wgpu::ShaderStages::FRAGMENT),
                unfiltered(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let pass_bind = views(
            device,
            &pass_layout,
            "ao",
            &[
                (0, buffer.as_entire_binding()),
                (1, wgpu::BindingResource::TextureView(&position)),
                (2, wgpu::BindingResource::TextureView(&normal)),
            ],
        );
        let pass = fullscreen(device, "ao", AO, &pass_layout);
        let blur_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ao blur"),
            entries: &[
                unfiltered(0, wgpu::ShaderStages::FRAGMENT),
                unfiltered(1, wgpu::ShaderStages::FRAGMENT),
                unfiltered(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let blur_bind = views(
            device,
            &blur_layout,
            "ao blur",
            &[
                (0, wgpu::BindingResource::TextureView(&raw)),
                (1, wgpu::BindingResource::TextureView(&position)),
                (2, wgpu::BindingResource::TextureView(&normal)),
            ],
        );
        let blur = fullscreen(device, "ao blur", BLUR, &blur_layout);
        Ambient {
            settings,
            prepass,
            prepass_bind,
            position,
            normal,
            depth,
            raw,
            pass,
            pass_bind,
            blur,
            blur_bind,
            visible,
            buffer,
            uniform,
            cleared: false,
        }
    }

    fn fullscreen_pass(
        encoder: &mut wgpu::CommandEncoder,
        label: &str,
        target: &wgpu::TextureView,
        pipeline: Option<(&wgpu::RenderPipeline, &wgpu::BindGroup)>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        if let Some((pipeline, bind)) = pipeline {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Record this frame's occlusion: the prepass over `draws` (vertex buffer, its vertices to draw, body slot offset), then the
    /// occlusion and its blur into `visible`; when off, `visible` is cleared to 1 once.
    pub fn encode<'a>(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view_proj: glam::Mat4,
        eye: glam::Vec3,
        bodies_bind: &wgpu::BindGroup,
        draws: impl Iterator<Item = (&'a wgpu::Buffer, std::ops::Range<u32>, std::ops::Range<u32>, u32)>,
        instances: &wgpu::Buffer,
    ) {
        if !self.settings.on() {
            if !self.cleared {
                Self::fullscreen_pass(encoder, "ao off", &self.visible, None);
                self.cleared = true;
            }
            return;
        }
        self.uniform.view_proj = view_proj.to_cols_array_2d();
        self.uniform.eye = eye.extend(1.0).to_array();
        self.uniform.size[2] = (self.uniform.size[2] + 1.0) % 1024.0;
        queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(&self.uniform));
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ao prepass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.position,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.normal,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.prepass);
            pass.set_bind_group(0, &self.prepass_bind, &[]);
            pass.set_vertex_buffer(1, instances.slice(..));
            for (buffer, vertices, placed, offset) in draws {
                pass.set_bind_group(1, bodies_bind, &[offset]);
                pass.set_vertex_buffer(0, buffer.slice(..));
                pass.draw(vertices, placed);
            }
        }
        Self::fullscreen_pass(
            encoder,
            "ao",
            &self.raw,
            Some((&self.pass, &self.pass_bind)),
        );
        Self::fullscreen_pass(
            encoder,
            "ao blur",
            &self.visible,
            Some((&self.blur, &self.blur_bind)),
        );
    }
}
