// Copyright 2026 Dimensional Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Per pixel depth along the optical axis and the body shown, drawn with the camera renderer's projection.

use glam::{Mat3, Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::lens::Pinhole;
use crate::scene::{Scene, Vertex};

const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const OUT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

const SHADER: &str = r#"
struct Frame { view_proj: mat4x4<f32>, eye: vec4<f32>, forward: vec4<f32> };
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var<uniform> id: vec4<f32>;

struct VOut { @builtin(position) clip: vec4<f32>, @location(0) world: vec3<f32>, @location(1) @interpolate(flat) object: f32 };

struct IOut { @builtin(position) clip: vec4<f32>, @location(0) world: vec3<f32>, @location(1) @interpolate(flat) id: f32, @location(2) @interpolate(flat) object: f32 };

// A part's vertex: its position and (w) the object it is of.
@vertex fn vs(@location(0) position: vec4<f32>) -> VOut {
    var o: VOut;
    o.clip = frame.view_proj * vec4<f32>(position.xyz, 1.0);
    o.world = position.xyz;
    o.object = position.w;
    return o;
}

@fragment fn fs(v: VOut) -> @location(0) vec4<f32> {
    return vec4<f32>(dot(v.world - frame.eye.xyz, frame.forward.xyz), id.x, v.object, 0.0);
}

// A placed mesh: its instance's frame and its own id, whatever draw it is batched in.
@vertex fn vs_placed(@location(0) position: vec3<f32>, @location(1) c0: vec4<f32>, @location(2) c1: vec4<f32>, @location(3) c2: vec4<f32>, @location(4) c3: vec4<f32>, @location(5) placed_id: f32, @location(6) placed_object: f32) -> IOut {
    var o: IOut;
    let world = mat4x4<f32>(c0, c1, c2, c3) * vec4<f32>(position, 1.0);
    o.clip = frame.view_proj * world;
    o.world = world.xyz;
    o.id = placed_id;
    o.object = placed_object;
    return o;
}

@fragment fn fs_placed(v: IOut) -> @location(0) vec4<f32> {
    return vec4<f32>(dot(v.world - frame.eye.xyz, frame.forward.xyz), v.id, v.object, 0.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniform {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    forward: [f32; 4],
}

struct Draw {
    buffer: wgpu::Buffer,
    count: u32,
    offset: u32,
}

/// A placement as the probe draws it: its frame (columns), its body + 1 and its object (`Semantics`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PlacedInstance {
    model: [[f32; 4]; 4],
    id: f32,
    object: f32,
}

/// One shared mesh drawn at each of its placements (instances `instances` of the placed buffer).
struct PlacedDraw {
    buffer: wgpu::Buffer,
    count: u32,
    instances: std::ops::Range<u32>,
}

/// One scene's geometry on the probe's device: its parts, the ids they are drawn with, and its shared meshes at
/// their placements.
struct Group {
    draws: Vec<Draw>,
    ids_bind: wgpu::BindGroup,
    placed_draws: Vec<PlacedDraw>,
    placed_buffer: Option<wgpu::Buffer>,
}

impl Group {
    /// `scene`'s parts drawn opaque (parts with no opacity left out, as the camera leaves them out) and its shared
    /// meshes at their most detailed placements, each placement its own body's id.
    fn of(device: &wgpu::Device, ids_layout: &wgpu::BindGroupLayout, scene: &Scene) -> Group {
        let align = device.limits().min_uniform_buffer_offset_alignment.max(16);
        let shown: Vec<&crate::scene::Part> = scene.parts.iter().filter(|p| !p.vertices.is_empty() && scene.materials.get(p.material).is_none_or(|m| m.opacity > 0.0)).collect();
        let mut ids = vec![0u8; align as usize * shown.len().max(1)];
        let mut draws = Vec::new();
        for (index, part) in shown.iter().enumerate() {
            let id = part.body.map_or(0.0, |b| b as f32 + 1.0);
            let at = index * align as usize;
            ids[at..at + 4].copy_from_slice(&id.to_le_bytes());
            // Each vertex's object, from the gprims the part's vertices came from, in order.
            let objects = part.prims.iter().flat_map(|(prim, count)| std::iter::repeat_n(scene.semantics.object(prim) as f32, *count as usize)).chain(std::iter::repeat(0.0));
            let positions: Vec<[f32; 4]> = part.vertices.iter().zip(objects).map(|(v, o): (&Vertex, f32)| [v.position[0], v.position[1], v.position[2], o]).collect();
            draws.push(Draw {
                buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("probe part"), contents: bytemuck::cast_slice(&positions), usage: wgpu::BufferUsages::VERTEX }),
                count: positions.len() as u32,
                offset: (index * align as usize) as u32,
            });
        }
        let mut instances = Vec::new();
        let mut placed_draws = Vec::new();
        let mut by_mesh: Vec<Vec<PlacedInstance>> = vec![Vec::new(); scene.meshes.len()];
        for p in &scene.placements {
            let opaque = scene.materials.get(p.material).is_none_or(|m| m.opacity > 0.0);
            if !opaque || p.lod.is_some_and(|(_, level)| level != 0) {
                continue;
            }
            by_mesh[p.mesh].push(PlacedInstance { model: p.transform.to_cols_array_2d(), id: p.body.map_or(0.0, |b| b as f32 + 1.0), object: scene.semantics.object(&p.prim) as f32 });
        }
        for (mesh, placed) in scene.meshes.iter().zip(by_mesh) {
            if placed.is_empty() || mesh.vertices.is_empty() {
                continue;
            }
            let first = instances.len() as u32;
            instances.extend(placed);
            let positions: Vec<[f32; 3]> = mesh.vertices.iter().map(|v: &Vertex| v.position).collect();
            placed_draws.push(PlacedDraw {
                buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("probe mesh"), contents: bytemuck::cast_slice(&positions), usage: wgpu::BufferUsages::VERTEX }),
                count: positions.len() as u32,
                instances: first..instances.len() as u32,
            });
        }
        let placed_buffer = (!instances.is_empty()).then(|| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("probe placements"), contents: bytemuck::cast_slice(&instances), usage: wgpu::BufferUsages::VERTEX }));
        let ids_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("probe ids"), contents: &ids, usage: wgpu::BufferUsages::UNIFORM });
        let ids_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("probe ids"),
            layout: ids_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ids_buffer, offset: 0, size: wgpu::BufferSize::new(16) }) }],
        });
        Group { draws, ids_bind, placed_draws, placed_buffer }
    }
}

/// Per pixel the depth along the optical axis (m, 0 = nothing) and its part's body + 1 (0 = the world's own or nothing).
pub struct Probe {
    device: wgpu::Device,
    queue: wgpu::Queue,
    lens: Pinhole,
    width: u32,
    height: u32,
    near: f32,
    frame_buffer: wgpu::Buffer,
    frame_bind: wgpu::BindGroup,
    ids_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    placed_pipeline: wgpu::RenderPipeline,
    /// Each scene drawn (`add`) by its key, on the one device.
    groups: Vec<(u64, Group)>,
    out: wgpu::Texture,
    out_view: wgpu::TextureView,
    depth: wgpu::TextureView,
    readback: wgpu::Buffer,
    row: u32,
    /// Which probe this is of those made (each makes its own device).
    id: usize,
}

/// Probes made so far.
static PROBES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Probe {
    /// Every part of `scene` drawn opaque (parts with no opacity left out, as the camera leaves them out).
    pub fn new(
        scene: &Scene,
        lens: Pinhole,
        near: f32,
    ) -> Result<Probe, String> {
        Probe::of_scenes(&[scene], lens, near)
    }

    /// `new` of several scenes drawn together: a large map's base and the cells loaded (each naming its own gprims'
    /// objects by the map's ids).
    pub fn of_scenes(
        scenes: &[&Scene],
        lens: Pinhole,
        near: f32,
    ) -> Result<Probe, String> {
        let (width, height) = (lens.width, lens.height);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("no GPU adapter: {e}"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("probe"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| e.to_string())?;
        let frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe frame"),
            size: std::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform = |binding: u32, dynamic: bool, size: Option<u64>| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: size.and_then(wgpu::BufferSize::new),
            },
            count: None,
        };
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("probe frame"),
            entries: &[uniform(0, false, None)],
        });
        let ids_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("probe ids"),
            entries: &[uniform(0, true, Some(16))],
        });
        let frame_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("probe frame"),
            layout: &frame_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buffer.as_entire_binding(),
            }],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("probe"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("probe"),
            bind_group_layouts: &[Some(&frame_layout), Some(&ids_layout)],
            immediate_size: 0,
        });
        let part_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<[f32; 4]>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x4],
        };
        let positions_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<[f32; 3]>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3],
        };
        let placed_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<PlacedInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32, 6 => Float32],
        };
        let make = |vs: &str, fs: &str, buffers: &[Option<wgpu::VertexBufferLayout>]| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("probe"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: OUT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = make("vs", "fs", &[Some(part_layout)]);
        let placed_pipeline = make("vs_placed", "fs_placed", &[Some(positions_layout), Some(placed_layout)]);
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let target = |format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("probe target"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let out = target(
            OUT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let out_view = out.create_view(&Default::default());
        let depth =
            target(DEPTH, wgpu::TextureUsages::RENDER_ATTACHMENT).create_view(&Default::default());
        let row = (width * 16).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe readback"),
            size: u64::from(row) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let groups = scenes.iter().enumerate().map(|(k, scene)| (k as u64, Group::of(&device, &ids_layout, scene))).collect();
        Ok(Probe {
            device,
            queue,
            width,
            height,
            lens,
            near,
            frame_buffer,
            frame_bind,
            ids_layout,
            pipeline,
            placed_pipeline,
            groups,
            id: PROBES.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            out,
            out_view,
            depth,
            readback,
            row,
        })
    }

    /// `scene` drawn too, as `key` (the scenes `of_scenes` was made with are keys 0 on), on the same device.
    pub fn add(&mut self, key: u64, scene: &Scene) {
        self.remove(key);
        let group = Group::of(&self.device, &self.ids_layout, scene);
        self.groups.push((key, group));
    }

    /// The scene drawn as `key` no longer drawn (its buffers freed). Whether it was there.
    pub fn remove(&mut self, key: u64) -> bool {
        let before = self.groups.len();
        self.groups.retain(|(k, _)| *k != key);
        self.groups.len() != before
    }

    /// The keys of the scenes drawn, in the order they were added.
    pub fn keys(&self) -> Vec<u64> {
        self.groups.iter().map(|(k, _)| *k).collect()
    }

    /// Which probe this is of those made in this process: one kept and changed keeps its number.
    pub fn id(&self) -> usize {
        self.id
    }

    /// Depth, body and object (`Semantics`) per pixel (rows top down) from `eye` with optical axes `optical` (x
    /// right, y down, z forward).
    pub fn render(&mut self, eye: Vec3, optical: Mat3) -> Result<(Vec<f32>, Vec<u32>, Vec<u32>), String> {
        let camera = Mat4::from_cols(
            optical.x_axis.extend(0.0),
            (-optical.y_axis).extend(0.0),
            (-optical.z_axis).extend(0.0),
            eye.extend(1.0),
        );
        let projection = self.lens.projection(self.near);
        let frame = FrameUniform {
            view_proj: (projection * camera.inverse()).to_cols_array_2d(),
            eye: eye.extend(1.0).to_array(),
            forward: optical.z_axis.extend(0.0).to_array(),
        };
        self.queue
            .write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&frame));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("probe"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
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
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.frame_bind, &[]);
            for (_, group) in &self.groups {
                pass.set_pipeline(&self.pipeline);
                for draw in &group.draws {
                    pass.set_bind_group(1, &group.ids_bind, &[draw.offset]);
                    pass.set_vertex_buffer(0, draw.buffer.slice(..));
                    pass.draw(0..draw.count, 0..1);
                }
                if let Some(placed) = &group.placed_buffer {
                    pass.set_pipeline(&self.placed_pipeline);
                    pass.set_bind_group(1, &group.ids_bind, &[0]);
                    pass.set_vertex_buffer(1, placed.slice(..));
                    for draw in &group.placed_draws {
                        pass.set_vertex_buffer(0, draw.buffer.slice(..));
                        pass.draw(0..draw.count, draw.instances.clone());
                    }
                }
            }
        }
        encoder.copy_texture_to_buffer(
            self.out.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        let slice = self.readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
            .map_err(|e| e.to_string())?;
        let count = (self.width * self.height) as usize;
        let (mut depth, mut body, mut object) = (Vec::with_capacity(count), Vec::with_capacity(count), Vec::with_capacity(count));
        {
            let data = slice.get_mapped_range().map_err(|e| e.to_string())?;
            for line in data
                .chunks_exact(self.row as usize)
                .take(self.height as usize)
            {
                for texel in line.as_chunks::<16>().0.iter().take(self.width as usize) {
                    let [d, b, o, _]: [f32; 4] = bytemuck::cast(*texel);
                    depth.push(d);
                    body.push(b.round() as u32);
                    object.push(o.round() as u32);
                }
            }
        }
        self.readback.unmap();
        Ok((depth, body, object))
    }
}
