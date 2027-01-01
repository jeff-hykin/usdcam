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

//! What happens to a camera's linear light after Bevy draws it: the stage's tone curve and grade (usdcam's AgX LUT,
//! its look's contrast and saturation, vignette and night grade), a distorted lens's resample, YUV 4:2:0 on the GPU,
//! and the readback ring (three buffers: a frame drawn behind, the one before it on its way, the last read).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use wgpu::util::DeviceExt;

use bevy::prelude::*;
use bevy::render::{
    extract_component::{ExtractComponent, ExtractComponentPlugin},
    renderer::{RenderContext, ViewQuery},
    view::ViewTarget,
    RenderApp,
};

use crate::lut::Agx;
use crate::render::{Format, Options};

/// On a camera drawing a whole output (not one of a fisheye's faces): its output chain, encoded in the camera's own
/// frame once post-processing is done, reading Bevy's main texture, so Bevy's upscaling pass (a copy of that texture
/// into `light`) is left out.
#[derive(Component, Clone, ExtractComponent)]
#[extract_app(RenderApp)]
pub(crate) struct MainOut(pub Arc<Mutex<Chain>>);

pub(crate) struct MainOutPlugin;

impl Plugin for MainOutPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ExtractComponentPlugin::<MainOut>::default());
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else { return };
        render_app
            .add_systems(bevy::core_pipeline::schedule::Core3d, main_out.after(bevy::core_pipeline::Core3dSystems::PostProcess))
            .add_systems(bevy::render::Render, no_upscaling.in_set(bevy::render::RenderSystems::Render).before(bevy::render::renderer::render_system));
    }
}

/// The current view's output chain, into the readback buffer its frame was given (`Output::encode`), from the main
/// texture post-processing left.
fn main_out(view: ViewQuery<(&ViewTarget, &MainOut)>, mut ctx: RenderContext) {
    let (target, out) = view.into_inner();
    let mut chain = out.0.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(at) = chain.at {
        let light: &wgpu::TextureView = target.main_texture_view();
        chain.encode(ctx.command_encoder(), Some(light), at);
    }
}

/// A `MainOut` view's upscaling pipeline taken away before the frame is drawn (Bevy gives it one again each frame),
/// so its upscaling pass, which needs one, does not run.
fn no_upscaling(mut commands: Commands, views: Query<Entity, (With<MainOut>, With<bevy::core_pipeline::upscaling::ViewUpscalingPipeline>)>) {
    for view in &views {
        commands.entity(view).remove::<bevy::core_pipeline::upscaling::ViewUpscalingPipeline>();
    }
}

/// The camera's linear light as Bevy leaves it (its HDR target).
pub(crate) const LIGHT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const SHOWN: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ToneUniform {
    egamut: [[f32; 4]; 3],
    /// Low stop, high stop, curve, LUT size.
    range: [f32; 4],
    /// AgX look contrast and saturation, the vignette's darkening at the corners.
    grade: [f32; 4],
    /// The night grade: shadow tint and black point, highlight tint and shadow saturation, grain and the frame's number.
    night: [[f32; 4]; 3],
    /// x: 1 when each shown pixel reads the drawn light through the remap (a lens's distortion).
    remap: [f32; 4],
    /// Depth of field (`Focus`): the distance in focus (meters), the blur circle's scale (pixels: its diameter is
    /// this times |d - focus| / d), its largest diameter (pixels), 1 when on.
    focus: [f32; 4],
}

const TONE: &str = r#"
struct Tone { egamut: mat3x3<f32>, range: vec4<f32>, grade: vec4<f32>, night: array<vec4<f32>, 3>, remap: vec4<f32>, focus: vec4<f32> };
@group(0) @binding(5) var depth: texture_2d<f32>;
@group(0) @binding(4) var remap: texture_2d<f32>;
@group(0) @binding(0) var light: texture_2d<f32>;
@group(0) @binding(1) var lut: texture_3d<f32>;
@group(0) @binding(2) var lut_sampler: sampler;
@group(0) @binding(3) var<uniform> tone: Tone;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

// The sRGB transfer curve IEC 61966-2-1 defines.
fn srgb(x: vec3<f32>) -> vec3<f32> {
    let c = clamp(x, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, 12.92 * c, c <= vec3<f32>(0.0031308));
}

// Khronos PBR Neutral (KhronosGroup/ToneMapping).
fn neutral(color: vec3<f32>) -> vec3<f32> {
    let start = 0.8 - 0.04;
    let desaturation = 0.15;
    let low = min(color.r, min(color.g, color.b));
    let offset = select(0.04, low - 6.25 * low * low, low < 0.08);
    var c = color - offset;
    let peak = max(c.r, max(c.g, c.b));
    if (peak < start) { return c; }
    let span = 1.0 - start;
    let new_peak = 1.0 - span * span / (peak + span - start);
    c *= new_peak / peak;
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(c, vec3<f32>(new_peak), g);
}

// The night grade on the shown image: the darks desaturated and tinted toward the shadow tint, the lights toward the highlight tint, a black point, and grain that changes every frame.
fn night(shown: vec3<f32>, p: vec2<f32>) -> vec4<f32> {
    let luma = dot(shown, vec3<f32>(0.2126, 0.7152, 0.0722));
    var o = vec3<f32>(luma) + mix(tone.night[1].w, 1.0, smoothstep(0.0, 0.5, luma)) * (shown - vec3<f32>(luma));
    o *= mix(tone.night[0].rgb, tone.night[1].rgb, smoothstep(0.1, 0.9, luma));
    o = max(o - vec3<f32>(tone.night[0].w), vec3<f32>(0.0)) / (1.0 - tone.night[0].w);
    let seed = dot(p + vec2<f32>(tone.night[2].y * 37.0, tone.night[2].y * 17.0), vec2<f32>(12.9898, 78.233));
    o += vec3<f32>(tone.night[2].x * (fract(sin(seed) * 43758.5453) - 0.5));
    return vec4<f32>(clamp(o, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// The drawn light at a point of the drawn pinhole's pixels (bilinear).
fn light_at(at: vec2<f32>) -> vec3<f32> {
    let limit = vec2<i32>(textureDimensions(light)) - vec2<i32>(1);
    let low = clamp(vec2<i32>(floor(at)), vec2<i32>(0), limit);
    let high = min(low + vec2<i32>(1), limit);
    let f = clamp(at - floor(at), vec2<f32>(0.0), vec2<f32>(1.0));
    let top = mix(textureLoad(light, low, 0).rgb, textureLoad(light, vec2<i32>(high.x, low.y), 0).rgb, f.x);
    let bottom = mix(textureLoad(light, vec2<i32>(low.x, high.y), 0).rgb, textureLoad(light, high, 0).rgb, f.x);
    return mix(top, bottom, f.y);
}

// A drawn point's blur circle's diameter in pixels (thin lens): 0 in focus, larger nearer and farther; nothing drawn
// (depth 0) is as far as can be.
fn blur_at(at: vec2<f32>) -> f32 {
    let limit = vec2<i32>(textureDimensions(depth)) - vec2<i32>(1);
    let d = textureLoad(depth, clamp(vec2<i32>(at), vec2<i32>(0), limit), 0).r;
    let ratio = select(1.0, abs(d - tone.focus.x) / d, d > 0.0);
    return min(tone.focus.y * ratio, tone.focus.z);
}

// Depth of field at a drawn point: its neighbors within its blur circle, each counted where its own circle reaches
// this far (so what is sharp in front stays sharp, and a blurred background does not bleed over it).
fn focused(at: vec2<f32>) -> vec3<f32> {
    let own = blur_at(at);
    if (own < 0.5) { return light_at(at); }
    var sum = vec3<f32>(0.0);
    var weight = 0.0;
    // Taps enough to cover the circle (about one per two pixels of its area, 16 to 96), the spiral turned per pixel so
    // a large blur shows no fixed pattern of dots.
    let taps = clamp(i32(0.4 * own * own), 16, 96);
    let turn = fract(sin(dot(at, vec2<f32>(12.9898, 78.233))) * 43758.5453) * 6.2831853;
    for (var k = 0; k < taps; k++) {
        let r = sqrt((f32(k) + 0.5) / f32(taps)) * 0.5 * own;
        let a = f32(k) * 2.39996323 + turn;
        let q = at + r * vec2<f32>(cos(a), sin(a));
        let reach = 0.5 * blur_at(q);
        let w = select(0.0, 1.0, reach >= r || k == 0);
        sum += w * light_at(q);
        weight += w;
    }
    return sum / max(weight, 1.0);
}

// The drawn light a shown pixel sees: its own texel, or through a distorted lens the drawn pinhole's light at the
// remap's point; with depth of field, blurred by how far it is from the focus.
fn drawn(p: vec2<f32>) -> vec3<f32> {
    // Pixel coordinates count from a pixel's center, as the remap's points do.
    var at = p - vec2<f32>(0.5);
    if (tone.remap.x >= 0.5) { at = textureLoad(remap, vec2<i32>(p), 0).xy; } else if (tone.focus.w < 0.5) { return textureLoad(light, vec2<i32>(p), 0).rgb; }
    if (tone.focus.w >= 0.5) { return focused(at); }
    return light_at(at);
}

@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return shade(p.xy);
}

// A shown pixel's toned color, at its center p.
fn shade(p: vec2<f32>) -> vec4<f32> {
    // A vignette: the light falls off as the squared distance from the middle, by `grade.z` at the corners.
    let size = vec2<f32>(textureDimensions(light));
    let off = (p - 0.5 * size) / (0.5 * size);
    let c = drawn(p) * (1.0 - tone.grade.z * 0.5 * dot(off, off));
    let curve = tone.range.z;
    // No curve: the light clipped at 1, as MuJoCo writes it.
    if (curve < 0.5) { return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0); }
    if (curve < 1.5) { return night(srgb(c), p); }
    if (curve > 2.5) { return night(srgb(neutral(c)), p); }
    // AgX: Linear Rec.709 -> E-Gamut, the lg2 allocation, the LUT, then Rec.1886's 2.4 power to sRGB.
    let low = tone.range.x;
    let high = tone.range.y;
    let stops = log2(max(tone.egamut * c, vec3<f32>(exp2(low))));
    var encoded = clamp((stops - low) / (high - low), vec3<f32>(0.0), vec3<f32>(1.0));
    // An AgX look in its log encoding (Blender's log-style grading): contrast about middle grey, then saturation.
    let pivot = (log2(0.18) - low) / (high - low);
    encoded = clamp(vec3<f32>(pivot) + tone.grade.x * (encoded - vec3<f32>(pivot)), vec3<f32>(0.0), vec3<f32>(1.0));
    let luma = dot(encoded, vec3<f32>(0.2126, 0.7152, 0.0722));
    encoded = clamp(vec3<f32>(luma) + tone.grade.y * (encoded - vec3<f32>(luma)), vec3<f32>(0.0), vec3<f32>(1.0));
    let n = tone.range.w;
    let at = (encoded * (n - 1.0) + 0.5) / n;
    // The LUT's red runs slowest, so it is the texture's depth.
    let code = textureSampleLevel(lut, lut_sampler, vec3<f32>(at.b, at.g, at.r), 0.0).rgb;
    return night(srgb(pow(clamp(code, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.4))), p);
}
"#;

// YUV 4:2:0 in the same pass as the tone (appended to TONE): each invocation tones a 4x2 block of shown pixels, rounds
// them to 8 bits as the RGB image has them, and writes their 8 luma bytes and 2 chroma pairs straight into the
// readback layout (BT.601 limited range; chroma the mean of each 2x2 block).
const YUV: &str = r#"
@group(1) @binding(0) var<storage, read_write> planes: array<u32>;

fn rgb8(p: vec2<u32>) -> vec3<f32> {
    return floor(clamp(shade(vec2<f32>(p) + vec2<f32>(0.5)).rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5);
}

fn luma(c: vec3<f32>) -> u32 {
    return u32(floor(0.2578125 * c.r + 0.50390625 * c.g + 0.09765625 * c.b + 16.0));
}

@compute @workgroup_size(8, 8) fn yuv(@builtin(global_invocation_id) id: vec3<u32>) {
    let x0 = id.x * 4u;
    let y0 = id.y * 2u;
    if (x0 >= SIZE.x || y0 >= SIZE.y) { return; }
    var top = 0u;
    var bottom = 0u;
    var chroma = 0u;
    for (var k = 0u; k < 2u; k++) {
        let x = x0 + 2u * k;
        let a = rgb8(vec2<u32>(x, y0));
        let b = rgb8(vec2<u32>(x + 1u, y0));
        let c = rgb8(vec2<u32>(x, y0 + 1u));
        let d = rgb8(vec2<u32>(x + 1u, y0 + 1u));
        top |= (luma(a) << (16u * k)) | (luma(b) << (16u * k + 8u));
        bottom |= (luma(c) << (16u * k)) | (luma(d) << (16u * k + 8u));
        let m = (a + b + c + d) / 4.0;
        let u = u32(clamp(floor(-0.1484375 * m.r - 0.2890625 * m.g + 0.4375 * m.b + 128.0), 0.0, 255.0));
        let v = u32(clamp(floor(0.4375 * m.r - 0.3671875 * m.g - 0.0703125 * m.b + 128.0), 0.0, 255.0));
        chroma |= (u << (16u * k)) | (v << (16u * k + 8u));
    }
    planes[(y0 * ROWS.x + x0) / 4u] = top;
    planes[((y0 + 1u) * ROWS.x + x0) / 4u] = bottom;
    planes[(ROWS.z + (y0 / 2u) * ROWS.y + x0) / 4u] = chroma;
}
"#;

/// The YUV conversion: one compute pass that tones and writes both planes into `planes`, laid out as the readback.
struct Yuv {
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    planes: wgpu::Buffer,
    /// Workgroups across and down.
    groups: (u32, u32),
    /// Bytes a row of each plane takes in the readback buffer, and where the chroma plane starts.
    luma_row: u32,
    chroma_row: u32,
    chroma_at: u64,
}

/// The tone curve's code in the shader: 0 the light clipped at 1 (MuJoCo's), 1 sRGB alone (linear, or after one of Bevy's curves), 2 AgX, 3 Khronos PBR Neutral.
pub(crate) fn curve(tone_map: Option<&str>) -> f32 {
    match tone_map {
        None => 0.0,
        Some("agx") => 2.0,
        Some("neutral") => 3.0,
        Some("linear" | "none") => 1.0,
        // Bevy's own curves (render::bevy_tone_map) hand over light already in [0, 1]: sRGB's encoding alone.
        Some(other) if crate::render::bevy_tone_map(Some(other)).is_some() => 1.0,
        Some(other) => {
            tracing::warn!("{other} tone mapping is not implemented; showing it without a curve");
            1.0
        }
    }
}

/// A value in [0, 65504] (half's largest) as IEEE half-float bits.
/// Depth of field's uniform (`ToneUniform::focus`) from `Options::focus` and the drawn lens: a thin lens of the focal
/// length the pinhole's has on a sensor `sensor_height` tall, so a point at d blurs to a circle
/// f² / (N (s - f)) |d - s| / d across on the sensor (s the focus), in the drawn image's pixels.
fn focus_uniform(options: &Options) -> [f32; 4] {
    let Some(focus) = &options.focus else { return [0.0; 4] };
    let pixels_per_meter = options.lens.height as f32 / focus.sensor_height.max(1e-6);
    let f = options.lens.fy / pixels_per_meter;
    let s = focus.distance.max(f * 1.01);
    let scale = f * f / (focus.f_stops.max(0.1) * (s - f)) * pixels_per_meter;
    [s, scale, focus.max_blur_pixels.max(0.0), 1.0]
}

fn half(value: f32) -> u16 {
    half::f16::from_f32(value.clamp(0.0, 65504.0)).to_bits()
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType, dimension: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture { sample_type, view_dimension: dimension, multisampled: false },
        count: None,
    }
}

fn aligned(bytes: u32) -> u32 {
    bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
}

fn fullscreen(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState { module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// One camera's output: the target Bevy draws its light into, and everything from there to the bytes handed back.
/// The drawn pinhole's depth in meters along the optical axis (`depth_out` writes it), for depth of field.
struct Depth {
    drawn: wgpu::Texture,
}

/// What the tone pass reads besides the light, to make a bind group for another light texture.
struct ToneInputs {
    device: wgpu::Device,
    layout: wgpu::BindGroupLayout,
    lut: wgpu::TextureView,
    sampler: wgpu::Sampler,
    buffer: wgpu::Buffer,
    remap: wgpu::TextureView,
    depth: wgpu::TextureView,
}

impl ToneInputs {
    fn bind(&self, light: &wgpu::TextureView) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tone"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(light) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.lut) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: self.buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.remap) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&self.depth) },
            ],
        })
    }
}

/// An output's passes from the drawn light to a readback buffer: recorded by `Output::encode` after Bevy's frame, or
/// (`in_graph`, `MainOut`) inside it.
pub(crate) struct Chain {
    tone_pipeline: wgpu::RenderPipeline,
    /// Reading `light`.
    tone_bind: wgpu::BindGroup,
    shown: wgpu::Texture,
    shown_view: wgpu::TextureView,
    yuv: Option<Yuv>,
    readback: Vec<wgpu::Buffer>,
    row: u32,
    size: (u32, u32),
    tone_inputs: ToneInputs,
    /// Tone bind groups for the main textures Bevy handed over (the same few each frame).
    main_binds: Vec<(wgpu::TextureView, wgpu::BindGroup)>,
    /// Encoded in the camera's frame (`MainOut`).
    pub(crate) in_graph: bool,
    /// With `in_graph`: the readback buffer the frame being drawn goes into, until its copy is submitted.
    at: Option<usize>,
}

impl Chain {
    /// The tone pass (with YUV, one compute pass toning into both planes) from `light` (None: the output's own
    /// `light` texture), then the copy into readback buffer `at`.
    fn encode(&mut self, encoder: &mut wgpu::CommandEncoder, light: Option<&wgpu::TextureView>, at: usize) {
        let tone_bind = match light {
            Some(view) => match self.main_binds.iter().find(|(v, _)| v == view) {
                Some((_, bind)) => bind.clone(),
                None => {
                    let bind = self.tone_inputs.bind(view);
                    if self.main_binds.len() >= 4 {
                        self.main_binds.remove(0);
                    }
                    self.main_binds.push((view.clone(), bind.clone()));
                    bind
                }
            },
            None => self.tone_bind.clone(),
        };
        let (width, height) = self.size;
        if let Some(yuv) = &self.yuv {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("output"), timestamp_writes: None });
                pass.set_pipeline(&yuv.pipeline);
                pass.set_bind_group(0, &tone_bind, &[]);
                pass.set_bind_group(1, &yuv.bind, &[]);
                pass.dispatch_workgroups(yuv.groups.0, yuv.groups.1, 1);
            }
            encoder.copy_buffer_to_buffer(&yuv.planes, 0, &self.readback[at], 0, yuv.planes.size());
            return;
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("output"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.shown_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.tone_pipeline);
            pass.set_bind_group(0, &tone_bind, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            self.shown.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback[at],
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.row), rows_per_image: Some(height) },
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
    }
}

pub(crate) struct Output {
    depth: Option<Depth>,
    /// Bevy's target: the drawn pinhole's linear light.
    pub light: wgpu::Texture,
    tone: ToneUniform,
    tone_buffer: wgpu::Buffer,
    pub(crate) chain: Arc<Mutex<Chain>>,
    format: Format,
    /// The image handed back (the lens's, after any remap).
    pub size: (u32, u32),
    row: u32,
    readback: Vec<wgpu::Buffer>,
    ready: Vec<Arc<AtomicBool>>,
    /// The submission each readback buffer's frame went out in (set where it is submitted, maybe the render thread).
    submissions: Vec<Arc<Mutex<Option<wgpu::SubmissionIndex>>>>,
    next: usize,
}

impl Output {
    /// Depth of field's focus moved to `meters` (from the next frame).
    pub(crate) fn set_focus(&mut self, queue: &wgpu::Queue, meters: f32) {
        if self.tone.focus[3] > 0.0 {
            self.tone.focus[0] = meters.max(1e-3);
            queue.write_buffer(&self.tone_buffer, 0, bytemuck::bytes_of(&self.tone));
        }
    }

    /// The texture a camera's `depth_out` pass writes (the drawn pinhole's size), with depth of field.
    pub(crate) fn depth_target(&self) -> Option<wgpu::TextureView> {
        self.depth.as_ref().map(|d| d.drawn.create_view(&Default::default()))
    }

    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue, agx: &Agx, options: &Options) -> Result<Output, String> {
        let drawn = (options.lens.width, options.lens.height);
        let size = options.remap.as_ref().map_or(drawn, |r| r.size());
        tracing::info!(drawn_width = drawn.0, drawn_height = drawn.1, shown_width = size.0, shown_height = size.1, "camera target");
        if options.format != Format::Rgb && (size.0 % 2 != 0 || size.1 % 2 != 0) {
            return Err(format!("a YUV 4:2:0 image is an even size, not {}x{}", size.0, size.1));
        }
        let light = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("light"),
            size: wgpu::Extent3d { width: drawn.0, height: drawn.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: LIGHT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let lut = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("agx"),
                size: wgpu::Extent3d { width: agx.size, height: agx.size, depth_or_array_layers: agx.size },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                // Half floats: filterable on every backend, and finer than the LUT's 16-bit code values need near 1.
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(
                &agx.lut
                    .iter()
                    .map(|c| c.map(|v| half(v.clamp(0.0, 1.0))))
                    .map(|[r, g, b]| [r, g, b, half(1.0)])
                    .collect::<Vec<[u16; 4]>>(),
            ),
        );
        let lut_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let column = |j: usize| [agx.rec709_to_egamut[0][j], agx.rec709_to_egamut[1][j], agx.rec709_to_egamut[2][j], 0.0];
        let g = &options.grade;
        let tone = ToneUniform {
            egamut: [column(0), column(1), column(2)],
            range: [agx.log2_range[0], agx.log2_range[1], curve(options.tone_map.as_deref()), agx.size as f32],
            grade: [g.contrast, g.saturation, g.vignette, 0.0],
            night: [
                g.shadow_tint.extend(g.black_point).to_array(),
                g.highlight_tint.extend(g.shadow_saturation).to_array(),
                [g.grain, 0.0, 0.0, 0.0],
            ],
            remap: [if options.remap.is_some() { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
            focus: focus_uniform(options),
        };
        let tone_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tone"),
            contents: bytemuck::bytes_of(&tone),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let unfiltered = wgpu::TextureSampleType::Float { filterable: false };
        let tone_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tone"),
            entries: &[
                texture_entry(0, unfiltered, wgpu::TextureViewDimension::D2),
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: true }, wgpu::TextureViewDimension::D3),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                texture_entry(4, unfiltered, wgpu::TextureViewDimension::D2),
                texture_entry(5, unfiltered, wgpu::TextureViewDimension::D2),
            ],
        });
        let tone_module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("tone"), source: wgpu::ShaderSource::Wgsl(TONE.into()) });
        let tone_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tone"),
            bind_group_layouts: &[Some(&tone_layout)],
            immediate_size: 0,
        });
        let tone_pipeline = fullscreen(device, "tone", &tone_pipeline_layout, &tone_module, "fs", SHOWN);
        let shown = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shown"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHOWN,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        // Where each shown pixel reads the drawn light: the lens's distortion, or a 1x1 stand-in when there is none.
        let (remap_size, remap_data): ((u32, u32), Vec<[f32; 2]>) = match &options.remap {
            Some(r) => (r.size(), r.points().to_vec()),
            None => ((1, 1), vec![[0.0, 0.0]]),
        };
        let remap_view = device
            .create_texture_with_data(
                queue,
                &wgpu::TextureDescriptor {
                    label: Some("remap"),
                    size: wgpu::Extent3d { width: remap_size.0, height: remap_size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rg32Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                bytemuck::cast_slice(&remap_data),
            )
            .create_view(&Default::default());
        let shown_view = shown.create_view(&Default::default());
        let row = aligned(size.0 * 4);
        let yuv = (options.format != Format::Rgb).then(|| {
            let (luma_row, chroma_row) = (aligned(size.0), aligned(size.0));
            let chroma_at = u64::from(luma_row) * u64::from(size.1);
            let source = format!(
                "{TONE}\nconst SIZE = vec2<u32>({}u, {}u);\nconst ROWS = vec3<u32>({luma_row}u, {chroma_row}u, {chroma_at}u);\n{YUV}",
                size.0, size.1
            );
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("yuv"), source: wgpu::ShaderSource::Wgsl(source.into()) });
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("yuv"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                }],
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("yuv"),
                bind_group_layouts: &[Some(&tone_layout), Some(&layout)],
                immediate_size: 0,
            });
            let planes = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("yuv planes"),
                size: chroma_at + u64::from(chroma_row) * u64::from(size.1 / 2),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("yuv"),
                layout: &layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: planes.as_entire_binding() }],
            });
            Yuv {
                pipeline: device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("yuv"),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some("yuv"),
                    compilation_options: Default::default(),
                    cache: None,
                }),
                bind,
                planes,
                groups: (size.0.div_ceil(4).div_ceil(8), (size.1 / 2).div_ceil(8)),
                luma_row,
                chroma_row,
                chroma_at,
            }
        });
        let readback_size = match &yuv {
            Some(y) => y.chroma_at + u64::from(y.chroma_row) * u64::from(size.1 / 2),
            None => u64::from(row) * u64::from(size.1),
        };
        let readback: Vec<wgpu::Buffer> = (0..2 + options.frames_in_flight.max(1) as usize)
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("readback"),
                    size: readback_size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        // For depth of field (`Focus`).
        let depth = options.focus.is_some().then(|| Depth {
            drawn: device.create_texture(&wgpu::TextureDescriptor {
                label: Some("depth drawn"),
                size: wgpu::Extent3d { width: drawn.0, height: drawn.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            }),
        });
        let light_view = light.create_view(&Default::default());
        let lut_view = lut.create_view(&Default::default());
        // The drawn depth for depth of field, or a stand-in.
        let depth_view = match &depth {
            Some(d) => d.drawn.create_view(&Default::default()),
            None => device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("no depth"),
                    size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R32Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default()),
        };
        let tone_inputs = ToneInputs { device: device.clone(), layout: tone_layout, lut: lut_view, sampler: lut_sampler, buffer: tone_buffer.clone(), remap: remap_view, depth: depth_view };
        let tone_bind = tone_inputs.bind(&light_view);
        let chain = Chain {
            tone_pipeline,
            tone_bind,
            shown,
            shown_view,
            yuv,
            readback: readback.clone(),
            row,
            size,
            tone_inputs,
            main_binds: Vec::new(),
            in_graph: false,
            at: None,
        };
        Ok(Output {
            depth,
            light,
            tone,
            tone_buffer,
            chain: Arc::new(Mutex::new(chain)),
            format: options.format,
            size,
            row,
            ready: (0..readback.len()).map(|_| Arc::new(AtomicBool::new(false))).collect(),
            submissions: (0..readback.len()).map(|_| Arc::default()).collect(),
            readback,
            next: 0,
        })
    }

    /// The next readback buffer for this frame, whose index it returns: the output chain recorded into `encoder`
    /// (reading `light`, after the frame), or, drawn in the camera's frame (`MainOut`), left for the frame to record.
    pub(crate) fn encode(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder) -> usize {
        if self.tone.night[2][0] > 0.0 {
            self.tone.night[2][1] = (self.tone.night[2][1] + 1.0) % 1024.0;
            queue.write_buffer(&self.tone_buffer, 0, bytemuck::bytes_of(&self.tone));
        }
        let at = self.next;
        self.next = (self.next + 1) % self.readback.len();
        self.ready[at].store(false, Ordering::Release);
        *self.submissions[at].lock().unwrap_or_else(|p| p.into_inner()) = None;
        let mut chain = self.chain.lock().unwrap_or_else(|p| p.into_inner());
        if chain.in_graph {
            chain.at = Some(at);
        } else {
            chain.encode(encoder, None, at);
        }
        at
    }

    /// What to do once readback buffer `at`'s frame went out (in the submission given, on any thread): ask for it to be
    /// mapped once the GPU is done with it.
    pub(crate) fn on_submit(&self, at: usize) -> impl FnOnce(wgpu::SubmissionIndex) + Send + 'static {
        let (buffer, ready, submission) = (self.readback[at].clone(), Arc::clone(&self.ready[at]), Arc::clone(&self.submissions[at]));
        let chain = Arc::clone(&self.chain);
        move |index| {
            // The frame is drawn: no later draw writes into this buffer while it is mapped.
            let mut chain = chain.lock().unwrap_or_else(|p| p.into_inner());
            if chain.at == Some(at) {
                chain.at = None;
            }
            drop(chain);
            *submission.lock().unwrap_or_else(|p| p.into_inner()) = Some(index);
            ready.store(false, Ordering::Release);
            buffer.slice(..).map_async(wgpu::MapMode::Read, move |_| ready.store(true, Ordering::Release));
        }
    }

    /// Whether readback buffer `at`'s frame has been submitted.
    pub(crate) fn is_submitted(&self, at: usize) -> bool {
        self.submissions[at].lock().unwrap_or_else(|p| p.into_inner()).is_some()
    }

    /// Wait for readback buffer `at`'s frame alone (not frames submitted after it), until it is mapped.
    pub(crate) fn wait(&self, device: &wgpu::Device, at: usize) -> Result<(), String> {
        let submission = self.submissions[at].lock().unwrap_or_else(|p| p.into_inner()).clone();
        if let Some(index) = submission {
            device
                .poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None })
                .map_err(|e| e.to_string())?;
        }
        while !self.ready[at].load(Ordering::Acquire) {
            device.poll(wgpu::PollType::Poll).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// The mapped readback buffer `at` into `out` (packed RGB, or the YUV planes; resized, reused), and unmapped.
    pub(crate) fn take(&mut self, at: usize, out: &mut Vec<u8>) -> Result<(), String> {
        let (width, height) = self.size;
        let buffer = &self.readback[at];
        let chain = self.chain.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(yuv) = &chain.yuv {
            let (w, h) = (width as usize, height as usize);
            let (half_w, half_h) = (w / 2, h / 2);
            out.resize(w * h + 2 * half_w * half_h, 0);
            {
                let data = buffer.slice(..).get_mapped_range().map_err(|e| e.to_string())?;
                let (luma_plane, chroma_out) = out.split_at_mut(w * h);
                for (line, row) in data.chunks(yuv.luma_row as usize).take(h).zip(luma_plane.chunks_exact_mut(w)) {
                    row.copy_from_slice(&line[..w]);
                }
                let chroma = &data[yuv.chroma_at as usize..];
                match self.format {
                    Format::Nv12 => {
                        for (line, row) in chroma.chunks(yuv.chroma_row as usize).take(half_h).zip(chroma_out.chunks_exact_mut(2 * half_w)) {
                            row.copy_from_slice(&line[..2 * half_w]);
                        }
                    }
                    _ => {
                        let (u_plane, v_plane) = chroma_out.split_at_mut(half_w * half_h);
                        for ((line, u), v) in chroma
                            .chunks(yuv.chroma_row as usize)
                            .take(half_h)
                            .zip(u_plane.chunks_exact_mut(half_w))
                            .zip(v_plane.chunks_exact_mut(half_w))
                        {
                            for ((pair, u), v) in line.as_chunks::<2>().0.iter().zip(u.iter_mut()).zip(v.iter_mut()) {
                                *u = pair[0];
                                *v = pair[1];
                            }
                        }
                    }
                }
            }
            buffer.unmap();
            return Ok(());
        }
        out.resize((width * height * 3) as usize, 0);
        {
            let data = buffer.slice(..).get_mapped_range().map_err(|e| e.to_string())?;
            for (line, row) in data.chunks_exact(self.row as usize).take(height as usize).zip(out.chunks_exact_mut((width * 3) as usize)) {
                for (pixel, to) in line.as_chunks::<4>().0.iter().zip(row.as_chunks_mut::<3>().0) {
                    *to = [pixel[0], pixel[1], pixel[2]];
                }
            }
        }
        buffer.unmap();
        Ok(())
    }
}
