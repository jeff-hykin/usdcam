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

//! A lamp's shadow of still geometry drawn once and kept, as games cache a lamp's static shadow map, for an unbaked
//! stage's point and spot lamps. Each of a lamp's shadow views (a point lamp's six faces, a spot lamp's one) has a
//! depth picture of the merged still casters (`world::merged_casters`) drawn from exactly that view the first frame
//! it is drawn; every frame after, the picture is written into Bevy's shadow map for the view before Bevy's own
//! shadow pass, which then keeps it (its first use of the map clears it, this one does) and draws only what is on
//! the lamp's layers: still casters that are not opaque (and moving parts that are not). The still casters are on no
//! lamp layer.
//!
//! The opaque moving parts are drawn into each view here too, over the kept picture, one draw per mesh for all its
//! parts in the view (their poses in a buffer, the parts in the view listed for it), instead of by Bevy's shadow pass,
//! which encoded a draw per part per view (~3k parts of a crowd in 12 lamp faces: ~6 ms of the drawing thread a frame).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use bevy::ecs::system::Res;
use bevy::math::{Mat4, Vec3, Vec4};
use bevy::pbr::{ExtractedPointLight, LightEntity, ShadowView};
use bevy::prelude::*;
use bevy::render::renderer::{RenderContext, RenderQueue, ViewQuery};
use bevy::render::Extract;
use bevy::render::sync_world::MainEntity;
use bevy::render::view::ExtractedView;

/// The merged still casters: each cell's bounds and triangles (world positions, three a triangle).
pub(crate) struct Cells(pub Vec<(Vec3, Vec3, Vec<[f32; 3]>)>);

/// The still casters that are not opaque, by material: how it lets light through (`still_shadow::CasterLook`) and
/// each cell's bounds and triangles (world position and texture coordinate, three a triangle). Drawn into the kept
/// pictures too, cut out where their texture lets light through as Bevy's shadow pass cuts them.
pub(crate) struct AlphaCells(pub Vec<(crate::still_shadow::CasterLook, Vec<(Vec3, Vec3, Vec<[f32; 5]>)>)>);

/// A material's casters on the GPU: its look, its texture's id (None: drawn solid, or cut by its alpha alone), the
/// bind group reading them (made once the texture is on the GPU), and each cell's bounds, vertex buffer and count.
struct AlphaGroup {
    look: [f32; 8],
    texture: Option<bevy::asset::AssetId<Image>>,
    bind: Option<wgpu::BindGroup>,
    cells: Vec<(Vec3, Vec3, wgpu::Buffer, u32)>,
}

/// The opaque moving parts' meshes (positions and triangles, in the part's frame, with their bounding sphere there)
/// and which mesh each part draws, in `BodyPoses`' order.
#[derive(Default)]
pub(crate) struct Bodies {
    pub meshes: Vec<(Vec<[f32; 3]>, Vec<u32>, Vec3, f32)>,
    pub parts: Vec<usize>,
}

/// Each opaque moving part's world from part this frame (`Bodies::parts`' order), None while it is hidden (main world,
/// extracted for `kept_lamp_depth`).
#[derive(Resource, Default)]
pub(crate) struct BodyPoses(pub Arc<Vec<Option<Mat4>>>);

/// The moving parts on the GPU: every mesh in one vertex and index buffer, the parts in mesh order with their first
/// index, index count and base vertex, and the per frame buffers (poses, each view's listed parts and clip from world).
struct BodyGpu {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    /// Each mesh's first index, index count, base vertex and bounding sphere.
    meshes: Vec<(u32, u32, i32, Vec3, f32)>,
    /// Part numbers sorted by mesh.
    order: Vec<u32>,
    parts: Vec<usize>,
    poses: wgpu::Buffer,
    listed: wgpu::Buffer,
    clips: wgpu::Buffer,
    /// How many views' slots `listed` and `clips` hold.
    slots: u32,
    bind: Option<wgpu::BindGroup>,
}

/// A view's clip from world slot in `BodyGpu::clips` (a uniform read at a dynamic offset).
const CLIP_SLOT: u64 = 256;

/// A shadow view's kept picture of the still casters.
struct Kept {
    /// The view it was drawn from (its clip from world); drawn again if the view changes.
    clip_from_world: Mat4,
    size: (u32, u32),
    /// Its texture's view, and the bind group the copy into Bevy's shadow map reads it through.
    view: wgpu::TextureView,
    copy: wgpu::BindGroup,
    /// The frame it was last used, the least recently used going first past `KEEP_VIEWS`.
    used: u64,
    /// Whether every caster was drawn (a texture not yet on the GPU leaves its casters out: drawn again next frame).
    whole: bool,
}

/// The merged casters on the GPU, the two pipelines and the kept pictures (in the render world).
#[derive(Resource)]
pub(crate) struct LampDepth(Mutex<State>);

struct State {
    /// Each cell's bounds and vertex buffer (made on first use from `pending`), and its vertex count.
    cells: Vec<(Vec3, Vec3, wgpu::Buffer, u32)>,
    pending: Option<Cells>,
    alpha_pending: Option<AlphaCells>,
    alpha: Vec<AlphaGroup>,
    alpha_draw: Option<(wgpu::RenderPipeline, wgpu::BindGroupLayout, wgpu::Sampler)>,
    draw: Option<(wgpu::RenderPipeline, wgpu::BindGroupLayout)>,
    copy: Option<(wgpu::RenderPipeline, wgpu::BindGroupLayout)>,
    kept: HashMap<(Entity, usize), Kept>,
    frame: u64,
    bodies: Option<Bodies>,
    body_gpu: Option<BodyGpu>,
    body_draw: Option<(wgpu::RenderPipeline, wgpu::BindGroupLayout)>,
    /// This frame's poses (a new Arc each frame), whether they are on the GPU yet, and the views' slots used so far.
    poses: Arc<Vec<Option<Mat4>>>,
    poses_uploaded: bool,
    slot: u32,
}

/// Pictures kept at most: a point lamp's six faces for a few more lamps than draw live shadows at once, so a lamp
/// trading places with the next one keeps its picture.
const KEEP_VIEWS: usize = 6 * 6;

/// Bevy's shadow maps' format (`CORE_3D_DEPTH_FORMAT`).
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

const SHADER: &str = r#"
@group(0) @binding(0) var<uniform> clip_from_world: mat4x4<f32>;
@vertex fn draw_vs(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
    return clip_from_world * vec4<f32>(p, 1.0);
}

@group(0) @binding(0) var kept: texture_depth_2d;
@vertex fn copy_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn copy_fs(@builtin(position) at: vec4<f32>) -> @builtin(frag_depth) f32 {
    return textureLoad(kept, vec2<i32>(at.xy), 0);
}
"#;

impl LampDepth {
    pub(crate) fn new(cells: Cells, alpha: AlphaCells, bodies: Bodies) -> LampDepth {
        LampDepth(Mutex::new(State {
            cells: Vec::new(),
            pending: Some(cells),
            alpha_pending: Some(alpha),
            alpha: Vec::new(),
            alpha_draw: None,
            draw: None,
            copy: None,
            kept: HashMap::new(),
            frame: 0,
            bodies: (!bodies.parts.is_empty()).then_some(bodies),
            body_gpu: None,
            body_draw: None,
            poses: Arc::default(),
            poses_uploaded: true,
            slot: 0,
        }))
    }
}

/// The moving parts' poses of the frame into the render world.
pub(crate) fn extract_body_poses(poses: Extract<Option<Res<BodyPoses>>>, depth: Option<Res<LampDepth>>) {
    let (Some(poses), Some(depth)) = (poses.as_ref(), depth) else { return };
    let mut state = depth.0.lock().unwrap_or_else(|p| p.into_inner());
    state.poses = Arc::clone(&poses.0);
    state.poses_uploaded = false;
    state.slot = 0;
}

const BODY_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> clip_from_world: mat4x4<f32>;
@group(0) @binding(1) var<storage, read> poses: array<mat4x4<f32>>;
@group(0) @binding(2) var<storage, read> listed: array<u32>;
@vertex fn body_vs(@location(0) p: vec3<f32>, @builtin(instance_index) i: u32) -> @builtin(position) vec4<f32> {
    return clip_from_world * (poses[listed[i]] * vec4<f32>(p, 1.0));
}
"#;

fn body_pipeline(device: &wgpu::Device) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("lamp depth bodies"), source: wgpu::ShaderSource::Wgsl(BODY_SHADER.into()) });
    let storage = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lamp depth bodies"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(64) },
                count: None,
            },
            storage(1),
            storage(2),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("lamp depth bodies"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("lamp depth bodies"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("body_vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3] })],
        },
        fragment: None,
        primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(), bias: Default::default() }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    (pipeline, layout)
}

impl BodyGpu {
    fn new(device: &wgpu::Device, bodies: Bodies) -> BodyGpu {
        use wgpu::util::DeviceExt;
        let (mut vertices, mut indices, mut meshes) = (Vec::new(), Vec::new(), Vec::new());
        for (positions, triangles, center, radius) in &bodies.meshes {
            meshes.push((indices.len() as u32, triangles.len() as u32, vertices.len() as i32, *center, *radius));
            vertices.extend_from_slice(positions);
            indices.extend_from_slice(triangles);
        }
        tracing::info!(meshes = bodies.meshes.len(), parts = bodies.parts.len(), "moving parts drawn into the lamps' shadow views");
        let mut order: Vec<u32> = (0..bodies.parts.len() as u32).collect();
        order.sort_by_key(|&p| bodies.parts[p as usize]);
        let buffer = |label, contents: &[u8], usage| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage });
        let poses = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lamp depth body poses"),
            size: (bodies.parts.len().max(1) * 64) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (listed, clips) = slot_buffers(device, bodies.parts.len(), 0);
        BodyGpu {
            vertices: buffer("lamp depth body vertices", bytemuck::cast_slice(&vertices), wgpu::BufferUsages::VERTEX),
            indices: buffer("lamp depth body indices", bytemuck::cast_slice(&indices), wgpu::BufferUsages::INDEX),
            meshes,
            order,
            parts: bodies.parts,
            poses,
            listed,
            clips,
            slots: 0,
            bind: None,
        }
    }
}

/// Buffers for `slots` views' listed parts (each `parts` long) and clips from world.
fn slot_buffers(device: &wgpu::Device, parts: usize, slots: u32) -> (wgpu::Buffer, wgpu::Buffer) {
    let usage = |u| u | wgpu::BufferUsages::COPY_DST;
    let listed = device.create_buffer(&wgpu::BufferDescriptor { label: Some("lamp depth listed parts"), size: (parts.max(1) * 4 * slots.max(1) as usize) as u64, usage: usage(wgpu::BufferUsages::STORAGE), mapped_at_creation: false });
    let clips = device.create_buffer(&wgpu::BufferDescriptor { label: Some("lamp depth view clips"), size: CLIP_SLOT * slots.max(1) as u64, usage: usage(wgpu::BufferUsages::UNIFORM), mapped_at_creation: false });
    (listed, clips)
}

/// Whether a sphere is wholly outside a view's sides or behind its near plane (reverse z).
fn sphere_outside(clip: &Mat4, center: Vec3, radius: f32) -> bool {
    let rows = [clip.row(0), clip.row(1), clip.row(2), clip.row(3)];
    let planes = [rows[3] + rows[0], rows[3] - rows[0], rows[3] + rows[1], rows[3] - rows[1], rows[3] - rows[2]];
    let p = center.extend(1.0);
    planes.iter().any(|plane| plane.dot(p) < -radius * plane.truncate().length())
}

/// Bevy's clip from world for a view, as its view uniform has it.
fn clip_from_world(view: &ExtractedView) -> Mat4 {
    view.clip_from_world.unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse())
}

/// Whether a box is wholly outside a view (every corner past one side of its clip volume; reverse z, infinite far).
fn outside(clip_from_world: &Mat4, low: Vec3, high: Vec3) -> bool {
    let corners: Vec<Vec4> = (0..8)
        .map(|k| clip_from_world.mul_vec4(Vec4::new(if k & 1 == 0 { low.x } else { high.x }, if k & 2 == 0 { low.y } else { high.y }, if k & 4 == 0 { low.z } else { high.z }, 1.0)))
        .collect();
    let all = |f: &dyn Fn(&Vec4) -> bool| corners.iter().all(f);
    all(&|c| c.x > c.w) || all(&|c| c.x < -c.w) || all(&|c| c.y > c.w) || all(&|c| c.y < -c.w) || all(&|c| c.z > c.w)
}

fn pipelines(device: &wgpu::Device) -> ((wgpu::RenderPipeline, wgpu::BindGroupLayout), (wgpu::RenderPipeline, wgpu::BindGroupLayout)) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("lamp depth"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
    let entry = |binding, ty, visibility| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
    let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lamp depth draw"),
        entries: &[entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, wgpu::ShaderStages::VERTEX)],
    });
    let copy_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lamp depth copy"),
        entries: &[entry(0, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, wgpu::ShaderStages::FRAGMENT)],
    });
    let depth = |compare| Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(true), depth_compare: Some(compare), stencil: Default::default(), bias: Default::default() });
    let pipeline = |label, layout: &wgpu::BindGroupLayout, vs, fs: Option<&str>, buffers: &[Option<wgpu::VertexBufferLayout>], compare| {
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(layout)], immediate_size: 0 });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), compilation_options: Default::default(), buffers },
            fragment: fs.map(|fs| wgpu::FragmentState { module: &module, entry_point: Some(fs), compilation_options: Default::default(), targets: &[] }),
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: depth(compare),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    let vertex = [Some(wgpu::VertexBufferLayout { array_stride: 12, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3] })];
    // As Bevy's shadow pipeline draws: nearer is greater (reverse z), no depth bias (it is applied when sampled).
    let draw = pipeline("lamp depth draw", &draw_layout, "draw_vs", None, &vertex, wgpu::CompareFunction::GreaterEqual);
    let copy = pipeline("lamp depth copy", &copy_layout, "copy_vs", Some("copy_fs"), &[], wgpu::CompareFunction::Always);
    ((draw, draw_layout), (copy, copy_layout))
}

const ALPHA_SHADER: &str = r#"
@group(0) @binding(0) var<uniform> clip_from_world: mat4x4<f32>;
struct Look { u: vec2<f32>, v: vec2<f32>, t: vec2<f32>, alpha: f32, cutoff: f32 }
@group(1) @binding(0) var<uniform> look: Look;
@group(1) @binding(1) var color: texture_2d<f32>;
@group(1) @binding(2) var color_sampler: sampler;
struct Out { @builtin(position) at: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn vs(@location(0) p: vec3<f32>, @location(1) uv: vec2<f32>) -> Out {
    return Out(clip_from_world * vec4<f32>(p, 1.0), look.u * uv.x + look.v * uv.y + look.t);
}
@fragment fn fs(in: Out) {
    if look.cutoff >= 0.0 && look.alpha * textureSample(color, color_sampler, in.uv).a < look.cutoff {
        discard;
    }
}
"#;

/// The pipeline drawing the still casters that are not opaque into a kept picture (`ALPHA_SHADER`), its look's bind
/// group layout and the sampler their textures are read with.
fn alpha_pipeline(device: &wgpu::Device, view_layout: &wgpu::BindGroupLayout) -> (wgpu::RenderPipeline, wgpu::BindGroupLayout, wgpu::Sampler) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("lamp depth casters not opaque"), source: wgpu::ShaderSource::Wgsl(ALPHA_SHADER.into()) });
    let entry = |binding, ty, visibility| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lamp depth caster look"),
        entries: &[
            entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, wgpu::ShaderStages::VERTEX_FRAGMENT),
            entry(1, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, wgpu::ShaderStages::FRAGMENT),
            entry(2, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), wgpu::ShaderStages::FRAGMENT),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("lamp depth casters not opaque"), bind_group_layouts: &[Some(view_layout), Some(&layout)], immediate_size: 0 });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("lamp depth casters not opaque"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 20, step_mode: wgpu::VertexStepMode::Vertex, attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2] })],
        },
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[] }),
        primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::GreaterEqual), stencil: Default::default(), bias: Default::default() }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("lamp depth caster texture"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    (pipeline, layout, sampler)
}

/// A one-texel white texture, for casters cut by their material's alpha alone.
fn white_view(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    use wgpu::util::DeviceExt;
    let texture = device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: Some("lamp depth white"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &[255, 255, 255, 255],
    );
    texture.create_view(&Default::default())
}

/// Before Bevy's shadow pass of a point or spot lamp's view: the view's kept picture of the still casters (drawn now
/// when it has none, or its view changed) written into its shadow map.
pub(crate) fn kept_lamp_depth(
    view: ViewQuery<(&ShadowView, &LightEntity, &ExtractedView)>,
    lights: Query<(&MainEntity, &ExtractedPointLight)>,
    depth: Option<Res<LampDepth>>,
    queue: Res<RenderQueue>,
    images: Res<bevy::render::render_asset::RenderAssets<bevy::render::texture::GpuImage>>,
    mut ctx: RenderContext,
) {
    let Some(depth) = depth else { return };
    let (shadow, light, extracted) = view.into_inner();
    let (light_entity, face) = match light {
        LightEntity::Point { light_entity, face_index } => (*light_entity, *face_index),
        LightEntity::Spot { light_entity } => (*light_entity, 0),
        LightEntity::Directional { .. } => return,
    };
    let Ok((main, point)) = lights.get(light_entity) else { return };
    let (origin, range) = (point.transform.translation(), point.range);
    let mut state = depth.0.lock().unwrap_or_else(|p| p.into_inner());
    let state = &mut *state;
    let device = ctx.render_device().wgpu_device().clone();
    if let Some(cells) = state.pending.take() {
        use wgpu::util::DeviceExt;
        for (low, high, positions) in cells.0 {
            if positions.is_empty() {
                continue;
            }
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("still casters"), contents: bytemuck::cast_slice(&positions), usage: wgpu::BufferUsages::VERTEX });
            state.cells.push((low, high, buffer, positions.len() as u32));
        }
        let (draw, copy) = pipelines(&device);
        if let Some(alpha) = state.alpha_pending.take() {
            use wgpu::util::DeviceExt;
            for (look, cells) in alpha.0 {
                let cells: Vec<(Vec3, Vec3, wgpu::Buffer, u32)> = cells
                    .into_iter()
                    .filter(|c| !c.2.is_empty())
                    .map(|(low, high, vertices)| {
                        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("still casters not opaque"), contents: bytemuck::cast_slice(&vertices), usage: wgpu::BufferUsages::VERTEX });
                        (low, high, buffer, vertices.len() as u32)
                    })
                    .collect();
                if cells.is_empty() {
                    continue;
                }
                let [u, v, t] = look.uv;
                // Textured and cut out: its texture's id; else drawn solid or cut by its alpha alone, through white.
                let texture = look.texture.as_ref().filter(|_| look.cutoff >= 0.0).map(|h| h.id());
                state.alpha.push(AlphaGroup { look: [u[0], u[1], v[0], v[1], t[0], t[1], look.alpha, look.cutoff], texture, bind: None, cells });
            }
            state.alpha_draw = Some(alpha_pipeline(&device, &draw.1));
        }
        state.draw = Some(draw);
        state.copy = Some(copy);
    }
    let (Some((draw, draw_layout)), Some((copy, copy_layout))) = (&state.draw, &state.copy) else { return };
    state.frame += 1;
    let frame = state.frame;
    let key = (main.id(), face);
    let clip = clip_from_world(extracted);
    let size = (extracted.viewport.z.max(1), extracted.viewport.w.max(1));
    let fresh = state.kept.get(&key).is_some_and(|k| k.clip_from_world == clip && k.size == size && k.whole);
    if !fresh {
        // The least recently used pictures go past the most kept.
        while state.kept.len() >= KEEP_VIEWS {
            let Some(oldest) = state.kept.iter().min_by_key(|(_, k)| k.used).map(|(k, _)| *k) else { break };
            state.kept.remove(&oldest);
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("kept lamp depth"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let texture_view = texture.create_view(&Default::default());
        let uniform = {
            use wgpu::util::DeviceExt;
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("kept lamp depth view"), contents: bytemuck::cast_slice(&clip.to_cols_array()), usage: wgpu::BufferUsages::UNIFORM })
        };
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: draw_layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }] });
        let (mut whole, mut white) = (true, None);
        let queue = &queue;
        let encoder = ctx.command_encoder();
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("kept lamp depth draw"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &texture_view, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(draw);
            pass.set_bind_group(0, &bind, &[]);
            // Only the cells within the lamp's reach (nothing past it can shadow what it lights) and in the view.
            for (low, high, buffer, vertices) in &state.cells {
                if (origin.clamp(*low, *high) - origin).length() > range || outside(&clip, *low, *high) {
                    continue;
                }
                pass.set_vertex_buffer(0, buffer.slice(..));
                pass.draw(0..*vertices, 0..1);
            }
            // The casters that are not opaque, cut out by their texture's alpha.
            if let Some((pipeline, layout, sampler)) = &state.alpha_draw {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind, &[]);
                for group in &mut state.alpha {
                    if group.bind.is_none() {
                        let view = match group.texture {
                            Some(id) => match images.get(id) {
                                Some(image) => (*image.texture_view).clone(),
                                None => {
                                    whole = false;
                                    continue;
                                }
                            },
                            None => white.get_or_insert_with(|| white_view(&device, &queue)).clone(),
                        };
                        use wgpu::util::DeviceExt;
                        let look = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("lamp depth caster look"), contents: bytemuck::cast_slice(&group.look), usage: wgpu::BufferUsages::UNIFORM });
                        group.bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("lamp depth caster look"),
                            layout,
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: look.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
                            ],
                        }));
                    }
                    let Some(group_bind) = &group.bind else { continue };
                    pass.set_bind_group(1, group_bind, &[]);
                    for (low, high, buffer, vertices) in &group.cells {
                        if (origin.clamp(*low, *high) - origin).length() > range || outside(&clip, *low, *high) {
                            continue;
                        }
                        pass.set_vertex_buffer(0, buffer.slice(..));
                        pass.draw(0..*vertices, 0..1);
                    }
                }
            }
        }
        let copy_bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: copy_layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&texture_view) }] });
        tracing::debug!(lamp = ?key.0, face, kept = state.kept.len(), "a lamp's still casters drawn into its kept picture");
        state.kept.insert(key, Kept { clip_from_world: clip, size, view: texture_view, copy: copy_bind, used: frame, whole });
    }
    // The opaque moving parts in this view: their poses on the GPU once a frame, then the ones in reach and in view
    // listed in this view's slot, a draw per mesh.
    let mut body_draws: Vec<(u32, u32, i32, u32, u32)> = Vec::new();
    let mut body_slot = 0u32;
    if let Some(bodies) = state.bodies.take() {
        state.body_gpu = Some(BodyGpu::new(&device, bodies));
        state.body_draw = Some(body_pipeline(&device));
    }
    if let (Some(gpu), Some((_, layout))) = (state.body_gpu.as_mut(), state.body_draw.as_ref()) {
        if !state.poses_uploaded && state.poses.len() == gpu.parts.len() {
            let flat: Vec<[f32; 16]> = state.poses.iter().map(|p| p.unwrap_or(Mat4::ZERO).to_cols_array()).collect();
            queue.write_buffer(&gpu.poses, 0, bytemuck::cast_slice(&flat));
            state.poses_uploaded = true;
        }
        if state.poses_uploaded && state.poses.len() == gpu.parts.len() {
            let mut listed: Vec<u32> = Vec::new();
            for &p in &gpu.order {
                let Some(pose) = state.poses[p as usize] else { continue };
                let mesh = gpu.parts[p as usize];
                let (first, count, base, center, radius) = gpu.meshes[mesh];
                let scale = pose.x_axis.truncate().length().max(pose.y_axis.truncate().length()).max(pose.z_axis.truncate().length());
                let (c, r) = (pose.transform_point3(center), radius * scale);
                if c.distance(origin) - r > range || sphere_outside(&clip, c, r) {
                    continue;
                }
                let at = listed.len() as u32;
                listed.push(p);
                match body_draws.last_mut() {
                    Some(d) if d.0 == first && d.2 == base && d.4 == at => d.4 = at + 1,
                    _ => body_draws.push((first, count, base, at, at + 1)),
                }
            }
            if !listed.is_empty() {
                if state.slot >= gpu.slots {
                    gpu.slots = (state.slot + 1).max(gpu.slots * 2).max(16);
                    (gpu.listed, gpu.clips) = slot_buffers(&device, gpu.parts.len(), gpu.slots);
                    gpu.bind = None;
                }
                if gpu.bind.is_none() {
                    gpu.bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("lamp depth bodies"),
                        layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &gpu.clips, offset: 0, size: wgpu::BufferSize::new(64) }) },
                            wgpu::BindGroupEntry { binding: 1, resource: gpu.poses.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: gpu.listed.as_entire_binding() },
                        ],
                    }));
                }
                tracing::debug!(face, parts = listed.len(), draws = body_draws.len(), "moving parts in a lamp's shadow view");
                body_slot = state.slot;
                state.slot += 1;
                let base_instance = body_slot * gpu.parts.len() as u32;
                for d in &mut body_draws {
                    d.3 += base_instance;
                    d.4 += base_instance;
                }
                queue.write_buffer(&gpu.listed, (base_instance as u64) * 4, bytemuck::cast_slice(&listed));
                queue.write_buffer(&gpu.clips, body_slot as u64 * CLIP_SLOT, bytemuck::cast_slice(&clip.to_cols_array()));
            } else {
                body_draws.clear();
            }
        }
    }
    let Some(kept) = state.kept.get_mut(&key) else { return };
    kept.used = frame;
    let _ = &kept.view;
    // The shadow map's first use this frame (this one) clears it; Bevy's pass after it keeps what is written here.
    let attachment = shadow.depth_attachment.get_attachment(wgpu::StoreOp::Store);
    let encoder = ctx.command_encoder();
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("kept lamp depth copy"),
        color_attachments: &[],
        depth_stencil_attachment: Some(attachment),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_viewport(extracted.viewport.x as f32, extracted.viewport.y as f32, size.0 as f32, size.1 as f32, 0.0, 1.0);
    pass.set_pipeline(copy);
    pass.set_bind_group(0, &kept.copy, &[]);
    pass.draw(0..3, 0..1);
    if let (false, Some(gpu), Some((pipeline, _))) = (body_draws.is_empty(), state.body_gpu.as_ref(), state.body_draw.as_ref()) {
        let Some(bind) = gpu.bind.as_ref() else { return };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind, &[(body_slot as u64 * CLIP_SLOT) as u32]);
        pass.set_vertex_buffer(0, gpu.vertices.slice(..));
        pass.set_index_buffer(gpu.indices.slice(..), wgpu::IndexFormat::Uint32);
        for &(first, count, base, start, end) in &body_draws {
            pass.draw_indexed(first..first + count, base, start..end);
        }
    }
}
