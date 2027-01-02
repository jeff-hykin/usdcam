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
//! the lamp's layers: what moves, and still casters that are not opaque. The still casters are on no lamp layer.

use std::collections::HashMap;
use std::sync::Mutex;

use bevy::ecs::system::Res;
use bevy::math::{Mat4, Vec3, Vec4};
use bevy::pbr::{ExtractedPointLight, LightEntity, ShadowView};
use bevy::prelude::*;
use bevy::render::renderer::{RenderContext, ViewQuery};
use bevy::render::sync_world::MainEntity;
use bevy::render::view::ExtractedView;

/// The merged still casters: each cell's bounds and triangles (world positions, three a triangle).
pub(crate) struct Cells(pub Vec<(Vec3, Vec3, Vec<[f32; 3]>)>);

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
}

/// The merged casters on the GPU, the two pipelines and the kept pictures (in the render world).
#[derive(Resource)]
pub(crate) struct LampDepth(Mutex<State>);

struct State {
    /// Each cell's bounds and vertex buffer (made on first use from `pending`), and its vertex count.
    cells: Vec<(Vec3, Vec3, wgpu::Buffer, u32)>,
    pending: Option<Cells>,
    draw: Option<(wgpu::RenderPipeline, wgpu::BindGroupLayout)>,
    copy: Option<(wgpu::RenderPipeline, wgpu::BindGroupLayout)>,
    kept: HashMap<(Entity, usize), Kept>,
    frame: u64,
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
    pub(crate) fn new(cells: Cells) -> LampDepth {
        LampDepth(Mutex::new(State { cells: Vec::new(), pending: Some(cells), draw: None, copy: None, kept: HashMap::new(), frame: 0 }))
    }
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

/// Before Bevy's shadow pass of a point or spot lamp's view: the view's kept picture of the still casters (drawn now
/// when it has none, or its view changed) written into its shadow map.
pub(crate) fn kept_lamp_depth(
    view: ViewQuery<(&ShadowView, &LightEntity, &ExtractedView)>,
    lights: Query<(&MainEntity, &ExtractedPointLight)>,
    depth: Option<Res<LampDepth>>,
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
        state.draw = Some(draw);
        state.copy = Some(copy);
    }
    let (Some((draw, draw_layout)), Some((copy, copy_layout))) = (&state.draw, &state.copy) else { return };
    state.frame += 1;
    let frame = state.frame;
    let key = (main.id(), face);
    let clip = clip_from_world(extracted);
    let size = (extracted.viewport.z.max(1), extracted.viewport.w.max(1));
    let fresh = state.kept.get(&key).is_some_and(|k| k.clip_from_world == clip && k.size == size);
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
        }
        let copy_bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: copy_layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&texture_view) }] });
        tracing::debug!(lamp = ?key.0, face, kept = state.kept.len(), "a lamp's still casters drawn into its kept picture");
        state.kept.insert(key, Kept { clip_from_world: clip, size, view: texture_view, copy: copy_bind, used: frame });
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
}
