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

//! A spot lamp's shadow of still geometry, drawn once and kept, as games cache a lamp's static shadow map: while a
//! lamp draws a live shadow (one of the few nearest the camera, in a baked stage), what never moves is drawn into a
//! picture from the lamp of how far it sees, once, when the lamp becomes one of them; Bevy's shadow of the lamp then
//! draws only what moves, and `shaders/baked_ao.wesl` takes the darker of the two.

use std::sync::Arc;

use bevy::{
    asset::RenderAssetUsages,
    image::{ImageSampler, ImageSamplerDescriptor},
    prelude::*,
    render::{render_asset::RenderAssets, render_resource::TextureUsages, texture::GpuImage},
};
use glam::{Mat4, Vec3};
use rayon::prelude::*;

/// Lamps whose still shadow is kept at once (side by side in one picture): the most `lampShadows` asks for.
pub(crate) const STILL_SLOTS: usize = 4;

/// A still mesh's triangles that cast lamp shadows: corners as x, y, z, u, v (the world's, uv as the mesh's).
#[derive(Clone)]
pub(crate) enum Corners {
    /// Its own (a baked part's tile, or the rest of a part).
    Own(Arc<Vec<[f32; 5]>>),
    /// A shared mesh's (`StillCasters::meshes`), placed.
    Placed { mesh: usize, transform: Mat4 },
    /// Triangles of a part of a cell's scene, which the cell keeps while it is in the world.
    Part { scene: Arc<crate::scene::Scene>, part: usize, triangles: Arc<Vec<u32>> },
}

#[derive(Clone)]
pub(crate) struct Caster {
    pub material: usize,
    pub center: Vec3,
    pub radius: f32,
    pub corners: Corners,
}

/// How a material's surface lets light through: its base color texture's alpha (as Bevy's shadow pass reads it).
#[derive(Clone)]
pub(crate) struct CasterLook {
    pub texture: Option<Handle<Image>>,
    /// Base color alpha.
    pub alpha: f32,
    /// Below this alpha it lets light through (-1: never).
    pub cutoff: f32,
    /// The material's uv transform (columns of a 2x3 matrix).
    pub uv: [[f32; 2]; 3],
}

/// A cell's still geometry casting kept lamp shadows: its casters (placed ones name its `meshes`), its materials' looks, its bounds.
pub(crate) struct CellCasters {
    pub casters: Vec<Caster>,
    pub meshes: Vec<Arc<Vec<[f32; 5]>>>,
    pub looks: Vec<(usize, CasterLook)>,
    pub bounds: (Vec3, Vec3),
}

/// The still geometry that casts lamp shadows, and the lamps.
#[derive(Clone)]
pub(crate) struct StillCasters {
    pub casters: Vec<Caster>,
    pub meshes: Vec<Arc<Vec<[f32; 5]>>>,
    /// The cells in the world, each its casters and its own meshes (`CellCasters`).
    pub cells: Vec<(usize, Arc<Vec<Caster>>, Arc<Vec<Arc<Vec<[f32; 5]>>>>)>,
    pub looks: Vec<CasterLook>,
    pub lamps: Vec<crate::scene::Lamp>,
    /// How far from a lamp its live shadow reaches (look `lampShadowRange`).
    pub range: f32,
    /// Texels on a side of a lamp's picture (look `spotShadowSize`).
    pub size: u32,
    /// Look `spotShadowWeight`: written in the state row for the shader.
    pub weight: f32,
}

impl StillCasters {
    /// Whether lamp `i`'s still shadow is kept (a spot lamp; an omni lamp's stays Bevy's).
    pub(crate) fn keeps(lamps: &[crate::scene::Lamp], i: usize) -> bool {
        lamps.get(i).is_some_and(|l| !l.omni && l.cone > -1.0)
    }
}

/// The pictures, and which lamp each slot holds.
pub(crate) struct StillShadows {
    casters: Arc<StillCasters>,
    /// The casters of lamps gathered ahead (the next nearest), on the GPU, and those being gathered.
    ready: std::collections::HashMap<usize, Ready>,
    gathering: std::collections::HashSet<usize>,
    gathered: (std::sync::mpsc::Sender<(usize, Gathered)>, std::sync::mpsc::Receiver<(usize, Gathered)>),
    /// The pictures side by side (R16Float, the lamp's distance to what it sees), as materials bind it.
    pub(crate) image: Handle<Image>,
    depth: wgpu::TextureView,
    pipeline: wgpu::RenderPipeline,
    clear: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    blank: wgpu::TextureView,
    /// Per slot: the lamp (scene index) whose still shadow it holds, and whether it is drawn yet.
    slots: [Option<(usize, bool)>; STILL_SLOTS],
    /// The lamps drawing live shadows, and whether the picture's state row is to be written again.
    live: Vec<usize>,
    state_stale: bool,
    /// Lamps whose casters changed while they were being gathered: what comes back is dropped.
    stale: std::collections::HashSet<usize>,
}

/// A lamp's view: clip from world, as the shader projects a point into its picture.
pub(crate) fn lamp_view(l: &crate::scene::Lamp, range: f32) -> Mat4 {
    let axis = l.axis.normalize_or(Vec3::NEG_Z);
    let up = if axis.z.abs() > 0.9 { Vec3::X } else { Vec3::Z };
    Mat4::perspective_rh(2.0 * half_angle(l), 1.0, NEAR, range.max(2.0 * NEAR)) * Mat4::look_to_rh(l.position, axis, up)
}

/// How close to a lamp something may be and still cast no shadow of it, meters: its own fixture around its light (a
/// lamp head's glowing sphere), as Bevy's spot shadow's near plane (`SpotLight::shadow_map_near_z`) and the bake
/// (`bake::Settings::lamp_near`) leave it out.
const NEAR: f32 = 0.1;

/// Half the angle a lamp's picture spans: its cone's (at most 85 degrees).
fn half_angle(l: &crate::scene::Lamp) -> f32 {
    l.cone.clamp(-1.0, 1.0).acos().clamp(0.05, 85f32.to_radians())
}

const SHADER: &str = r#"
struct View { clip_from_world: mat4x4<f32>, lamp: vec4<f32>, uv0: vec4<f32>, uv1: vec4<f32>, alpha: vec4<f32> }
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var color: texture_2d<f32>;
@group(0) @binding(2) var color_sampler: sampler;
struct Out { @builtin(position) clip: vec4<f32>, @location(0) world: vec3<f32>, @location(1) uv: vec2<f32> }
@vertex fn vs(@location(0) p: vec3<f32>, @location(1) uv: vec2<f32>) -> Out {
    var out: Out;
    out.clip = view.clip_from_world * vec4<f32>(p, 1.0);
    out.world = p;
    // As the mesh's uv (v flipped, world.rs mesh_of) through the material's transform.
    let flipped = vec2<f32>(uv.x, 1.0 - uv.y);
    out.uv = view.uv0.xy * flipped.x + view.uv0.zw * flipped.y + view.uv1.xy;
    return out;
}
// Nothing seen, at the far plane: a slot's square before its casters are drawn.
@vertex fn clear_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 1.0, 1.0);
}
@fragment fn clear_fs() -> @location(0) vec4<f32> {
    return vec4<f32>(65504.0, 0.0, 0.0, 1.0);
}
@fragment fn fs(in: Out) -> @location(0) vec4<f32> {
    if view.alpha.y >= 0.0 && view.alpha.x * textureSample(color, color_sampler, in.uv).a < view.alpha.y {
        discard;
    }
    return vec4<f32>(distance(in.world, view.lamp.xyz), 0.0, 0.0, 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewUniform {
    clip_from_world: [[f32; 4]; 4],
    lamp: [f32; 4],
    uv0: [f32; 4],
    uv1: [f32; 4],
    alpha: [f32; 4],
}

/// What the pictures hold where nothing is: farther than any lamp reaches (half's largest).
const NOTHING: f64 = 65504.0;

/// The pictures of `STILL_SLOTS` lamps side by side, `size` texels on a side each, as materials bind them, and a last
/// row of state: per lamp of the lamp table (`bake::SLOT_LAMPS`) 1 while it draws a live shadow, and from
/// `STATE_SLOTS_AT` per slot its lamp plus one (0: none). Marked there, not in the materials, a change of the live
/// lamps changes no material (each changed one Bevy would prepare again).
pub(crate) const STATE_SLOTS_AT: u32 = crate::bake::SLOT_LAMPS as u32;

pub(crate) fn image(world: &mut World, size: u32) -> Handle<Image> {
    let size = size.max(1);
    let extent = bevy::render::render_resource::Extent3d { width: (size * STILL_SLOTS as u32).max(STATE_SLOTS_AT + STILL_SLOTS as u32 + 1), height: size + 1, depth_or_array_layers: 1 };
    // Filled as Bevy's `Image::new_fill` fills it, but by copies of whole runs, not a byte at a time (~15 ms).
    let mut image = Image::new_uninit(extent, bevy::render::render_resource::TextureDimension::D2, bevy::render::render_resource::TextureFormat::R16Float, RenderAssetUsages::RENDER_WORLD);
    image.data = Some(half::f16::from_f64(NOTHING).to_le_bytes().repeat((extent.width * extent.height) as usize));
    image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_DST;
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor::nearest());
    world.resource_mut::<Assets<Image>>().add(image)
}

impl StillShadows {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue, casters: StillCasters, image: Handle<Image>) -> StillShadows {
        let size = casters.size.max(1);
        let depth = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("still shadow depth"),
                // As large as the picture (a pass's attachments are one size); each slot uses its square.
                size: wgpu::Extent3d { width: (size * STILL_SLOTS as u32).max(STATE_SLOTS_AT + STILL_SLOTS as u32 + 1), height: size + 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let blank = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("still shadow blank"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(blank.as_image_copy(), &[255; 4], wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: None }, wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("still shadow"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("still shadow"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("still shadow"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("still shadow"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 20,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2],
                })],
            },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::R16Float.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let clear_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("still shadow clear"), bind_group_layouts: &[], immediate_size: 0 });
        let clear = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("still shadow clear"),
            layout: Some(&clear_layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("clear_vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("clear_fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::R16Float.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        StillShadows { casters: Arc::new(casters), ready: Default::default(), gathering: Default::default(), gathered: std::sync::mpsc::channel(), image, depth, pipeline, clear, layout, sampler, blank: blank.create_view(&Default::default()), slots: [None; STILL_SLOTS], live: Vec::new(), state_stale: true, stale: Default::default() }
    }

    /// Cell `id`'s casters put in (Some, it joined) or taken out (None, it left), each kept lamp reaching it drawn again.
    pub(crate) fn change_cell(&mut self, id: usize, cell: Option<CellCasters>) {
        let mut casters = (*self.casters).clone();
        let bounds = casters.cells.iter().find(|c| c.0 == id).filter(|c| !c.1.is_empty()).map(|c| bounds_of(&c.1));
        casters.cells.retain(|c| c.0 != id);
        let mut reach = bounds.into_iter().collect::<Vec<_>>();
        if let Some(cell) = cell {
            reach.push(cell.bounds);
            for (i, look) in cell.looks {
                if casters.looks.len() <= i {
                    casters.looks.resize(i + 1, CasterLook { texture: None, alpha: 1.0, cutoff: -1.0, uv: [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]] });
                }
                casters.looks[i] = look;
            }
            casters.cells.push((id, Arc::new(cell.casters), Arc::new(cell.meshes)));
        }
        let touched: Vec<usize> = (0..casters.lamps.len())
            .filter(|&i| StillCasters::keeps(&casters.lamps, i))
            .filter(|&i| reach.iter().any(|(low, high)| crate::world::lit_by(&casters.lamps[i], casters.range, (*low + *high) / 2.0, (*high - *low).length() / 2.0)))
            .collect();
        self.casters = Arc::new(casters);
        for lamp in touched {
            self.ready.remove(&lamp);
            if self.gathering.contains(&lamp) {
                self.stale.insert(lamp);
            }
            for slot in self.slots.iter_mut().flatten().filter(|(l, _)| *l == lamp) {
                slot.1 = false;
            }
        }
    }

    /// Give the lamps drawing live shadows (`live`, scene indices) slots, keeping a lamp's where it already has one.
    /// Per slot, the lamp it holds; true when that changed.
    pub(crate) fn assign(&mut self, live: &[usize]) -> bool {
        self.live = live.to_vec();
        self.state_stale = true;
        let wanted: Vec<usize> = live.iter().copied().filter(|&i| StillCasters::keeps(&self.casters.lamps, i)).take(STILL_SLOTS).collect();
        let mut changed = false;
        for slot in &mut self.slots {
            if slot.is_some_and(|(lamp, _)| !wanted.contains(&lamp)) {
                *slot = None;
                changed = true;
            }
        }
        for lamp in wanted {
            if self.slots.iter().any(|s| s.is_some_and(|(l, _)| l == lamp)) {
                continue;
            }
            if let Some(free) = self.slots.iter_mut().find(|s| s.is_none()) {
                *free = Some((lamp, false));
                changed = true;
            }
        }
        changed
    }

    /// Gather the casters of `lamps` (the next nearest, likely to draw a live shadow soon) on other cores, so a lamp
    /// joining the live ones draws its picture without gathering then; the oldest gathered beyond a few are dropped.
    pub(crate) fn prefetch(&mut self, lamps: &[usize], device: &wgpu::Device, queue: &wgpu::Queue) {
        while let Ok((lamp, gathered)) = self.gathered.1.try_recv() {
            self.gathering.remove(&lamp);
            if !self.stale.remove(&lamp) {
                self.ready.insert(lamp, Ready::new(device, queue, gathered));
            }
        }
        let held: Vec<usize> = self.slots.iter().flatten().map(|(l, _)| *l).collect();
        // Kept a while (a lamp's rank flickers as the camera moves), the farthest dropped past a few.
        while self.ready.len() > 2 * STILL_SLOTS {
            let position = |l: &usize| self.casters.lamps[*l].position;
            let at = lamps.first().map_or(Vec3::ZERO, |l| position(l));
            let Some(&far) = self.ready.keys().max_by(|a, b| position(a).distance(at).total_cmp(&position(b).distance(at))) else { break };
            self.ready.remove(&far);
        }
        for &lamp in lamps.iter().filter(|&&i| StillCasters::keeps(&self.casters.lamps, i)) {
            if self.ready.contains_key(&lamp) || self.gathering.contains(&lamp) || held.contains(&lamp) {
                continue;
            }
            self.gathering.insert(lamp);
            let (casters, send) = (self.casters.clone(), self.gathered.0.clone());
            // On one core: the frame being drawn keeps the rest.
            rayon::spawn(move || {
                let _ = send.send((lamp, gather(&casters, lamp, false)));
            });
        }
    }

    /// Whether a slot's lamp is not drawn yet.
    pub(crate) fn pending(&self) -> bool {
        self.slots.iter().any(|s| s.is_some_and(|(_, drawn)| !drawn))
    }

    /// Draw the slots not drawn yet, once their picture and the casters' textures are on the GPU (`render`, the render
    /// world). Whether a frame drawn before this one lacks them (one is still waiting, or was drawn just now).
    pub(crate) fn draw(&mut self, render: &World, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if !self.pending() && !self.state_stale {
            return false;
        }
        let images = render.resource::<RenderAssets<GpuImage>>();
        let Some(target) = images.get(&self.image) else { return true };
        let drawn = self.draw_slots(images, target, device, queue);
        // The state row, once the slots it names are drawn.
        if !self.pending() && self.state_stale {
            let size = self.casters.size.max(1);
            let mut row = vec![half::f16::ZERO; (STATE_SLOTS_AT as usize) + STILL_SLOTS + 1];
            row[STATE_SLOTS_AT as usize + STILL_SLOTS] = half::f16::from_f32(self.casters.weight);
            for &l in self.live.iter().filter(|&&l| l < STATE_SLOTS_AT as usize) {
                row[l] = half::f16::ONE;
            }
            for (k, slot) in self.slots.iter().enumerate() {
                row[STATE_SLOTS_AT as usize + k] = half::f16::from_f32(slot.map_or(0.0, |(l, _)| l as f32 + 1.0));
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &target.texture, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: size, z: 0 }, aspect: wgpu::TextureAspect::All },
                bytemuck::cast_slice(&row),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row.len() as u32 * 2), rows_per_image: None },
                wgpu::Extent3d { width: row.len() as u32, height: 1, depth_or_array_layers: 1 },
            );
            self.state_stale = false;
            return true;
        }
        drawn
    }

    /// Draw the slots not drawn yet, once the casters' textures are on the GPU. Whether a frame drawn before this one
    /// lacks them.
    fn draw_slots(&mut self, images: &RenderAssets<GpuImage>, target: &GpuImage, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if !self.pending() {
            return false;
        }
        let looks: Vec<Option<wgpu::TextureView>> = self
            .casters
            .looks
            .iter()
            .map(|l| match &l.texture {
                Some(t) if l.cutoff >= 0.0 => images.get(t).map(|g| (*g.texture_view).clone()),
                _ => Some(self.blank.clone()),
            })
            .collect();
        if looks.iter().any(Option::is_none) {
            return true;
        }
        let size = self.casters.size.max(1);
        for k in 0..STILL_SLOTS {
            let Some((lamp, false)) = self.slots[k] else { continue };
            let l = &self.casters.lamps[lamp];
            let view = lamp_view(l, self.casters.range);
            let ready = self.ready.remove(&lamp).unwrap_or_else(|| Ready::new(device, queue, gather(&self.casters, lamp, true)));
            let buffer = &ready.buffer;
            let mut draws = Vec::new();
            for (m, range) in ready.ranges.iter().cloned() {
                let look = &self.casters.looks[m];
                let uniform = ViewUniform {
                    clip_from_world: view.to_cols_array_2d(),
                    lamp: [l.position.x, l.position.y, l.position.z, 0.0],
                    uv0: [look.uv[0][0], look.uv[0][1], look.uv[1][0], look.uv[1][1]],
                    uv1: [look.uv[2][0], look.uv[2][1], 0.0, 0.0],
                    alpha: [look.alpha, if look.texture.is_some() { look.cutoff } else { -1.0 }, 0.0, 0.0],
                };
                let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("still shadow view"),
                    size: std::mem::size_of::<ViewUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&uniform_buffer, 0, bytemuck::bytes_of(&uniform));
                let color = looks[m].as_ref().unwrap_or(&self.blank);
                let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("still shadow"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uniform_buffer.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(color) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    ],
                });
                draws.push((bind, range));
            }
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("still shadow"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target.texture_view,
                        depth_slice: None,
                        resolve_target: None,
                        // Only this slot's square is cleared and drawn (the viewport and scissor keep to it).
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_viewport((k as u32 * size) as f32, 0.0, size as f32, size as f32, 0.0, 1.0);
                pass.set_scissor_rect(k as u32 * size, 0, size, size);
                // The slot's square starts as nothing (a render pass would clear the whole picture).
                pass.set_pipeline(&self.clear);
                pass.draw(0..3, 0..1);
                pass.set_pipeline(&self.pipeline);
                pass.set_vertex_buffer(0, buffer.slice(..));
                for (bind, range) in &draws {
                    pass.set_bind_group(0, bind, &[]);
                    pass.draw(range.clone(), 0..1);
                }
            }
            queue.submit([encoder.finish()]);
            self.slots[k] = Some((lamp, true));
        }
        true
    }
}

/// A lamp's casters: what lies in its cone within its live-shadow range, placed, by material.
pub(crate) struct Gathered {
    corners: Vec<[f32; 5]>,
    /// Per material with any: its corners' range.
    ranges: Vec<(usize, std::ops::Range<u32>)>,
}

/// `parallel`: on every core (the frame waits on it), else on the calling thread alone.
fn gather(casters: &StillCasters, lamp: usize, parallel: bool) -> Gathered {
    let l = &casters.lamps[lamp];
    let lit = |c: &&Caster| crate::world::lit_by(l, casters.range, c.center, c.radius);
    let mut near: Vec<(&Caster, &[Arc<Vec<[f32; 5]>>])> = casters.casters.iter().filter(lit).map(|c| (c, &casters.meshes[..])).collect();
    for (_, cell, meshes) in &casters.cells {
        near.extend(cell.iter().filter(lit).map(|c| (c, &meshes[..])));
    }
    fn place<'a>(c: &'a Caster, meshes: &[Arc<Vec<[f32; 5]>>]) -> (usize, std::borrow::Cow<'a, [[f32; 5]]>) {
        match &c.corners {
            Corners::Own(corners) => (c.material, std::borrow::Cow::Borrowed(&corners[..])),
            Corners::Part { scene, part, triangles } => {
                let vertices = &scene.parts[*part].vertices;
                let corner = |v: &crate::scene::Vertex| [v.position[0], v.position[1], v.position[2], v.uv[0], v.uv[1]];
                (c.material, std::borrow::Cow::Owned(triangles.iter().flat_map(|&t| vertices[3 * t as usize..3 * t as usize + 3].iter().map(corner)).collect()))
            }
            Corners::Placed { mesh, transform } => (
                c.material,
                std::borrow::Cow::Owned(
                    meshes[*mesh]
                        .iter()
                        .map(|v| {
                            let p = transform.transform_point3(Vec3::new(v[0], v[1], v[2]));
                            [p.x, p.y, p.z, v[3], v[4]]
                        })
                        .collect(),
                ),
            ),
        }
    }
    let placed: Vec<(usize, std::borrow::Cow<[[f32; 5]]>)> =
        if parallel { near.par_iter().map(|(c, meshes)| place(c, meshes)).collect() } else { near.iter().map(|(c, meshes)| place(c, meshes)).collect() };
    let mut by_look: Vec<Vec<[f32; 5]>> = vec![Vec::new(); casters.looks.len()];
    for (material, corners) in &placed {
        by_look[*material].extend_from_slice(corners);
    }
    let mut ranges = Vec::new();
    let mut at = 0u32;
    for (m, part) in by_look.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
        ranges.push((m, at..at + part.len() as u32));
        at += part.len() as u32;
    }
    Gathered { corners: by_look.concat(), ranges }
}

/// The bounds of `casters`' spheres.
fn bounds_of(casters: &[Caster]) -> (Vec3, Vec3) {
    casters.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(low, high), c| (low.min(c.center - c.radius), high.max(c.center + c.radius)))
}

/// Gathered casters on the GPU.
struct Ready {
    buffer: wgpu::Buffer,
    ranges: Vec<(usize, std::ops::Range<u32>)>,
}

impl Ready {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue, gathered: Gathered) -> Ready {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("still shadow casters"),
            size: (gathered.corners.len().max(1) * 20) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&gathered.corners));
        Ready { buffer, ranges: gathered.ranges }
    }
}
