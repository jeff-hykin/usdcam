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

//! A camera's frames drawn offscreen by a headless Bevy app (Metal, Vulkan, DX12, GL): the stage as Bevy entities
//! (`world`), each camera Bevy's HDR camera into a target of its own, then usdcam's tone curve, lens resample, YUV
//! and readback on the same GPU (`output`). The app runs one update per frame, synchronously: no pipelined render
//! thread, every frame drawn from the poses set before it.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, MutexGuard};

use bevy::{
    anti_alias::{fxaa::Fxaa, smaa::Smaa},
    pbr::{ContactShadows, DistanceFog, FogFalloff, ScreenSpaceAmbientOcclusion},
    light::VolumetricFog,
    post_process::auto_exposure::AutoExposure,
    render::view::{ColorGrading, ColorGradingGlobal},
    post_process::bloom::{Bloom, BloomCompositeMode, BloomPrefilter},
    asset::AssetPath,
    pbr::{generate::RenderEnvironmentMap, ExtendedMaterial, MaterialExtension},
    render::render_resource::AsBindGroup,
    shader::ShaderRef,
    app::{AppLabel, PluginsState, SubApps, TaskPoolThreadAssignmentPolicy, TerminalCtrlCHandlerPlugin},
    camera::{visibility::RenderLayers, CameraProjection, Exposure, Hdr, ManualTextureViewHandle, RenderTarget, Viewport},
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    light::{EnvironmentMapLight, GeneratedEnvironmentMapLight, Skybox},
    log::LogPlugin,
    math::Vec3A,
    prelude::*,
    render::{
        pipelined_rendering::PipelinedRenderingPlugin,
        render_asset::RenderAssets,
        render_resource::{CachedPipelineState, PipelineCache},
        renderer::{RenderAdapterInfo, RenderDevice, RenderQueue},
        settings::{RenderResources, WgpuSettings},
        texture::{GpuImage, ManualTextureView, ManualTextureViews},
        RenderApp, RenderPlugin,
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use glam::{Mat3, Mat4, Vec3};

use crate::lut::Agx;
use crate::output::Output;
use crate::scene::{Scene, Style};

/// How a camera draws.
#[derive(Clone, Debug)]
pub struct Options {
    /// The pinhole it draws through (a lens's distortion is the caller's: see `Camera`).
    pub lens: crate::lens::Pinhole,
    /// Nothing nearer the lens than this, meters.
    pub near: f32,
    pub shadows: bool,
    /// Texels on a side of the sun's shadow map (each of Bevy's cascades).
    pub shadow_size: u32,
    /// Multisamples a pixel (1, 2 or 4).
    pub samples: u32,
    /// FXAA over the finished image (not with SSAO, which brings SMAA).
    pub fxaa: bool,
    /// The tone curve: "agx", "neutral", "linear", "none" ("filmic" is shown without one), None: the raw clipped light MuJoCo writes.
    pub tone_map: Option<String>,
    /// MuJoCo's headlight; None: on only when the stage brings no lights.
    pub headlight: Option<bool>,
    /// The stage's lamps (RectLight, DiskLight, SphereLight) light it.
    pub lamps: bool,
    /// The stage's grade: AgX look contrast and saturation, and a vignette.
    pub grade: crate::scene::Grade,
    /// How GPU memory is taken, filled and given back, and geometry streaming (`Look::memory`).
    pub memory: crate::look::Memory,
    /// Texels on the longest side of bloom's largest picture (`Look::bloom_size`).
    pub bloom_size: u32,
    /// Lamps farther than this from every camera are left out (`Look::lamp_distance`); 0: none are.
    pub lamp_distance: f32,
    /// Lamps fade in over this many meters inside `lamp_distance` (`Look::lamp_fade`).
    pub lamp_fade: f32,
    /// The most meters a lamp lights from it (`Look::lamp_range`); 0: its reach.
    pub lamp_range: f32,
    /// Still geometry farther than this from every camera is not drawn, by cells `cell_size` on a side (`Look`).
    pub draw_distance: f32,
    pub cell_size: f32,
    /// The merged still shadow casters' cells, meters on a side (`Look::caster_cell`).
    pub caster_cell: f32,
    /// The lod level of the sun's merged still casters (`Look::sun_caster_level`).
    pub sun_caster_level: u8,
    /// How many of the sun's nearest cascades the moving bodies cast their shadow in (`Look::body_sun_cascades`).
    pub body_sun_cascades: u8,
    /// Draws built on the GPU (Bevy's indirect draws) rather than batched on the CPU (`Look::indirect_drawing`).
    pub indirect_drawing: bool,
    /// Bevy's systems in parallel on its pool threads, not all on the drawing thread (`Look::parallel_systems`).
    pub parallel_systems: bool,
    /// The render app draws a frame on a thread of its own while the next is made ready (`Look::pipelined_rendering`).
    pub pipelined_rendering: bool,
    /// Frames drawing at once while drawn behind (`Look::frames_in_flight`).
    pub frames_in_flight: u32,
    /// Screen tiles lamps are sorted into a view, and their depth slices (`Look::light_clusters`).
    pub light_clusters: [u32; 2],
    /// How the light bake is made (`Look::bake`).
    pub bake: crate::look::Bake,
    pub style: Style,
    /// Leave out what is outside the view (Bevy always does: kept for the API).
    pub cull: bool,
    /// The image handed back: packed RGB, or YUV 4:2:0 converted on the GPU for a video encoder.
    pub format: Format,
    /// A lod group is drawn a level coarser each time its bounding sphere's size on screen halves below this many pixels (0: always the most detailed).
    pub lod_pixels: f32,
    /// How far past a threshold (a share of it) a group's size must go before its level changes, so it does not flicker.
    pub lod_hysteresis: f32,
    /// A distorted lens: the image handed back is resampled on the GPU from `lens` (the larger pinhole drawn) through this.
    pub remap: Option<std::sync::Arc<crate::lens::Remap>>,
    /// Depth of field (`look::Focus`): what is nearer or farther than its distance blurs, as through a real lens.
    pub focus: Option<crate::look::Focus>,
    /// Meters from the camera within which the contact ray takes nothing as an occluder (`Look::contact_near`).
    pub contact_near: f32,
    /// Specular anti-aliasing's variance and threshold (`Look::specular_aa_variance`, `Look::specular_aa_threshold`).
    pub specular_aa: [f32; 2],
    /// Reflections of the stage in shiny surfaces (`look::Reflections`); the first camera's are the engine's.
    pub reflections: Option<crate::look::Reflections>,
    /// A large map streamed by its cells (`crate::partition`): how, and its cells (the scene drawn is its base); the
    /// first camera's is the engine's.
    pub partition: Option<(crate::look::Partition, std::sync::Arc<crate::cache::RegionIndex>)>,
}

/// The image a renderer hands back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Format {
    /// Packed 8-bit sRGB, 3 bytes a pixel.
    #[default]
    Rgb,
    /// Planar 4:2:0 YUV (I420: Y, then U, then V), BT.601 limited range, converted on the GPU; even width and height.
    I420,
    /// 4:2:0 YUV with interleaved chroma (NV12: Y, then UV pairs), as hardware video encoders take it.
    Nv12,
}

/// A material as it goes on an entity: Bevy's standard one, or with the mesh's baked occlusion and the look's contact
/// occlusion on its ambient (`shaders/baked_ao.wesl`).
#[derive(Clone)]
pub(crate) enum MaterialHandle {
    Standard(Handle<StandardMaterial>),
    Baked(Handle<ExtendedMaterial<StandardMaterial, BakedOcclusion>>),
    Still(Handle<ExtendedMaterial<StandardMaterial, StillOcclusion>>),
    BakedPlain(Handle<ExtendedMaterial<StandardMaterial, BakedOcclusionPlain>>),
    StillPlain(Handle<ExtendedMaterial<StandardMaterial, StillOcclusionPlain>>),
}

/// Whether materials are made without bindless tables (`BakedOcclusionPlain`): on NVIDIA's Vulkan driver.
static PLAIN_MATERIALS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `PLAIN_MATERIALS` for the GPU the engine runs on.
fn plain_materials(adapter: &wgpu::AdapterInfo) -> bool {
    // USDCAM_PLAIN_MATERIALS=1: the NVIDIA path anywhere, to test it on another GPU.
    std::env::var_os("USDCAM_PLAIN_MATERIALS").is_some() || (adapter.backend == wgpu::Backend::Vulkan && adapter.vendor == 0x10de)
}

impl MaterialHandle {
    /// `contact`: how much of the ambient a surface loses with something straight above it (0: none).
    /// `lightmap`: the bake's atlas (`bake::Baked::pages`, its slots laid out alike, its pages across, a page's texels on a side).
    /// `still`: on a mesh that never moves in a baked stage, kept out of the depth prepass (see `StillOcclusion`).
    /// `contact_near`: meters from the camera within which nothing occludes for `contact` (`Look::contact_near`).
    /// `specular_aa`: specular anti-aliasing's variance (0: off) and threshold (`Look::specular_aa_variance`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(world: &mut World, material: StandardMaterial, baked: bool, contact: f32, contact_near: f32, specular_aa: [f32; 2], lightmap: Option<&Lightmap>, still: bool) -> MaterialHandle {
        if baked || contact > 0.0 || lightmap.is_some() || specular_aa[0] > 0.0 {
            let (across, page) = lightmap.map_or((0.0, 0.0), |l| (l.across as f32, l.page as f32));
            let extension = BakedOcclusion {
                contact: bevy::math::Vec4::new(contact, lightmap.map_or(0.0, |l| l.shadow_range), across, page),
                near: bevy::math::Vec4::new(contact_near, specular_aa[0], specular_aa[1], 0.0),
                lightmap: lightmap.map(|l| l.atlas.clone()),
                slots: lightmap.map(|l| l.slots.clone()),
                more_slots: lightmap.map(|l| l.more_slots.clone()),
                lamps: lightmap.map_or_else(Vec::new, |l| l.lamps.clone()),
                still: lightmap.and_then(|l| l.still.clone()),
                moon: lightmap.and_then(|l| l.moon.clone()),
            };
            if still {
                let BakedOcclusion { contact, near, lightmap, slots, more_slots, lamps, still, moon } = extension;
                let extended = ExtendedMaterial { base: material, extension: StillOcclusion { contact, near, lightmap, slots, more_slots, lamps, still, moon } };
                if PLAIN_MATERIALS.load(std::sync::atomic::Ordering::Relaxed) {
                    let StillOcclusion { contact, near, lightmap, slots, more_slots, lamps, still, moon } = extended.extension;
                    let plain = ExtendedMaterial { base: extended.base, extension: StillOcclusionPlain { contact, near, lightmap, slots, more_slots, lamps, still, moon } };
                    return MaterialHandle::StillPlain(world.resource_mut::<Assets<ExtendedMaterial<StandardMaterial, StillOcclusionPlain>>>().add(plain));
                }
                return MaterialHandle::Still(world.resource_mut::<Assets<ExtendedMaterial<StandardMaterial, StillOcclusion>>>().add(extended));
            }
            let extended = ExtendedMaterial { base: material, extension };
            if PLAIN_MATERIALS.load(std::sync::atomic::Ordering::Relaxed) {
                let BakedOcclusion { contact, near, lightmap, slots, more_slots, lamps, still, moon } = extended.extension;
                let plain = ExtendedMaterial { base: extended.base, extension: BakedOcclusionPlain { contact, near, lightmap, slots, more_slots, lamps, still, moon } };
                return MaterialHandle::BakedPlain(world.resource_mut::<Assets<ExtendedMaterial<StandardMaterial, BakedOcclusionPlain>>>().add(plain));
            }
            MaterialHandle::Baked(world.resource_mut::<Assets<ExtendedMaterial<StandardMaterial, BakedOcclusion>>>().add(extended))
        } else {
            MaterialHandle::Standard(world.resource_mut::<Assets<StandardMaterial>>().add(material))
        }
    }

    /// Point its textures that are `old` at `new` instead. A texture's image replaced in place under its handle is not
    /// seen by a material Bevy has already bound (its bindless table keeps the old one): a new handle is.
    pub(crate) fn retexture(&self, world: &mut World, old: AssetId<Image>, new: &Handle<Image>) {
        fn swap(m: &mut StandardMaterial, old: AssetId<Image>, new: &Handle<Image>) {
            for t in [&mut m.base_color_texture, &mut m.normal_map_texture, &mut m.metallic_roughness_texture] {
                if t.as_ref().is_some_and(|h| h.id() == old) {
                    *t = Some(new.clone());
                }
            }
        }
        match self {
            MaterialHandle::Standard(h) => world.resource_mut::<Assets<StandardMaterial>>().get_mut(h).map(|mut m| swap(&mut m, old, new)),
            MaterialHandle::Baked(h) => world.resource_mut::<Assets<ExtendedMaterial<StandardMaterial, BakedOcclusion>>>().get_mut(h).map(|mut m| swap(&mut m.base, old, new)),
            MaterialHandle::Still(h) => world.resource_mut::<Assets<ExtendedMaterial<StandardMaterial, StillOcclusion>>>().get_mut(h).map(|mut m| swap(&mut m.base, old, new)),
            MaterialHandle::BakedPlain(h) => world.resource_mut::<Assets<ExtendedMaterial<StandardMaterial, BakedOcclusionPlain>>>().get_mut(h).map(|mut m| swap(&mut m.base, old, new)),
            MaterialHandle::StillPlain(h) => world.resource_mut::<Assets<ExtendedMaterial<StandardMaterial, StillOcclusionPlain>>>().get_mut(h).map(|mut m| swap(&mut m.base, old, new)),
        };
    }

    pub(crate) fn id(&self) -> bevy::asset::UntypedAssetId {
        match self {
            MaterialHandle::Standard(h) => h.id().untyped(),
            MaterialHandle::Baked(h) => h.id().untyped(),
            MaterialHandle::Still(h) => h.id().untyped(),
            MaterialHandle::BakedPlain(h) => h.id().untyped(),
            MaterialHandle::StillPlain(h) => h.id().untyped(),
        }
    }

    pub(crate) fn insert(&self, entity: &mut EntityWorldMut) {
        match self {
            MaterialHandle::Standard(h) => entity.insert(MeshMaterial3d(h.clone())),
            MaterialHandle::Baked(h) => entity.insert(MeshMaterial3d(h.clone())),
            MaterialHandle::Still(h) => entity.insert(MeshMaterial3d(h.clone())),
            MaterialHandle::BakedPlain(h) => entity.insert(MeshMaterial3d(h.clone())),
            MaterialHandle::StillPlain(h) => entity.insert(MeshMaterial3d(h.clone())),
        };
    }
}

/// A mesh's `primvars:ao` (its second uv set's x) and the look's contact occlusion on the ambient and environment light.
/// Bindless (all materials one bind group, Bevy's batching); `BakedOcclusionPlain` where that crashes (`plain_materials`).
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
#[data(50, BakedOcclusionUniform, binding_array(101))]
#[bindless(index_table(range(50..61), binding(100)))]
pub(crate) struct BakedOcclusion {
    /// x: how much of the ambient a surface loses with something straight above it; y: how far a lamp's live shadow
    /// reaches (`Lightmap::shadow_range`); z: the bake's atlas pages across; w: texels on a side of a page.
    contact: bevy::math::Vec4,
    /// `BakedOcclusionUniform::near`.
    near: bevy::math::Vec4,
    /// The bake's atlas (`crate::bake`): a mesh instance tagged as baked (`BAKED_TAG`) takes its diffuse light from
    /// it instead of the live lights.
    #[texture(51)]
    #[sampler(52)]
    lightmap: Option<Handle<Image>>,
    /// The lamps each texel of the atlas is lit by live (`bake::Baked::slots`, rgba8: lamp plus one and how much of it
    /// is unshadowed, twice), its first two and its next two.
    #[texture(53)]
    #[sampler(54)]
    slots: Option<Handle<Image>>,
    #[texture(55)]
    #[sampler(56)]
    more_slots: Option<Handle<Image>>,
    /// The slots' lamps (`LAMP_TABLE`).
    lamps: Vec<bevy::math::Vec4>,
    /// The kept still shadows of the lamps drawing live ones (`still_shadow`): their picture, and in its last row which
    /// lamps draw live shadows and which each slot holds.
    #[texture(57)]
    #[sampler(58)]
    still: Option<Handle<Image>>,
    /// The baked moon's still shadow (`bake::MoonMap`, rg16 float: a depth's whole meters and the rest).
    #[texture(59)]
    #[sampler(60)]
    moon: Option<Handle<Image>>,
}

/// The bake as materials take it.
#[derive(Clone)]
pub(crate) struct Lightmap {
    pub(crate) atlas: Handle<Image>,
    pub(crate) slots: Handle<Image>,
    pub(crate) more_slots: Handle<Image>,
    /// Pages across the atlas, and a page's texels on a side.
    pub(crate) across: u32,
    pub(crate) page: u32,
    /// Three per lamp a slot can name (`bake::SLOT_LAMPS`), as `lamp_entry` lays them out.
    pub(crate) lamps: Vec<bevy::math::Vec4>,
    /// How far from a lamp its live shadow reaches (look `lampShadowRange`); the bake's shadow beyond.
    pub(crate) shadow_range: f32,
    /// The kept still lamp shadows' picture (`still_shadow`), when kept.
    pub(crate) still: Option<Handle<Image>>,
    /// The baked moon's still shadow (`bake::MoonMap`), when the bake holds the moon.
    pub(crate) moon: Option<Handle<Image>>,
}

/// Vec4s in the lamp table: three per lamp, then the moon's (`moon_entry`), then its picture's (`moon_map_entry`).
pub(crate) const LAMP_TABLE: usize = 3 * crate::bake::SLOT_LAMPS + 5;

/// The sun or moon in the lamp table (after the lamps): the way its light travels and whether there is one (1; 2 when
/// the bake holds it, `bake::Light::moon`), and its irradiance. Baked surfaces take its light live, shadowed by what
/// moves (`world::build`) and, baked, by the bake's slot.
pub(crate) fn moon_entry(sun: Option<&crate::scene::Sun>, baked: bool) -> [bevy::math::Vec4; 2] {
    match sun {
        Some(s) => [
            bevy::math::Vec4::new(s.direction.x, s.direction.y, s.direction.z, if baked { 2.0 } else { 1.0 }),
            bevy::math::Vec4::new(s.irradiance.x, s.irradiance.y, s.irradiance.z, 0.0),
        ],
        None => [bevy::math::Vec4::ZERO; 2],
    }
}

/// The moon's picture in the lamp table (`bake::MoonMap`): its corner and meters a texel, its axes with its texels on
/// a side (0: none) and nothing.
pub(crate) fn moon_map_entry(map: Option<&crate::bake::MoonMap>) -> [bevy::math::Vec4; 3] {
    match map {
        Some(m) => {
            let v = |a: [f32; 3], w: f32| bevy::math::Vec4::new(a[0], a[1], a[2], w);
            [v(m.origin, m.cell), v(m.u, m.size as f32), v(m.v, 0.0)]
        }
        None => [bevy::math::Vec4::ZERO; 3],
    }
}

/// A lamp in the table: its position and softness, its intensity and reach (negative while it draws a live shadow,
/// which then stands in for the bake's), its axis and cone (-2: omni).
pub(crate) fn lamp_entry(l: &crate::scene::Lamp) -> [bevy::math::Vec4; 3] {
    let v = |a: glam::Vec3, w: f32| bevy::math::Vec4::new(a.x, a.y, a.z, w);
    [
        v(l.position, l.softness),
        v(l.intensity, crate::world::lamp_reach(l.intensity.max_element())),
        v(l.axis.normalize_or(glam::Vec3::NEG_Z), if l.omni { -2.0 } else { l.cone }),
    ]
}

/// Mark which of a lamp table's lamps draw live shadows (`live`, scene lamp indices).
fn set_live(table: &mut [bevy::math::Vec4], live: &[usize]) {
    for (i, entry) in table.chunks_exact_mut(3).enumerate() {
        entry[1].w = entry[1].w.abs() * if live.contains(&i) { -1.0 } else { 1.0 };
    }
}

/// A mesh instance's `MeshTag` when it is baked: this bit, its page (bits 0..4), its texels' corner in that page
/// (x in bits 4..16, y in bits 16..28) and its texels per uv as 2 to (bits 28..31 less 4) of its mesh's.
pub(crate) const BAKED_TAG: u32 = 1 << 31;

/// `BakedOcclusion` as its bindless slot holds it, so every material draws in one batch (a plain uniform made each its own).
#[derive(Clone, bevy::render::render_resource::ShaderType)]
pub(crate) struct BakedOcclusionUniform {
    contact: bevy::math::Vec4,
    /// x: meters from the camera within which what the contact ray meets is not an occluder (`Look::contact_near`);
    /// y and z: specular anti-aliasing's variance and threshold (`Look::specular_aa_variance`).
    near: bevy::math::Vec4,
    lamps: [bevy::math::Vec4; LAMP_TABLE],
}

impl BakedOcclusionUniform {
    fn of(contact: bevy::math::Vec4, near: bevy::math::Vec4, lamps: &[bevy::math::Vec4]) -> Self {
        let mut table = [bevy::math::Vec4::ZERO; LAMP_TABLE];
        for (t, l) in table.iter_mut().zip(lamps) {
            *t = *l;
        }
        Self { contact, near, lamps: table }
    }
}

impl Default for BakedOcclusionUniform {
    fn default() -> Self {
        Self::of(bevy::math::Vec4::ZERO, bevy::math::Vec4::ZERO, &[])
    }
}

impl From<&BakedOcclusion> for BakedOcclusionUniform {
    fn from(value: &BakedOcclusion) -> Self {
        Self::of(value.contact, value.near, &value.lamps)
    }
}

impl MaterialExtension for BakedOcclusion {
    fn fragment_shader() -> ShaderRef {
        ShaderRef::Path(AssetPath::from_path_buf(bevy::asset::embedded_path!("shaders/baked_ao.wesl")).with_source("embedded"))
    }

    fn deferred_fragment_shader() -> ShaderRef {
        Self::fragment_shader()
    }
}

/// `BakedOcclusion` on a mesh that never moves in a baked stage: drawn without a depth prepass. The prepass is only
/// read by the contact ray (`shaders/baked_ao.wesl`), and what a still mesh would hold there the bake already
/// shades (its sky rays see every still occluder): only moving meshes, whose occlusion the bake cannot hold, are in it.
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
#[data(50, BakedOcclusionUniform, binding_array(101))]
#[bindless(index_table(range(50..61), binding(100)))]
pub(crate) struct StillOcclusion {
    contact: bevy::math::Vec4,
    /// `BakedOcclusionUniform::near`.
    near: bevy::math::Vec4,
    #[texture(51)]
    #[sampler(52)]
    lightmap: Option<Handle<Image>>,
    #[texture(53)]
    #[sampler(54)]
    slots: Option<Handle<Image>>,
    #[texture(55)]
    #[sampler(56)]
    more_slots: Option<Handle<Image>>,
    lamps: Vec<bevy::math::Vec4>,
    #[texture(57)]
    #[sampler(58)]
    still: Option<Handle<Image>>,
    #[texture(59)]
    #[sampler(60)]
    moon: Option<Handle<Image>>,
}

impl From<&StillOcclusion> for BakedOcclusionUniform {
    fn from(value: &StillOcclusion) -> Self {
        Self::of(value.contact, value.near, &value.lamps)
    }
}

impl MaterialExtension for StillOcclusion {
    fn fragment_shader() -> ShaderRef {
        BakedOcclusion::fragment_shader()
    }

    fn deferred_fragment_shader() -> ShaderRef {
        BakedOcclusion::fragment_shader()
    }

    fn enable_prepass() -> bool {
        false
    }
}


/// `BakedOcclusion` and `StillOcclusion` not bindless (a bind group per material), for NVIDIA's Vulkan driver: Bevy's
/// bindless tables with this shader crashed its shader compiler (driver 595, `libnvidia-gpucomp`) on some pipelines.
/// Elsewhere the bindless ones are used: on Metal a bind group per material drew 2x1080p at a quarter of the speed.
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
#[uniform(50, BakedOcclusionUniform)]
pub(crate) struct BakedOcclusionPlain {
    /// x: how much of the ambient a surface loses with something straight above it; y: how far a lamp's live shadow
    /// reaches (`Lightmap::shadow_range`); z: the bake's atlas pages across; w: texels on a side of a page.
    contact: bevy::math::Vec4,
    /// `BakedOcclusionUniform::near`.
    near: bevy::math::Vec4,
    /// The bake's atlas (`crate::bake`): a mesh instance tagged as baked (`BAKED_TAG`) takes its diffuse light from
    /// it instead of the live lights.
    #[texture(51)]
    #[sampler(52)]
    lightmap: Option<Handle<Image>>,
    /// The lamps each texel of the atlas is lit by live (`bake::Baked::slots`, rgba8: lamp plus one and how much of it
    /// is unshadowed, twice), its first two and its next two.
    #[texture(53)]
    #[sampler(54)]
    slots: Option<Handle<Image>>,
    #[texture(55)]
    #[sampler(56)]
    more_slots: Option<Handle<Image>>,
    /// The slots' lamps (`LAMP_TABLE`).
    lamps: Vec<bevy::math::Vec4>,
    /// The kept still shadows of the lamps drawing live ones (`still_shadow`): their picture, and in its last row which
    /// lamps draw live shadows and which each slot holds.
    #[texture(57)]
    #[sampler(58)]
    still: Option<Handle<Image>>,
    #[texture(59)]
    #[sampler(60)]
    moon: Option<Handle<Image>>,
}

impl From<&BakedOcclusionPlain> for BakedOcclusionUniform {
    fn from(value: &BakedOcclusionPlain) -> Self {
        Self::of(value.contact, value.near, &value.lamps)
    }
}

impl MaterialExtension for BakedOcclusionPlain {
    fn fragment_shader() -> ShaderRef {
        ShaderRef::Path(AssetPath::from_path_buf(bevy::asset::embedded_path!("shaders/baked_ao.wesl")).with_source("embedded"))
    }

    fn deferred_fragment_shader() -> ShaderRef {
        BakedOcclusion::fragment_shader()
    }
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
#[uniform(50, BakedOcclusionUniform)]
pub(crate) struct StillOcclusionPlain {
    contact: bevy::math::Vec4,
    /// `BakedOcclusionUniform::near`.
    near: bevy::math::Vec4,
    #[texture(51)]
    #[sampler(52)]
    lightmap: Option<Handle<Image>>,
    #[texture(53)]
    #[sampler(54)]
    slots: Option<Handle<Image>>,
    #[texture(55)]
    #[sampler(56)]
    more_slots: Option<Handle<Image>>,
    lamps: Vec<bevy::math::Vec4>,
    #[texture(57)]
    #[sampler(58)]
    still: Option<Handle<Image>>,
    #[texture(59)]
    #[sampler(60)]
    moon: Option<Handle<Image>>,
}

impl From<&StillOcclusionPlain> for BakedOcclusionUniform {
    fn from(value: &StillOcclusionPlain) -> Self {
        Self::of(value.contact, value.near, &value.lamps)
    }
}

impl MaterialExtension for StillOcclusionPlain {
    fn fragment_shader() -> ShaderRef {
        BakedOcclusion::fragment_shader()
    }

    fn deferred_fragment_shader() -> ShaderRef {
        BakedOcclusion::fragment_shader()
    }

    fn enable_prepass() -> bool {
        false
    }
}

/// An OpenCV pinhole (any principal point, fx and fy apart) as Bevy's projection: usdcam's reversed-depth, far-less
/// matrix, which is the form Bevy's own perspective takes.
#[derive(Clone, Debug)]
struct PinholeProjection {
    lens: crate::lens::Pinhole,
    near: f32,
}

impl CameraProjection for PinholeProjection {
    fn get_clip_from_view(&self) -> bevy::math::Mat4 {
        bevy::math::Mat4::from_cols_array(&self.lens.projection(self.near).to_cols_array())
    }

    fn get_clip_from_view_for_sub(&self, _sub_view: &bevy::camera::SubCameraView) -> bevy::math::Mat4 {
        self.get_clip_from_view()
    }

    fn update(&mut self, _width: f32, _height: f32) {}

    fn far(&self) -> f32 {
        f32::MAX
    }

    fn get_frustum_corners(&self, z_near: f32, z_far: f32) -> [Vec3A; 8] {
        // The view's corners at depths z_near and z_far (both negative: Bevy looks down -z), from the pixel grid's edges.
        let p = &self.lens;
        let (w, h) = (p.width as f32, p.height as f32);
        // Pixel edges in OpenCV's frame (centres at integers): -0.5 and size - 0.5.
        let x = |u: f32| (u - 0.5 - p.cx) / p.fx;
        let y = |v: f32| -(v - 0.5 - p.cy) / p.fy;
        let corners = [(w, h), (w, 0.0), (0.0, 0.0), (0.0, h)];
        let at = |z: f32, (u, v): (f32, f32)| Vec3A::new(x(u) * z.abs(), y(v) * z.abs(), z);
        let mut out = [Vec3A::ZERO; 8];
        for (i, c) in corners.into_iter().enumerate() {
            out[i] = at(z_near, c);
            out[4 + i] = at(z_far, c);
        }
        out
    }
}

/// The Bevy app a stage is drawn in, shared by every camera made on it.
pub(crate) struct Engine {
    apps: Apps,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: wgpu::AdapterInfo,
    built: crate::world::Built,
    /// Each camera's entity, by its index.
    cameras: Vec<Entity>,
    /// The splat clouds' twins in the position pass, and the camera that draws it (made on first use).
    splats: Vec<crate::gaussians::DepthCloud>,
    depth: Option<DepthPass>,
    /// The lod rule's focal length (the first camera's), threshold and hysteresis.
    lod: (f32, f32, f32),
    /// Nothing nearer the lens than this (the textures' streaming judges distance from it on).
    near: f32,
    /// Whether the streamed textures have been read for a first view (`stream::Streamer::settle`).
    textures_settled: bool,
    /// Whether the GPU memory the images take has been logged (once, after the first frame: `log_image_memory`).
    memory_logged: bool,
    /// Each camera's eye where it was last drawn (by camera index), for what streams and levels of detail follow.
    eyes: Vec<Option<glam::Vec3>>,
    /// How GPU memory is taken, filled and given back (the look's).
    memory: crate::look::Memory,
    /// `Look::lamp_distance` and `Look::lamp_fade`, and each lamp's (by `built.lamps` index) share of its light now.
    lamp_distance: f32,
    lamp_fade: f32,
    lamp_levels: Vec<f32>,
    /// Updates drawn, and the one after which GPU memory is logged next.
    frames: u64,
    memory_log_at: u64,
    environment: Environment,
    directional_sky: bool,
    /// How many lamps cast shadows.
    lamp_shadows: usize,
    /// The lamps (scene indices) casting them now, as the baked materials' lamp tables have it.
    live_lamps: Vec<usize>,
    /// The kept still lamp shadows (`still_shadow`), in a baked stage whose lamps draw live shadows.
    still: Option<crate::still_shadow::StillShadows>,
    /// The splats' sort buffers were in place after the last update, and before the one before it (see `settle_splats`).
    splats_ready: bool,
    splats_settled: bool,
    /// A frame was handed back with pipelines never made (said once).
    stall_warned: bool,
    /// Where the last stall stood (things waiting, environment still filtering): a frame there is not drawn again.
    stalled_at: Option<(usize, bool)>,
    /// `Look::reflections`, and the cubes drawn for it by cell (x, y, height).
    reflections: Option<crate::look::Reflections>,
    probes: HashMap<(i32, i32, i32), Probe>,
    /// A camera's reflection cube was not on the GPU yet when a frame began (`settle_cubes`).
    cubes_missing: bool,
    /// The cameras' environment light before any took a cube (`aim_probes`): what a cube's faces are drawn with, so
    /// a cube never holds another's reflections (and one drawn is the same whatever was drawn before it).
    base_environment: Option<Option<EnvironmentMapLight>>,
    /// The cells wanted next (nearest a camera first), and the cube being drawn.
    probe_queue: Vec<((i32, i32, i32), glam::Vec3)>,
    capture: Option<Capture>,
    /// Cubes whose faces are all drawn, being read back and made into levels.
    reading: Vec<Capture>,
    /// The frame being drawn stands alone (`Renderer::submit`): the cubes next to its cameras are drawn before it.
    standalone: bool,
    /// The face camera every cube's faces are drawn with, one a frame (kept, so Bevy keeps its view's state), and its target.
    probe_camera: Option<(Entity, ManualTextureViewHandle)>,
    /// What the cubes kept on disk are kept under (the bake's key and how they are drawn; None: not kept), and the
    /// cells' cubes being read back from there.
    probe_key: Option<u64>,
    probe_reads: Vec<((i32, i32, i32), glam::Vec3, std::sync::mpsc::Receiver<Option<Vec<u8>>>)>,
    /// Cells whose kept cube could not be read (drawn instead).
    probe_misses: std::collections::HashSet<(i32, i32, i32)>,
    /// Cells whose cube is out of date (a large map's cell near it joined or left the world): drawn again, the old one
    /// reflected until the new one is placed.
    stale_probes: std::collections::HashSet<(i32, i32, i32)>,
    /// Cubes drawn (each face, read back and placed) since the engine was made.
    cubes_drawn: u64,
    /// A large map's cells streamed in and out by where the cameras are (`crate::partition`), None for a stage read whole.
    partition: Option<crate::partition::Partition>,
    /// Each camera's own partition settings (by camera index): the cameras are the partition's streaming sources.
    sources: Vec<Option<crate::look::Partition>>,
    /// Whether the frame waits for the bake's pages its cells brought (a view that waits for its cells).
    settling_pages: bool,
    /// Whether the render app's update may run behind the caller (`Look::pipelined_rendering`), and whether the last
    /// frame drawn needed no drawing again (nothing settling: the next one may be drawn behind).
    pipelined: bool,
    steady: bool,
}

/// A cell's reflections: the light probe Bevy's shiny surfaces in it read.
struct Probe {
    entity: Entity,
    center: glam::Vec3,
    /// Its cube was on the GPU when a frame was last drawn (`Engine::note_cubes_drawn`): a camera can take it without
    /// that frame being drawn again.
    on_gpu: bool,
}

/// Where the sky's environment map is in being made (see `Engine::settle_environment`).
#[derive(Clone, Copy)]
enum Environment {
    Generating,
    Swapped { uniform: AssetId<Image>, present: bool },
    Done,
}

impl Environment {
    fn generating(&self) -> bool {
        matches!(self, Environment::Generating)
    }
}

/// What the render thread is sent: the render app, and what to do once its update is done (the frame's readback copies).
type RenderJob = (SubApp, Box<dyn FnOnce() + Send>);

/// Bevy's main and render apps. The render app's update can run on a thread of its own (`draw_behind`) while the
/// caller makes the next frame ready, as Bevy's `PipelinedRenderingPlugin` moves it; `worlds` waits for it first.
struct Apps {
    main: SubApp,
    /// The render app; None while it draws on `thread`.
    render: Option<SubApp>,
    /// Bevy's other sub apps (none so far), updated after the render app as `SubApps::update` does.
    others: Vec<SubApp>,
    /// Whether a frame was drawn on the thread and not yet checked for drawing again (`Engine::update`).
    unchecked: bool,
    /// The thread the render app's update runs on (made the first time it is used), and its way back.
    thread: Option<(std::sync::mpsc::Sender<RenderJob>, std::sync::mpsc::Receiver<std::thread::Result<SubApp>>)>,
}

impl Apps {
    fn new(apps: SubApps) -> Result<Apps, String> {
        let SubApps { main, mut sub_apps } = apps;
        let render = sub_apps.remove(&RenderApp.intern()).ok_or("no render app")?;
        Ok(Apps { main, render: Some(render), others: sub_apps.into_values().collect(), unchecked: false, thread: None })
    }

    /// Wait for the render app's update on its thread to be done, if one is drawing (a panic there is raised here).
    fn join(&mut self) {
        if self.render.is_some() {
            return;
        }
        let Some((_, back)) = &self.thread else { return };
        match back.recv() {
            Ok(Ok(render)) => self.render = Some(render),
            Ok(Err(panic)) => std::panic::resume_unwind(panic),
            Err(_) => panic!("usdcam's render thread ended"),
        }
    }

    /// The main world and the render world, the render app's update on its thread waited for first.
    fn worlds(&mut self) -> (&mut World, Option<&mut World>) {
        self.join();
        (self.main.world_mut(), self.render.as_mut().map(|r| r.world_mut()))
    }

    /// Bevy's `SubApps::update`: the main schedule, then the render app extracts and draws, on this thread.
    fn update(&mut self) {
        self.main.run_default_schedule();
        self.extract();
        self.draw();
        self.main.world_mut().clear_trackers();
    }

    /// The render app (and any other) takes what it draws from the main world.
    fn extract(&mut self) {
        self.join();
        let main = self.main.world_mut();
        for app in self.render.iter_mut().chain(self.others.iter_mut()) {
            app.extract(main);
        }
    }

    /// The render app's update (and any other's) on this thread.
    fn draw(&mut self) {
        self.join();
        for app in self.render.iter_mut().chain(self.others.iter_mut()) {
            app.update();
        }
    }

    /// The render app's update on its thread, then `then` there; the caller goes on until something needs the render
    /// world (`worlds`, `update`, `extract`, `draw`), which waits for it.
    fn draw_behind(&mut self, then: Box<dyn FnOnce() + Send>) {
        self.join();
        let Some(render) = self.render.take() else { return };
        let (send, _) = self.thread.get_or_insert_with(|| {
            let (send, receive) = std::sync::mpsc::channel::<RenderJob>();
            let (back, returned) = std::sync::mpsc::channel();
            std::thread::Builder::new()
                .name("usdcam render".into())
                .spawn(move || {
                    frame_thread();
                    while let Ok((mut render, then)) = receive.recv() {
                        let drawn = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                            render.update();
                            then();
                            render
                        }));
                        if back.send(drawn).is_err() {
                            break;
                        }
                    }
                })
                .expect("usdcam's render thread could not be made");
            (send, returned)
        });
        send.send((render, then)).unwrap_or_else(|_| panic!("usdcam's render thread ended"));
        self.unchecked = true;
        for app in &mut self.others {
            app.update();
        }
    }
}

impl Drop for Apps {
    fn drop(&mut self) {
        // The render world is dropped here, where it was made (its non-send data), not on its thread.
        if self.render.is_none() {
            if let Some((_, back)) = &self.thread {
                if let Ok(Ok(render)) = back.recv() {
                    self.render = Some(render);
                }
            }
        }
    }
}

/// The tracing subscriber, Ctrl-C handler, window loop and render thread are the host's or not wanted: Bevy's own are left out.
/// Ask the OS to run the calling thread as user-interactive work (macOS: Apple silicon's performance cores; a busy
/// machine otherwise moves a frame's work onto efficiency cores and it misses its rate).
pub(crate) fn interactive_thread() {
    #[cfg(target_os = "macos")]
    // SAFETY: sets the calling thread's own QoS class; no memory is touched.
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

/// `interactive_thread`, and on macOS a time-constraint thread, for the two threads every frame runs on (the drawing
/// thread, the render thread): a process whose QoS is clamped (started under a background launchd job, as an
/// agent-run sim is) has every thread at utility priority whatever QoS it asks, so they took turns of ~10 ms with a
/// sim's busy threads; time-constraint threads are scheduled ahead of them (the kernel demotes one that runs past its
/// share).
pub(crate) fn frame_thread() {
    interactive_thread();
    #[cfg(target_os = "macos")]
    // SAFETY: sets the calling thread's own scheduling policy; no memory is touched.
    #[allow(deprecated)]
    unsafe {
        let mut timebase = libc::mach_timebase_info { numer: 0, denom: 0 };
        libc::mach_timebase_info(&mut timebase);
        let ticks = |ms: f64| (ms * 1e6 * f64::from(timebase.denom) / f64::from(timebase.numer.max(1))) as u32;
        // A frame at 60 Hz: up to a third of it computing, done within it.
        let mut policy = libc::thread_time_constraint_policy { period: ticks(1000.0 / 60.0), computation: ticks(5.0), constraint: ticks(16.0), preemptible: 1 };
        libc::thread_policy_set(
            libc::mach_thread_self(),
            libc::THREAD_TIME_CONSTRAINT_POLICY as u32,
            (&mut policy as *mut libc::thread_time_constraint_policy).cast(),
            libc::THREAD_TIME_CONSTRAINT_POLICY_COUNT,
        );
    }
}

/// The `EnvironmentMapLight` (unfilled placeholders) Bevy 0.20's `generate_environment_map_light` would give `generated`'s entity; None where Bevy would wait or refuse.
fn environment_placeholders(world: &mut World, generated: &GeneratedEnvironmentMapLight) -> Option<EnvironmentMapLight> {
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor, TextureViewDimension};
    let mut images = world.resource_mut::<Assets<Image>>();
    let size = images.get(&generated.environment_map)?.texture_descriptor.size;
    let base = size.width;
    if size.height != base || !base.is_power_of_two() || base > 8192 {
        return None;
    }
    let mips = 32 - base.leading_zeros();
    let cube = |width: u32| Extent3d { width, height: width, depth_or_array_layers: 6 };
    let mut diffuse = Image::new_fill(cube(32), TextureDimension::D2, &[0; 8], TextureFormat::Rgba16Float, bevy::asset::RenderAssetUsages::all());
    diffuse.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING;
    diffuse.texture_view_descriptor = Some(TextureViewDescriptor { dimension: Some(TextureViewDimension::Cube), ..default() });
    let mut specular = Image::new_uninit(cube(base), TextureDimension::D2, TextureFormat::Rgba16Float, bevy::asset::RenderAssetUsages::all());
    specular.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING;
    specular.texture_descriptor.mip_level_count = mips;
    specular.data = None;
    specular.texture_view_descriptor = Some(TextureViewDescriptor { dimension: Some(TextureViewDimension::Cube), mip_level_count: Some(mips), ..default() });
    Some(EnvironmentMapLight {
        diffuse_map: images.add(diffuse),
        specular_map: images.add(specular),
        intensity: generated.intensity,
        rotation: generated.rotation,
        affects_lightmapped_mesh_diffuse: generated.affects_lightmapped_mesh_diffuse,
    })
}

/// The GPU device Bevy makes for a renderer drawing with `memory`'s settings.
fn wgpu_settings(memory: &crate::look::Memory) -> WgpuSettings {
    WgpuSettings {
        backends: Some(wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY)),
        power_preference: wgpu::PowerPreference::HighPerformance,
        // USDCAM_GPU_TIMING: each render pass's GPU time (timestamp queries, Vulkan and DX12). Not on Apple GPUs: Metal
        // samples their timestamps only at pass boundaries, which Bevy's diagnostics do not use, and asking for the
        // encoder and in-pass timestamps fails to make the device (on a Mac `ioreg -c AGXDeviceUserClient`'s
        // accumulatedGPUTime gives a process's whole GPU time instead).
        features: if std::env::var_os("USDCAM_GPU_TIMING").is_some() && !cfg!(target_os = "macos") {
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
        } else {
            wgpu::Features::empty()
        },
        // Small blocks (`look::Memory::gpu_block_min_megabytes`, 8-64 MB by default, wgpu's own 128-256): a block
        // goes back only once all in it is freed, so streamed meshes and textures free memory (CudaLaptop:
        // 1.88 vs 2.02 GB, fps the same).
        memory_hints: wgpu::MemoryHints::Manual {
            suballocated_device_memory_block_size: crate::look::Memory::bytes(memory.gpu_block_min_megabytes) as u64..crate::look::Memory::bytes(memory.gpu_block_max_megabytes) as u64,
        },
        ..default()
    }
}

/// A GPU device being made on a thread (`start_gpu`) and what it is made with (`gpu_made_with`), for the next renderer made with the same.
static EARLY_GPU: Mutex<Option<(String, std::thread::JoinHandle<RenderResources>)>> = Mutex::new(None);

/// What of `settings` a device is made with (`wgpu_settings` sets no more).
fn gpu_made_with(settings: &WgpuSettings) -> String {
    format!("{:?} {:?} {:?} {:?}", settings.backends, settings.power_preference, settings.features, settings.memory_hints)
}

/// Start making the GPU device for `memory`'s settings on a thread while the stage is read (~0.03 s on a Mac, ~0.25 s with NVIDIA); nothing if one is already.
pub(crate) fn start_gpu(memory: &crate::look::Memory) {
    let mut early = EARLY_GPU.lock().unwrap_or_else(|p| p.into_inner());
    if early.is_some() {
        return;
    }
    let settings = wgpu_settings(memory);
    let Some(backends) = settings.backends else { return };
    let made = std::thread::Builder::new().name("usdcam gpu".into()).spawn({
        let settings = settings.clone();
        move || {
            let _made_or_destroyed = GPU_LIFETIME.lock().unwrap_or_else(|p| p.into_inner());
            bevy::tasks::block_on(bevy::render::renderer::initialize_renderer(backends, None, &settings))
        }
    });
    if let Ok(thread) = made {
        *early = Some((gpu_made_with(&settings), thread));
    }
}

/// The device `start_gpu` made with `settings`, when it did (and did not fail).
fn early_gpu(settings: &WgpuSettings) -> Option<RenderResources> {
    let mut early = EARLY_GPU.lock().unwrap_or_else(|p| p.into_inner());
    if early.as_ref().is_none_or(|(made_with, _)| *made_with != gpu_made_with(settings)) {
        return None;
    }
    let (_, thread) = early.take()?;
    drop(early);
    thread.join().ok()
}

fn headless(memory: &crate::look::Memory, parallel_systems: bool, indirect_drawing: bool, early: Option<RenderResources>) -> Result<SubApps, String> {
    let mut app = App::new();
    let settings = wgpu_settings(memory);
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() })
            .set(RenderPlugin {
                render_creation: match early {
                    Some(resources) => resources.into(),
                    None => settings.into(),
                },
                synchronous_pipeline_compilation: true,
                ..default()
            })
            .disable::<WinitPlugin>()
            .disable::<LogPlugin>()
            .disable::<TerminalCtrlCHandlerPlugin>()
            .disable::<PipelinedRenderingPlugin>()
            // A frame waits on its slowest system: the threads that run them ask for the performance cores.
            .set(TaskPoolPlugin {
                task_pool_options: TaskPoolOptions {
                    compute: TaskPoolThreadAssignmentPolicy { on_thread_spawn: Some(Arc::new(interactive_thread)), ..TaskPoolOptions::default().compute },
                    ..default()
                },
            }),
    );
    if std::env::var_os("USDCAM_GPU_TIMING").is_some() {
        app.add_plugins(bevy::render::diagnostic::RenderDiagnosticsPlugin);
    }
    bevy::asset::embedded_asset!(app, "shaders/baked_ao.wesl");
    app.add_plugins(crate::depth_out::DepthOutPlugin);
    app.add_plugins(crate::output::MainOutPlugin);
    app.add_plugins(MaterialPlugin::<ExtendedMaterial<StandardMaterial, BakedOcclusion>>::default());
    app.add_plugins(MaterialPlugin::<ExtendedMaterial<StandardMaterial, StillOcclusion>>::default());
    app.add_plugins(MaterialPlugin::<ExtendedMaterial<StandardMaterial, BakedOcclusionPlain>>::default());
    app.add_plugins(MaterialPlugin::<ExtendedMaterial<StandardMaterial, StillOcclusionPlain>>::default());
    crate::gaussians::add(&mut app);
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    // Bevy 0.20.1's GPU light clustering drops a spot light pointing (near) straight down from every cluster, so
    // usdcam's down-facing lamps would light nothing: lights are clustered on the CPU (a few lamps, cheap).
    app.world_mut().resource_mut::<bevy::light::cluster::GlobalClusterSettings>().gpu_clustering = None;
    if app.get_sub_app(RenderApp).is_none() {
        return Err("no GPU adapter: Bevy's renderer did not start".into());
    }
    // Lamp shadows batched on the CPU too (`Look::indirect_drawing` off): Bevy builds spot and point lamp shadows'
    // draws on the GPU whenever the GPU can, whatever the cameras ask, remaking a few buffers and a bind group for
    // each material in them every frame (CudaLaptop, 1 camera 1080p, one sample, 2 lamp shadows: 205 -> 228 fps).
    if !indirect_drawing {
        fn cpu_batched_lamp_shadows(support: Option<bevy::ecs::system::ResMut<bevy::render::batching::gpu_preprocessing::GpuPreprocessingSupport>>) {
            use bevy::render::batching::gpu_preprocessing::GpuPreprocessingMode;
            if let Some(mut support) = support {
                if support.max_supported_mode == GpuPreprocessingMode::Culling {
                    support.max_supported_mode = GpuPreprocessingMode::PreprocessingOnly;
                }
            }
        }
        if let Some(render) = app.get_sub_app_mut(RenderApp) {
            render.add_systems(bevy::render::Render, cpu_batched_lamp_shadows.in_set(bevy::render::RenderSystems::ExtractCommands));
        }
    }
    // Moving bodies in the sun's nearest cascades alone (`Look::body_sun_cascades`), and reflection cube faces
    // without the sun's shadows (`look::Reflections::sun_shadows`).
    app.add_systems(bevy::app::First, sharp_lamp_falloff);
    app.add_systems(PostUpdate, bodies_in_near_cascades.after(bevy::light::SimulationLightSystems::CheckLightVisibility));
    app.add_systems(
        PostUpdate,
        unshadowed_face_cascades.after(bevy::light::SimulationLightSystems::UpdateLightFrusta).before(bevy::light::SimulationLightSystems::CheckLightVisibility),
    );
    // A lamp's kept picture of the still casters written into its shadow map before Bevy's shadow pass (`lamp_depth`).
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render.add_systems(
            bevy::core_pipeline::schedule::Core3d,
            crate::lamp_depth::kept_lamp_depth.before(bevy::pbr::shared_shadow_pass::<{ bevy::pbr::EARLY_SHADOW_PASS }>),
        );
        render.add_systems(bevy::render::ExtractSchedule, crate::lamp_depth::extract_body_poses);
    }
    // Every schedule on the drawing thread (`Look::parallel_systems` off): no wait on a pool thread for each system.
    if !parallel_systems {
        fn on_this_thread(world: &mut bevy::ecs::world::World) {
            if let Some(mut schedules) = world.get_resource_mut::<bevy::ecs::schedule::Schedules>() {
                for (_, schedule) in schedules.iter_mut() {
                    schedule.set_executor(bevy::ecs::schedule::SingleThreadedExecutor::new());
                }
            }
        }
        on_this_thread(app.world_mut());
        if let Some(render) = app.get_sub_app_mut(RenderApp) {
            on_this_thread(render.world_mut());
        }
    }
    Ok(std::mem::take(app.sub_apps_mut()))
}

impl Engine {
    fn new(scene: &Scene, moving: &BTreeSet<usize>, hidden: &BTreeSet<usize>, options: &Options) -> Result<Engine, String> {
        // The thread that makes the engine is the one that draws with it.
        frame_thread();
        // Waited for before the lock: its thread holds it while it makes the device.
        let early = early_gpu(&wgpu_settings(&options.memory));
        let mut apps = {
            let _made_or_destroyed = GPU_LIFETIME.lock().unwrap_or_else(|p| p.into_inner());
            Apps::new(headless(&options.memory, options.parallel_systems, options.indirect_drawing, early)?)?
        };
        let render = apps.worlds().1.ok_or("no render app")?;
        let device = render.resource::<RenderDevice>().wgpu_device().clone();
        let queue: wgpu::Queue = (**render.resource::<RenderQueue>()).clone();
        let adapter: wgpu::AdapterInfo = (**render.resource::<RenderAdapterInfo>()).clone();
        PLAIN_MATERIALS.store(plain_materials(&adapter), std::sync::atomic::Ordering::Relaxed);
        crate::world::BC_TEXTURES.store(device.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC), std::sync::atomic::Ordering::Relaxed);
        if options.memory.stream_distance > 0.0 && options.memory.mesh_buffer_megabytes > 0.0 {
            // Streamed geometry frees GPU memory only as whole buffers empty (`look::Memory::mesh_buffer_megabytes`).
            if let Some(render) = apps.worlds().1 {
                if let Some(mut settings) = render.get_resource_mut::<bevy::render::mesh::allocator::MeshAllocatorSettings>() {
                    let bytes = crate::look::Memory::bytes(options.memory.mesh_buffer_megabytes) as u64;
                    settings.max_slab_size = bytes;
                    settings.large_threshold = bytes;
                }
            }
        }
        let world = apps.main.world_mut();
        let mut built = crate::world::build(world, scene, moving, hidden, options);
        for c in &built.carried {
            if let Ok(mut e) = world.get_entity_mut(c.entity) {
                e.insert(MovingPart);
            }
        }
        // The moving parts the lamps' shadow views draw themselves (`lamp_depth`): their meshes, each once, read now
        // (Bevy drops a mesh's data from this world once it is on the GPU).
        let bodies = {
            let mut bodies = crate::lamp_depth::Bodies::default();
            let mut seen: HashMap<bevy::asset::AssetId<Mesh>, usize> = HashMap::new();
            let assets = world.resource::<Assets<Mesh>>();
            for c in built.carried.iter().filter(|c| c.lamp_depth) {
                let Some(handle) = world.get::<Mesh3d>(c.entity) else { continue };
                let id = handle.id();
                let mesh = match seen.get(&id) {
                    Some(&m) => m,
                    None => {
                        let Some(mesh) = assets.get(id) else { continue };
                        let Some(positions) = mesh.attribute(Mesh::ATTRIBUTE_POSITION).and_then(|a| a.as_float3()) else { continue };
                        let triangles: Vec<u32> = match mesh.indices() {
                            Some(indices) => indices.iter().map(|i| i as u32).collect(),
                            None => (0..positions.len() as u32).collect(),
                        };
                        let (low, high) = positions.iter().fold((glam::Vec3::splat(f32::MAX), glam::Vec3::splat(f32::MIN)), |(l, h), p| (l.min(glam::Vec3::from(*p)), h.max(glam::Vec3::from(*p))));
                        let center = (low + high) / 2.0;
                        let radius = positions.iter().map(|p| glam::Vec3::from(*p).distance(center)).fold(0.0, f32::max);
                        bodies.meshes.push((positions.to_vec(), triangles, bevy::math::Vec3::from_array(center.to_array()), radius));
                        seen.insert(id, bodies.meshes.len() - 1);
                        bodies.meshes.len() - 1
                    }
                };
                bodies.parts.push(mesh);
            }
            bodies
        };
        world.insert_resource(BodySunCascades(options.body_sun_cascades as usize));
        let still = built.still.take().map(|(casters, image)| crate::still_shadow::StillShadows::new(&device, &queue, casters, image));
        // A stage lit by the headlight alone (none of its own lights) shows its splats as captured.
        let (ambient, lamps_on, as_captured) = (built.ambient, options.lamps && !scene.lamps.is_empty(), built.headlight.is_some());
        let splats = crate::gaussians::spawn(world, scene, |p| {
            if as_captured {
                return glam::Vec3::ONE;
            }
            crate::world::light_at(scene, glam::Vec3::from_array(ambient.to_array()), lamps_on, p)
        });
        {
            let mut reach: Vec<f32> = built.lamps.iter().map(|l| crate::world::lamp_reach(l.peak)).collect();
            reach.sort_by(f32::total_cmp);
            tracing::debug!(lamps = reach.len(), reach_min = reach.first().copied(), reach_median = reach.get(reach.len() / 2).copied(), reach_max = reach.last().copied(), "lamp reaches");
        }
        tracing::info!(adapter = %adapter.name, backend = ?adapter.backend, parts = scene.parts.len(), placed = scene.placements.len(), lamps = scene.lamps.len(), "camera renderer ready");
        let mut engine = Engine { apps, device, queue, adapter, built, cameras: Vec::new(), splats, depth: None, lod: (options.lens.fy, options.lod_pixels, options.lod_hysteresis), near: options.near, textures_settled: false, memory_logged: false, eyes: Vec::new(), memory: options.memory, lamp_distance: options.lamp_distance, lamp_fade: options.lamp_fade, lamp_levels: Vec::new(), frames: 0, memory_log_at: 0, environment: Environment::Generating, directional_sky: options.grade.directional_sky, lamp_shadows: options.grade.night.lamp_shadows as usize, live_lamps: Vec::new(), still, splats_ready: false, splats_settled: false, stall_warned: false, stalled_at: None, reflections: options.reflections, probes: HashMap::new(), cubes_missing: false, base_environment: None, probe_queue: Vec::new(), capture: None, reading: Vec::new(), standalone: false, probe_camera: None, probe_key: None, probe_reads: Vec::new(), probe_misses: Default::default(), stale_probes: Default::default(), cubes_drawn: 0, partition: None, sources: Vec::new(), settling_pages: false, pipelined: options.pipelined_rendering, steady: false };
        // The merged still casters go to the render world, for the lamps' kept pictures of them (`lamp_depth`).
        if let (Some((cells, alpha)), (_, Some(render))) = (engine.built.caster_cells.take(), engine.apps.worlds()) {
            render.insert_resource(crate::lamp_depth::LampDepth::new(cells, alpha, bodies));
            engine.apps.main.world_mut().insert_resource(crate::lamp_depth::BodyPoses::default());
        }
        engine.partition = options.partition.as_ref().map(|(_, index)| crate::partition::Partition::new(Arc::clone(index), engine.built.live.context().clone()));
        if let (Some(partition), Some((settings, _))) = (engine.partition.as_mut(), options.partition.as_ref()) {
            if settings.proxies {
                let ambient = glam::Vec3::from_array(engine.built.ambient.to_array());
                let light = |p: glam::Vec3, n: glam::Vec3| crate::world::surface_light(scene, ambient, lamps_on, p, n);
                partition.spawn_proxies(engine.apps.main.world_mut(), &light);
            }
        }
        // A large map's cubes reflect the cells in the world when they were drawn: not kept on disk.
        engine.probe_key = options.reflections.filter(|_| options.partition.is_none()).and_then(|r| probe_key(&engine.built, &r, options));
        // The materials' textures a batch at a time, then the bake's large images in pieces, before the first frame.
        let staged = std::mem::take(&mut engine.built.staged);
        engine.stage(staged);
        let uploads = std::mem::take(&mut engine.built.uploads);
        engine.upload(uploads);
        Ok(engine)
    }

    /// A camera drawing into `output`'s light target as `options` say; its index.
    /// With `face`, one of a wide fisheye's views: its part of the target, and whether it is the first (which clears it).
    fn add_camera(&mut self, output: &Output, options: &Options, face: Option<(Viewport, bool)>) -> usize {
        let index = self.cameras.len();
        let world = self.apps.main.world_mut();
        let handle = ManualTextureViewHandle(index as u32);
        let size = match &face {
            Some(_) => UVec2::new(output.light.width(), output.light.height()),
            None => UVec2::new(options.lens.width, options.lens.height),
        };
        world.resource_mut::<ManualTextureViews>().insert(
            handle,
            ManualTextureView {
                texture_view: output.light.create_view(&Default::default()).into(),
                size,
                view_format: crate::output::LIGHT,
            },
        );
        let clear = self.built.clear;
        // Depth of field: Bevy's depth buffer in meters after its main pass (`depth_out`).
        let depth = output.depth_target();
        let camera3d = if depth.is_some() {
            Camera3d { depth_texture_usages: (wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING).into(), ..default() }
        } else {
            Camera3d::default()
        };
        let mut camera = world.spawn((
            camera3d,
            RenderTarget::TextureView(handle),
            RenderLayers::from_layers(&[0, crate::world::STILL_LAYER, crate::world::LIT_LAYER]),
            Projection::custom(PinholeProjection { lens: options.lens, near: options.near }),
            Hdr,
            // usdcam's own tone curves and grade follow (output.rs) on Bevy's linear light; Bevy's own curves when the look names one.
            bevy_tone_map(options.tone_map.as_deref()).unwrap_or(Tonemapping::None),
            DebandDither::Disabled,
            // Bevy's exposure is 1 / (1.2 2^ev100): 1 here, usdcam's light as it is.
            Exposure { ev100: -(1.2f32.log2()) },
            Camera {
                // The splat plugin indexes its per-camera sort buffers by order.
                order: index as isize,
                is_active: false,
                // A face after a wide fisheye's first draws over what that one cleared.
                clear_color: match face {
                    Some((_, false)) => ClearColorConfig::None,
                    _ => ClearColorConfig::Custom(Color::linear_rgb(clear.x, clear.y, clear.z)),
                },
                viewport: face.as_ref().map(|(v, _)| v.clone()),
                // A face writes its part of the target over the others' (Bevy's default clears all of it each camera).
                output_mode: match face {
                    Some(_) => bevy::camera::CameraOutputMode::Write { blend_state: None, clear_color: ClearColorConfig::None },
                    None => default(),
                },
                ..default()
            },
            Transform::IDENTITY,
        ));
        // Ambient occlusion (Bevy's screen-space AO, its radius the look's) needs one sample a pixel: SMAA smooths the edges then.
        // Draws batched on the CPU, not built on the GPU (`Look::indirect_drawing`): the GPU's indirect draws remade
        // ~1500 buffers and ~1000 descriptor sets a frame, 12.5 vs 5.3 ms of a frame's CPU on NVIDIA (Linux, Vulkan)
        // and slower on an M5 Max too (131 vs 145 fps a camera).
        if !options.indirect_drawing {
            camera.insert(bevy::render::view::NoIndirectDrawing);
        }
        if face.is_none() {
            output.chain.lock().unwrap_or_else(|p| p.into_inner()).in_graph = true;
            camera.insert(crate::output::MainOut(Arc::clone(&output.chain)));
        }
        let [total, z_slices] = options.light_clusters;
        camera.insert(bevy::light::cluster::ClusterConfig::FixedZ { total, z_slices, z_config: default(), dynamic_resizing: true });
        if let Some(view) = depth {
            camera.insert(crate::depth_out::DepthTarget { view, near: options.near });
        }
        let occlusion = options.grade.occlusion;
        // Baked surfaces hold their occlusion (the sky they see): screen-space ambient occlusion would darken only what
        // is lit live, at the cost of a pass over every pixel.
        let ssao = occlusion.on() && occlusion.strength > 0.0 && !self.built.baked;
        // Bevy's screen-space ambient occlusion takes one sample a pixel, so with it SMAA smooths the edges (in each
        // frame alone: thin bright edges still flicker as the camera moves); else the look's multisamples.
        if ssao {
            camera.insert((Msaa::Off, Smaa::default()));
            camera.insert(ScreenSpaceAmbientOcclusion { radius: occlusion.radius.max(1e-3), ..default() });
        } else {
            camera.insert(match options.samples { 0 | 1 => Msaa::Off, 2 | 3 => Msaa::Sample2, _ => Msaa::Sample4 });
            if options.fxaa {
                camera.insert(Fxaa::default());
            }
        }
        if occlusion.on() && occlusion.contact > 0.0 {
            // The contact ray (straight up, `shaders/baked_ao.wesl`) reaches contactDistance. The depth buffer has no
            // backs: what it passes behind counts as solid as deep as aoRadius, the reach the look gives occluders.
            let length = occlusion.contact_distance.max(1e-3);
            camera.insert(ContactShadows { length, thickness: occlusion.radius.max(1e-3), linear_steps: occlusion.contact_steps.max(1), ..default() });
        }
        let night = options.grade.night;
        if night.fog_density > 0.0 {
            let fog = night.fog_color.map_or(self.built.ambient, |c| bevy::math::Vec3::from_array(c.to_array()));
            camera.insert(DistanceFog {
                color: Color::linear_rgb(fog.x, fog.y, fog.z),
                falloff: FogFalloff::Exponential { density: night.fog_density },
                ..default()
            });
        }
        if night.volumetric > 0.0 {
            // The haze the shadowed lamps light (a fog volume over the stage, `world.rs`); no light of its own.
            camera.insert(VolumetricFog { ambient_intensity: 0.0, ..default() });
        }
        camera.insert(ColorGrading {
            global: ColorGradingGlobal { exposure: night.exposure, temperature: night.temperature, tint: night.tint, ..default() },
            ..default()
        });
        if night.auto_exposure {
            camera.insert(AutoExposure::default());
        }
        if night.bloom > 0.0 {
            // Added on top of the light (a lamp's glow), not mixed into it (Bevy's energy-conserving default dims what it spreads from).
            camera.insert(Bloom {
                intensity: night.bloom,
                prefilter: BloomPrefilter { threshold: night.bloom_threshold, threshold_softness: 0.0 },
                composite_mode: BloomCompositeMode::Additive,
                max_mip_dimension: options.bloom_size,
                ..Bloom::NATURAL
            });
        }
        let generated = self.built.sky.as_ref().map(|sky| GeneratedEnvironmentMapLight { environment_map: sky.reflected.clone(), intensity: 1.0, ..default() });
        if let (Some(sky), Some(generated)) = (&self.built.sky, &generated) {
            self.environment = Environment::Generating;
            camera.insert((Skybox { image: Some(sky.sky.clone()), brightness: 1.0, ..default() }, generated.clone()));
        }
        let entity = camera.id();
        // Bevy's placeholders for the filtered map, made without its byte-at-a-time fill of ~50 MB it then drops (~25 ms a camera).
        if let Some(light) = generated.as_ref().and_then(|g| environment_placeholders(world, g)) {
            world.entity_mut(entity).insert(light);
        }
        if !self.splats.is_empty() {
            crate::gaussians::camera(world, entity, index);
        }
        self.cameras.push(entity);
        self.sources.push(options.partition.as_ref().map(|(settings, _)| *settings));
        (self.splats_ready, self.splats_settled) = (false, false);
        // The splat plugin indexes its cameras by order: the position pass's camera stays after every view's.
        if let Some(pass) = &self.depth {
            let order = self.cameras.len();
            let world = self.apps.main.world_mut();
            if let Some(mut c) = world.get_mut::<Camera>(pass.camera) {
                c.order = order as isize;
            }
            if let Some(mut s) = world.get_mut::<bevy_gaussian_splatting::sort::SortTrigger>(pass.camera) {
                s.camera_index = order;
            }
        }
        index
    }

    /// Draw cameras `views` (index, eye, optical axes) with the moving bodies at `poses`, one Bevy update; the
    /// others stay idle.
    /// The GPU memory the images take (Bevy's render targets and shadow maps are not images: the rest of the process's),
    /// grouped by format and size, largest first: what to make smaller.
    fn log_image_memory(&mut self) {
        let Some(render) = self.apps.worlds().1 else { return };
        let Some(gpu) = render.get_resource::<RenderAssets<GpuImage>>() else { return };
        let mut groups: HashMap<String, (usize, u64)> = HashMap::new();
        let mut total = 0u64;
        for (_, image) in gpu.iter() {
            let d = &image.texture_descriptor;
            let bytes = gpu_image_bytes(image);
            total += bytes;
            // Material textures (block-compressed with mips) pooled; any other image by its own format and size.
            let key = if d.mip_level_count > 1 && d.format.is_compressed() {
                format!("{:?} textures", d.format)
            } else {
                format!("{:?} {}x{}x{}", d.format, d.size.width, d.size.height, d.size.depth_or_array_layers)
            };
            let g = groups.entry(key).or_default();
            g.0 += 1;
            g.1 += bytes;
        }
        let mut groups: Vec<_> = groups.into_iter().collect();
        groups.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
        let largest: Vec<String> = groups.iter().take(12).map(|(k, (n, b))| format!("{} MB {k} (x{n})", b >> 20)).collect();
        let meshes = render.get_resource::<bevy::render::mesh::allocator::MeshAllocator>().map_or(0, |m| m.slabs_size());
        tracing::info!(images_megabytes = total >> 20, meshes_megabytes = meshes >> 20, images = gpu.iter().count(), largest = largest.join("; "), "GPU memory of images and meshes");
    }

    /// With `behind` (it records this frame's readback copies, to be submitted after the frame), the render app's update
    /// runs on its thread and this returns while it draws, when the last frame needed no drawing again
    /// (`Look::pipelined_rendering`); true when it did. A frame drawing behind is checked as the next one begins: one
    /// that needed drawing again went out as drawn, and the frames after it are drawn here, redrawn as needed, until
    /// one needs none.
    /// `record` is called just before the frame is first drawn (an output drawn in the camera's frame, `MainOut`,
    /// needs its readback buffer by then); not drawn behind, what it returns comes back to be run once the frame is.
    fn update(&mut self, views: &[(usize, Vec3, Mat3)], poses: &HashMap<usize, Mat4>, record: Option<&mut dyn FnMut() -> Box<dyn FnOnce() + Send>>, behind: bool) -> (bool, Option<Box<dyn FnOnce() + Send>>) {
        // Every camera's eye where it was last drawn: cameras drawn in separate calls (robots in different places)
        // each keep their textures and levels of detail, not only those drawn in this call.
        for &(index, eye, _) in views {
            if self.eyes.len() <= index {
                self.eyes.resize(index + 1, None);
            }
            self.eyes[index] = Some(glam::Vec3::from_array(eye.to_array()));
        }
        let eyes: Vec<glam::Vec3> = self.eyes.iter().flatten().copied().collect();
        let mut lap = Lap::new();
        let sources = self.sources_at(None);
        self.stream_cells(&sources, false);
        lap.to(7);
        if let (false, Some(geometry)) = (eyes.is_empty(), self.built.geometry.as_mut()) {
            // GPU memory logged again a few frames after meshes come or go (Bevy frees a buffer once it empties).
            if geometry.update(self.apps.main.world_mut(), &eyes) {
                self.memory_logged = false;
                self.memory_log_at = self.frames + 3;
            }
        }
        lap.to(8);
        self.frames += 1;
        if self.textures_settled && !self.memory_logged && self.frames >= self.memory_log_at {
            self.memory_logged = true;
            self.log_image_memory();
        }
        // The streamed textures as fine as the nearest camera sees them: all read before the first frame, then as they move.
        if let (false, Some(mut stream)) = (eyes.is_empty(), self.built.stream.take()) {
            if self.textures_settled {
                stream.update(self.apps.main.world_mut(), &eyes, self.lod.0, self.near, poses, crate::look::Memory::bytes(self.memory.upload_batch_megabytes));
            } else {
                let images = stream.settle(self.apps.main.world(), &eyes, self.lod.0, self.near, poses);
                let adopted: Vec<(usize, Handle<Image>)> = images.iter().map(|(i, h, _)| (*i, h.clone())).collect();
                self.stage(images.into_iter().map(|(_, h, image)| (h, image)).collect());
                for (i, h) in adopted {
                    stream.adopt(self.apps.main.world_mut(), i, h);
                }
                self.textures_settled = true;
                tracing::info!(megabytes = stream.resident_bytes() >> 20, full_megabytes = stream.full_bytes() >> 20, "streamed textures read for the first view");
            }
            self.built.live.retexture(&stream.take_replaced());
            self.built.stream = Some(stream);
        }
        lap.to(9);
        let world = self.apps.main.world_mut();
        for (index, &entity) in self.cameras.iter().enumerate() {
            let view = views.iter().find(|v| v.0 == index);
            if let Some(mut camera) = world.get_mut::<Camera>(entity) {
                camera.is_active = view.is_some();
            }
            if let Some(&(_, eye, optical)) = view {
                if let Some(mut t) = world.get_mut::<Transform>(entity) {
                    *t = camera_transform(eye, optical);
                }
            }
        }
        let lamp_depth_bodies = world.contains_resource::<crate::lamp_depth::BodyPoses>();
        let mut body_poses = Vec::new();
        for c in &self.built.carried {
            let pose = poses.get(&c.body).copied().unwrap_or(Mat4::IDENTITY);
            let matrix = crate::world::mat4(pose) * c.local;
            if let Some(mut t) = world.get_mut::<Transform>(c.entity) {
                let placed = Transform::from_matrix(matrix);
                if *t != placed {
                    *t = placed;
                }
            }
            if lamp_depth_bodies && c.lamp_depth {
                let shown = world.get::<Visibility>(c.entity).is_none_or(|v| *v != Visibility::Hidden);
                body_poses.push(shown.then_some(bevy::math::Mat4::from_cols_array(&matrix.to_cols_array())));
            }
        }
        if lamp_depth_bodies {
            world.insert_resource(crate::lamp_depth::BodyPoses(Arc::new(body_poses)));
        }
        if let Some(cells) = self.built.cells.as_mut() {
            cells.update(world, &eyes);
        }
        lap.to(10);
        // The bake's pages nearest the cameras into the atlas (`page_stream`), for a bake larger than it.
        if let Some(pages) = self.built.pages.as_mut() {
            if let (world, Some(render)) = self.apps.worlds() {
                pages.update(world, render, &self.device, &self.queue, &eyes);
            }
        }
        self.hold_unpaged();
        lap.to(11);
        let world = self.apps.main.world_mut();
        // Each lod group's level, from the camera nearest it (cameras far apart each see what is near them in detail).
        if !eyes.is_empty() {
            let (focal, threshold, slack) = self.lod;
            let cells = self.built.cells.as_ref();
            for g in self.built.lods.iter_mut().filter(|g| g.cell.is_none_or(|c| cells.is_none_or(|cells| cells.shown(c)))) {
                let center = match g.body.and_then(|b| poses.get(&b)) {
                    Some(pose) => pose.transform_point3(g.center),
                    None => g.center,
                };
                let eye = eyes.iter().copied().min_by(|a, b| a.distance_squared(center).total_cmp(&b.distance_squared(center))).unwrap_or(center);
                let level = g.choose(center, eye, focal, threshold, slack);
                if g.level != Some(level) {
                    for (k, entities) in g.entities.iter().enumerate() {
                        let shown = if k == usize::from(level) { Visibility::Inherited } else { Visibility::Hidden };
                        for &e in entities {
                            if let Some(mut v) = world.get_mut::<Visibility>(e) {
                                *v = shown;
                            }
                        }
                    }
                    g.level = Some(level);
                }
            }
        }
        // Lamps farther than `Look::lamp_distance` from every camera are left out of every view, and fade in over
        // `Look::lamp_fade` inside it.
        if self.lamp_distance > 0.0 && !eyes.is_empty() {
            self.lamp_levels.resize(self.built.lamps.len(), 1.0);
            for (i, lamp) in self.built.lamps.iter().enumerate() {
                let nearest = eyes.iter().map(|e| e.distance(lamp.position)).fold(f32::INFINITY, f32::min);
                let level = lamp_level(nearest, self.lamp_distance, self.lamp_fade);
                let was = self.lamp_levels[i];
                if level == was {
                    continue;
                }
                self.lamp_levels[i] = level;
                if let Ok(mut e) = world.get_entity_mut(lamp.entity) {
                    if (level == 0.0) != (was == 0.0) {
                        e.insert(if level == 0.0 { Visibility::Hidden } else { Visibility::Inherited });
                    }
                    let lumens = 4.0 * std::f32::consts::PI * std::f32::consts::PI * lamp.peak * level;
                    if let Some(mut light) = e.get_mut::<PointLight>() {
                        light.intensity = lumens;
                    } else if let Some(mut light) = e.get_mut::<SpotLight>() {
                        light.intensity = lumens;
                    }
                }
            }
        }
        // The few lamps brightest at the (first) camera cast shadows.
        if let (Some(&(_, eye, _)), true) = (views.first(), self.lamp_shadows > 0) {
            let mut order: Vec<(f32, Entity, usize)> = self
                .built
                .lamps
                .iter()
                .enumerate()
                .map(|(i, l)| (l.peak * self.lamp_levels.get(i).copied().unwrap_or(1.0) / (l.position - eye).length_squared().max(1e-6), l.entity, l.index))
                .collect();
            order.sort_by(|a, b| b.0.total_cmp(&a.0));
            // On baked surfaces these lamps' light takes their live shadow in place of the bake's (a shadowmask).
            // A lamp drawing a live shadow keeps it until another lamp is brighter there than the next one down too, so
            // two about as bright (the camera between them) do not trade it frame by frame.
            let mut live: Vec<usize> = order.iter().take(self.lamp_shadows + 1).map(|o| o.2).filter(|i| self.live_lamps.contains(i)).collect();
            for o in &order {
                if live.len() >= self.lamp_shadows {
                    break;
                }
                if !live.contains(&o.2) {
                    live.push(o.2);
                }
            }
            live.truncate(self.lamp_shadows);
            live.sort_unstable();
            // The next nearest are likely to join them: their kept shadows' casters are gathered ahead.
            if let Some(still) = self.still.as_mut() {
                let next: Vec<usize> = order.iter().skip(self.lamp_shadows).take(self.lamp_shadows.max(1)).map(|o| o.2).collect();
                still.prefetch(&next, &self.device, &self.queue);
            }
            if live != self.live_lamps {
                // With kept still shadows the live lamps are marked in their picture (no material changes, which
                // would make Bevy prepare every material again); else in each material's lamp table.
                if let Some(still) = self.still.as_mut() {
                    still.assign(&live);
                } else {
                    for (_, m) in world.resource_mut::<Assets<ExtendedMaterial<StandardMaterial, StillOcclusion>>>().iter_mut() {
                        set_live(&mut m.extension.lamps, &live);
                    }
                    for (_, m) in world.resource_mut::<Assets<ExtendedMaterial<StandardMaterial, BakedOcclusion>>>().iter_mut() {
                        set_live(&mut m.extension.lamps, &live);
                    }
                    for (_, m) in world.resource_mut::<Assets<ExtendedMaterial<StandardMaterial, StillOcclusionPlain>>>().iter_mut() {
                        set_live(&mut m.extension.lamps, &live);
                    }
                    for (_, m) in world.resource_mut::<Assets<ExtendedMaterial<StandardMaterial, BakedOcclusionPlain>>>().iter_mut() {
                        set_live(&mut m.extension.lamps, &live);
                    }
                }
                self.live_lamps = live;
            }
            for (_, entity, index) in order {
                let wanted = self.live_lamps.contains(&index) && self.built.lamps.iter().any(|l| l.index == index && l.casts);
                // Keep the lamp's range fixed: the shadow-range clamp introduced in 0.2.0
                // triggers intermittent mesh/material corruption on Metal. Full-range shadows cost more draw work.
                if let Some(mut light) = world.get_mut::<PointLight>(entity) {
                    if light.shadow_maps_enabled != wanted {
                        light.shadow_maps_enabled = wanted;
                    }
                }
                if let Some(mut light) = world.get_mut::<bevy::light::SpotLight>(entity) {
                    if light.shadow_maps_enabled != wanted {
                        light.shadow_maps_enabled = wanted;
                    }
                }
            }
        }
        // MuJoCo's headlight shines along the (first) camera's view.
        if let (Some(light), Some(&(_, _, optical))) = (self.built.headlight, views.first()) {
            if let Some(mut t) = world.get_mut::<Transform>(light) {
                let forward = bevy::math::Vec3::from_array(optical.z_axis.to_array());
                *t = Transform::IDENTITY.looking_to(forward, if forward.z.abs() > 0.99 { bevy::math::Vec3::Y } else { bevy::math::Vec3::Z });
            }
        }
        lap.to(12);
        // The reflections the cameras' surroundings want: the first frame's drawn now, the rest a cube face with each frame.
        self.plan_probes(views, behind);
        self.step_capture();
        self.aim_probes(views, behind);
        lap.to(13);
        // Bevy's `SubApps::update`, timed by part (USDCAM_FRAME_TIMING): the main world, extracting, the render world
        // (drawing behind: waiting for the last frame).
        let started = std::time::Instant::now();
        self.apps.main.run_default_schedule();
        let main = started.elapsed().as_secs_f64();
        lap = Lap::new();
        self.apps.join();
        lap.to(16);
        self.note_cubes_drawn();
        // The frame drawing behind, done and checked as `update`'s first round would have after it.
        if std::mem::take(&mut self.apps.unchecked) {
            let (settling, waiting) = self.settling();
            self.steady = (!settling && waiting == 0) || self.stalled_at == Some((waiting, self.environment.generating()));
        }
        // Drawn before the frame when it can be (it needs its picture and textures on the GPU, a frame after they are made).
        let _ = self.draw_still();
        lap.to(14);
        let at = std::time::Instant::now();
        let mut copies = record.map(|record| record());
        self.apps.extract();
        let extract = at.elapsed().as_secs_f64();
        let drawn_behind = behind && self.pipelined && self.steady && copies.is_some();
        match copies.take_if(|_| drawn_behind) {
            Some(copies) => self.apps.draw_behind(copies),
            None => self.apps.draw(),
        }
        self.apps.main.world_mut().clear_trackers();
        let render = started.elapsed().as_secs_f64() - main - extract;
        if let Some(store) = self.apps.main.world().get_resource::<bevy::diagnostic::DiagnosticsStore>() {
            let mut passes: Vec<(f64, String)> = store
                .iter()
                .filter(|d| d.path().as_str().ends_with("elapsed_gpu"))
                .filter_map(|d| Some((d.smoothed()?, d.path().as_str().trim_start_matches("render/").trim_end_matches("/elapsed_gpu").to_string())))
                .collect();
            passes.sort_by(|a, b| b.0.total_cmp(&a.0));
            // Nothing timed (USDCAM_GPU_TIMING unset, or a GPU without the timestamps): nothing to log.
            if !passes.is_empty() {
                let line = passes.iter().take(14).map(|(ms, name)| format!("{name} {ms:.2}")).collect::<Vec<_>>().join(", ");
                GPU_TIMES.with(|g| *g.borrow_mut() = Some(line));
                GPU_PASSES.with(|g| *g.borrow_mut() = passes.iter().map(|(ms, name)| (name.clone(), *ms)).collect());
            }
        }
        FRAME_TIMES.with(|t| {
            t.borrow_mut().add(4, main).add(5, extract).add(6, render);
        });
        if drawn_behind {
            return (true, None);
        }
        let mut lap = Lap::new();
        // A frame drawn before every pipeline it needs exists (a shader still loading, a pipeline still compiling)
        // leaves things out, and one drawn before its environment map was made whole lights it otherwise: draw it
        // again until neither is so.
        // Only while that makes progress: a pipeline the driver never makes (Bevy's environment filtering and SSAO stay
        // queued on NVIDIA's Vulkan driver) would otherwise have every frame drawn MAX_REDRAWS times.
        let mut last = (usize::MAX, false);
        let mut stalled = 0;
        self.steady = false;
        for round in 0..MAX_REDRAWS {
            let (settling, waiting) = self.settling();
            if !settling && waiting == 0 {
                self.steady = round == 0;
                return (false, copies);
            }
            // Stalled at the same point a frame before: nothing will change by drawing this one again.
            if round == 0 && self.stalled_at == Some((waiting, self.environment.generating())) {
                self.steady = true;
                return (false, copies);
            }
            stalled = if (waiting, self.environment.generating()) == last { stalled + 1 } else { 0 };
            last = (waiting, self.environment.generating());
            if stalled >= STALLED_REDRAWS {
                self.stalled_at = Some(last);
                if !self.stall_warned {
                    eprintln!("usdcam: {waiting} pipelines never made (the environment map unfiltered: {}); frames are drawn without them", self.environment.generating());
                    self.stall_warned = true;
                }
                return (false, copies);
            }
            self.apps.update();
            FRAME_TIMES.with(|t| t.borrow_mut().redraws += 1);
            lap.to(15);
        }
        tracing::warn!("pipelines still waiting after {MAX_REDRAWS} redraws of a frame");
        (false, copies)
    }

    /// After a frame is drawn: whether anything settling wants it drawn again (`settle_*`, `draw_still`), and how many
    /// pipelines are still being made.
    fn settling(&mut self) -> (bool, usize) {
        let why = [self.settle_environment(), self.settle_splats(), self.draw_still(), self.settle_cubes(), self.settle_pages()];
        let waiting = self.waiting_count();
        FRAME_TIMES.with(|t| {
            let mut t = t.borrow_mut();
            for (k, &w) in why.iter().enumerate() {
                t.unsteady |= u8::from(w) << k;
            }
            t.unsteady |= u8::from(waiting > 0) << 5;
        });
        (why.contains(&true), waiting)
    }

    /// The partition's streaming sources: each camera last drawn at its eye with its own settings, and `also` (a
    /// camera's eye about to be drawn, by its index).
    fn sources_at(&self, also: Option<(usize, glam::Vec3)>) -> Vec<crate::partition::Source> {
        let at = |index: usize, eye: glam::Vec3| self.sources.get(index).copied().flatten().map(|settings| crate::partition::Source { eye, settings });
        self.eyes.iter().enumerate().filter_map(|(i, e)| at(i, (*e)?)).chain(also.and_then(|(i, eye)| at(i, eye))).collect()
    }

    /// A large map's cells into and out of the world for `sources` (`partition::Partition::update`): the first
    /// view's, and with `wait`, every cell in range joins now, its images staged before the frame; later ones' images
    /// go to Bevy as they come.
    fn stream_cells(&mut self, sources: &[crate::partition::Source], wait: bool) {
        let Some(partition) = self.partition.as_mut() else { return };
        if sources.is_empty() {
            return;
        }
        let first = wait || !partition.settled();
        let before = partition.loaded().0;
        let images = partition.update(self.apps.main.world_mut(), &mut self.built, sources, wait);
        let changed = partition.take_changed();
        // The cells' still geometry into the kept lamp shadows (`still_shadow`), as they join and leave.
        for (id, casters) in std::mem::take(&mut self.built.cell_casters) {
            if let Some(still) = self.still.as_mut() {
                still.change_cell(id, casters);
            }
        }
        self.settling_pages |= first && self.built.pages.is_some();
        if partition.loaded().0 != before {
            self.memory_logged = false;
            self.memory_log_at = self.frames + 3;
        }
        self.outdate_probes(&changed);
        if first {
            self.stage(images);
        } else {
            let mut assets = self.apps.main.world_mut().resource_mut::<Assets<Image>>();
            for (handle, image) in images {
                let _ = assets.insert(handle.id(), image);
            }
        }
        self.hold_unpaged();
    }

    /// A view waiting for its cells waits for their bake's pages too (`PageStreamer::settle`); whether to draw the frame again.
    fn settle_pages(&mut self) -> bool {
        if !self.settling_pages {
            return false;
        }
        let eyes: Vec<glam::Vec3> = self.eyes.iter().flatten().copied().collect();
        let (Some(pages), (world, Some(render))) = (self.built.pages.as_mut(), self.apps.worlds()) else {
            self.settling_pages = false;
            return false;
        };
        pages.update(world, render, &self.device, &self.queue, &eyes);
        let waiting = pages.settle(world, render, &self.device, &self.queue);
        if !waiting && !pages.busy() {
            self.settling_pages = false;
        }
        self.hold_unpaged();
        true
    }

    /// The cells whose bake's pages are not all in the atlas held as their proxies (`partition::Partition::hold_unpaged`).
    fn hold_unpaged(&mut self) {
        if let Some(partition) = self.partition.as_ref() {
            partition.hold_unpaged(self.apps.main.world_mut(), &self.built);
        }
    }

    /// Draw the kept still shadows a lamp new among the live ones needs, once their picture and textures are on the
    /// GPU. Whether the frame is to be drawn again (one still waits, or was drawn after it).
    fn draw_still(&mut self) -> bool {
        let Some(still) = self.still.as_mut() else { return false };
        let Some(render) = self.apps.worlds().1 else { return false };
        still.draw(render, &self.device, &self.queue)
    }

    /// The environment map's progress, after an update: once Bevy has filtered it (its reflections), its diffuse
    /// light is made the uniform ambient (as usdcam 0.1 lit a surface) and it is not filtered again every frame; the
    /// frame is drawn again until the frame drawn had that ambient in place. Whether to draw again.
    fn settle_environment(&mut self) -> bool {
        let Some(render) = self.apps.worlds().1 else { return false };
        match self.environment {
            Environment::Done => false,
            Environment::Generating => {
                let filtered = render.query::<&RenderEnvironmentMap>().iter(render).next().is_some();
                if !filtered {
                    // Nothing to filter (no sky) or not yet: only a camera with a sky waits for it.
                    return self.built.sky.is_some() && self.cameras_with_sky();
                }
                if self.directional_sky {
                    // Keep Bevy's filtered irradiance; stop regenerating the static environment.
                    let world = self.apps.main.world_mut();
                    let filtered: Vec<Entity> = world.query_filtered::<Entity, With<GeneratedEnvironmentMapLight>>().iter(world).collect();
                    for e in filtered { world.entity_mut(e).remove::<GeneratedEnvironmentMapLight>(); }
                    self.environment = Environment::Done;
                    return true;
                }
                let a = self.built.ambient;
                let world = self.apps.main.world_mut();
                let uniform = EnvironmentMapLight::solid_color(&mut world.resource_mut::<Assets<Image>>(), Color::linear_rgb(a.x, a.y, a.z)).diffuse_map;
                let filtered: Vec<Entity> = world.query_filtered::<Entity, With<GeneratedEnvironmentMapLight>>().iter(world).collect();
                for e in filtered {
                    let mut entity = world.entity_mut(e);
                    entity.remove::<GeneratedEnvironmentMapLight>();
                    if let Some(mut light) = entity.get_mut::<EnvironmentMapLight>() {
                        light.diffuse_map = uniform.clone();
                    }
                }
                self.environment = Environment::Swapped { uniform: uniform.id(), present: false };
                true
            }
            Environment::Swapped { uniform, present } => {
                // Bevy reads a light's images before it prepares new ones: the frame after the image is on the GPU has it.
                if present {
                    self.environment = Environment::Done;
                    return false;
                }
                let now = render.resource::<RenderAssets<GpuImage>>().get(uniform).is_some();
                self.environment = Environment::Swapped { uniform, present: now };
                true
            }
        }
    }

    /// Whether the splats need the frame drawn again: the plugin gives each cloud its sort buffers (sized for every
    /// camera) during an update, and a cloud is drawn only from the update after that. Settled once the buffers were
    /// in place when an update began.
    fn settle_splats(&mut self) -> bool {
        if self.splats.is_empty() || self.splats_settled {
            return false;
        }
        let world = self.apps.main.world_mut();
        let cameras = world.query::<&bevy_gaussian_splatting::GaussianCamera>().iter(world).count();
        let handles: Vec<Option<AssetId<bevy_gaussian_splatting::sort::SortedEntries>>> = world
            .query_filtered::<Option<&bevy_gaussian_splatting::sort::SortedEntriesHandle>, With<bevy_gaussian_splatting::PlanarGaussian3dHandle>>()
            .iter(world)
            .map(|h| h.map(|h| h.0.id()))
            .collect();
        let depth_active = self.depth.as_ref().is_some_and(|d| world.get::<Camera>(d.camera).is_some_and(|c| c.is_active));
        let entries = world.resource::<Assets<bevy_gaussian_splatting::sort::SortedEntries>>();
        let sized = handles.iter().all(|h| h.and_then(|id| entries.get(id)).is_some_and(|e| e.camera_count == cameras));
        // and the plugin's sort has what it runs with (its bind groups for each cloud a camera sees, made a frame after the buffers):
        // the clouds, and their position-pass twins while that pass draws.
        let wanted = if depth_active { 2 * self.splats.len() } else { self.splats.len() };
        let sortable = self.apps.worlds().1.is_some_and(|render| {
            render.query::<&bevy_gaussian_splatting::sort::radix::RadixBindGroup>().iter(render).count() >= wanted
        });
        let ready = sized && sortable;
        if ready && self.splats_ready {
            self.splats_settled = true;
            return false;
        }
        self.splats_ready = ready;
        true
    }

    /// Whether the frame is to be drawn again for the cameras' reflection cubes (`aim_probes`): one an active camera
    /// reflects is not on the GPU yet, or was not when this frame began (Bevy reads a light's images before it
    /// prepares new ones, so the frame after has it).
    fn settle_cubes(&mut self) -> bool {
        let world = self.apps.main.world_mut();
        let wanted: Vec<AssetId<Image>> = self
            .cameras
            .iter()
            .filter(|&&e| world.get::<Camera>(e).is_some_and(|c| c.is_active))
            .filter_map(|&e| world.get::<EnvironmentMapLight>(e).map(|l| l.specular_map.id()))
            .collect();
        let Some(render) = self.apps.worlds().1 else { return false };
        let images = render.resource::<RenderAssets<GpuImage>>();
        if wanted.iter().any(|id| images.get(*id).is_none()) {
            self.cubes_missing = true;
            return true;
        }
        std::mem::take(&mut self.cubes_missing)
    }

    /// The reflection cubes now on the GPU (the frame drawn last prepared them), marked so (`Probe::on_gpu`).
    fn note_cubes_drawn(&mut self) {
        if self.probes.values().all(|p| p.on_gpu) {
            return;
        }
        let (world, Some(render)) = self.apps.worlds() else { return };
        let images = render.resource::<RenderAssets<GpuImage>>();
        for p in self.probes.values_mut().filter(|p| !p.on_gpu) {
            p.on_gpu = world.get::<EnvironmentMapLight>(p.entity).is_some_and(|l| images.get(l.specular_map.id()).is_some());
        }
    }

    /// Whether any active camera has the sky's environment map still to filter.
    fn cameras_with_sky(&mut self) -> bool {
        let world = self.apps.main.world_mut();
        world.query::<(&Camera, &GeneratedEnvironmentMapLight)>().iter(world).any(|(c, _)| c.is_active)
    }

    /// Whether any of Bevy's pipelines is queued or compiling.
    /// Pipelines still being made.
    fn waiting_count(&mut self) -> usize {
        self.apps
            .worlds()
            .1
            .and_then(|r| r.get_resource::<PipelineCache>())
            .map_or(0, |cache| cache.pipelines().filter(|p| matches!(p.state, CachedPipelineState::Queued | CachedPipelineState::Creating(_))).count())
    }

    /// Hand Bevy `images` (their handles reserved) about `look::Memory::upload_batch_megabytes` an update, waiting for each batch to be on
    /// the GPU, so their staging copies are never all there at once (a street's ~2.7 GB of textures, with the bake's,
    /// overran an 8 GB laptop GPU, and Bevy then drew nothing).
    fn stage(&mut self, images: Vec<(Handle<Image>, Image)>) {
        let mut pending = images.into_iter().peekable();
        while pending.peek().is_some() {
            let (mut bytes, most) = (0, crate::look::Memory::bytes(self.memory.upload_batch_megabytes));
            let mut batch = Vec::new();
            while let Some((_, image)) = pending.peek() {
                let size = image.data.as_ref().map_or(0, Vec::len);
                if !batch.is_empty() && bytes + size > most {
                    break;
                }
                bytes += size;
                batch.extend(pending.next());
            }
            let mut assets = self.apps.main.world_mut().resource_mut::<Assets<Image>>();
            let ids: Vec<AssetId<Image>> = batch.iter().map(|(h, _)| h.id()).collect();
            for (handle, image) in batch {
                let _ = assets.insert(handle.id(), image);
            }
            for _ in 0..MAX_REDRAWS {
                self.apps.update();
                let on_gpu = self.apps.worlds().1.and_then(|r| r.get_resource::<RenderAssets<GpuImage>>()).is_some_and(|gpu| ids.iter().all(|id| gpu.get(*id).is_some()));
                if on_gpu {
                    break;
                }
            }
            let index = self.queue.submit([]);
            let _ = self.device.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None });
        }
    }

    /// Write the large images' texels (`world::Upload`) in pieces of `look::Memory::upload_piece_megabytes`, each submitted and waited
    /// for, so one piece's staging copy is on the GPU at a time. Their (empty) textures are made on Bevy's next updates.
    fn upload(&mut self, uploads: Vec<crate::world::Upload>) {
        if uploads.is_empty() {
            return;
        }
        for _ in 0..MAX_REDRAWS {
            let ready = self.apps.worlds().1.and_then(|r| r.get_resource::<RenderAssets<GpuImage>>()).is_some_and(|gpu| uploads.iter().all(|u| gpu.get(&u.image).is_some()));
            if ready {
                break;
            }
            self.apps.update();
        }
        let Some(gpu) = self.apps.worlds().1.and_then(|r| r.get_resource::<RenderAssets<GpuImage>>()) else { return };
        // Each piece copied while the one before it goes up (two staging copies at most), not after it.
        let mut before: Option<wgpu::SubmissionIndex> = None;
        let (mut spare, mut pieces): ([Option<(wgpu::Buffer, wgpu::SubmissionIndex)>; 2], usize) = ([None, None], 0);
        for u in &uploads {
            let Some(image) = gpu.get(&u.image) else {
                tracing::warn!("an image to upload in pieces never reached the GPU");
                continue;
            };
            let rows_per_piece = (crate::look::Memory::bytes(self.memory.upload_piece_megabytes) as u32 / u.row_bytes.max(1)).max(1);
            let mut row = 0;
            while row < u.rows {
                let rows = rows_per_piece.min(u.rows - row);
                let start = (row * u.row_bytes) as usize;
                let length = (rows * u.row_bytes) as usize;
                let width = image.texture_descriptor.size.width;
                // A block-compressed image's rows are rows of blocks, each this many texels high.
                let tall = image.texture_descriptor.format.block_dimensions().1;
                let to = wgpu::TexelCopyTextureInfo { texture: &image.texture, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: row * tall, z: 0 }, aspect: wgpu::TextureAspect::All };
                let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(u.row_bytes), rows_per_image: Some(rows) };
                let extent = wgpu::Extent3d { width, height: rows * tall, depth_or_array_layers: 1 };
                let index = match &u.texels {
                    crate::cache::Texels::Bytes(texels) => {
                        self.queue.write_texture(to, &texels[start..start + length], layout, extent);
                        self.queue.submit([])
                    }
                    // From the file straight into a staging buffer, read on every core (rows a buffer copy can take).
                    crate::cache::Texels::File(file) if u.row_bytes % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT == 0 => {
                        // Two staging buffers in turn (making one took ~6 ms a piece, filling it ~1 ms), each free once its piece is up.
                        let turn = pieces % 2;
                        pieces += 1;
                        let staging = match spare[turn].take() {
                            Some((buffer, used)) if buffer.size() >= length as u64 => {
                                let _ = self.device.poll(wgpu::PollType::Wait { submission_index: Some(used), timeout: None });
                                let mapped = Arc::new(std::sync::atomic::AtomicBool::new(false));
                                let flag = Arc::clone(&mapped);
                                buffer.slice(..length as u64).map_async(wgpu::MapMode::Write, move |done| flag.store(done.is_ok(), std::sync::atomic::Ordering::Release));
                                let _ = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
                                mapped.load(std::sync::atomic::Ordering::Acquire).then_some(buffer)
                            }
                            _ => None,
                        }
                        .unwrap_or_else(|| {
                            let size = (rows_per_piece * u.row_bytes) as u64;
                            self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("usdcam upload"), size, usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true })
                        });
                        match staging.slice(..length as u64).get_mapped_range_mut() {
                            Ok(mut mapped) => {
                                let mut whole = mapped.slice(..);
                                // SAFETY: the mapped range is `length` bytes, valid and initialized, alive while `whole` is, and only written (by the file's reads), never read.
                                let out = unsafe { std::slice::from_raw_parts_mut(whole.as_raw_element_ptr().as_ptr(), whole.len()) };
                                if let Err(error) = file.read_into(start, out) {
                                    tracing::warn!(%error, "an image's texels could not be read from their file");
                                }
                            }
                            Err(error) => tracing::warn!(?error, "an upload's staging buffer could not be mapped"),
                        }
                        staging.unmap();
                        let mut encoder = self.device.create_command_encoder(&Default::default());
                        encoder.copy_buffer_to_texture(wgpu::TexelCopyBufferInfo { buffer: &staging, layout }, to, extent);
                        let index = self.queue.submit([encoder.finish()]);
                        spare[turn] = Some((staging, index.clone()));
                        index
                    }
                    crate::cache::Texels::File(file) => {
                        let mut texels = vec![0u8; length];
                        if let Err(error) = file.read_into(start, &mut texels) {
                            tracing::warn!(%error, "an image's texels could not be read from their file");
                        }
                        self.queue.write_texture(to, &texels, layout, extent);
                        self.queue.submit([])
                    }
                };
                if let Some(previous) = before.replace(index) {
                    let _ = self.device.poll(wgpu::PollType::Wait { submission_index: Some(previous), timeout: None });
                }
                row += rows;
            }
        }
        if let Some(last) = before {
            let _ = self.device.poll(wgpu::PollType::Wait { submission_index: Some(last), timeout: None });
        }
    }
}

thread_local! {
    /// USDCAM_GPU_TIMING: the passes' GPU times (Bevy's render diagnostics), the largest first, logged with the frame times.
    static GPU_TIMES: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    /// USDCAM_GPU_TIMING: every pass's smoothed GPU milliseconds a frame, the largest first (`gpu_passes`).
    static GPU_PASSES: std::cell::RefCell<Vec<(String, f64)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// USDCAM_FRAME_TIMING=1: where a frame's time goes, logged each 300 frames.
    static FRAME_TIMES: std::cell::RefCell<FrameTimes> = std::cell::RefCell::new(FrameTimes::default());
}

/// Mean milliseconds a frame (every camera drawn together) in the Bevy update, encoding and submitting, waiting for
/// the GPU, and copying out.
#[derive(Default)]
struct FrameTimes {
    sums: [f64; 7],
    frames: u32,
    /// The last frame's seconds by part (`FRAME_PARTS`), and how often it was drawn again.
    last: [f64; FRAME_PARTS.len()],
    redraws: u32,
    /// What made the last frame be drawn again, by bit (`UNSTEADY`).
    unsteady: u8,
    /// Images handed Bevy for the last frame (each made and filled on the GPU), by what made them (`IMAGES`).
    images: [u32; IMAGES.len()],
}

/// What hands Bevy images during a frame, by `FrameTimes::images` index.
const IMAGES: [&str; 2] = ["texture levels", "cubes"];

/// `n` images handed Bevy this frame by `IMAGES[at]` (`last_frame`).
pub(crate) fn count_images(at: usize, n: usize) {
    FRAME_TIMES.with(|t| t.borrow_mut().images[at] += n as u32);
}

/// What can make a frame be drawn again (`Engine::settling`), by bit.
const UNSTEADY: [&str; 6] = ["environment", "splats", "still", "cubes", "pages", "pipelines"];

/// The parts of a frame's time `last_frame` reports, by the index `FrameTimes` keeps them at.
const FRAME_PARTS: [&str; 17] = [
    "update", "submit", "wait", "copy", "main", "extract", "render", "cells", "geometry", "textures", "cell_entities", "pages", "lamps", "probes", "still",
    "redraw", "join",
];

/// The time since the last lap, added to a part of the frame (`FrameTimes::last`).
struct Lap(std::time::Instant);

impl Lap {
    fn new() -> Lap {
        Lap(std::time::Instant::now())
    }

    fn to(&mut self, at: usize) {
        let now = std::time::Instant::now();
        let seconds = (now - self.0).as_secs_f64();
        FRAME_TIMES.with(|t| t.borrow_mut().last[at] += seconds);
        self.0 = now;
    }
}

/// With USDCAM_GPU_TIMING (Vulkan, DX12): each render pass's GPU milliseconds a frame (Bevy's smoothed render
/// diagnostics, nested passes under their parent's path), the largest first, as of the last frame drawn on this
/// thread; empty when nothing is timed.
pub fn gpu_passes() -> Vec<(String, f64)> {
    GPU_PASSES.with(|g| g.borrow().clone())
}

/// Diagnostics: the milliseconds the last frame drawn on this thread spent in each part (the Bevy update and its
/// usdcam parts, submitting, waiting for and copying out the frames handed back), and how often it was drawn again.
/// Also what made it be drawn on the calling thread and again (settling).
/// Also the images handed Bevy for it, by what made them.
pub fn last_frame() -> (Vec<(&'static str, f64)>, u32, Vec<&'static str>, Vec<(&'static str, u32)>) {
    FRAME_TIMES.with(|t| {
        let t = t.borrow();
        let unsteady = UNSTEADY.iter().enumerate().filter(|(k, _)| t.unsteady >> k & 1 == 1).map(|(_, &n)| n).collect();
        let images = IMAGES.iter().copied().zip(t.images).filter(|i| i.1 > 0).collect();
        (FRAME_PARTS.iter().zip(t.last).map(|(&name, s)| (name, s * 1000.0)).collect(), t.redraws, unsteady, images)
    })
}

impl FrameTimes {
    fn add(&mut self, at: usize, seconds: f64) -> &mut Self {
        if at < self.sums.len() {
            self.sums[at] += seconds;
        }
        self.last[at] += seconds;
        self
    }

    fn tick(&mut self) {
        self.frames += 1;
        if self.frames >= 300 && GPU_TIMES.with(|g| g.borrow().is_some()) {
            GPU_TIMES.with(|g| {
                if let Some(line) = g.borrow_mut().take() {
                    tracing::info!(passes = %line, "GPU time a frame by pass, ms");
                }
            });
        }
        if self.frames >= 300 {
            if std::env::var_os("USDCAM_FRAME_TIMING").is_some() {
                let ms = self.sums.map(|s| s * 1000.0 / f64::from(self.frames));
                tracing::info!(update_ms = ms[0], submit_ms = ms[1], wait_ms = ms[2], copy_ms = ms[3], main_ms = ms[4], extract_ms = ms[5], render_ms = ms[6], "frame times");
            }
            (self.sums, self.frames) = Default::default();
        }
    }
}

/// The GPU memory an image takes, its every level and layer.
fn gpu_image_bytes(image: &GpuImage) -> u64 {
    let d = &image.texture_descriptor;
    let (bw, bh) = d.format.block_dimensions();
    let block = u64::from(d.format.block_copy_size(None).unwrap_or(4));
    let layers = u64::from(d.size.depth_or_array_layers);
    (0..d.mip_level_count)
        .map(|m| {
            let (w, h) = ((d.size.width >> m).max(1), (d.size.height >> m).max(1));
            u64::from(w.div_ceil(bw)) * u64::from(h.div_ceil(bh)) * block * layers
        })
        .sum()
}

/// How many times a frame is drawn again while its pipelines are still being made before it is handed back as it is (a shader that never loads).
const MAX_REDRAWS: usize = 1000;

/// Redraws in a row with nothing new made (no pipeline, no environment step) after which a frame is handed back as it is.
const STALLED_REDRAWS: usize = 8;



/// Bevy's own tone curve a look names, its sRGB encoding left to the output (`output::curve` takes these as linear).
pub(crate) fn bevy_tone_map(name: Option<&str>) -> Option<Tonemapping> {
    Some(match name? {
        "tony_mc_mapface" => Tonemapping::TonyMcMapface,
        "aces" => Tonemapping::AcesFitted,
        "blender_filmic" => Tonemapping::BlenderFilmic,
        "bevy_agx" => Tonemapping::AgX,
        "reinhard" => Tonemapping::ReinhardLuminance,
        "somewhat_boring" => Tonemapping::SomewhatBoringDisplayTransform,
        _ => return None,
    })
}

/// A camera pose (eye, optical axes: x right, y down, z forward) as a Bevy transform (it looks down -z, y up).
fn camera_transform(eye: Vec3, optical: Mat3) -> Transform {
    let v = |v: Vec3| bevy::math::Vec3::from_array(v.to_array());
    Transform::from_matrix(bevy::math::Mat4::from_cols(
        v(optical.x_axis).extend(0.0),
        (-v(optical.y_axis)).extend(0.0),
        (-v(optical.z_axis)).extend(0.0),
        v(eye).extend(1.0),
    ))
}

/// The splats' position pass: a camera on the depth layer drawing into a float target of the drawn pinhole's size, and its readback.
struct DepthPass {
    camera: Entity,
    lens: crate::lens::Pinhole,
    target: wgpu::Texture,
    readback: wgpu::Buffer,
    row: u32,
}

impl Engine {
    /// Per pixel of `lens` (rows top down) the splats' depth along the optical axis from `eye` (each cloud's
    /// opacity-weighted depth, the nearest cloud's where several cover a pixel; 0 where none covers half of it).
    /// None when the stage has no splats.
    fn splat_depth(&mut self, lens: crate::lens::Pinhole, near: f32, eye: Vec3, optical: Mat3) -> Result<Option<Vec<f32>>, String> {
        if self.splats.is_empty() {
            return Ok(None);
        }
        if self.depth.as_ref().is_none_or(|d| d.lens != lens) {
            self.depth_pass(lens, near);
        }
        let Some(pass) = &self.depth else { return Ok(None) };
        let (camera, row, (w, h)) = (pass.camera, pass.row, (lens.width as usize, lens.height as usize));
        let forward = optical.z_axis;
        let mut depth = vec![0.0f32; w * h];
        let twins: Vec<(Entity, glam::Vec3, glam::Vec3)> = self.splats.iter().map(|c| (c.entity, c.low, c.size)).collect();
        for &(entity, low, size) in &twins {
            {
                let world = self.apps.main.world_mut();
                for &(other, _, _) in &twins {
                    if let Some(mut v) = world.get_mut::<Visibility>(other) {
                        *v = if other == entity { Visibility::Inherited } else { Visibility::Hidden };
                    }
                }
                if let Some(mut t) = world.get_mut::<Transform>(camera) {
                    *t = camera_transform(eye, optical);
                }
                if let Some(mut c) = world.get_mut::<Camera>(camera) {
                    c.is_active = true;
                }
            }
            self.update(&[], &HashMap::new(), None, false);
            let Some(pass) = &self.depth else { return Ok(None) };
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                pass.target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &pass.readback,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h as u32) },
                },
                wgpu::Extent3d { width: w as u32, height: h as u32, depth_or_array_layers: 1 },
            );
            let index = self.queue.submit([encoder.finish()]);
            let slice = pass.readback.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            self.device
                .poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None })
                .map_err(|e| e.to_string())?;
            let rgba: Vec<[f32; 4]> = {
                let data = slice.get_mapped_range().map_err(|e| e.to_string())?;
                data.chunks(row as usize).take(h).flat_map(|line| bytemuck::cast_slice::<u8, [f32; 4]>(&line[..w * 16]).to_vec()).collect()
            };
            pass.readback.unmap();
            for (d, cloud) in depth.iter_mut().zip(crate::splat::depth_from_positions(&rgba, low, size, eye, forward)) {
                if cloud > 0.0 && (*d == 0.0 || cloud < *d) {
                    *d = cloud;
                }
            }
        }
        let world = self.apps.main.world_mut();
        if let Some(mut c) = world.get_mut::<Camera>(camera) {
            c.is_active = false;
        }
        Ok(Some(depth))
    }

    /// The position pass's camera for `lens`, replacing any for another lens.
    fn depth_pass(&mut self, lens: crate::lens::Pinhole, near: f32) {
        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("splat positions"),
            size: wgpu::Extent3d { width: lens.width, height: lens.height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let row = (lens.width * 16).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splat positions"),
            size: u64::from(row) * u64::from(lens.height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let order = self.cameras.len();
        let world = self.apps.main.world_mut();
        if let Some(old) = self.depth.take() {
            world.despawn(old.camera);
        }
        let handle = ManualTextureViewHandle(DEPTH_TARGET);
        world.resource_mut::<ManualTextureViews>().insert(
            handle,
            ManualTextureView {
                texture_view: target.create_view(&Default::default()).into(),
                size: UVec2::new(lens.width, lens.height),
                view_format: wgpu::TextureFormat::Rgba32Float,
            },
        );
        let camera = world
            .spawn((
                Camera3d::default(),
                RenderTarget::TextureView(handle),
                Projection::custom(PinholeProjection { lens, near }),
                Hdr,
                Tonemapping::None,
                DebandDither::Disabled,
                Exposure { ev100: -(1.2f32.log2()) },
                Camera { order: order as isize, is_active: false, clear_color: ClearColorConfig::Custom(Color::NONE), ..default() },
                Msaa::Off,
                RenderLayers::layer(crate::gaussians::DEPTH_LAYER),
                Transform::IDENTITY,
            ))
            .id();
        crate::gaussians::camera(world, camera, order);
        (self.splats_ready, self.splats_settled) = (false, false);
        self.depth = Some(DepthPass { camera, lens, target, readback, row });
    }
}

/// The position pass's target among the cameras' (theirs are numbered by camera from 0).
const DEPTH_TARGET: u32 = u32::MAX;
/// A reflection cube's six faces' targets, below the position pass's.
const PROBE_TARGET: u32 = u32::MAX - 1;

/// A cube's faces as Bevy samples them (its cubemaps' z turned around): each face's right, down and forward in the
/// world, in its layer order (+x, -x, +y, -y, then -z and +z of the world).
const CUBE_FACES: [[[f32; 3]; 3]; 6] = [
    [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]],
    [[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]],
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
    [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
];

/// A reflection cube's face camera whose faces take no shadow of the sun (`look::Reflections::sun_shadows` off).
#[derive(Component)]
pub(crate) struct UnshadowedFace;

/// Bevy's range falloff of a point or spot light, `(1 - (d/r)^4)^2`, dims a lamp's light well inside its range (to
/// 88% at half of it, 53% at 0.72): the falloff is made 1 to 85% of the range and smooth to nothing at it, so a lamp
/// lights as its inverse square (as Cycles lights, with no range) out to near its range, and a shorter range
/// (`Look::lamp_range`) leaves out only its far light instead of dimming its near light too.
const BEVY_RANGE_FALLOFF: &str = "    let smoothFactor = saturate(1.0 - factor * factor);\n    return smoothFactor * smoothFactor;";
const SHARP_RANGE_FALLOFF: &str = "    let fade = saturate((1.0 - factor) / (1.0 - 0.85 * 0.85));\n    return fade * fade * (3.0 - 2.0 * fade);";

/// `BEVY_RANGE_FALLOFF` swapped for `SHARP_RANGE_FALLOFF` in Bevy's lighting shader once it is loaded (before the
/// first frame's pipelines are made, as usdcam waits for them).
fn sharp_lamp_falloff(mut shaders: ResMut<Assets<bevy::shader::Shader>>, mut done: Local<bool>) {
    if *done {
        return;
    }
    let found = shaders.iter().find(|(_, s)| s.path.ends_with("pbr_lighting.wesl")).map(|(id, _)| id);
    let Some(id) = found else { return };
    *done = true;
    let Some(mut shader) = shaders.get_mut(id) else { return };
    let source = shader.source.as_str().replace(BEVY_RANGE_FALLOFF, SHARP_RANGE_FALLOFF);
    if source == shader.source.as_str() {
        tracing::warn!("Bevy's light range falloff not found in its lighting shader: lamps keep Bevy's falloff");
        return;
    }
    shader.source = bevy::shader::Source::Wesl(source.into());
}

/// A moving body's part (`Built::carried`).
#[derive(Component)]
pub(crate) struct MovingPart;

/// How many of the sun's nearest cascades the moving bodies cast their shadow in (`Look::body_sun_cascades`; 0: all).
#[derive(Resource)]
pub(crate) struct BodySunCascades(pub usize);

/// The moving parts left out of the sun's cascades past `BodySunCascades`: each cascade draws every body in it, and
/// past the nearest few a body's shadow is a few texels.
fn bodies_in_near_cascades(n: Option<Res<BodySunCascades>>, bodies: Query<(), With<MovingPart>>, mut lights: Query<&mut bevy::camera::visibility::CascadesVisibleEntities>) {
    let Some(n) = n.map(|n| n.0).filter(|&n| n > 0) else { return };
    for mut visible in &mut lights {
        for cascades in visible.entities.values_mut() {
            for c in cascades.iter_mut().skip(n) {
                c.entities.retain(|e| !bodies.contains(*e));
            }
        }
    }
}

/// A cube face camera's sun cascades see nothing (`UnshadowedFace`): Bevy gives every active camera cascades of its
/// own, each drawing the sun's casters and every body again, for a face drawn at 256 texels.
fn unshadowed_face_cascades(faces: Query<Entity, With<UnshadowedFace>>, mut lights: Query<&mut bevy::camera::primitives::CascadesFrusta>) {
    if faces.is_empty() {
        return;
    }
    // Everything is behind this plane.
    let nothing = bevy::shape::HalfSpace::new(bevy::math::Vec4::new(0.0, 0.0, 1.0, -1.0e30));
    for mut frusta in &mut lights {
        for face in &faces {
            if let Some(list) = frusta.frusta.get_mut(&face) {
                for f in list.iter_mut() {
                    f.0.half_spaces = [nothing; 6];
                }
            }
        }
    }
}

/// A reflection cube being drawn a face a frame, as games time-slice their live reflection probes
/// (`Engine::step_capture`): no frame waits on it.
struct Capture {
    key: (i32, i32, i32),
    center: glam::Vec3,
    size: u32,
    texture: wgpu::Texture,
    /// Its six face cameras (idle but for the one drawing), and their targets.
    faces: Vec<(Entity, ManualTextureViewHandle)>,
    /// The faces drawn so far.
    drawn: usize,
    /// Its read back, once all six are drawn: the buffer, its row's bytes, and whether it is mapped.
    read: Option<(wgpu::Buffer, u32, Arc<std::sync::atomic::AtomicBool>)>,
    /// Its levels, made on a worker thread from what was read back.
    levels: Option<std::sync::mpsc::Receiver<Vec<u8>>>,
    /// The cameras' environment light when it began (its diffuse is the probe's).
    environment: Option<EnvironmentMapLight>,
    /// A large map's cell near it joined or left the world while it was drawn (`Engine::outdate_probes`).
    outdated: bool,
    /// Its faces' views, drawn one a frame by the shared face camera (`Engine::probe_camera`); empty with cameras of its own.
    views: Vec<wgpu::TextureView>,
    /// Steps left before its last face's frame is surely submitted and it can be read back.
    wait: u32,
}

/// Meters between the heights cubes are drawn at: a camera's cube is drawn at its own height, to this.
const PROBE_HEIGHT_STEP: f32 = 0.25;

/// The cell (ground cells `spacing` on a side, heights `PROBE_HEIGHT_STEP` apart) whose cube a camera at `eye`
/// reflects.
fn probe_cell(eye: Vec3, spacing: f32) -> (i32, i32, i32) {
    ((eye.x / spacing).floor() as i32, (eye.y / spacing).floor() as i32, (eye.z / PROBE_HEIGHT_STEP).round() as i32)
}

/// The key the reflection cubes are kept on disk under: the bake's (all the still light was made from), and what
/// else the cubes are drawn with. None without a bake (nothing says the stage is the same next time).
fn probe_key(built: &crate::world::Built, r: &crate::look::Reflections, options: &Options) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let bake = built.bake_key?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (env!("CARGO_PKG_VERSION"), CUBE_FORMAT, bake, r.size.max(4).next_power_of_two(), r.spacing.to_bits(), r.sun_shadows, r.bodies, format!("{:?}", options.grade), options.lamps, options.near.to_bits()).hash(&mut h);
    Some(h.finish())
}

/// The format of a cube kept on disk (`cube_levels`'s bytes), in its key.
const CUBE_FORMAT: u32 = 4;

/// Where a cell's cube is kept (`probe_key`), None when cubes are not kept.
fn cube_file(key: Option<u64>, cell: (i32, i32, i32), center: glam::Vec3) -> Option<std::path::PathBuf> {
    let dir = crate::cache::directory()?;
    Some(dir.join(format!("{:016x}-{}_{}_{}_{}.cube", key?, cell.0, cell.1, cell.2, (center.z * 4.0).round() as i32)))
}

/// A cube of `size`'s bytes with all its levels (`cube_levels`).
fn cube_bytes(size: u32) -> usize {
    let mut side = size as usize;
    let mut texels = 0;
    loop {
        texels += side * side;
        if side == 1 {
            break;
        }
        side /= 2;
    }
    texels * 6 * 8
}

impl Engine {
    /// The cells around the cameras in `views` (`look::Reflections::ahead` cells out) still without a cube, nearest a
    /// camera first. Before any cube is drawn, those next to the cameras are drawn at once (the first frame has them);
    /// the rest a face a frame (`step_capture`).
    /// Streaming (`streaming`), the cubes read back are placed one a frame.
    fn plan_probes(&mut self, views: &[(usize, Vec3, Mat3)], streaming: bool) {
        let Some(r) = self.reflections else { return };
        if views.is_empty() || (self.built.stream.is_some() && !self.textures_settled) {
            return;
        }
        let s = r.spacing.max(1.0);
        let eyes: Vec<glam::Vec3> = views.iter().map(|v| v.1).collect();
        let cells = |reach: i32| -> Vec<((i32, i32, i32), glam::Vec3, f32)> {
            let mut out: Vec<((i32, i32, i32), glam::Vec3, f32)> = Vec::new();
            for eye in &eyes {
                let (cx, cy, cz) = probe_cell(*eye, s);
                for dx in -reach..=reach {
                    for dy in -reach..=reach {
                        let key = (cx + dx, cy + dy, cz);
                        if !out.iter().any(|w| w.0 == key) {
                            let center = glam::Vec3::new((key.0 as f32 + 0.5) * s, (key.1 as f32 + 0.5) * s, key.2 as f32 * PROBE_HEIGHT_STEP);
                            let near = eyes.iter().map(|e| e.distance(center)).fold(f32::MAX, f32::min);
                            out.push((key, center, near));
                        }
                    }
                }
            }
            out
        };
        if (self.probes.is_empty() && self.capture.is_none()) || self.standalone {
            let started = std::time::Instant::now();
            let first: Vec<((i32, i32, i32), glam::Vec3, f32)> = cells(1).into_iter().filter(|w| !self.probes.contains_key(&w.0)).collect();
            let mut read = 0;
            for &(key, center, _) in &first {
                let size = r.size.max(4).next_power_of_two();
                if let Some(bytes) = cube_file(self.probe_key, key, center).and_then(|f| std::fs::read(f).ok()).filter(|b| b.len() == cube_bytes(size)) {
                    let entity = self.place_cube(center, size, bytes, None, r);
                    self.probes.insert(key, Probe { entity, center, on_gpu: false });
                    read += 1;
                    continue;
                }
                match self.capture_probe(key, center, r) {
                    Ok(entity) => {
                        self.probes.insert(key, Probe { entity, center, on_gpu: false });
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "reflections not drawn: the stage reflects the sky alone");
                        self.reflections = None;
                        return;
                    }
                }
            }
            if !first.is_empty() {
                tracing::info!(drawn = first.len() - read, read_from_disk = read, seconds = started.elapsed().as_secs_f64(), "reflections for the frame");
            }
        }
        // The cubes read back from disk, placed as they arrive (streaming, one a frame, nearest first: each is a texture
        // to make and fill on the GPU); one not there (or not whole) is drawn instead.
        let size = r.size.max(4).next_power_of_two();
        let mut missing = Vec::new();
        let mut i = 0;
        while i < self.probe_reads.len() {
            match self.probe_reads[i].2.try_recv() {
                Err(std::sync::mpsc::TryRecvError::Empty) => i += 1,
                done => {
                    let (key, center, _) = self.probe_reads.remove(i);
                    match done.ok().flatten() {
                        Some(bytes) => {
                            let entity = self.place_cube(center, size, bytes, None, r);
                            if let Some(old) = self.probes.insert(key, Probe { entity, center, on_gpu: false }) {
                                self.apps.main.world_mut().despawn(old.entity);
                            }
                            tracing::debug!(?key, "a reflection cube read from disk");
                            if streaming {
                                break;
                            }
                        }
                        None => missing.push(key),
                    }
                }
            }
        }
        self.probe_misses.extend(missing);
        let drawing: Vec<(i32, i32, i32)> = self.capture.iter().chain(self.reading.iter()).map(|c| c.key).collect();
        let around = cells(r.ahead.max(1) as i32);
        let near: std::collections::HashSet<(i32, i32, i32)> = around.iter().map(|w| w.0).collect();
        // An out-of-date cube no camera wants now goes (drawn again when one comes back near).
        let far: Vec<(i32, i32, i32)> = self.stale_probes.iter().filter(|k| !around.iter().any(|w| w.0 == **k)).copied().collect();
        for key in far {
            self.stale_probes.remove(&key);
            if let Some(p) = self.probes.remove(&key) {
                self.apps.main.world_mut().despawn(p.entity);
            }
        }
        let mut wanted: Vec<((i32, i32, i32), glam::Vec3, f32)> = around
            .into_iter()
            .filter(|w| (!self.probes.contains_key(&w.0) || self.stale_probes.contains(&w.0)) && !drawing.contains(&w.0) && !self.probe_reads.iter().any(|p| p.0 == w.0))
            .collect();
        wanted.sort_by(|a, b| a.2.total_cmp(&b.2));
        // Each cell's cube read from disk when it is kept there (on a worker thread), else drawn.
        let mut queue = Vec::new();
        for (key, center, _) in wanted {
            match cube_file(self.probe_key, key, center).filter(|f| !self.probe_misses.contains(&key) && f.exists()) {
                Some(file) => {
                    let (send, receive) = std::sync::mpsc::channel();
                    let want = cube_bytes(size);
                    std::thread::spawn(move || {
                        let _ = send.send(std::fs::read(file).ok().filter(|b| b.len() == want));
                    });
                    self.probe_reads.push((key, center, receive));
                }
                None => queue.push((key, center)),
            }
        }
        self.probe_queue = queue;
        // The farthest from every camera go past the most kept (never one the cameras want now).
        let most = r.most.max((2 * r.ahead.max(1) as usize + 1).pow(2) * eyes.len().max(1));
        while self.probes.len() > most {
            let far = self.probes.iter().filter(|(k, _)| !near.contains(k)).map(|(k, p)| (*k, eyes.iter().map(|e| e.distance(p.center)).fold(f32::MAX, f32::min))).max_by(|a, b| a.1.total_cmp(&b.1));
            let Some((key, _)) = far else { break };
            if let Some(p) = self.probes.remove(&key) {
                self.apps.main.world_mut().despawn(p.entity);
            }
        }
    }

    /// The cubes within `Reflections::recapture_distance` of a large map's cells that joined or left the world
    /// (`changed`, their bounds) marked to be drawn again, and the one being drawn as out of date when it is.
    fn outdate_probes(&mut self, changed: &[(glam::Vec3, glam::Vec3)]) {
        let Some(r) = self.reflections.filter(|r| r.recapture_distance > 0.0) else { return };
        let near = |center: glam::Vec3| changed.iter().any(|(low, high)| center.truncate().clamp(low.truncate(), high.truncate()).distance(center.truncate()) <= r.recapture_distance);
        for (key, p) in &self.probes {
            if near(p.center) {
                self.stale_probes.insert(*key);
            }
        }
        for c in self.capture.iter_mut().chain(self.reading.iter_mut()).filter(|c| near(c.center)) {
            c.outdated = true;
        }
    }

    /// The next step of the cubes being drawn, before this frame's update: the shared face camera draws the next
    /// face of the cube being drawn with the frame (a new cube begun for the nearest cell wanted once the last is
    /// drawn, so it draws a face every frame while any is wanted), and the cubes drawn move on in their read back
    /// (`step_reads`).
    fn step_capture(&mut self) {
        let Some(r) = self.reflections else { return };
        self.step_reads(r);
        if self.capture.as_ref().is_some_and(|c| c.drawn >= 6) {
            let Some(mut c) = self.capture.take() else { return };
            // Its last face is drawn with the frame begun last step, submitted once this step's update joins it.
            c.wait = 1;
            self.reading.push(c);
        }
        if self.capture.is_none() {
            if self.probe_queue.is_empty() {
                // Idle, so it draws nothing (Bevy then lets its view go).
                if let Some(mut camera) = self.probe_camera.and_then(|(camera, _)| self.apps.main.world_mut().get_mut::<Camera>(camera)) {
                    if camera.is_active {
                        camera.is_active = false;
                    }
                }
                return;
            }
            let (key, center) = self.probe_queue.remove(0);
            let capture = self.begin_shared_capture(key, center, r);
            self.capture = Some(capture);
        }
        let (Some(c), Some((camera, handle))) = (self.capture.as_mut(), self.probe_camera) else { return };
        let world = self.apps.main.world_mut();
        let [right, down, forward] = CUBE_FACES[c.drawn];
        world.resource_mut::<ManualTextureViews>().insert(handle, ManualTextureView { texture_view: c.views[c.drawn].clone().into(), size: UVec2::splat(c.size), view_format: crate::output::LIGHT });
        let optical = Mat3::from_cols(Vec3::from_array(right), Vec3::from_array(down), Vec3::from_array(forward));
        if let Some(mut t) = world.get_mut::<Transform>(camera) {
            *t = camera_transform(c.center, optical);
        }
        if let Some(mut camera) = world.get_mut::<Camera>(camera) {
            if !camera.is_active {
                camera.is_active = true;
            }
        }
        c.drawn += 1;
    }

    /// A drawn cube's levels (`ready`, None: it failed) placed as its cell's probe, and its capture let go.
    fn finish_capture(&mut self, c: Capture, ready: Option<Vec<u8>>, r: crate::look::Reflections) {
        let (key, center, outdated) = (c.key, c.center, c.outdated);
        match ready {
            Some(bytes) => {
                let entity = self.place_probe(c, bytes, r);
                self.cubes_drawn += 1;
                // The cube it was drawn again for, replaced (reflected until now, so no frame went without one).
                if let Some(old) = self.probes.insert(key, Probe { entity, center, on_gpu: false }) {
                    self.apps.main.world_mut().despawn(old.entity);
                }
                if !outdated {
                    self.stale_probes.remove(&key);
                }
            }
            None => self.end_capture(c),
        }
    }

    /// The drawn cubes' read backs moved on a step each: the copy asked for once its last face is submitted, the
    /// levels made on a worker thread once mapped, and the probe placed once they are made.
    fn step_reads(&mut self, r: crate::look::Reflections) {
        if self.reading.iter().any(|c| c.read.is_some()) {
            let _ = self.device.poll(wgpu::PollType::Poll);
        }
        let mut i = 0;
        while i < self.reading.len() {
            let c = &mut self.reading[i];
            if c.wait > 0 {
                c.wait -= 1;
                if c.wait == 0 {
                    let (buffer, row) = read_cube(&self.device, &self.queue, &c.texture, c.size);
                    let mapped = Arc::new(std::sync::atomic::AtomicBool::new(false));
                    let flag = mapped.clone();
                    buffer.slice(..).map_async(wgpu::MapMode::Read, move |done| flag.store(done.is_ok(), std::sync::atomic::Ordering::Release));
                    c.read = Some((buffer, row, mapped));
                }
                i += 1;
                continue;
            }
            if let Some((buffer, row, mapped)) = &c.read {
                if mapped.load(std::sync::atomic::Ordering::Acquire) {
                    let data = buffer.slice(..).get_mapped_range().ok().map(|v| v.to_vec());
                    buffer.unmap();
                    let (row, size) = (*row, c.size);
                    let file = cube_file(self.probe_key, c.key, c.center);
                    let (send, receive) = std::sync::mpsc::channel();
                    if let Some(data) = data {
                        std::thread::spawn(move || {
                            let levels = cube_levels(&data, row, size);
                            keep_cube(file, &levels);
                            let _ = send.send(levels);
                        });
                    }
                    c.read = None;
                    c.levels = Some(receive);
                }
                i += 1;
                continue;
            }
            let ready = match c.levels.as_ref().map(|l| l.try_recv()) {
                Some(Ok(bytes)) => Some(bytes),
                Some(Err(std::sync::mpsc::TryRecvError::Empty)) => {
                    i += 1;
                    continue;
                }
                _ => None,
            };
            let c = self.reading.remove(i);
            self.finish_capture(c, ready, r);
        }
    }

    /// A cube's texture and its faces' views, drawn by the shared face camera (made the first time).
    fn begin_shared_capture(&mut self, key: (i32, i32, i32), center: glam::Vec3, r: crate::look::Reflections) -> Capture {
        let size = r.size.max(4).next_power_of_two();
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("reflection cube"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::output::LIGHT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let views: Vec<wgpu::TextureView> = (0..6)
            .map(|k| texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_array_layer: k, array_layer_count: Some(1), ..Default::default() }))
            .collect();
        let lens = crate::lens::Pinhole { width: size, height: size, fx: size as f32 / 2.0, fy: size as f32 / 2.0, cx: (size as f32 - 1.0) / 2.0, cy: (size as f32 - 1.0) / 2.0 };
        let (near, clear) = (self.near, self.built.clear);
        let sky = self.built.sky.as_ref().map(|s| s.sky.clone());
        let world = self.apps.main.world_mut();
        let environment = match &self.base_environment {
            Some(base) => base.clone(),
            None => self.cameras.first().and_then(|&e| world.get::<EnvironmentMapLight>(e).cloned()),
        };
        let camera = match self.probe_camera {
            Some((camera, _)) => camera,
            None => {
                let handle = ManualTextureViewHandle(PROBE_TARGET - 6);
                world.resource_mut::<ManualTextureViews>().insert(handle, ManualTextureView { texture_view: views[0].clone().into(), size: UVec2::splat(size), view_format: crate::output::LIGHT });
                let mut face = world.spawn((
                    Camera3d::default(),
                    RenderTarget::TextureView(handle),
                    if r.bodies { RenderLayers::from_layers(&[0, crate::world::STILL_LAYER, crate::world::LIT_LAYER]) } else { RenderLayers::layer(crate::world::STILL_LAYER) },
                    Projection::custom(PinholeProjection { lens, near }),
                    Hdr,
                    Tonemapping::None,
                    DebandDither::Disabled,
                    Exposure { ev100: -(1.2f32.log2()) },
                    Camera { order: -1, is_active: false, clear_color: ClearColorConfig::Custom(Color::linear_rgb(clear.x, clear.y, clear.z)), ..default() },
                    Msaa::Off,
                    bevy::render::view::NoIndirectDrawing,
                    Transform::IDENTITY,
                ));
                if let Some(sky) = &sky {
                    face.insert(Skybox { image: Some(sky.clone()), brightness: 1.0, ..default() });
                }
                if !r.sun_shadows {
                    face.insert(UnshadowedFace);
                }
                let id = face.id();
                self.probe_camera = Some((id, handle));
                id
            }
        };
        if let Some(light) = &environment {
            world.entity_mut(camera).insert(light.clone());
        }
        Capture { key, center, size, texture, faces: Vec::new(), drawn: 0, read: None, levels: None, environment, outdated: false, views, wait: 0 }
    }

    /// A cube's texture, and its six face cameras idle (`Capture`).
    fn begin_capture(&mut self, key: (i32, i32, i32), center: glam::Vec3, r: crate::look::Reflections) -> Capture {
        let size = r.size.max(4).next_power_of_two();
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("reflection cube"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::output::LIGHT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let lens = crate::lens::Pinhole { width: size, height: size, fx: size as f32 / 2.0, fy: size as f32 / 2.0, cx: (size as f32 - 1.0) / 2.0, cy: (size as f32 - 1.0) / 2.0 };
        let (near, clear) = (self.near, self.built.clear);
        let sky = self.built.sky.as_ref().map(|s| s.sky.clone());
        let world = self.apps.main.world_mut();
        let environment = match &self.base_environment {
            Some(base) => base.clone(),
            None => self.cameras.first().and_then(|&e| world.get::<EnvironmentMapLight>(e).cloned()),
        };
        let mut faces = Vec::new();
        for (k, [right, down, forward]) in CUBE_FACES.iter().enumerate() {
            let handle = ManualTextureViewHandle(PROBE_TARGET - k as u32);
            let view = texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: k as u32,
                array_layer_count: Some(1),
                ..Default::default()
            });
            world.resource_mut::<ManualTextureViews>().insert(handle, ManualTextureView { texture_view: view.into(), size: UVec2::splat(size), view_format: crate::output::LIGHT });
            let optical = Mat3::from_cols(Vec3::from_array(*right), Vec3::from_array(*down), Vec3::from_array(*forward));
            let mut face = world.spawn((
                Camera3d::default(),
                RenderTarget::TextureView(handle),
                if r.bodies { RenderLayers::from_layers(&[0, crate::world::STILL_LAYER, crate::world::LIT_LAYER]) } else { RenderLayers::layer(crate::world::STILL_LAYER) },
                Projection::custom(PinholeProjection { lens, near }),
                Hdr,
                Tonemapping::None,
                DebandDither::Disabled,
                Exposure { ev100: -(1.2f32.log2()) },
                Camera { order: -1 - k as isize, is_active: false, clear_color: ClearColorConfig::Custom(Color::linear_rgb(clear.x, clear.y, clear.z)), ..default() },
                Msaa::Off,
                bevy::render::view::NoIndirectDrawing,
                camera_transform(center, optical),
            ));
            if !r.sun_shadows {
                face.insert(UnshadowedFace);
            }
            if let Some(sky) = &sky {
                face.insert(Skybox { image: Some(sky.clone()), brightness: 1.0, ..default() });
            }
            if let Some(light) = &environment {
                face.insert(light.clone());
            }
            faces.push((face.id(), handle));
        }
        Capture { key, center, size, texture, faces, drawn: 0, read: None, levels: None, environment, outdated: false, views: Vec::new(), wait: 0 }
    }

    /// A capture's face cameras and targets let go.
    fn end_capture(&mut self, c: Capture) {
        let world = self.apps.main.world_mut();
        for (entity, handle) in c.faces {
            world.despawn(entity);
            world.resource_mut::<ManualTextureViews>().remove(&handle);
        }
    }

    /// A capture's cube `bytes` (its levels, `cube_levels`) placed as a light probe over its cell; its entity.
    fn place_probe(&mut self, c: Capture, bytes: Vec<u8>, r: crate::look::Reflections) -> Entity {
        let (size, center, environment) = (c.size, c.center, c.environment.clone());
        self.end_capture(c);
        self.place_cube(center, size, bytes, environment, r)
    }

    /// A cube of `size` (its levels' `bytes`) placed as a light probe over the cell around `center`, its diffuse
    /// `environment`'s (None: the cameras' now); its entity.
    fn place_cube(&mut self, center: glam::Vec3, size: u32, bytes: Vec<u8>, environment: Option<EnvironmentMapLight>, r: crate::look::Reflections) -> Entity {
        let environment = environment.or_else(|| self.cameras.first().and_then(|&e| self.apps.main.world().get::<EnvironmentMapLight>(e).cloned()));
        let mut image = Image::default();
        image.data = Some(bytes);
        image.texture_descriptor.size = wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 };
        image.texture_descriptor.mip_level_count = size.trailing_zeros() + 1;
        image.texture_descriptor.format = crate::output::LIGHT;
        image.texture_descriptor.dimension = wgpu::TextureDimension::D2;
        image.texture_view_descriptor = Some(wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::Cube), ..Default::default() });
        image.asset_usage = bevy::asset::RenderAssetUsages::RENDER_WORLD;
        let world = self.apps.main.world_mut();
        let specular = world.resource_mut::<Assets<Image>>().add(image);
        count_images(1, 1);
        // What is not baked takes its diffuse light as the cameras do (the reflections are the specular alone): none
        // more when they have no environment of their own.
        let diffuse = match environment {
            Some(light) => light.diffuse_map,
            None => EnvironmentMapLight::solid_color(&mut world.resource_mut::<Assets<Image>>(), Color::BLACK).diffuse_map,
        };
        let s = r.spacing.max(1.0);
        let light = EnvironmentMapLight { diffuse_map: diffuse, specular_map: specular, intensity: 1.0, rotation: Quat::IDENTITY, affects_lightmapped_mesh_diffuse: false };
        // The cell, overlapping its neighbors as much as it fades out toward them.
        let cell = Transform::from_translation(bevy::math::Vec3::from_array(center.to_array())).with_scale(bevy::math::Vec3::splat(s * 1.25));
        if !r.blend {
            // Kept for `aim_probes` (each camera takes the cube nearest it): not a light probe of Bevy's.
            return world.spawn((light, cell)).id();
        }
        world
            .spawn((
                LightProbe { falloff: bevy::math::Vec3::splat(0.2) },
                // What a street reflects is mostly beyond the cell (buildings, the far road): seen as if far away, not
                // as if on the cell's box (Bevy's default, for a probe filling a room).
                bevy::light::ParallaxCorrection::None,
                light,
                cell,
            ))
            .id()
    }

    /// Each camera in `views` reflecting the cube nearest its eye (`look::Reflections::blend` off): what games call
    /// a camera's nearest probe. A surface then costs what reflecting the sky does, and a camera's reflections change
    /// as it enters a new cell rather than blending across them.
    /// Streaming (`streaming`), a camera takes only a cube already on the GPU when any is, so no frame is drawn again for one.
    fn aim_probes(&mut self, views: &[(usize, Vec3, Mat3)], streaming: bool) {
        let Some(r) = self.reflections else { return };
        if r.blend || self.probes.is_empty() {
            return;
        }
        let world = self.apps.main.world_mut();
        if self.base_environment.is_none() {
            // Taken before any camera reflects a cube, and only once the sky's own is made (nothing left filtering).
            if self.cameras.iter().any(|&c| world.get::<GeneratedEnvironmentMapLight>(c).is_some()) {
                return;
            }
            self.base_environment = Some(self.cameras.first().and_then(|&e| world.get::<EnvironmentMapLight>(e).cloned()));
        }
        for &(index, eye, _) in views {
            let Some(&camera) = self.cameras.get(index) else { continue };
            // Its own cell's cube, else the nearest (ties by cell, so every run picks the same).
            let s = r.spacing.max(1.0);
            let own = probe_cell(eye, s);
            // Of the cubes on the GPU, when any is (one placed since would have the frame drawn again for it).
            let any_on_gpu = streaming && self.probes.values().any(|p| p.on_gpu);
            let nearest = self.probes.get(&own).filter(|p| p.on_gpu || !any_on_gpu).or_else(|| {
                self.probes
                    .iter()
                    .filter(|(_, p)| p.on_gpu || !any_on_gpu)
                    .min_by(|a, b| a.1.center.distance_squared(eye).total_cmp(&b.1.center.distance_squared(eye)).then(a.0.cmp(b.0)))
                    .map(|(_, p)| p)
            });
            let Some(nearest) = nearest else { continue };
            let Some(cube) = world.get::<EnvironmentMapLight>(nearest.entity).map(|l| l.specular_map.clone()) else { continue };
            // The sky's own environment still being filtered (`settle_environment`) keeps its map until it is done.
            if world.get::<GeneratedEnvironmentMapLight>(camera).is_some() {
                continue;
            }
            match world.get::<EnvironmentMapLight>(camera).map(|l| l.specular_map.id() == cube.id()) {
                Some(true) => {}
                Some(false) => {
                    if let Some(mut light) = world.get_mut::<EnvironmentMapLight>(camera) {
                        light.specular_map = cube;
                    }
                }
                None => {
                    let diffuse = world.get::<EnvironmentMapLight>(nearest.entity).map(|l| l.diffuse_map.clone()).unwrap_or_default();
                    world.entity_mut(camera).insert(EnvironmentMapLight { diffuse_map: diffuse, specular_map: cube, intensity: 1.0, rotation: Quat::IDENTITY, affects_lightmapped_mesh_diffuse: false });
                }
            }
        }
    }

    /// A cube drawn at once, every face in the same update (the other cameras idle meanwhile), read back and placed:
    /// for the first frame. Its probe's entity.
    fn capture_probe(&mut self, key: (i32, i32, i32), center: glam::Vec3, r: crate::look::Reflections) -> Result<Entity, String> {
        let c = self.begin_capture(key, center, r);
        let world = self.apps.main.world_mut();
        let mut idle: Vec<(Entity, bool)> = Vec::new();
        for e in self.cameras.iter().copied().chain(self.depth.as_ref().map(|d| d.camera)) {
            if let Some(mut camera) = world.get_mut::<Camera>(e) {
                idle.push((e, camera.is_active));
                camera.is_active = false;
            }
        }
        for (e, _) in &c.faces {
            if let Some(mut camera) = world.get_mut::<Camera>(*e) {
                camera.is_active = true;
            }
        }
        // Drawn once every pipeline the faces need is made (they are queued by the first draw), or none has come for
        // `STALLED_REDRAWS` draws in a row (one the driver never makes): a cube drawn with pipelines still compiling
        // leaves things out, and is kept on disk so.
        self.apps.update();
        let (mut last, mut stalled) = (usize::MAX, 0);
        for _ in 0..MAX_REDRAWS {
            let waiting = self.waiting_count();
            if waiting == 0 {
                break;
            }
            stalled = if waiting == last { stalled + 1 } else { 0 };
            if stalled >= STALLED_REDRAWS {
                break;
            }
            last = waiting;
            self.apps.update();
        }
        self.apps.update();
        let world = self.apps.main.world_mut();
        for (e, active) in idle {
            if let Some(mut camera) = world.get_mut::<Camera>(e) {
                camera.is_active = active;
            }
        }
        let (buffer, row) = read_cube(&self.device, &self.queue, &c.texture, c.size);
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).map_err(|e| e.to_string())?;
        let data = slice.get_mapped_range().map_err(|e| e.to_string())?.to_vec();
        buffer.unmap();
        let bytes = cube_levels(&data, row, c.size);
        keep_cube(cube_file(self.probe_key, c.key, c.center), &bytes);
        self.cubes_drawn += 1;
        Ok(self.place_probe(c, bytes, r))
    }
}

/// A cube's levels written to `file` (via a file beside it, so a reader never sees half of one).
fn keep_cube(file: Option<std::path::PathBuf>, levels: &[u8]) {
    let Some(file) = file else { return };
    let part = file.with_extension(format!("cube.{}", std::process::id()));
    if std::fs::write(&part, levels).and_then(|_| std::fs::rename(&part, &file)).is_err() {
        let _ = std::fs::remove_file(&part);
    }
}

/// A cube's six faces copied into a buffer to read (submitted, not waited on), and its row's bytes.
fn read_cube(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture, size: u32) -> (wgpu::Buffer, u32) {
    let row = (size * 8).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("reflection cube"),
        size: u64::from(row) * u64::from(size) * 6,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(size) } },
        wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 6 },
    );
    queue.submit([encoder.finish()]);
    (buffer, row)
}

/// A cube's faces as read back (`read_cube`), each with its smaller levels (a box filter: the rougher a surface the
/// smaller the level it reads), face after face as Bevy's image data has them.
fn cube_levels(data: &[u8], row: u32, size: u32) -> Vec<u8> {
    let s = size as usize;
    let mut bytes: Vec<u8> = Vec::new();
    for layer in 0..6 {
        let mut level: Vec<[f32; 4]> = (0..s)
            .flat_map(|y| {
                let at = (layer * s + y) * row as usize;
                bytemuck::cast_slice::<u8, [half::f16; 4]>(&data[at..at + s * 8]).iter().map(|p| p.map(|c| c.to_f32())).collect::<Vec<_>>()
            })
            .collect();
        let mut side = s;
        loop {
            bytes.extend(level.iter().flat_map(|p| p.map(half::f16::from_f32)).flat_map(|c| c.to_le_bytes()));
            if side == 1 {
                break;
            }
            let half_side = side / 2;
            level = (0..half_side * half_side)
                .map(|i| {
                    let (x, y) = (2 * (i % half_side), 2 * (i / half_side));
                    let [a, b, c, d] = [level[y * side + x], level[y * side + x + 1], level[(y + 1) * side + x], level[(y + 1) * side + x + 1]];
                    std::array::from_fn(|k| (a[k] + b[k] + c[k] + d[k]) / 4.0)
                })
                .collect();
            side = half_side;
        }
    }
    bytes
}

/// A lamp's share of its light with its nearest camera `nearest` meters away: none past `distance`, rising smoothly
/// (smoothstep) to all of it `fade` meters inside.
fn lamp_level(nearest: f32, distance: f32, fade: f32) -> f32 {
    let fade = fade.min(distance);
    if fade <= 0.0 {
        return if nearest > distance { 0.0 } else { 1.0 };
    }
    let t = ((distance - nearest) / fade).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod lamp_fade_tests {
    use super::lamp_level;

    #[test]
    fn a_lamp_fades_in_over_its_fade_inside_the_lamp_distance() {
        assert_eq!(lamp_level(41.0, 40.0, 10.0), 0.0);
        assert_eq!(lamp_level(40.0, 40.0, 10.0), 0.0);
        assert_eq!(lamp_level(35.0, 40.0, 10.0), 0.5);
        assert_eq!(lamp_level(30.0, 40.0, 10.0), 1.0);
        assert!(lamp_level(38.0, 40.0, 10.0) < lamp_level(36.0, 40.0, 10.0));
        // No fade: on at once.
        assert_eq!(lamp_level(40.5, 40.0, 0.0), 0.0);
        assert_eq!(lamp_level(39.5, 40.0, 0.0), 1.0);
    }
}

fn locked(engine: &Mutex<Engine>) -> MutexGuard<'_, Engine> {
    engine.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// One camera on a stage drawn by Bevy, and what it hands back.
pub struct Renderer {
    // Dropped in `Drop` under `GPU_LIFETIME` (the last renderer of an engine destroys its GPU device).
    engine: std::mem::ManuallyDrop<Arc<Mutex<Engine>>>,
    /// Its cameras in the engine: one, or a wide fisheye's faces (`lens::Remap::faces`), each with its rotation off
    /// the lens's optical frame.
    cameras: Vec<(usize, Mat3)>,
    output: std::mem::ManuallyDrop<Output>,
    /// The readback buffers of the frames `render_into` started and has not handed back, oldest first.
    pending: std::collections::VecDeque<usize>,
    /// Whether a frame of its was drawn behind (`Look::pipelined_rendering`): from then on frames come back two calls
    /// after they are started, not one.
    late: bool,
    /// Frames drawing at once while drawn behind (`Look::frames_in_flight`).
    in_flight: usize,
    pub adapter: wgpu::AdapterInfo,
}

/// Held while a GPU device is made or destroyed: NVIDIA's Vulkan driver (595, Linux) deadlocks when one thread
/// destroys a device while another makes an instance (cameras made and dropped on several threads at once).
static GPU_LIFETIME: Mutex<()> = Mutex::new(());

impl Drop for Renderer {
    fn drop(&mut self) {
        let _made_or_destroyed = GPU_LIFETIME.lock().unwrap_or_else(|p| p.into_inner());
        // SAFETY: each is dropped once, here, and never used after.
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.output);
            std::mem::ManuallyDrop::drop(&mut self.engine);
        }
    }
}

impl Renderer {
    /// A renderer of `scene` without the parts of `hidden` bodies, `moving` bodies posed each frame.
    pub fn new(
        scene: &Scene,
        moving: &BTreeSet<usize>,
        hidden: &BTreeSet<usize>,
        agx: &Agx,
        options: Options,
    ) -> Result<Renderer, String> {
        let engine = Arc::new(Mutex::new(Engine::new(scene, moving, hidden, &options)?));
        Renderer::on(engine, scene, agx, &options)
    }

    fn on(engine: Arc<Mutex<Engine>>, _scene: &Scene, agx: &Agx, options: &Options) -> Result<Renderer, String> {
        let (device, queue) = {
            let e = locked(&engine);
            (e.device.clone(), e.queue.clone())
        };
        let output = Output::new(&device, &queue, agx, options)?;
        Renderer::with_output(engine, output, options)
    }

    /// A renderer drawing into `output` (made for `options`), its cameras added to `engine`.
    fn with_output(engine: Arc<Mutex<Engine>>, output: Output, options: &Options) -> Result<Renderer, String> {
        let (output, cameras, adapter) = {
            let mut e = locked(&engine);
            // A wide fisheye: a camera a face, each drawing its part of the atlas, the first clearing it.
            let faces = options.remap.as_ref().map_or(&[][..], |r| &r.faces[..]);
            let cameras = if faces.is_empty() {
                vec![(e.add_camera(&output, options, None), Mat3::IDENTITY)]
            } else {
                faces
                    .iter()
                    .enumerate()
                    .map(|(k, face)| {
                        let face_options = Options { lens: face.pinhole, ..options.clone() };
                        let viewport = Viewport { physical_position: UVec2::new(face.origin.0, face.origin.1), physical_size: UVec2::new(face.pinhole.width, face.pinhole.height), ..default() };
                        (e.add_camera(&output, &face_options, Some((viewport, k == 0))), face.rotation)
                    })
                    .collect()
            };
            (output, cameras, e.adapter.clone())
        };
        Ok(Renderer { engine: std::mem::ManuallyDrop::new(engine), cameras, output: std::mem::ManuallyDrop::new(output), pending: Default::default(), late: false, in_flight: options.frames_in_flight.max(1) as usize, adapter })
    }

    /// Another view of the same scene in the same Bevy app: its own lens, target and readback; the scene's entities, meshes, textures and materials shared with this one.
    pub fn view(&self, scene: &Scene, agx: &Agx, options: Options) -> Result<Renderer, String> {
        Renderer::on(Arc::clone(&self.engine), scene, agx, &options)
    }

    /// `view` for each of `options` at once: their targets (textures, lens remap, pipelines) made on threads of
    /// their own, as a robot's cameras start together.
    pub fn views(&self, _scene: &Scene, agx: &Agx, options: Vec<Options>) -> Result<Vec<Renderer>, String> {
        let (device, queue) = {
            let e = locked(&self.engine);
            (e.device.clone(), e.queue.clone())
        };
        let outputs: Vec<Result<Output, String>> = std::thread::scope(|s| {
            let made: Vec<_> = options.iter().map(|o| s.spawn(|| Output::new(&device, &queue, agx, o))).collect();
            made.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("a camera target's thread panicked".into()))).collect()
        });
        outputs.into_iter().zip(&options).map(|(output, o)| Renderer::with_output(Arc::clone(&self.engine), output?, o)).collect()
    }

    /// One frame (rows top down) seen from `eye` with the camera's optical axes `optical` (columns x right, y down, z forward in the world), each moving body at `poses` (its world-from-body, by body).
    pub fn render(&mut self, eye: Vec3, optical: Mat3, poses: &HashMap<usize, Mat4>) -> Result<Vec<u8>, String> {
        let at = Renderer::submit(&mut [&mut *self], &[(eye, optical)], poses)?[0];
        let mut rgb = Vec::new();
        self.collect(at, &mut rgb)?;
        Ok(rgb)
    }

    /// Streaming: draw this pose and hand back the frame drawn on the call before (false on the first call, `rgb` untouched), so the GPU draws one frame while the caller handles the last. `rgb` is reused.
    pub fn render_into(&mut self, eye: Vec3, optical: Mat3, poses: &HashMap<usize, Mat4>, rgb: &mut Vec<u8>) -> Result<bool, String> {
        Renderer::stream(&mut [&mut *self], &[(eye, optical)], poses, std::slice::from_mut(rgb), false)
    }

    /// Streaming several renderers on one engine (the others made with `view`) in one Bevy update and one submit:
    /// start each one's frame from its view and fill `images` (one per renderer, reused) with the frames started on
    /// the call before; false on the first call.
    /// With `Look::pipelined_rendering` the render app draws a frame on its own thread while the next call makes the
    /// next frame ready, and frames come back one call later: the frames started two calls before (false once more,
    /// on the first call drawn behind).
    pub fn render_all_into(renderers: &mut [&mut Renderer], views: &[(Vec3, Mat3)], poses: &HashMap<usize, Mat4>, images: &mut [Vec<u8>]) -> Result<bool, String> {
        Renderer::stream(renderers, views, poses, images, true)
    }

    /// `render_all_into`, the frame drawn behind only when `behind`.
    fn stream(renderers: &mut [&mut Renderer], views: &[(Vec3, Mat3)], poses: &HashMap<usize, Mat4>, images: &mut [Vec<u8>], behind: bool) -> Result<bool, String> {
        let (at, drawn_behind) = Renderer::submit_behind(renderers, views, poses, behind, false)?;
        let mut ready = true;
        for ((renderer, at), image) in renderers.iter_mut().zip(at).zip(images.iter_mut()) {
            renderer.pending.push_back(at);
            renderer.late |= drawn_behind;
            match renderer.pending.len() > if renderer.late { 1 + renderer.in_flight } else { 1 } {
                true => {
                    let last = renderer.pending.pop_front().unwrap_or(at);
                    renderer.collect(last, image)?;
                }
                false => ready = false,
            }
        }
        Ok(ready)
    }

    /// The oldest frame `render_into` started and has not handed back, waited for (true when there was one).
    pub fn flush_into(&mut self, rgb: &mut Vec<u8>) -> Result<bool, String> {
        let Some(last) = self.pending.pop_front() else {
            return Ok(false);
        };
        self.collect(last, rgb)?;
        Ok(true)
    }

    /// Draw `renderers` (all on one engine) from `views` in one Bevy update and one submit of their outputs; each one's readback buffer index.
    /// A frame on its own (not one of a stream): the streamed textures are read as fine as these views want first,
    /// as for the first frame, so a camera moved far since the last frame is not drawn with the coarser levels it had.
    pub(crate) fn submit(renderers: &mut [&mut Renderer], views: &[(Vec3, Mat3)], poses: &HashMap<usize, Mat4>) -> Result<Vec<usize>, String> {
        Ok(Renderer::submit_behind(renderers, views, poses, false, true)?.0)
    }

    /// `submit`, and with `behind` the render app's update maybe on its thread (`Engine::update`), each output's
    /// readback copy submitted there once the frame is: whether it was.
    /// With `settle`, the streamed textures are read for `views` before the frame (`submit`).
    fn submit_behind(renderers: &mut [&mut Renderer], views: &[(Vec3, Mat3)], poses: &HashMap<usize, Mat4>, behind: bool, settle: bool) -> Result<(Vec<usize>, bool), String> {
        let Some(first) = renderers.first() else {
            return Ok((Vec::new(), false));
        };
        let engine = Arc::clone(&first.engine);
        if renderers.iter().any(|r| !Arc::ptr_eq(&r.engine, &engine)) {
            return Err("cameras drawn together must share a stage: make them with `another`".into());
        }
        FRAME_TIMES.with(|t| {
            let mut t = t.borrow_mut();
            t.last = Default::default();
            t.redraws = 0;
            t.unsteady = 0;
            t.images = Default::default();
        });
        let mut e = locked(&engine);
        if settle {
            e.textures_settled = false;
        }
        e.standalone = settle;
        let cameras: Vec<(usize, Vec3, Mat3)> = renderers.iter().zip(views).flat_map(|(r, &(eye, optical))| r.cameras.iter().map(move |&(camera, rotation)| (camera, eye, optical * rotation))).collect();
        let started = std::time::Instant::now();
        let (device, queue) = (e.device.clone(), e.queue.clone());
        let mut at: Vec<usize> = Vec::new();
        let mut record = || -> Box<dyn FnOnce() + Send> {
            let mut encoder = device.create_command_encoder(&Default::default());
            at = renderers.iter_mut().map(|r| r.output.encode(&queue, &mut encoder)).collect();
            let submitted: Vec<_> = renderers.iter().zip(&at).map(|(r, &at)| r.output.on_submit(at)).collect();
            let (commands, queue) = (encoder.finish(), queue.clone());
            Box::new(move || {
                let index = queue.submit([commands]);
                for done in submitted {
                    done(index.clone());
                }
            })
        };
        let (drawn_behind, copies) = e.update(&cameras, poses, Some(&mut record as &mut dyn FnMut() -> Box<dyn FnOnce() + Send>), behind);
        let updated = started.elapsed().as_secs_f64();
        if let Some(copies) = copies {
            copies();
        }
        FRAME_TIMES.with(|t| {
            t.borrow_mut().add(0, updated).add(1, started.elapsed().as_secs_f64() - updated).tick();
        });
        Ok((at, drawn_behind))
    }

    /// Wait for readback buffer `at`'s frame and copy it into `out`.
    pub(crate) fn collect(&mut self, at: usize, out: &mut Vec<u8>) -> Result<(), String> {
        // A frame still drawing behind submits its copies when done.
        let device = {
            let mut e = locked(&self.engine);
            if !self.output.is_submitted(at) {
                e.apps.join();
            }
            e.device.clone()
        };
        let started = std::time::Instant::now();
        self.output.wait(&device, at)?;
        let waited = started.elapsed().as_secs_f64();
        let taken = self.output.take(at, out);
        FRAME_TIMES.with(|t| {
            t.borrow_mut().add(2, waited).add(3, started.elapsed().as_secs_f64() - waited);
        });
        taken
    }

    /// The stage's splats' depth along the optical axis per pixel of `lens` from `eye` (None when it has none): see `Engine::splat_depth`.
    pub fn splat_depth(&mut self, lens: crate::lens::Pinhole, near: f32, eye: Vec3, optical: Mat3) -> Result<Option<Vec<f32>>, String> {
        locked(&self.engine).splat_depth(lens, near, eye, optical)
    }

    /// Depth of field's focus moved to `meters` from the next frame (a lens focusing); nothing without
    /// `Options::focus`.
    pub fn set_focus(&mut self, meters: f32) {
        // Not the frame drawing behind (its copy is submitted after this write).
        let queue = {
            let mut e = locked(&self.engine);
            e.apps.join();
            e.queue.clone()
        };
        self.output.set_focus(&queue, meters);
    }

    /// The image handed back, width and height.
    pub fn size(&self) -> (u32, u32) {
        self.output.size
    }

    /// A large map's cells in the world once every one in range of `eye` (and of the cameras last drawn) has joined
    /// it: the count of changes to them, and their scenes by cell. None for a stage read whole.
    pub(crate) fn cells_near(&mut self, eye: Vec3) -> Option<(u64, Vec<(usize, Arc<Scene>)>)> {
        let mut e = locked(&self.engine);
        e.partition.as_ref()?;
        let sources = e.sources_at(Some((self.cameras[0].0, glam::Vec3::from_array(eye.to_array()))));
        e.stream_cells(&sources, true);
        e.partition.as_ref().map(crate::partition::Partition::loaded)
    }

    /// The keys of a large map's cells in the world (`cache::CellInfo::key`); empty for a stage read whole.
    pub fn loaded_cells(&self) -> Vec<String> {
        locked(&self.engine).partition.as_ref().map(crate::partition::Partition::loaded_keys).unwrap_or_default()
    }

    /// Entities, meshes, images and materials in the world.
    #[cfg(test)]
    pub(crate) fn counts(&self) -> [usize; 4] {
        let mut e = locked(&self.engine);
        let entities = { let world = e.apps.main.world_mut(); world.query::<Entity>().iter(world).count() };
        let world = e.apps.main.world();
        let materials = world.resource::<Assets<StandardMaterial>>().len()
            + world.resource::<Assets<ExtendedMaterial<StandardMaterial, BakedOcclusion>>>().len()
            + world.resource::<Assets<ExtendedMaterial<StandardMaterial, StillOcclusion>>>().len()
            + world.resource::<Assets<ExtendedMaterial<StandardMaterial, BakedOcclusionPlain>>>().len()
            + world.resource::<Assets<ExtendedMaterial<StandardMaterial, StillOcclusionPlain>>>().len();
        [entities, world.resource::<Assets<Mesh>>().len(), world.resource::<Assets<Image>>().len(), materials]
    }

    /// The bake's pages: how many are streamed from, how many are in a slot, and the slots of those cell `key` brought.
    #[cfg(test)]
    pub(crate) fn pages_of(&self, key: &str) -> ((usize, usize), Vec<Option<usize>>) {
        let e = locked(&self.engine);
        let Some(pages) = e.built.pages.as_ref() else { return ((0, 0), Vec::new()) };
        let cell = e.partition.as_ref().and_then(|p| p.cell_number(key));
        (pages.counts(), cell.map_or_else(Vec::new, |i| pages.of(Some(i)).into_iter().map(|(_, slot)| slot).collect()))
    }

    /// The bake's pages on their way read and put in now (as a view that waits for its cells has them).
    #[cfg(test)]
    pub(crate) fn finish_pages(&self) {
        let mut e = locked(&self.engine);
        e.settling_pages = true;
        for _ in 0..MAX_REDRAWS {
            if !e.settling_pages {
                break;
            }
            e.settle_pages();
        }
    }

    /// The GPU memory of every image, bytes.
    #[cfg(test)]
    pub(crate) fn image_bytes(&self) -> u64 {
        let mut e = locked(&self.engine);
        let gpu = e.apps.worlds().1.and_then(|r| r.get_resource::<RenderAssets<GpuImage>>());
        gpu.map_or(0, |gpu| gpu.iter().map(|(_, image)| gpu_image_bytes(image)).sum())
    }

    /// Waits for the cells asked of the partition's worker to be made ready (they join on the next frames).
    #[cfg(test)]
    pub(crate) fn finish_asked_cells(&self) {
        if let Some(partition) = locked(&self.engine).partition.as_mut() {
            partition.finish_asked();
        }
    }

    /// The draw distance's cells with a parent in the world.
    #[cfg(test)]
    pub(crate) fn grid_cells(&self) -> usize {
        locked(&self.engine).built.cells.as_ref().map_or(0, crate::cells::Cells::count)
    }

    /// The cells with a reflection cube, those out of date, the cubes drawn so far, and whether one is being drawn
    /// or waits to be.
    #[cfg(test)]
    pub(crate) fn cubes(&self) -> (BTreeSet<(i32, i32, i32)>, BTreeSet<(i32, i32, i32)>, u64, bool) {
        let e = locked(&self.engine);
        (e.probes.keys().copied().collect(), e.stale_probes.iter().copied().collect(), e.cubes_drawn, e.capture.is_some() || !e.probe_queue.is_empty() || !e.probe_reads.is_empty())
    }

    /// The keys of a large map's cells whose proxy is drawn.
    #[cfg(test)]
    pub(crate) fn proxies_shown(&self) -> BTreeSet<String> {
        let e = locked(&self.engine);
        e.partition.as_ref().map(|p| p.proxies_shown(e.apps.main.world())).unwrap_or_default()
    }

    /// Holds the partition's worker (it takes no cell) or lets it go on.
    #[cfg(test)]
    pub(crate) fn hold_cells(&self, held: bool) {
        if let Some(partition) = locked(&self.engine).partition.as_ref() {
            partition.hold(held);
        }
    }

    /// The cells asked of the partition's worker, the next first, and those it took (`partition::Partition::asked`).
    #[cfg(test)]
    pub(crate) fn asked_cells(&self) -> (Vec<String>, Vec<String>) {
        locked(&self.engine).partition.as_ref().map(crate::partition::Partition::asked).unwrap_or_default()
    }
}
