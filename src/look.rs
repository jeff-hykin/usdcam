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

//! How a camera draws: shadows, multisampling, textures, the tone curve, the headlight and the lights' strengths.

use serde::{Deserialize, Serialize};

use crate::lens::Pinhole;
use crate::render::Options;
use crate::scene::{Scene, Style};

/// The tone curve a camera shows its light through.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ToneMap {
    /// The curve the stage's RenderSettings name, else the raw light clipped at 1 (as MuJoCo writes it).
    Stage,
    Agx,
    Neutral,
    Linear,
    None,
}

/// A light from the camera itself, as MuJoCo's headlight.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Headlight {
    On,
    Off,
    /// On only when the stage brings no lights of its own.
    Unlit,
}

/// How a camera draws.
#[derive(Debug, Clone, Serialize, Deserialize)]
/// Missing fields take their defaults.
#[serde(deny_unknown_fields, default)]
pub struct Look {
    pub shadows: bool,
    /// Texels on a side of the sun's shadow map.
    pub shadow_size: u32,
    /// Multisamples a pixel (1, 2 or 4).
    pub samples: u32,
    /// FXAA smooths edges over the finished image, one pass over every pixel (with Bevy's SSAO, which brings SMAA,
    /// it is not drawn).
    pub fxaa: bool,
    /// The stage's contact shadow (`dimos:look:contactShadow`, a ray straight up from each surface through the depth
    /// buffer) is drawn; off: it is not, whatever the stage says.
    pub contact_shadows: bool,
    pub textures: bool,
    pub tone_map: ToneMap,
    pub headlight: Headlight,
    /// Nothing nearer the lens than this, meters.
    pub near: f32,
    /// A sun (DistantLight) shines this many times its USD irradiance (4 matches Blender's renders of the same stage).
    pub sun_strength: f32,
    /// The stage's lamps (Rect/Disk/SphereLight) light it; None: as its RenderSettings say (`dimos:look:sceneLamps`), else on (as Blender lights it).
    pub scene_lamps: Option<bool>,
    /// A prim with a `lod` variant set is drawn a variant coarser each time its size on screen halves below this many pixels (0: always the most detailed).
    pub lod_pixels: f32,
    /// How far past a threshold, as a share of it, a prim's size must go before its variant changes.
    pub lod_hysteresis: f32,
    /// How GPU memory is taken, filled and given back, and geometry streaming.
    pub memory: Memory,
    /// Texels on the longest side of the largest picture bloom spreads light in (Bevy's 512): smaller is cheaper and
    /// its glow coarser.
    pub bloom_size: u32,
    /// Lamps farther than this many meters from every camera are left out, as games draw lights only so far (for maps
    /// with more lamps than one view needs; their light on the far ground goes with them); 0: every lamp lights.
    pub lamp_distance: f32,
    /// Lamps fade in over this many meters inside `lamp_distance` (none at it, full light this far inside it), so a
    /// lamp comes on gradually as a camera nears instead of all at once; 0: at once.
    pub lamp_fade: f32,
    /// A lamp lights at most this many meters from it (its range, where Bevy's falloff takes its light to nothing),
    /// as games cap a light's radius: each pixel shades only the lamps this near it, and a lamp's shadow views draw
    /// only what lies this near; 0: as far as its light shows (`lamp_reach`: a bright lamp's light reaches hundreds of
    /// meters, far past `lamp_distance`).
    pub lamp_range: f32,
    /// A draw distance: still geometry farther than this many meters from every camera is not drawn, judged by
    /// square cells of the ground `cell_size` meters on a side, so a frame's work follows what is near the cameras,
    /// not the size of the map; 0: everything is drawn.
    pub draw_distance: f32,
    pub cell_size: f32,
    /// Still opaque geometry casts its shadows as merged meshes, one per square cell of the ground this many meters
    /// on a side (unbaked stages): each shadow view draws a few meshes instead of an entity each. Smaller cells let a
    /// lamp's shadow faces leave out more of what is past them (fewer triangles), larger ones draw fewer meshes.
    pub caster_cell: f32,
    /// The lod level the sun's merged still casters are drawn at (0 the finest; a group with fewer takes its coarsest).
    /// They are drawn into every cascade each frame, so a coarser level costs less; lamps keep the finest (drawn once).
    /// 2 by default: the shadows match the finest level's (Pim's upgraded AIC: under 0.03% of pixels differ by over 2).
    pub sun_caster_level: u8,
    /// The moving bodies cast the sun's shadow in only this many of its nearest cascades (0: all of them). Each
    /// cascade draws every body in it; past the nearest two (~23 m of a 500 m stage) a body's shadow is a few texels.
    pub body_sun_cascades: u8,
    /// Draws built on the GPU (Bevy's indirect draws, with GPU culling) rather than batched on the CPU. Off: building
    /// them remade ~1500 GPU buffers a frame (NVIDIA on Linux: 56 -> 67 fps a camera with it off; M5 Max 131 -> 145).
    pub indirect_drawing: bool,
    /// Bevy's systems in parallel on its pool threads; off (the default) runs every schedule on the drawing thread, which a busy machine delays less (README).
    pub parallel_systems: bool,
    /// A camera rig's streamed frames (`Rig::render_into`) drawn by Bevy's render app on a thread of its own while the
    /// next frame is made ready, as Bevy's pipelined rendering does: frames come back one call later (README).
    pub pipelined_rendering: bool,
    /// With `pipelined_rendering`, how many frames are drawing at once: the frames handed back are those started this
    /// many calls before, plus one (1: two calls before). More keeps the GPU busy through a late call on a busy machine,
    /// each one more frame period of latency (README); images as with 1.
    pub frames_in_flight: u32,
    /// Lamps are sorted into this many screen tiles a view (`[total, depth slices]`), on the drawing thread each frame (README); Bevy's own is [4096, 24].
    pub light_clusters: [u32; 2],
    /// Depth of field: a lens focused at a distance, what is nearer or farther blurred (None: all sharp, as a
    /// pinhole). Its distance can follow the scene frame to frame (`Camera::set_focus`).
    pub focus: Option<Focus>,
    /// The stage itself in shiny surfaces (car paint, windows, wet ground), from probes captured around the cameras
    /// as they go (on by default; None: they reflect the sky alone).
    pub reflections: Option<Reflections>,
    /// A fisheye too wide for one pinhole is drawn as cube faces at this times its focal length: a face has the
    /// lens's detail at its middle and up to twice it across at its edges, so below 1 it draws fewer pixels (0.8: 36%
    /// fewer, about 2 dB less PSNR; the default) for a little less detail at the faces' middles; 1 draws them at the
    /// lens's own focal length.
    pub fisheye_face_scale: f32,
    /// What the contact shadow (the stage's contactShadow, a ray straight up from each surface through the depth
    /// buffer) meets within this many meters of the camera is not an occluder: a robot's own shell a few centimeters
    /// from its lens would otherwise darken the ground ahead in its shape.
    pub contact_near: f32,
    /// Specular anti-aliasing: a surface whose normal turns faster than a pixel shows is drawn rougher, by this times
    /// the normal's change across a pixel squared, so a lamp's highlight on a curved shiny edge (car trim, panel
    /// edges) covers whole pixels instead of sparkling from frame to frame (Tokuyoshi and Kaplanyan's filter, as
    /// Filament does it); 0: off. At 1 (with the threshold 0.5) a night street's one-frame sparkles were 28% of those
    /// with it off, at Filament's 0.15 and 0.2 59%.
    pub specular_aa_variance: f32,
    /// The most specular anti-aliasing adds to a surface's squared roughness.
    pub specular_aa_threshold: f32,
    /// How the light bake (`bake`, with the stage's `dimos:look:bake`) is made: more rays and bounces bake smoother,
    /// fuller light and take longer.
    pub bake: Bake,
    /// World-partition streaming of a large map (`Partition`): set, the stage is cooked into cells on disk and only
    /// those near the cameras are held (a baked map's cells each with a bake of their own). None: a stage of many
    /// regions streams with the defaults; any other is read whole.
    pub partition: Option<Partition>,
}

impl Default for Look {
    fn default() -> Self {
        Look {
            shadows: true,
            shadow_size: 2048,
            samples: 1,
            fxaa: true,
            contact_shadows: false,
            textures: true,
            tone_map: ToneMap::Stage,
            headlight: Headlight::Unlit,
            near: 0.01,
            sun_strength: 4.0,
            scene_lamps: None,
            lod_pixels: 60.0,
            lod_hysteresis: 0.15,
            memory: Memory::default(),
            bloom_size: 512,
            lamp_distance: 25.0,
            lamp_fade: 10.0,
            lamp_range: 0.0,
            draw_distance: 0.0,
            cell_size: 64.0,
            caster_cell: 16.0,
            sun_caster_level: 2,
            body_sun_cascades: 2,
            indirect_drawing: false,
            parallel_systems: false,
            pipelined_rendering: true,
            frames_in_flight: 1,
            light_clusters: [512, 8],
            focus: None,
            reflections: Some(Reflections::default()),
            fisheye_face_scale: 0.8,
            contact_near: 0.3,
            specular_aa_variance: 1.0,
            specular_aa_threshold: 0.5,
            bake: Bake::default(),
            partition: None,
        }
    }
}

/// How GPU memory is taken, filled and given back (`Look::memory`): settings of the machine and the run, not of the
/// stage. Sizes in megabytes. Missing fields take their defaults. The first camera on a stage sets them: cameras made
/// from it (`Camera::another`) share its GPU and engine.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Memory {
    /// Geometry streaming: a still mesh is on the GPU only while some camera is within this many meters of it (each
    /// camera, as robots far apart, keeping what is near it); 0: everything always.
    pub stream_distance: f32,
    /// the sizes of the blocks GPU memory is taken from
    /// the driver in. A block goes back only once all in it is freed, so smaller blocks give streamed memory back
    /// (wgpu's own default is 128-256).
    pub gpu_block_min_megabytes: f32,
    pub gpu_block_max_megabytes: f32,
    /// textures handed to the GPU an update while loading (and while streaming).
    pub upload_batch_megabytes: f32,
    /// an image at least this large is written to the GPU this much at a time (and streamed bake pages this much a frame).
    pub upload_piece_megabytes: f32,
    /// textures as fine as the nearest camera sees them, not always at full size
    /// (`USDCAM_TEXTURE_STREAMING=0` turns it off too).
    pub texture_streaming: bool,
    /// Textures stream only when all of them at full size would take more GPU memory than this (megabytes); below
    /// it every texture is kept at full size from the start. Streaming swaps a texture's level for a camera on the
    /// move, and each swap has Bevy prepare the materials reading it, and their meshes, again (CudaLaptop, a street
    /// of 641 MB of textures driven through: 90 -> 103 fps without). 0: whenever `texture_streaming` is on.
    pub stream_textures_above_megabytes: f32,
    /// GPU memory streamed textures may take, the nearest kept finest; 0: no
    /// limit (`USDCAM_TEXTURE_BUDGET_MB` overrides it).
    pub texture_budget_megabytes: f32,
    /// the share of a mesh's area whose texture density judges its level (the densest).
    pub texture_densest: f32,
    /// meters on a side of the cells a mesh is judged in, so a street-long part is judged by
    /// its nearest stretch.
    pub texture_cell: f32,
    /// a streamed mesh leaves once every camera is this many times `stream_distance` from it
    /// (above 1, so a mesh at the edge does not come and go).
    pub stream_keep: f32,
    /// the share of `stream_distance` a camera moves before what is near is judged again.
    pub stream_rejudge: f32,
    /// the side of the areas meshes come back an area at a time in, as a share of
    /// `stream_distance`.
    pub stream_area: f32,
    /// meshes put back on the GPU a frame (all near ones on the first).
    pub stream_load_megabytes: f32,
    /// the size of the GPU buffers meshes share while geometry streams; a buffer is
    /// freed once all its meshes are; 0: Bevy's own (up to 512, every mesh in one).
    pub mesh_buffer_megabytes: f32,
}

impl Default for Memory {
    fn default() -> Self {
        Memory {
            stream_distance: 0.0,
            gpu_block_min_megabytes: 8.0,
            gpu_block_max_megabytes: 64.0,
            upload_batch_megabytes: 256.0,
            upload_piece_megabytes: 64.0,
            texture_streaming: true,
            stream_textures_above_megabytes: 1024.0,
            texture_budget_megabytes: 0.0,
            texture_densest: 0.05,
            texture_cell: 8.0,
            stream_keep: 1.25,
            stream_rejudge: 0.05,
            stream_area: 0.5,
            stream_load_megabytes: 8.0,
            mesh_buffer_megabytes: 8.0,
        }
    }
}

impl Memory {
    pub(crate) fn bytes(megabytes: f32) -> usize {
        (megabytes.max(0.0) as f64 * (1u64 << 20) as f64) as usize
    }
}

/// A real lens's depth of field (`Look::focus`): a thin lens of the camera's focal length on a sensor `sensor_height`
/// tall, opened to `f_stops`, focused at `distance`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Focus {
    /// Meters to what is in focus.
    pub distance: f32,
    /// The aperture: smaller blurs more.
    pub f_stops: f32,
    /// The sensor's height, meters (a phone's ~5 mm; Super 35's 18.66 mm).
    pub sensor_height: f32,
    /// The largest blur, pixels across (a limit on the work a pixel does).
    pub max_blur_pixels: f32,
}

impl Default for Focus {
    fn default() -> Self {
        Focus { distance: 5.0, f_stops: 2.8, sensor_height: 0.01866, max_blur_pixels: 24.0 }
    }
}

/// Reflections of the stage (`Look::reflections`): a cube of what is all round drawn at the middle of each square
/// cell of the ground around a camera, at the camera's height, which the shiny surfaces in that cell reflect. Drawn
/// once, ahead of a camera coming near: those next to the cameras before the first frame, the rest a face a frame
/// alongside the frames (`ahead`). The moving bodies are in a cube as they were when it was drawn; splats are not.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Reflections {
    /// Meters on a side of a cell.
    pub spacing: f32,
    /// Texels on a side of a cube's face.
    pub size: u32,
    /// The most cubes kept (the farthest from every camera go first, and never fewer than the cameras want); each
    /// takes ~4 MB at 256.
    pub most: usize,
    /// How many cells out from a camera's own its cubes are drawn ahead of it, a face a frame alongside its frames
    /// (as games time-slice live reflection probes), so a cell's cube is there before the camera is: no frame waits.
    pub ahead: u32,
    /// Each surface blends the cubes of the cells it is in (Bevy's light probes: smooth across cells, ~10% of the
    /// frame rate). Off: each camera reflects the cube nearest it, as cheap as reflecting the sky, and its reflections
    /// change as it enters a new cell.
    pub blend: bool,
    /// A large map's cell (`Look::partition`) joining or leaving the world within this many meters (on the ground)
    /// of a cube's center has the cube drawn again (time-sliced as any other), so what it reflects follows what is in
    /// the world; 0: never.
    pub recapture_distance: f32,
    /// The sun's shadows in the cubes. Off, a cube's faces take none: Bevy draws a camera's own sun cascades (the
    /// sun's casters and every body again) for each face drawn.
    pub sun_shadows: bool,
    /// The moving bodies in the cubes (as they were when it was drawn).
    pub bodies: bool,
}

impl Default for Reflections {
    fn default() -> Self {
        Reflections { spacing: 12.0, size: 256, most: 60, ahead: 2, blend: false, recapture_distance: 36.0, sun_shadows: false, bodies: true }
    }
}

/// World-partition streaming (`Look::partition`, `crate::partition`), as Unreal's World Partition draws a world
/// larger than memory: the map kept on disk as cells (`cache::cook`), and the cameras the sources a cell is in the
/// world near. Meters, and megabytes. Missing fields take their defaults.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Partition {
    /// A cell joins the world once a camera is within this of its bounds (on the ground).
    pub loading_range: f32,
    /// It leaves once every camera is farther than the loading range times this (a camera at the edge does not make
    /// it come and go).
    pub unload_factor: f32,
    /// About this much of cells (their meshes and textures) joins the world a frame, the nearest first.
    pub budget_megabytes_per_frame: f32,
    /// A stage without payloads is cut into square cells this long on a side.
    pub grid_cell: f32,
    /// Each cell's proxy (`crate::hlod`: its geometry merged and simplified, one small texture from above) is drawn
    /// while the cell is not in the world, as Unreal's HLODs show what is past the loading range.
    pub proxies: bool,
    /// A proxy's geometry clustered into this many cells along its cell's largest extent.
    pub proxy_across: u32,
    /// Texels on a side of a proxy's texture.
    pub proxy_texels: u32,
}

impl Default for Partition {
    fn default() -> Self {
        Partition { loading_range: 256.0, unload_factor: 1.25, budget_megabytes_per_frame: 16.0, grid_cell: 128.0, proxies: true, proxy_across: 16, proxy_texels: 32 }
    }
}

/// How the light bake is made (`Look::bake`, `crate::bake::Settings`). Missing fields take their defaults.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Bake {
    /// Rays per texel toward the sky.
    pub sky_rays: u32,
    /// Bounces of light: 1 (direct light alone onto what it bounces from), 2, or more (each past the second one ray
    /// a bounce).
    pub bounces: u32,
    /// Rays per texel gathering the first bounce.
    pub bounce_rays: u32,
    /// Rays from each first bounce's surface gathering the second.
    pub second_bounce_rays: u32,
    /// Texels on a side of a light map page.
    pub page_size: u32,
    /// Light map texels per meter of surface; None: the stage's `dimos:look:bakeTexelsPerMeter` (10).
    pub texels_per_meter: Option<f32>,
    /// The lamps a texel keeps apart for per-pixel light (1 to 4, Unity's 4); None: the stage's
    /// `dimos:look:bakeLampsPerTexel` (4).
    pub lamps_per_texel: Option<u32>,
    /// A bake needing more pages than the GPU's atlas holds (16) keeps its density, its pages streamed in near the
    /// cameras (`page_stream`), for maps far larger than a street; off: the density lowered until it fits.
    pub stream_pages: bool,
    /// Streamed, how many pages are lit at once (each 256 MB at 4096 on a side until written).
    pub pages_at_once: u32,
    /// How many texels are lit as one batch (~80 bytes each until lit).
    pub texels_at_once: u32,
    /// Light the bake on the GPU (hardware ray queries) where it has them (on by default); else, and off, on the CPU.
    pub gpu: bool,
    /// Texels the GPU lights a submission (a long one would trip a driver's watchdog).
    pub gpu_texels_per_submit: u32,
    /// A texel's brightest bounce sample capped at this many times the mean of its others (0: not capped), so a
    /// bounce ray landing beside a lamp does not show as a speck.
    pub bounce_clamp: f32,
}

impl Default for Bake {
    fn default() -> Self {
        let d = crate::bake::Settings::default();
        Bake { sky_rays: d.sky_rays, bounces: d.bounces, bounce_rays: d.bounce_rays, second_bounce_rays: d.second_bounce_rays, page_size: d.page_size, texels_per_meter: None, lamps_per_texel: None, stream_pages: false, pages_at_once: d.pages_at_once, texels_at_once: d.texels_at_once, gpu: true, gpu_texels_per_submit: d.gpu_texels_per_submit, bounce_clamp: d.bounce_clamp }
    }
}

impl Look {
    /// The renderer's options for drawing `scene` through `lens` with this look.
    pub fn options(&self, scene: &Scene, lens: Pinhole, style: &Style) -> Options {
        let tone_map = match self.tone_map {
            ToneMap::Stage => scene.tone_map.clone(),
            ToneMap::Agx => Some("agx".into()),
            ToneMap::Neutral => Some("neutral".into()),
            ToneMap::Linear => Some("linear".into()),
            ToneMap::None => Some("none".into()),
        };
        let headlight = match self.headlight {
            Headlight::On => Some(true),
            Headlight::Off => Some(false),
            Headlight::Unlit => None,
        };
        let mut grade = scene.grade;
        if !self.contact_shadows {
            grade.occlusion.contact = 0.0;
        }
        Options {
            lens,
            near: self.near,
            shadows: self.shadows,
            shadow_size: self.shadow_size,
            samples: self.samples,
            fxaa: self.fxaa,
            tone_map,
            headlight,
            lamps: self.scene_lamps.or(scene.scene_lamps).unwrap_or(true),
            grade,
            style: style.clone(),
            cull: true,
            format: crate::render::Format::Rgb,
            lod_pixels: self.lod_pixels,
            lod_hysteresis: self.lod_hysteresis,
            memory: self.memory,
            bloom_size: self.bloom_size.max(1),
            lamp_distance: self.lamp_distance.max(0.0),
            lamp_fade: self.lamp_fade.max(0.0),
            lamp_range: self.lamp_range.max(0.0),
            draw_distance: self.draw_distance.max(0.0),
            cell_size: self.cell_size.max(1.0),
            caster_cell: self.caster_cell.max(1.0),
            sun_caster_level: self.sun_caster_level,
            body_sun_cascades: self.body_sun_cascades,
            indirect_drawing: self.indirect_drawing,
            parallel_systems: self.parallel_systems,
            pipelined_rendering: self.pipelined_rendering,
            frames_in_flight: self.frames_in_flight.clamp(1, 8),
            light_clusters: self.light_clusters.map(|n| n.max(1)),
            bake: self.bake,
            remap: None,
            focus: self.focus,
            reflections: self.reflections,
            contact_near: self.contact_near.max(0.0),
            specular_aa: [self.specular_aa_variance.max(0.0), self.specular_aa_threshold.clamp(0.0, 1.0)],
            partition: None,
        }
    }
}
