//! usdcam: render a USD stage from a camera pose with Bevy, offscreen (Metal, Vulkan, DX12, GL). RGB, depth and per-pixel body ids, through a pinhole or an OpenCV-distorted lens.
//!
//! ```no_run
//! use usdcam::{Camera, Lens, Look, Pose, Stage};
//!
//! let stage = Stage::open("scene.usda", &Look::default(), &Default::default())?;
//! let mut camera = Camera::new(&stage, Lens::from_fovy(640, 480, 60.0), Look::default())?;
//! let pose = Pose::look_at([4.0, -4.0, 2.0], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]);
//! camera.render(&pose)?.save_png("out.png")?;
//! let depth = camera.render_depth(&pose)?; // meters along the optical axis, 0 = nothing
//! # Ok::<(), String>(())
//! ```

#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented
    )
)]

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

pub use glam;

pub mod ao;
pub mod bake;
pub mod cache;
pub mod gaussians;
pub mod interp;
pub mod lens;
pub mod look;
pub mod lut;
mod output;
pub mod probe;
pub mod render;
pub mod scene;
mod sky;
mod stream;
mod cells;
mod page_stream;
mod partition;
pub mod hlod;
mod occluders;
mod gpu_bake;
mod depth_out;
mod geometry_stream;
mod still_shadow;
mod lamp_depth;
pub mod splat;
mod world;

pub use interp::{Interpolator, Kind, Motion, Predict, Prediction, Predictor, State, Timeline};
pub use lens::{DistortionModel, Lens, Pinhole};
pub use look::{Bake, Headlight, Look, Memory, Partition, ToneMap};
pub use lut::Agx;
pub use render::Format;
pub use scene::{Scene, Style};
pub use splat::{SplatCloud, Splats};

use glam::{Mat3, Mat4, Vec3};

/// A loaded stage: its drawn gprims, materials, lights and RenderSettings, ready to draw from any number of cameras.
pub struct Stage {
    /// What is drawn; of a large map streamed by its cells (`partition`), its base, with all its lamps, objects and
    /// classes, and its bounds the whole map's.
    pub scene: Scene,
    pub style: Style,
    /// A large map streamed by its cells (`Look::partition`): where they are on disk; None for a stage read whole.
    pub partition: Option<std::sync::Arc<cache::RegionIndex>>,
}

/// A map of at least this many regions (payloads) streams by its cells without `Look::partition` set.
const MANY_REGIONS: usize = 256;

impl Stage {
    /// Compose and read the stage at `path` (its sublayers, references, payloads and variants; a 3DGS .ply is a stage of its splats alone), as `look` (textures, sun strength) and `style` draw it; from the cache (see `cache`) when no layer changed since.
    pub fn open(path: impl AsRef<Path>, look: &Look, style: &Style) -> Result<Stage, String> {
        let path = path.as_ref().to_string_lossy().into_owned();
        // The GPU device its first camera will draw with made meanwhile (`render::start_gpu`).
        render::start_gpu(&look.memory);
        if [".ply", ".splat"].iter().any(|e| path.to_ascii_lowercase().ends_with(e)) {
            return Ok(Stage { scene: Scene::of_splats(&path)?, style: style.clone(), partition: None });
        }
        // Counted from the cached scene when it is fresh (composing the stage to count them took ~2 s a start).
        let many = || cache::cached_region_count(&path, "", look.textures, look.sun_strength, style).map_or_else(|| scene::regions(&path).is_ok_and(|r| r.len() >= MANY_REGIONS), |n| n >= MANY_REGIONS);
        if look.partition.is_some() || many() {
            let settings = look.partition.unwrap_or_default();
            match cache::cook(&path, &|_| None, "", look.textures, look.sun_strength, style, &settings) {
                // A baked map's cells each bake their own light as they first join (`world::bake_cell`).
                Ok(index) => match cache::cooked(&index.base) {
                    Some(base) => return Ok(Stage::of_cells(base, index, style)),
                    None => tracing::warn!(file = %index.base.display(), "a cooked map's base could not be read: the map is read whole"),
                },
                Err(error) => tracing::warn!(%error, "a large map is read whole (it streams by its cells only from the cache)"),
            }
        }
        let scene = cache::load(&path, &|_| None, "", look.textures, look.sun_strength, style)?;
        Ok(Stage {
            scene,
            style: style.clone(),
            partition: None,
        })
    }

    /// A cooked map (`cache::cook`) as its base, which every view draws with the map's lamps, objects, classes and
    /// bounds, its cells joining it near the cameras.
    fn of_cells(mut base: Scene, index: cache::RegionIndex, style: &Style) -> Stage {
        base.lamps = index.lamps.clone();
        base.semantics.objects = index.semantics.objects.clone();
        base.semantics.classes = index.semantics.classes.clone();
        for cell in &index.cells {
            base.bounds = (base.bounds.0.min(cell.bounds.0), base.bounds.1.max(cell.bounds.1));
        }
        Stage { scene: base, style: style.clone(), partition: Some(std::sync::Arc::new(index)) }
    }
}

/// Where a camera is: its eye and its optical axes in the stage's frame (columns: x right, y down, z forward, OpenCV's convention).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    pub eye: Vec3,
    pub optical: Mat3,
}

impl Pose {
    /// From a 4x4 world-from-camera transform (row-major, OpenCV optical axes: x right, y down, z forward), as `T_world_cam` usually is.
    pub fn from_matrix(rows: [[f32; 4]; 4]) -> Pose {
        let column = |c: usize| Vec3::new(rows[0][c], rows[1][c], rows[2][c]);
        Pose {
            eye: column(3),
            optical: Mat3::from_cols(column(0), column(1), column(2)),
        }
    }

    /// Looking from `eye` at `target`, `up` up in the image.
    pub fn look_at(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> Pose {
        let (eye, target, up) = (Vec3::from(eye), Vec3::from(target), Vec3::from(up));
        let forward = (target - eye).normalize_or(Vec3::X);
        let right = forward.cross(up).normalize_or(Vec3::Y);
        let down = forward.cross(right);
        Pose {
            eye,
            optical: Mat3::from_cols(right, down, forward),
        }
    }
}

/// An 8-bit sRGB image, rows top down, 3 bytes a pixel.
pub struct Rgb {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl Rgb {
    pub fn save_png(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let path = path.as_ref();
        image::save_buffer(
            path,
            &self.data,
            self.width,
            self.height,
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// Per pixel (rows top down) the distance in meters (0 where nothing is): along the optical axis, or for a fisheye
/// lens along the pixel's own ray (which still holds past 90 degrees, where the axis distance is 0 or less); and the body id of what is there (0 for the stage's own gprims).
pub struct Depth {
    pub width: u32,
    pub height: u32,
    pub meters: Vec<f32>,
    pub bodies: Vec<u32>,
    /// Segmentation: each pixel's object and its class (0 for none, the splats' too), named by the stage's
    /// `scene.semantics` (`scene::Semantics`).
    pub objects: Vec<u32>,
    pub classes: Vec<u32>,
}

impl Depth {
    /// A 16-bit grey PNG of the depth in millimeters (0 = nothing), as depth cameras send it.
    pub fn save_png(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let path = path.as_ref();
        let millimeters: Vec<u16> = self
            .meters
            .iter()
            .map(|m| (m * 1000.0).round().clamp(0.0, 65535.0) as u16)
            .collect();
        image::ImageBuffer::<image::Luma<u16>, _>::from_raw(self.width, self.height, millimeters)
            .ok_or("a depth image of the wrong size")?
            .save(path)
            .map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// A camera on a stage: draws RGB (and, on first ask, depth) from any pose, through its lens.
pub struct Camera<'s> {
    stage: &'s Stage,
    lens: Lens,
    look: Look,
    renderer: render::Renderer,
    probe: Option<probe::Probe>,
    /// A large map's cells its probes draw with the stage's base (`partition`), by cell, and the count of changes they
    /// are as of.
    probe_cells: (Option<u64>, Vec<(usize, std::sync::Arc<Scene>)>),
    /// A wide fisheye's probes, a face each (`lens::Remap::faces`).
    face_probes: Vec<probe::Probe>,
    /// The ideal pinhole drawn and how it maps to a distorted lens's pixels (the GPU resamples color; depth is resampled here).
    remap: Option<std::sync::Arc<lens::Remap>>,
    poses: HashMap<usize, Mat4>,
    /// Segmentation relabeled at run time (`relabel`): objects' classes over the stage's own, the classes named
    /// here beyond the stage's, and colors chosen for classes.
    labels: Labels,
}

/// What `Camera::relabel` and `Camera::set_class_color` change, over the stage's `Semantics` (which stays as read,
/// cached on disk with the stage).
#[derive(Default, Clone)]
struct Labels {
    /// Each relabeled object's class id.
    class_of: HashMap<u32, u32>,
    /// Class names beyond the stage's (their ids follow its last).
    extra: Vec<String>,
    /// Colors chosen for classes (`class_colors`), by class id.
    colors: HashMap<u32, [u8; 3]>,
}

/// A class to give objects (`Camera::relabel`): a name (an existing class or a new one), or a color, which is a
/// class of its own named by it (`#rrggbb`) and drawn in it.
#[derive(Clone, Debug, PartialEq)]
pub enum Label {
    Name(String),
    Color([u8; 3]),
}

impl From<&str> for Label {
    fn from(name: &str) -> Label {
        Label::Name(name.to_string())
    }
}

impl From<[u8; 3]> for Label {
    fn from(rgb: [u8; 3]) -> Label {
        Label::Color(rgb)
    }
}

impl<'s> Camera<'s> {
    /// Give `objects` (ids as `Depth::objects` has them) a class from the next `render_depth` on, over what the stage
    /// says, without changing the stage or its cache. A label naming a class the stage has reuses its id; a new one
    /// gets the next id. Returns the label's class id.
    pub fn relabel(&mut self, objects: impl IntoIterator<Item = u32>, label: impl Into<Label>) -> u32 {
        let label = label.into();
        let name = match &label {
            Label::Name(n) => n.clone(),
            Label::Color([r, g, b]) => format!("#{r:02x}{g:02x}{b:02x}"),
        };
        let class = self.class_id(&name);
        if let Label::Color(rgb) = label {
            self.labels.colors.insert(class, rgb);
        }
        for o in objects {
            self.labels.class_of.insert(o, class);
        }
        class
    }

    /// `relabel` every object whose prim path matches `pattern` (a regular expression: `Semantics::objects_matching`).
    /// The label's class id, and how many objects took it.
    pub fn relabel_matching(&mut self, pattern: &str, label: impl Into<Label>) -> Result<(u32, usize), String> {
        let objects = self.stage.scene.semantics.objects_matching(pattern)?;
        let count = objects.len();
        Ok((self.relabel(objects, label), count))
    }

    /// Undo `relabel` for `objects`: they take the stage's class again.
    pub fn clear_relabel(&mut self, objects: impl IntoIterator<Item = u32>) {
        for o in objects {
            self.labels.class_of.remove(&o);
        }
    }

    /// The color `class_colors` draws a class in (a class named here or in the stage).
    pub fn set_class_color(&mut self, class: &str, rgb: [u8; 3]) {
        let id = self.class_id(class);
        self.labels.colors.insert(id, rgb);
    }

    /// A class's id by name (the stage's, else one named here, else a new one).
    pub fn class_id(&mut self, name: &str) -> u32 {
        let stage = &self.stage.scene.semantics.classes;
        if let Some(i) = stage.iter().position(|c| c == name) {
            return i as u32 + 1;
        }
        let at = match self.labels.extra.iter().position(|c| c == name) {
            Some(i) => i,
            None => {
                self.labels.extra.push(name.to_string());
                self.labels.extra.len() - 1
            }
        };
        (stage.len() + at) as u32 + 1
    }

    /// A class id's name (the stage's classes, then those named here).
    pub fn class_name(&self, class: u32) -> Option<&str> {
        let stage = &self.stage.scene.semantics.classes;
        let i = class.checked_sub(1)? as usize;
        stage.get(i).or_else(|| self.labels.extra.get(i - stage.len().min(i))).map(String::as_str)
    }

    /// An object's class id: relabeled (`relabel`), else the stage's.
    pub fn class_of(&self, object: u32) -> u32 {
        self.labels.class_of.get(&object).copied().unwrap_or_else(|| self.stage.scene.semantics.class_of(object))
    }

    /// A segmentation image of `depth`'s classes, packed RGB: each class in its color (`set_class_color`, or a
    /// color of the label it was given), else one picked from its id; black where there is nothing or no class.
    pub fn class_colors(&self, depth: &Depth) -> Vec<u8> {
        depth
            .classes
            .iter()
            .flat_map(|&c| match c {
                0 => [0, 0, 0],
                c => self.labels.colors.get(&c).copied().unwrap_or_else(|| id_color(c)),
            })
            .collect()
    }

    /// A camera with the built-in AgX tables.
    pub fn new(stage: &'s Stage, lens: Lens, look: Look) -> Result<Camera<'s>, String> {
        Camera::with_agx(stage, lens, look, &Agx::builtin())
    }

    /// A camera whose AgX tone curve reads `agx` (e.g. Blender's own, `Agx::read`).
    pub fn with_agx(
        stage: &'s Stage,
        lens: Lens,
        look: Look,
        agx: &Agx,
    ) -> Result<Camera<'s>, String> {
        Camera::with_format(stage, lens, look, agx, Format::Rgb)
    }

    /// A camera whose `render_into` hands back `format`: packed RGB, or YUV 4:2:0 (I420 or NV12) converted on the GPU, ready for a video encoder.
    pub fn with_format(
        stage: &'s Stage,
        lens: Lens,
        look: Look,
        agx: &Agx,
        format: Format,
    ) -> Result<Camera<'s>, String> {
        let (remap, mut options) = Camera::options(stage, &lens, &look);
        options.format = format;
        let renderer = render::Renderer::new(
            &stage.scene,
            &BTreeSet::new(),
            &BTreeSet::new(),
            agx,
            options,
        )?;
        Ok(Camera {
            stage,
            lens,
            look,
            renderer,
            probe: None,
            probe_cells: (None, Vec::new()),
            face_probes: Vec::new(),
            labels: Labels::default(),
            remap,
            poses: HashMap::new(),
        })
    }

    fn options(
        stage: &Stage,
        lens: &Lens,
        look: &Look,
    ) -> (Option<std::sync::Arc<lens::Remap>>, render::Options) {
        let remap = lens.distorted().then(|| std::sync::Arc::new(lens::Remap::with_face_scale(lens, look.fisheye_face_scale)));
        let drawn = remap.as_ref().map_or(lens.pinhole, |r| r.source);
        let mut options = look.options(&stage.scene, drawn, &stage.style);
        options.remap = remap.clone();
        options.partition = stage.partition.clone().map(|index| (look.partition.unwrap_or_default(), index));
        (remap, options)
    }

    /// Another camera on the same stage and GPU (its own lens, look and view state; the scene's buffers and textures shared), to render with this one in a `Rig`.
    pub fn another(&self, lens: Lens, look: Look, agx: &Agx) -> Result<Camera<'s>, String> {
        let (remap, options) = Camera::options(self.stage, &lens, &look);
        let renderer = self.renderer.view(&self.stage.scene, agx, options)?;
        Ok(Camera {
            stage: self.stage,
            lens,
            look,
            renderer,
            probe: None,
            probe_cells: (None, Vec::new()),
            face_probes: Vec::new(),
            labels: Labels::default(),
            remap,
            poses: HashMap::new(),
        })
    }

    /// `another` for each of `views` (a lens and look each) at once: their lens remaps and targets made on threads of
    /// their own (a robot's cameras start together, not one after another).
    pub fn others(&self, views: Vec<(Lens, Look)>, agx: &Agx) -> Result<Vec<Camera<'s>>, String> {
        let stage = self.stage;
        let made: Vec<(Option<std::sync::Arc<lens::Remap>>, render::Options)> = std::thread::scope(|s| {
            let threads: Vec<_> = views.iter().map(|(lens, look)| s.spawn(move || Camera::options(stage, lens, look))).collect();
            threads.into_iter().map(|t| t.join().map_err(|_| "a camera's lens remap panicked".to_string())).collect::<Result<_, _>>()
        })?;
        let (remaps, options): (Vec<_>, Vec<_>) = made.into_iter().unzip();
        let renderers = self.renderer.views(&self.stage.scene, agx, options)?;
        Ok(renderers
            .into_iter()
            .zip(remaps)
            .zip(views)
            .map(|((renderer, remap), (lens, look))| Camera {
                stage: self.stage,
                lens,
                look,
                renderer,
                probe: None,
                probe_cells: (None, Vec::new()),
                face_probes: Vec::new(),
                labels: Labels::default(),
                remap,
                poses: HashMap::new(),
            })
            .collect())
    }

    pub fn lens(&self) -> &Lens {
        &self.lens
    }

    /// The GPU adapter it draws on.
    pub fn adapter(&self) -> &wgpu::AdapterInfo {
        &self.renderer.adapter
    }

    pub fn render(&mut self, pose: &Pose) -> Result<Rgb, String> {
        let data = self.renderer.render(pose.eye, pose.optical, &self.poses)?;
        let p = self.lens.pinhole;
        Ok(Rgb {
            width: p.width,
            height: p.height,
            data,
        })
    }

    /// Streaming: start drawing `pose` and put the frame started on the call before into `rgb` (packed RGB8, reused; false and untouched on the first call). The GPU draws a frame while the caller handles the last, one frame of latency.
    pub fn render_into(&mut self, pose: &Pose, rgb: &mut Vec<u8>) -> Result<bool, String> {
        self.renderer.render_into(pose.eye, pose.optical, &self.poses, rgb)
    }

    /// The frame the last `render_into` started (false when none is outstanding).
    pub fn flush_into(&mut self, rgb: &mut Vec<u8>) -> Result<bool, String> {
        self.renderer.flush_into(rgb)
    }

    /// `render` at `now`: every id in `timeline` interpolated to it, seen from camera `id`.
    pub fn render_at(&mut self, timeline: &mut Timeline, id: usize, now: f64) -> Result<Rgb, String> {
        let (views, bodies) = timeline.views_at(&[id], now)?;
        self.poses = bodies;
        self.render(&views[0])
    }

    /// `render_into` at `now`: every id in `timeline` interpolated to it, seen from camera `id`.
    pub fn render_into_at(&mut self, timeline: &mut Timeline, id: usize, now: f64, rgb: &mut Vec<u8>) -> Result<bool, String> {
        let (views, bodies) = timeline.views_at(&[id], now)?;
        self.poses = bodies;
        self.render_into(&views[0], rgb)
    }

    /// Depth of field's focus moved to `meters` from the next frame, as a lens focusing (`Look::focus`; nothing
    /// without it).
    pub fn set_focus(&mut self, meters: f32) {
        self.renderer.set_focus(meters);
    }

    /// Which of a large map's cells are in the world now (`cache::CellInfo::key`); empty for a stage read whole.
    pub fn loaded_cells(&self) -> Vec<String> {
        self.renderer.loaded_cells()
    }

    pub fn render_depth(&mut self, pose: &Pose) -> Result<Depth, String> {
        // A large map's cells in range of the pose joined first; those that left taken out of the probes and those
        // that joined added (on the probes' own devices).
        if let Some((changes, cells)) = self.renderer.cells_near(pose.eye) {
            if self.probe_cells.0 != Some(changes) {
                let gone: Vec<usize> = self.probe_cells.1.iter().map(|c| c.0).filter(|i| !cells.iter().any(|c| c.0 == *i)).collect();
                let came: Vec<&(usize, std::sync::Arc<Scene>)> = cells.iter().filter(|c| !self.probe_cells.1.iter().any(|o| o.0 == c.0)).collect();
                for probe in self.probe.iter_mut().chain(self.face_probes.iter_mut()) {
                    for &i in &gone {
                        probe.remove(i as u64 + 1);
                    }
                    for (i, scene) in &came {
                        probe.add(*i as u64 + 1, scene);
                    }
                }
                self.probe_cells = (Some(changes), cells);
            }
        }
        if self.remap.as_ref().is_some_and(|r| !r.faces.is_empty()) {
            return self.render_depth_faces(pose);
        }
        let probe = match &mut self.probe {
            Some(probe) => probe,
            None => {
                let drawn = self.remap.as_ref().map_or(self.lens.pinhole, |r| r.source);
                self.probe.insert(self.new_probe(drawn)?)
            }
        };
        let (mut meters, bodies, mut objects) = probe.render(pose.eye, pose.optical)?;
        // Splats (which the probe does not draw): their depth where they are nearer than any mesh, as the stage's own (body 0).
        let drawn = self.remap.as_ref().map_or(self.lens.pinhole, |r| r.source);
        let mut bodies = bodies;
        if let Some(splats) = self.renderer.splat_depth(drawn, self.look.near, pose.eye, pose.optical)? {
            for (((m, b), o), s) in meters.iter_mut().zip(bodies.iter_mut()).zip(objects.iter_mut()).zip(splats) {
                if s > 0.0 && (*m == 0.0 || s < *m) {
                    *m = s;
                    *b = 0;
                    *o = 0;
                }
            }
        }
        if self.lens.model == DistortionModel::Fisheye {
            ray_distance(&mut meters, drawn);
        }
        let p = self.lens.pinhole;
        let (meters, bodies, objects) = match &self.remap {
            Some(remap) => (remap.nearest(&meters), remap.nearest(&bodies), remap.nearest(&objects)),
            None => (meters, bodies, objects),
        };
        let classes = objects.iter().map(|&o| self.class_of(o)).collect();
        Ok(Depth { width: p.width, height: p.height, meters, bodies, objects, classes })
    }
}

impl Camera<'_> {
    /// A probe of `lens` drawing the stage (key 0) and a large map's cells in the world (each its cell's index + 1).
    fn new_probe(&self, lens: lens::Pinhole) -> Result<probe::Probe, String> {
        let mut probe = probe::Probe::new(&self.stage.scene, lens, self.look.near)?;
        for (i, scene) in &self.probe_cells.1 {
            probe.add(*i as u64 + 1, scene);
        }
        Ok(probe)
    }

    /// The probe drawing segmentation and depth (made on the first `render_depth`; a wide fisheye's are its faces').
    #[cfg(test)]
    pub(crate) fn depth_probe(&self) -> Option<&probe::Probe> {
        self.probe.as_ref().or(self.face_probes.first())
    }

    /// `render_depth` for a wide fisheye: each face's depth (and splats'), turned to distance along each pixel's ray,
    /// into the atlas, then through the lens.
    fn render_depth_faces(&mut self, pose: &Pose) -> Result<Depth, String> {
        let Some(remap) = self.remap.clone() else { return Err("no remap".into()) };
        let (aw, ah) = (remap.source.width as usize, remap.source.height as usize);
        let (mut meters, mut bodies, mut objects) = (vec![0.0f32; aw * ah], vec![0u32; aw * ah], vec![0u32; aw * ah]);
        if self.face_probes.len() != remap.faces.len() {
            self.face_probes = remap.faces.iter().map(|f| self.new_probe(f.pinhole)).collect::<Result<_, _>>()?;
        }
        for (face, probe) in remap.faces.iter().zip(&mut self.face_probes) {
            let optical = pose.optical * face.rotation;
            let (mut m, mut b, mut o) = probe.render(pose.eye, optical)?;
            if let Some(splats) = self.renderer.splat_depth(face.pinhole, self.look.near, pose.eye, optical)? {
                for (((m, b), o), s) in m.iter_mut().zip(b.iter_mut()).zip(o.iter_mut()).zip(splats) {
                    if s > 0.0 && (*m == 0.0 || s < *m) {
                        *m = s;
                        *b = 0;
                        *o = 0;
                    }
                }
            }
            let p = face.pinhole;
            for v in 0..p.height as usize {
                for u in 0..p.width as usize {
                    let i = v * p.width as usize + u;
                    let z = m[i];
                    let local = glam::Vec3::new((u as f32 - p.cx) / p.fx * z, (v as f32 - p.cy) / p.fy * z, z);
                    let at = (face.origin.1 as usize + v) * aw + face.origin.0 as usize + u;
                    if at < meters.len() {
                        meters[at] = if z > 0.0 { local.length() } else { 0.0 };
                        bodies[at] = b[i];
                        objects[at] = o[i];
                    }
                }
            }
        }
        let p = self.lens.pinhole;
        let objects = remap.nearest(&objects);
        let classes = objects.iter().map(|&o| self.class_of(o)).collect();
        Ok(Depth { width: p.width, height: p.height, meters: remap.nearest(&meters), bodies: remap.nearest(&bodies), objects, classes })
    }
}

/// Several cameras on one stage drawn together: one Bevy update and one submit for all of them, then each one's readback. Each camera keeps its own view state (culling, readback), so no view sees another's.
pub struct Rig<'s> {
    pub cameras: Vec<Camera<'s>>,
}

impl<'s> Rig<'s> {
    /// The cameras, the first made with `Camera::new` and the rest with its `another`.
    pub fn new(cameras: Vec<Camera<'s>>) -> Rig<'s> {
        Rig { cameras }
    }

    fn submit(&mut self, poses: &[Pose]) -> Result<Vec<usize>, String> {
        if poses.len() != self.cameras.len() {
            return Err(format!("{} poses for {} cameras", poses.len(), self.cameras.len()));
        }
        let views: Vec<(Vec3, Mat3)> = poses.iter().map(|p| (p.eye, p.optical)).collect();
        let bodies = self.cameras.first().map(|c| c.poses.clone()).unwrap_or_default();
        let mut renderers: Vec<&mut render::Renderer> = self.cameras.iter_mut().map(|c| &mut c.renderer).collect();
        render::Renderer::submit(&mut renderers, &views, &bodies)
    }

    fn collect(&mut self, at: &[usize], images: &mut [Vec<u8>]) -> Result<(), String> {
        for ((camera, &at), rgb) in self.cameras.iter_mut().zip(at).zip(images.iter_mut()) {
            camera.renderer.collect(at, rgb)?;
        }
        Ok(())
    }

    /// Each camera's image from its pose (`poses[i]` for camera i), drawn in one submit.
    pub fn render(&mut self, poses: &[Pose]) -> Result<Vec<Rgb>, String> {
        let at = self.submit(poses)?;
        let mut images = vec![Vec::new(); self.cameras.len()];
        self.collect(&at, &mut images)?;
        Ok(self
            .cameras
            .iter()
            .zip(images)
            .map(|(camera, data)| Rgb { width: camera.lens.pinhole.width, height: camera.lens.pinhole.height, data })
            .collect())
    }

    /// Streaming: start every camera's frame for `poses` and fill `images` (one per camera, reused) with the frames started on the call before; false on the first call.
    /// With `Look::pipelined_rendering` (on by default) a frame is drawn on a thread of its own while the next call
    /// makes the next one ready, and the frames handed back are those started two calls before (one call more
    /// latency; false once more, on the first call drawn so).
    pub fn render_into(&mut self, poses: &[Pose], images: &mut [Vec<u8>]) -> Result<bool, String> {
        if poses.len() != self.cameras.len() {
            return Err(format!("{} poses for {} cameras", poses.len(), self.cameras.len()));
        }
        let views: Vec<(Vec3, Mat3)> = poses.iter().map(|p| (p.eye, p.optical)).collect();
        let bodies = self.cameras.first().map(|c| c.poses.clone()).unwrap_or_default();
        let mut renderers: Vec<&mut render::Renderer> = self.cameras.iter_mut().map(|c| &mut c.renderer).collect();
        render::Renderer::render_all_into(&mut renderers, &views, &bodies, images)
    }

    /// Interpolated to `now`: camera i at camera id i's motion in `timeline`, the bodies at theirs.
    fn views_at(&mut self, timeline: &mut Timeline, now: f64) -> Result<Vec<Pose>, String> {
        let ids: Vec<usize> = (0..self.cameras.len()).collect();
        let (views, bodies) = timeline.views_at(&ids, now)?;
        if let Some(first) = self.cameras.first_mut() {
            first.poses = bodies;
        }
        Ok(views)
    }

    /// `render` at `now`: every id in `timeline` interpolated to it, camera i seen from camera id i.
    pub fn render_at(&mut self, timeline: &mut Timeline, now: f64) -> Result<Vec<Rgb>, String> {
        let views = self.views_at(timeline, now)?;
        self.render(&views)
    }

    /// `render_into` at `now`: every id in `timeline` interpolated to it, camera i seen from camera id i.
    pub fn render_into_at(&mut self, timeline: &mut Timeline, now: f64, images: &mut [Vec<u8>]) -> Result<bool, String> {
        let views = self.views_at(timeline, now)?;
        self.render_into(&views, images)
    }
}

/// A pinhole's depth along its axis turned to distance along each pixel's ray.
fn ray_distance(meters: &mut [f32], p: Pinhole) {
    for (i, m) in meters.iter_mut().enumerate() {
        let (x, y) = (((i % p.width as usize) as f32 - p.cx) / p.fx, ((i / p.width as usize) as f32 - p.cy) / p.fy);
        *m *= (x * x + y * y + 1.0).sqrt();
    }
}

/// A bright color for an id, the same every time (segmentation images).
fn id_color(id: u32) -> [u8; 3] {
    let mut x = id.wrapping_mul(2_654_435_761) ^ 0x9e37_79b9;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2c1b_3c6d);
    x ^= x >> 12;
    let h = (x % 360) as f32 / 60.0;
    let c = 0.95 * 0.75;
    let k = c * (1.0 - (h % 2.0 - 1.0).abs());
    let (r, g, b) = match h as u32 {
        0 => (c, k, 0.0),
        1 => (k, c, 0.0),
        2 => (0.0, c, k),
        3 => (0.0, k, c),
        4 => (k, 0.0, c),
        _ => (c, 0.0, k),
    };
    let m = 0.95 - c;
    [r, g, b].map(|t| ((t + m) * 255.0) as u8)
}
