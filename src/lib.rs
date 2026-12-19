//! usdcam: render a USD stage from a camera pose with wgpu, offscreen (Metal, Vulkan, GL; Mesa's lavapipe without a GPU). RGB, depth and per-pixel body ids, through a pinhole or an OpenCV-distorted lens.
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
pub mod cache;
pub mod lens;
pub mod look;
pub mod lut;
pub mod probe;
pub mod render;
pub mod scene;

pub use lens::{Lens, Pinhole};
pub use look::{Headlight, Look, ToneMap};
pub use lut::Agx;
pub use scene::{Scene, Style};

use glam::{Mat3, Mat4, Vec3};

/// A loaded stage: its drawn gprims, materials, lights and RenderSettings, ready to draw from any number of cameras.
pub struct Stage {
    pub scene: Scene,
    pub style: Style,
}

impl Stage {
    /// Compose and read the stage at `path` (its sublayers, references, payloads and variants), as `look` (textures, sun strength) and `style` draw it; from the cache (see `cache`) when no layer changed since.
    pub fn open(path: impl AsRef<Path>, look: &Look, style: &Style) -> Result<Stage, String> {
        let path = path.as_ref().to_string_lossy().into_owned();
        let scene = cache::load(&path, &|_| None, "", look.textures, look.sun_strength, style)?;
        Ok(Stage {
            scene,
            style: style.clone(),
        })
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

/// Per pixel (rows top down) the distance along the optical axis in meters (0 where nothing is), and the body id of what is there (0 for the stage's own gprims).
pub struct Depth {
    pub width: u32,
    pub height: u32,
    pub meters: Vec<f32>,
    pub bodies: Vec<u32>,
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
    /// The ideal pinhole drawn and how it maps to a distorted lens's pixels.
    remap: Option<lens::Remap>,
    poses: HashMap<usize, Mat4>,
}

impl<'s> Camera<'s> {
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
        let remap = lens.distorted().then(|| lens::Remap::new(&lens));
        let drawn = remap.as_ref().map_or(lens.pinhole, |r| r.source);
        let options = look.options(&stage.scene, drawn, &stage.style);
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
            remap,
            poses: HashMap::new(),
        })
    }

    pub fn lens(&self) -> &Lens {
        &self.lens
    }

    /// The GPU adapter it draws on.
    pub fn adapter(&self) -> &wgpu::AdapterInfo {
        &self.renderer.adapter
    }

    pub fn render(&mut self, pose: &Pose) -> Result<Rgb, String> {
        let rgb = self.renderer.render(pose.eye, pose.optical, &self.poses)?;
        let p = self.lens.pinhole;
        let data = match &self.remap {
            Some(remap) => remap.bytes(&rgb, 3),
            None => rgb,
        };
        Ok(Rgb {
            width: p.width,
            height: p.height,
            data,
        })
    }

    pub fn render_depth(&mut self, pose: &Pose) -> Result<Depth, String> {
        let probe = match &mut self.probe {
            Some(probe) => probe,
            None => {
                let drawn = self.remap.as_ref().map_or(self.lens.pinhole, |r| r.source);
                self.probe
                    .insert(probe::Probe::new(&self.stage.scene, drawn, self.look.near)?)
            }
        };
        let (meters, bodies) = probe.render(pose.eye, pose.optical)?;
        let p = self.lens.pinhole;
        let (meters, bodies) = match &self.remap {
            Some(remap) => (remap.nearest(&meters), remap.nearest(&bodies)),
            None => (meters, bodies),
        };
        Ok(Depth {
            width: p.width,
            height: p.height,
            meters,
            bodies,
        })
    }
}
