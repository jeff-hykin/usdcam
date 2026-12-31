//! A camera's lens: a pinhole's intrinsics (OpenCV's convention, pixel centers at whole numbers) and OpenCV's radial and tangential distortion.

use glam::Mat4;
use serde::{Deserialize, Serialize};

/// An ideal pinhole: the image's size in pixels and its intrinsics K, OpenCV's convention (the top-left pixel's center is (0, 0)).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pinhole {
    pub width: u32,
    pub height: u32,
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
}

impl Pinhole {
    /// A centered pinhole `fovy` degrees tall with square pixels.
    pub fn from_fovy(width: u32, height: u32, fovy: f32) -> Pinhole {
        // glam's own cot(fovy / 2), so a centered lens draws as glam's perspective of this field of view.
        let cot = Mat4::perspective_infinite_reverse_rh(fovy.to_radians(), 1.0, 1.0).y_axis.y;
        let half = height as f32 / 2.0;
        // The focal length whose ratio to half the height `projection` computes back to exactly this cot (a few ulps either side of half * cot).
        let mut focal = half * cot;
        for step in [0i32, 1, -1, 2, -2, 3, -3, 4, -4] {
            let tried = f32::from_bits((half * cot).to_bits().wrapping_add_signed(step));
            if tried / half == cot {
                focal = tried;
                break;
            }
        }
        Pinhole {
            width,
            height,
            fx: focal,
            fy: focal,
            cx: (width as f32 - 1.0) / 2.0,
            cy: (height as f32 - 1.0) / 2.0,
        }
    }

    /// Whether it is centered with square pixels, the lens a vertical field of view alone describes.
    fn centered(&self) -> bool {
        self.fx == self.fy
            && self.cx == (self.width as f32 - 1.0) / 2.0
            && self.cy == (self.height as f32 - 1.0) / 2.0
    }

    /// Vertical field of view, degrees.
    pub fn fovy(&self) -> f32 {
        (2.0 * (self.height as f32 / 2.0 / self.fy).atan()).to_degrees()
    }

    /// The GL camera's projection (y up, looking down -z) onto wgpu's clip space, reversed depth with no far plane.
    pub fn projection(&self, near: f32) -> Mat4 {
        let (w, h) = (self.width as f32, self.height as f32);
        if self.centered() {
            // glam's perspective_infinite_reverse_rh, its cot(fovy / 2) the focal length over half the height.
            let f = self.fy / (h / 2.0);
            return Mat4::from_cols(
                glam::Vec4::new(f / (w / h), 0.0, 0.0, 0.0),
                glam::Vec4::new(0.0, f, 0.0, 0.0),
                glam::Vec4::new(0.0, 0.0, 0.0, -1.0),
                glam::Vec4::new(0.0, 0.0, near, 0.0),
            );
        }
        // The rasterizer puts a pixel's center at +0.5, OpenCV at +0.
        let (cx, cy) = (self.cx + 0.5, self.cy + 0.5);
        Mat4::from_cols(
            glam::Vec4::new(2.0 * self.fx / w, 0.0, 0.0, 0.0),
            glam::Vec4::new(0.0, 2.0 * self.fy / h, 0.0, 0.0),
            glam::Vec4::new(1.0 - 2.0 * cx / w, 2.0 * cy / h - 1.0, 0.0, -1.0),
            glam::Vec4::new(0.0, 0.0, near, 0.0),
        )
    }
}

/// A real lens: a pinhole and its distortion coefficients in `model`'s order. Missing ones are 0; none at all (with
/// the standard model) is an ideal pinhole.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lens {
    #[serde(flatten)]
    pub pinhole: Pinhole,
    #[serde(default)]
    pub distortion: Vec<f64>,
    #[serde(default)]
    pub model: DistortionModel,
}

/// The model a lens's distortion coefficients are for, as ROS's CameraInfo names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistortionModel {
    /// OpenCV's standard model (k1, k2, p1, p2, k3, k4, k5, k6): ROS's `plumb_bob` (5) and `rational_polynomial` (8).
    #[default]
    #[serde(alias = "plumb_bob", alias = "rational_polynomial")]
    Standard,
    /// OpenCV's fisheye model (k1, k2, k3, k4: the angle off the axis, θ(1 + k1θ² + k2θ⁴ + k3θ⁶ + k4θ⁸), is the
    /// distance from the center): ROS's `equidistant`, Kannala-Brandt. Drawn through a pinhole, so up to ~150° across
    /// (`MAX_GROWTH`); wider, its edge is left black.
    #[serde(alias = "equidistant", alias = "kannala_brandt")]
    Fisheye,
}

impl DistortionModel {
    /// The model ROS's CameraInfo `distortion_model` names (the standard one for any other).
    pub fn from_ros(name: &str) -> DistortionModel {
        match name {
            "equidistant" | "fisheye" | "kannala_brandt" => DistortionModel::Fisheye,
            _ => DistortionModel::Standard,
        }
    }
}

impl Lens {
    pub fn pinhole(pinhole: Pinhole) -> Lens {
        Lens {
            pinhole,
            distortion: Vec::new(),
            model: DistortionModel::Standard,
        }
    }

    pub fn from_fovy(width: u32, height: u32, fovy: f32) -> Lens {
        Lens::pinhole(Pinhole::from_fovy(width, height, fovy))
    }

    pub fn distorted(&self) -> bool {
        self.model == DistortionModel::Fisheye || self.distortion.iter().any(|&k| k != 0.0)
    }

    fn coefficient(&self, i: usize) -> f64 {
        self.distortion.get(i).copied().unwrap_or(0.0)
    }

    /// The ideal (undistorted) normalized image point whose ray a distorted pixel (u, v) sees: OpenCV's undistortPoints iteration.
    pub fn undistort(&self, u: f64, v: f64) -> (f64, f64) {
        let p = &self.pinhole;
        let (xd, yd) = (
            (u - f64::from(p.cx)) / f64::from(p.fx),
            (v - f64::from(p.cy)) / f64::from(p.fy),
        );
        if self.model == DistortionModel::Fisheye {
            return self.undistort_fisheye(xd, yd);
        }
        let [k1, k2, p1, p2, k3, k4, k5, k6] = std::array::from_fn(|i| self.coefficient(i));
        let (mut x, mut y) = (xd, yd);
        for _ in 0..20 {
            let r2 = x * x + y * y;
            let inverse = (1.0 + ((k6 * r2 + k5) * r2 + k4) * r2) / (1.0 + ((k3 * r2 + k2) * r2 + k1) * r2);
            let dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
            let dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
            x = (xd - dx) * inverse;
            y = (yd - dy) * inverse;
        }
        (x, y)
    }

    /// The direction (in the camera's optical frame: x right, y down, z forward; unit length) a pixel (u, v) sees,
    /// past 90° off the axis too (a fisheye's edge), where `undistort`'s pinhole point does not exist.
    pub fn ray(&self, u: f64, v: f64) -> [f64; 3] {
        let p = &self.pinhole;
        let (xd, yd) = ((u - f64::from(p.cx)) / f64::from(p.fx), (v - f64::from(p.cy)) / f64::from(p.fy));
        if self.model == DistortionModel::Fisheye {
            let distorted = (xd * xd + yd * yd).sqrt();
            if distorted < 1e-12 {
                return [0.0, 0.0, 1.0];
            }
            let theta = self.fisheye_angle(distorted);
            let (s, c) = theta.sin_cos();
            return [s * xd / distorted, s * yd / distorted, c];
        }
        let (x, y) = self.undistort(u, v);
        let n = (x * x + y * y + 1.0).sqrt();
        [x / n, y / n, 1.0 / n]
    }

    /// The fisheye model's angle off the axis whose distorted radius is `distorted` (Newton, as OpenCV's
    /// fisheye::undistortPoints), from 0 to π.
    fn fisheye_angle(&self, distorted: f64) -> f64 {
        let [k1, k2, k3, k4] = std::array::from_fn(|i| self.coefficient(i));
        let mut theta = distorted;
        for _ in 0..20 {
            let t2 = theta * theta;
            let f = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - distorted;
            let slope = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)));
            theta -= f / slope.max(1e-9);
        }
        theta.clamp(0.0, std::f64::consts::PI)
    }

    /// `undistort` for the fisheye model: the angle off the axis whose distorted radius is (xd, yd)'s (Newton, as
    /// OpenCV's fisheye::undistortPoints), then its pinhole point (tan θ along the same direction). Past 90° there is
    /// none: such a pixel's point goes to the pinhole's edge.
    fn undistort_fisheye(&self, xd: f64, yd: f64) -> (f64, f64) {
        let distorted = (xd * xd + yd * yd).sqrt();
        if distorted < 1e-12 {
            return (xd, yd);
        }
        let theta = self.fisheye_angle(distorted).min(std::f64::consts::FRAC_PI_2 - 1e-6);
        let scale = theta.tan() / distorted;
        (xd * scale, yd * scale)
    }
}

/// Where each pixel of a distorted image is found in an ideal pinhole's image drawn at the same focal length: the pinhole to draw and a source point per pixel.
/// A fisheye wider than a pinhole can hold (past ~140° across) is drawn as views along a cube's faces around the
/// camera instead (`faces`), each cropped to what the lens sees of it, side by side in `source`.
#[derive(Debug, Clone)]
pub struct Remap {
    /// The image drawn: the pinhole, or (with `faces`) the faces' atlas (its size; its intrinsics mean nothing).
    pub source: Pinhole,
    /// A wide fisheye's views, empty for one pinhole.
    pub faces: Vec<Face>,
    width: u32,
    height: u32,
    /// Per output pixel (rows top down), its point in `source`'s pixels.
    at: Vec<[f32; 2]>,
}

/// One of a wide fisheye's views (`Remap::faces`): a pinhole looking along a cube face around the camera (a 90°
/// square at the lens's focal length, cropped to the part of it the lens sees).
#[derive(Debug, Clone)]
pub struct Face {
    /// Its optical axes in the camera's optical frame (columns: x right, y down, z forward).
    pub rotation: glam::Mat3,
    pub pinhole: Pinhole,
    /// Its top-left pixel in the atlas (`Remap::source`).
    pub origin: (u32, u32),
}

/// Changes whenever a lens's remap (`Remap::with_face_scale`) would differ, so those kept on disk are made again.
const REMAP_VERSION: u32 = 1;

/// The ideal pinhole drawn is at most this many times the image's size on a side (a fisheye's edge reaches to infinity).
const MAX_GROWTH: f64 = 3.0;

/// Pixels drawn around the part of a face the lens sees: screen-space effects (anti-aliasing, contact shadows) go
/// wrong at a view's edge, which would show as a seam where faces meet.
const FACE_MARGIN: f64 = 8.0;

/// A fisheye seeing farther off its axis than this (radians, ~70°) is drawn as cube faces (`Remap::faces`): one
/// pinhole would grow past `MAX_GROWTH` and leave its edge black.
const WIDEST_PINHOLE: f64 = 1.22;

/// A cube face showing less than this share of a fisheye's pixels is not drawn: its pixels go to the next face over,
/// which reaches past its 90° square to them. A view costs Bevy ~1.3 ms of CPU a frame whatever its size, and the
/// M20's down face showed 138 of 230,400 pixels.
const FOLDED_FACE_SHARE: f64 = 0.03;

/// How far off a face's axis (its forward component, ~75°) it takes a folded face's pixels.
const FOLD_REACH: f64 = 0.25;

impl Remap {
    pub fn new(lens: &Lens) -> Remap {
        Remap::with_face_scale(lens, 1.0)
    }

    /// `new`, a wide fisheye's cube faces drawn at `scale` times the lens's focal length (`Look::fisheye_face_scale`):
    /// a face has the lens's detail at its middle and twice it across at its edges, so below 1 it draws fewer pixels
    /// (0.8: 36% fewer) for a little less detail at the faces' middles.
    pub fn with_face_scale(lens: &Lens, scale: f32) -> Remap {
        // Kept on disk by the lens (a strongly distorted 1080p lens took ~0.2 s and more a camera, every start).
        let file = crate::cache::directory().zip(serde_json::to_vec(&(REMAP_VERSION, lens, scale.to_bits())).ok()).map(|(dir, key)| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            key.hash(&mut h);
            dir.join(format!("{:016x}.remap", h.finish()))
        });
        if let Some(remap) = file.as_deref().and_then(|f| std::fs::read(f).ok()).and_then(|bytes| Remap::unpack(&bytes)) {
            return remap;
        }
        let remap = Remap::made(lens, scale);
        if let Some(file) = file {
            crate::cache::store_file(&file, &remap.pack());
        }
        remap
    }

    /// As bytes (`unpack` reads them back).
    fn pack(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let pinhole = |out: &mut Vec<u8>, p: &Pinhole| {
            out.extend_from_slice(&p.width.to_le_bytes());
            out.extend_from_slice(&p.height.to_le_bytes());
            out.extend_from_slice(bytemuck::cast_slice(&[p.fx, p.fy, p.cx, p.cy]));
        };
        pinhole(&mut out, &self.source);
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        out.extend_from_slice(&(self.faces.len() as u64).to_le_bytes());
        for f in &self.faces {
            out.extend_from_slice(bytemuck::cast_slice(&f.rotation.to_cols_array()));
            pinhole(&mut out, &f.pinhole);
            out.extend_from_slice(&f.origin.0.to_le_bytes());
            out.extend_from_slice(&f.origin.1.to_le_bytes());
        }
        out.extend_from_slice(&(self.at.len() as u64).to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&self.at));
        out
    }

    /// `pack`'s bytes back, None when they are not whole.
    fn unpack(bytes: &[u8]) -> Option<Remap> {
        let mut r = crate::cache::Unpack::new(bytes);
        let pinhole = |r: &mut crate::cache::Unpack| Some(Pinhole { width: r.u32()?, height: r.u32()?, fx: r.f32()?, fy: r.f32()?, cx: r.f32()?, cy: r.f32()? });
        let source = pinhole(&mut r)?;
        let (width, height) = (r.u32()?, r.u32()?);
        let faces = (0..r.len()?)
            .map(|_| {
                let rotation = glam::Mat3::from_cols_slice(&r.items::<f32>(9)?);
                Some(Face { rotation, pinhole: pinhole(&mut r)?, origin: (r.u32()?, r.u32()?) })
            })
            .collect::<Option<Vec<_>>>()?;
        let n = r.len()?;
        let at = r.items::<[f32; 2]>(n)?;
        (r.done() && at.len() == width as usize * height as usize).then_some(Remap { source, faces, width, height, at })
    }

    /// `with_face_scale`, made.
    fn made(lens: &Lens, scale: f32) -> Remap {
        if lens.model == DistortionModel::Fisheye {
            let p = &lens.pinhole;
            let corners = [(0.0, 0.0), (f64::from(p.width), 0.0), (0.0, f64::from(p.height)), (f64::from(p.width), f64::from(p.height))];
            let widest = corners.iter().map(|&(u, v)| lens.ray(u, v)[2].clamp(-1.0, 1.0).acos()).fold(0.0, f64::max);
            if widest > WIDEST_PINHOLE {
                return Remap::faces_turned(lens, glam::Mat3::IDENTITY, scale.clamp(0.1, 4.0));
            }
        }
        let p = lens.pinhole;
        let (w, h) = (p.width as usize, p.height as usize);
        // Rows on their own threads (a 1080p lens was ~0.2 s a camera on one).
        use rayon::prelude::*;
        let ideal: Vec<(f64, f64)> = (0..h).into_par_iter().flat_map_iter(|v| (0..w).map(move |u| lens.undistort(u as f64, v as f64))).collect();
        let (mut low, mut high) = ([f64::MAX; 2], [f64::MIN; 2]);
        for &(x, y) in &ideal {
            low = [low[0].min(x), low[1].min(y)];
            high = [high[0].max(x), high[1].max(y)];
        }
        let (fx, fy) = (f64::from(p.fx), f64::from(p.fy));
        // The pinhole's pixels span what the lens sees, a pixel of margin around for the bilinear lookups.
        let reach = |low: f64, high: f64, focal: f64, size: usize| {
            let limit = MAX_GROWTH * size as f64 / focal / 2.0;
            (low.max(-limit), high.min(limit))
        };
        let (lx, hx) = reach(low[0], high[0], fx, w);
        let (ly, hy) = reach(low[1], high[1], fy, h);
        let source = Pinhole {
            width: ((hx - lx) * fx).ceil() as u32 + 3,
            height: ((hy - ly) * fy).ceil() as u32 + 3,
            fx: p.fx,
            fy: p.fy,
            cx: (-lx * fx + 1.0) as f32,
            cy: (-ly * fy + 1.0) as f32,
        };
        let at = ideal
            .into_iter()
            .map(|(x, y)| {
                [
                    (f64::from(source.cx) + fx * x) as f32,
                    (f64::from(source.cy) + fy * y) as f32,
                ]
            })
            .collect();
        Remap {
            source,
            faces: Vec::new(),
            width: p.width,
            height: p.height,
            at,
        }
    }

    /// `new` for a wide fisheye: each pixel's ray to the cube face it leaves through, each face that any pixel sees
    /// cropped to their bounds (a pixel of margin around), the faces packed in rows into one atlas.
    /// `faces` with the cube turned by `turn` (in the camera's frame) before its faces are fitted to the lens, and
    /// drawn at `scale` times its focal length.
    fn faces_turned(lens: &Lens, turn: glam::Mat3, scale: f32) -> Remap {
        let p = lens.pinhole;
        let (w, h) = (p.width as usize, p.height as usize);
        let (fx, fy) = (f64::from(p.fx * scale), f64::from(p.fy * scale));
        // The faces' axes in the camera's frame: front, right, left, down, up, back.
        let v = |x: f32, y: f32, z: f32| glam::Vec3::new(x, y, z);
        let rotations = [
            glam::Mat3::IDENTITY,
            glam::Mat3::from_cols(v(0., 0., -1.), v(0., 1., 0.), v(1., 0., 0.)),
            glam::Mat3::from_cols(v(0., 0., 1.), v(0., 1., 0.), v(-1., 0., 0.)),
            glam::Mat3::from_cols(v(1., 0., 0.), v(0., 0., -1.), v(0., 1., 0.)),
            glam::Mat3::from_cols(v(1., 0., 0.), v(0., 0., 1.), v(0., -1., 0.)),
            glam::Mat3::from_cols(v(-1., 0., 0.), v(0., 1., 0.), v(0., 0., -1.)),
        ]
        .map(|r| turn * r);
        // Each pixel's ray, and the face it leaves the cube through.
        let rays: Vec<glam::DVec3> = (0..h).flat_map(|v| (0..w).map(move |u| (u, v))).map(|(u, v)| glam::DVec3::from_array(lens.ray(u as f64, v as f64))).collect();
        let facing = |k: usize, d: glam::DVec3| rotations[k].z_axis.as_dvec3().dot(d);
        let nearest = |d: glam::DVec3, among: &[bool; 6]| (0..6).filter(|&k| among[k]).max_by(|&a, &b| facing(a, d).total_cmp(&facing(b, d)));
        let mut count = [0usize; 6];
        for &d in &rays {
            if let Some(k) = nearest(d, &[true; 6]) {
                count[k] += 1;
            }
        }
        // The faces drawn: those showing enough of the image, and any whose pixels no other reaches.
        let mut drawn = count.map(|n| n as f64 >= FOLDED_FACE_SHARE * (w * h) as f64);
        for k in 0..6 {
            if count[k] > 0 && !drawn[k] {
                let reached = rays.iter().filter(|&&d| nearest(d, &[true; 6]) == Some(k)).all(|&d| nearest(d, &drawn).is_some_and(|j| facing(j, d) > FOLD_REACH));
                drawn[k] = !reached;
            }
        }
        // Each pixel's face and its point in that face's whole 90° square (the square's center at (fx, fy)).
        let mut hits: Vec<(usize, f64, f64)> = Vec::with_capacity(w * h);
        let mut bounds = [[f64::MAX, f64::MAX, f64::MIN, f64::MIN]; 6];
        for &d in &rays {
            {
                let k = nearest(d, &drawn).unwrap_or(0);
                let local = rotations[k].as_dmat3().transpose() * d;
                let (x, y) = (fx + fx * local.x / local.z, fy + fy * local.y / local.z);
                let b = &mut bounds[k];
                *b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
                hits.push((k, x, y));
            }
        }
        // The faces seen, each its bounds' pixels (and `FACE_MARGIN` around), in rows no wider
        // than the widest face twice over.
        let seen: Vec<usize> = (0..6).filter(|&k| bounds[k][0] <= bounds[k][2]).collect();
        let crop = |k: usize| {
            let b = bounds[k];
            // Past the face's 90° square too: a pixel on its edge needs its margin (the next face's view starts there).
            let (x0, y0) = ((b[0] - FACE_MARGIN).floor(), (b[1] - FACE_MARGIN).floor());
            let (x1, y1) = ((b[2] + FACE_MARGIN).ceil(), (b[3] + FACE_MARGIN).ceil());
            (x0, y0, ((x1 - x0) as u32).max(1), ((y1 - y0) as u32).max(1))
        };
        let row_width = seen.iter().map(|&k| crop(k).2).max().unwrap_or(1) * 2;
        let (mut x, mut y, mut row, mut width) = (0u32, 0u32, 0u32, 0u32);
        let mut faces: Vec<Face> = Vec::new();
        let mut placed = [None; 6];
        for &k in &seen {
            let (x0, y0, cw, ch) = crop(k);
            if x > 0 && x + cw > row_width {
                (x, y, row) = (0, y + row, 0);
            }
            placed[k] = Some((faces.len(), x, y, x0, y0));
            faces.push(Face {
                rotation: rotations[k],
                pinhole: Pinhole { width: cw, height: ch, fx: fx as f32, fy: fy as f32, cx: (fx - x0) as f32, cy: (fy - y0) as f32 },
                origin: (x, y),
            });
            x += cw;
            width = width.max(x);
            row = row.max(ch);
        }
        let height = y + row;
        let at = hits
            .into_iter()
            .map(|(k, fx_, fy_)| match placed[k] {
                Some((_, ox, oy, x0, y0)) => [(f64::from(ox) + fx_ - x0) as f32, (f64::from(oy) + fy_ - y0) as f32],
                None => [0.0, 0.0],
            })
            .collect();
        Remap {
            source: Pinhole { width: width.max(1), height: height.max(1), fx: p.fx, fy: p.fy, cx: 0.0, cy: 0.0 },
            faces,
            width: p.width,
            height: p.height,
            at,
        }
    }

    /// An image of `channels` bytes per pixel drawn through `source`, as the distorted lens sees it (bilinear).
    pub fn bytes(&self, image: &[u8], channels: usize) -> Vec<u8> {
        let (sw, sh) = (self.source.width as usize, self.source.height as usize);
        let mut out = Vec::with_capacity(self.at.len() * channels);
        for &[u, v] in &self.at {
            let (u, v) = (
                u.clamp(0.0, (sw - 1) as f32),
                v.clamp(0.0, (sh - 1) as f32),
            );
            let (u0, v0) = (u.floor() as usize, v.floor() as usize);
            let (u1, v1) = ((u0 + 1).min(sw - 1), (v0 + 1).min(sh - 1));
            let (a, b) = (u - u0 as f32, v - v0 as f32);
            for c in 0..channels {
                let at = |x: usize, y: usize| f32::from(image[(y * sw + x) * channels + c]);
                let top = at(u0, v0) * (1.0 - a) + at(u1, v0) * a;
                let bottom = at(u0, v1) * (1.0 - a) + at(u1, v1) * a;
                out.push((top * (1.0 - b) + bottom * b).round() as u8);
            }
        }
        out
    }

    /// A per-pixel value drawn through `source`, the nearest pixel's (depth and ids do not blend).
    pub fn nearest<T: Copy>(&self, image: &[T]) -> Vec<T> {
        let (sw, sh) = (self.source.width as usize, self.source.height as usize);
        self.at
            .iter()
            .map(|&[u, v]| {
                let x = (u.round().max(0.0) as usize).min(sw - 1);
                let y = (v.round().max(0.0) as usize).min(sh - 1);
                image[y * sw + x]
            })
            .collect()
    }

    /// Per output pixel (rows top down), its point in `source`'s pixels.
    pub fn points(&self) -> &[[f32; 2]] {
        &self.at
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

#[cfg(test)]
mod fisheye_tests {
    use super::*;

    #[test]
    fn a_fisheye_pixel_sees_the_ray_its_angle_says() {
        let (k1, k2, k3, k4) = (0.05, -0.01, 0.002, 0.0005);
        let lens = Lens { pinhole: Pinhole { width: 800, height: 600, fx: 300.0, fy: 280.0, cx: 401.0, cy: 299.0 }, distortion: vec![k1, k2, k3, k4], model: DistortionModel::Fisheye };
        for theta in [0.05f64, 0.4, 0.9, 1.3] {
            for phi in [0.0f64, 1.0, 2.5, -2.0] {
                let t2 = theta * theta;
                let radius = theta * (1.0 + k1 * t2 + k2 * t2 * t2 + k3 * t2 * t2 * t2 + k4 * t2 * t2 * t2 * t2);
                let (u, v) = (401.0 + 300.0 * radius * phi.cos(), 299.0 + 280.0 * radius * phi.sin());
                let (x, y) = lens.undistort(u, v);
                let (ex, ey) = (theta.tan() * phi.cos(), theta.tan() * phi.sin());
                assert!((x - ex).abs() < 1e-6 * ex.abs().max(1.0) && (y - ey).abs() < 1e-6 * ey.abs().max(1.0), "θ {theta} φ {phi}: ({x}, {y}) vs ({ex}, {ey})");
            }
        }
        // Past 90° off the axis a ray points backward.
        let wide = Lens { pinhole: Pinhole { width: 1920, height: 1080, fx: 500.0, fy: 500.0, cx: 960.0, cy: 540.0 }, distortion: vec![0.0; 4], model: DistortionModel::Fisheye };
        let theta = 1.9f64;
        let d = wide.ray(960.0 + 500.0 * theta, 540.0);
        assert!((d[0] - theta.sin()).abs() < 1e-6 && (d[2] - theta.cos()).abs() < 1e-6, "{d:?}");
        // So it is drawn as faces, every pixel landing inside the face it looks through.
        let remap = Remap::new(&wide);
        assert!(remap.faces.len() >= 3, "{} faces", remap.faces.len());
        for &[u, v] in &remap.at {
            let inside = remap.faces.iter().any(|f| {
                let (x, y) = (u - f.origin.0 as f32, v - f.origin.1 as f32);
                x >= 0.0 && y >= 0.0 && x <= f.pinhole.width as f32 - 1.0 && y <= f.pinhole.height as f32 - 1.0
            });
            assert!(inside, "({u}, {v}) in no face");
        }
        // ROS's name for it.
        assert_eq!(DistortionModel::from_ros("equidistant"), DistortionModel::Fisheye);
        let parsed: Lens = serde_json::from_str(r#"{"width":8,"height":6,"fx":3,"fy":3,"cx":4,"cy":3,"distortion":[0.1],"model":"equidistant"}"#).unwrap();
        assert_eq!(parsed.model, DistortionModel::Fisheye);
    }

    #[test]
    fn a_lens_remap_reads_back_as_made() {
        let wide = Lens { pinhole: Pinhole { width: 320, height: 240, fx: 80.0, fy: 80.0, cx: 160.0, cy: 120.0 }, distortion: vec![0.0; 4], model: DistortionModel::Fisheye };
        let plumb = Lens { pinhole: Pinhole { width: 320, height: 240, fx: 200.0, fy: 190.0, cx: 161.0, cy: 119.0 }, distortion: vec![-0.2, 0.05, 0.001, 0.0005, -0.01], model: Default::default() };
        for lens in [wide, plumb] {
            let made = Remap::made(&lens, 1.0);
            let back = Remap::unpack(&made.pack()).expect("reads back");
            assert_eq!(format!("{made:?}"), format!("{back:?}"));
            assert!(Remap::unpack(&made.pack()[..20]).is_none());
        }
    }

    #[test]
    fn the_m20s_fisheyes_draw_no_sliver_faces() {
        // Its front and rear lenses (data/camera_calib): their down and up faces showed a few hundred pixels each.
        let front = Lens { pinhole: Pinhole { width: 1920, height: 1080, fx: 727.1022, fy: 753.5697, cx: 809.5423, cy: 579.826 }, distortion: vec![-0.07256116, 0.0112633, 0.0, 0.0], model: DistortionModel::Fisheye };
        let rear = Lens { pinhole: Pinhole { width: 1920, height: 1080, fx: 707.4196, fy: 708.0744, cx: 929.4776, cy: 576.2349 }, distortion: vec![0.04156769, -0.01627777, 0.0, 0.0], model: DistortionModel::Fisheye };
        for lens in [front, rear] {
            let remap = Remap::new(&lens);
            assert_eq!(remap.faces.len(), 3, "{:?}", remap.faces.iter().map(|f| (f.pinhole.width, f.pinhole.height)).collect::<Vec<_>>());
            // Every pixel still inside the face it is drawn by, and that face looking its way.
            for (&[u, v], i) in remap.at.iter().zip(0..) {
                let face = remap.faces.iter().find(|f| {
                    let (x, y) = (u - f.origin.0 as f32, v - f.origin.1 as f32);
                    x >= 0.0 && y >= 0.0 && x <= f.pinhole.width as f32 - 1.0 && y <= f.pinhole.height as f32 - 1.0
                });
                let Some(face) = face else { panic!("({u}, {v}) in no face") };
                let d = glam::DVec3::from_array(lens.ray((i % 1920) as f64, (i / 1920) as f64));
                assert!(face.rotation.z_axis.as_dvec3().dot(d) > FOLD_REACH, "pixel {i} drawn by a face looking away");
            }
        }
    }

    #[test]
    #[ignore]
    fn turned_cubes_for_the_m20() {
        let front = Lens { pinhole: Pinhole { width: 1920, height: 1080, fx: 727.1022, fy: 753.5697, cx: 809.5423, cy: 579.826 }, distortion: vec![-0.07256116, 0.0112633, 0.0, 0.0], model: DistortionModel::Fisheye };
        for yaw in (-50..=50).step_by(5) {
            for pitch in [-15, 0, 15] {
                let turn = glam::Mat3::from_rotation_y((yaw as f32).to_radians()) * glam::Mat3::from_rotation_x((pitch as f32).to_radians());
                let r = Remap::faces_turned(&front, turn, 1.0);
                let pixels: u32 = r.faces.iter().map(|f| f.pinhole.width * f.pinhole.height).sum();
                println!("yaw {yaw:4} pitch {pitch:4}: {} views, {:.2} M pixels", r.faces.len(), pixels as f64 / 1e6);
            }
        }
    }
}
