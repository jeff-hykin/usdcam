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

    /// `undistort` for the fisheye model: the angle off the axis whose distorted radius is (xd, yd)'s (Newton, as
    /// OpenCV's fisheye::undistortPoints), then its pinhole point (tan θ along the same direction). Past 90° there is
    /// none: such a pixel's point goes to the pinhole's edge.
    fn undistort_fisheye(&self, xd: f64, yd: f64) -> (f64, f64) {
        let [k1, k2, k3, k4] = std::array::from_fn(|i| self.coefficient(i));
        let distorted = (xd * xd + yd * yd).sqrt();
        if distorted < 1e-12 {
            return (xd, yd);
        }
        let mut theta = distorted;
        for _ in 0..20 {
            let t2 = theta * theta;
            let f = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - distorted;
            let slope = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)));
            theta -= f / slope.max(1e-9);
        }
        let theta = theta.clamp(0.0, std::f64::consts::FRAC_PI_2 - 1e-6);
        let scale = theta.tan() / distorted;
        (xd * scale, yd * scale)
    }
}

/// Where each pixel of a distorted image is found in an ideal pinhole's image drawn at the same focal length: the pinhole to draw and a source point per pixel.
#[derive(Debug, Clone)]
pub struct Remap {
    pub source: Pinhole,
    width: u32,
    height: u32,
    /// Per output pixel (rows top down), its point in `source`'s pixels.
    at: Vec<[f32; 2]>,
}

/// The ideal pinhole drawn is at most this many times the image's size on a side (a fisheye's edge reaches to infinity).
const MAX_GROWTH: f64 = 3.0;

impl Remap {
    pub fn new(lens: &Lens) -> Remap {
        let p = lens.pinhole;
        let (w, h) = (p.width as usize, p.height as usize);
        let mut ideal = Vec::with_capacity(w * h);
        let (mut low, mut high) = ([f64::MAX; 2], [f64::MIN; 2]);
        for v in 0..h {
            for u in 0..w {
                let (x, y) = lens.undistort(u as f64, v as f64);
                low = [low[0].min(x), low[1].min(y)];
                high = [high[0].max(x), high[1].max(y)];
                ideal.push((x, y));
            }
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
        // ROS's name for it.
        assert_eq!(DistortionModel::from_ros("equidistant"), DistortionModel::Fisheye);
        let parsed: Lens = serde_json::from_str(r#"{"width":8,"height":6,"fx":3,"fy":3,"cx":4,"cy":3,"distortion":[0.1],"model":"equidistant"}"#).unwrap();
        assert_eq!(parsed.model, DistortionModel::Fisheye);
    }
}
