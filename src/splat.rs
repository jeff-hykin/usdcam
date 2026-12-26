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

//! 3D Gaussian splats (Kerbl et al. 2023): read from the 3DGS .ply layout or a USD `ParticleField3DGaussianSplat` (see `scene`), with the reference math a renderer of them follows (EWA projection, spherical-harmonic color).

use std::path::Path;
use std::sync::Arc;

use glam::{Mat3, Mat4, Quat, Vec3};

/// The splats of one cloud, in its own frame, as the 3DGS paper defines them (activations applied: linear scales and opacities).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Splats {
    pub positions: Vec<[f32; 3]>,
    /// Unit quaternions, (w, x, y, z).
    pub rotations: Vec<[f32; 4]>,
    /// Standard deviations along the rotated axes, meters.
    pub scales: Vec<[f32; 3]>,
    /// In [0, 1].
    pub opacities: Vec<f32>,
    /// The spherical harmonics' degree (0 to 3), the same for every splat.
    pub degree: u32,
    /// Per splat, (degree + 1)² RGB coefficients in the usual order (l, then m from -l to l), as 3DGS stores them: the color is 0.5 plus their sum over the bases.
    pub sh: Vec<[f32; 3]>,
}

impl Splats {
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Coefficients per splat.
    pub fn coefficients(&self) -> usize {
        ((self.degree + 1) * (self.degree + 1)) as usize
    }

    /// Read a 3DGS .ply (binary little-endian; `x y z`, `f_dc_*`, `f_rest_*`, `opacity` as a logit, `scale_*` as logs, `rot_*` real first), as the reference implementation writes it.
    pub fn read_ply(path: impl AsRef<Path>) -> Result<Splats, String> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Splats::parse_ply(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// `read_ply` on a file's bytes.
    pub fn parse_ply(bytes: &[u8]) -> Result<Splats, String> {
        let end = b"end_header\n";
        let header_end = bytes
            .windows(end.len())
            .position(|w| w == end)
            .ok_or("no end_header")?
            + end.len();
        let header = std::str::from_utf8(&bytes[..header_end]).map_err(|_| "a header that is not text")?;
        let mut count = None;
        let mut format = None;
        // (name, type) of the vertex element's properties, in order.
        let mut properties: Vec<(String, String)> = Vec::new();
        let mut in_vertex = false;
        for line in header.lines() {
            let words: Vec<&str> = line.split_whitespace().collect();
            match words.as_slice() {
                ["format", f, ..] => format = Some(f.to_string()),
                ["element", name, n] => {
                    if count.is_some() && in_vertex {
                        // Elements after the vertices do not move them.
                        in_vertex = false;
                        continue;
                    }
                    if *name != "vertex" {
                        return Err(format!("a '{name}' element before the vertices"));
                    }
                    in_vertex = true;
                    count = Some(n.parse::<usize>().map_err(|_| "a vertex count that is not a number")?);
                }
                ["property", "list", ..] if in_vertex => return Err("a list property on the vertices".into()),
                ["property", kind, name] if in_vertex => properties.push((name.to_string(), kind.to_string())),
                _ => {}
            }
        }
        if format.as_deref() != Some("binary_little_endian") {
            return Err(format!("{} .ply: only binary_little_endian is read", format.unwrap_or_default()));
        }
        let count = count.ok_or("no vertex element")?;
        let size_of = |kind: &str| -> Result<usize, String> {
            Ok(match kind {
                "char" | "uchar" | "int8" | "uint8" => 1,
                "short" | "ushort" | "int16" | "uint16" => 2,
                "int" | "uint" | "float" | "int32" | "uint32" | "float32" => 4,
                "double" | "float64" => 8,
                other => return Err(format!("a property of type {other}")),
            })
        };
        let mut offsets = std::collections::HashMap::new();
        let mut stride = 0;
        for (name, kind) in &properties {
            offsets.insert(name.as_str(), (stride, kind.as_str()));
            stride += size_of(kind)?;
        }
        let data = bytes
            .get(header_end..header_end + count * stride)
            .ok_or(format!("{count} vertices of {stride} bytes, but the file is shorter"))?;
        let read = |row: &[u8], name: &str| -> Option<f32> {
            let &(at, kind) = offsets.get(name)?;
            let b = &row[at..];
            Some(match kind {
                "float" | "float32" => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                "double" | "float64" => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32,
                "uchar" | "uint8" => f32::from(b[0]),
                "char" | "int8" => f32::from(b[0] as i8),
                "short" | "int16" => f32::from(i16::from_le_bytes([b[0], b[1]])),
                "ushort" | "uint16" => f32::from(u16::from_le_bytes([b[0], b[1]])),
                "int" | "int32" => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
                _ => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            })
        };
        for needed in ["x", "y", "z"] {
            if !offsets.contains_key(needed) {
                return Err(format!("no '{needed}' property"));
            }
        }
        let rest = (0..).take_while(|i| offsets.contains_key(format!("f_rest_{i}").as_str())).count();
        let degree = match rest {
            0 => 0,
            9 => 1,
            24 => 2,
            45 => 3,
            n => return Err(format!("{n} f_rest coefficients (9, 24 or 45 make degree 1, 2 or 3)")),
        };
        let per = ((degree + 1) * (degree + 1)) as usize;
        let rest_names: Vec<String> = (0..rest).map(|i| format!("f_rest_{i}")).collect();
        let mut splats = Splats {
            positions: Vec::with_capacity(count),
            rotations: Vec::with_capacity(count),
            scales: Vec::with_capacity(count),
            opacities: Vec::with_capacity(count),
            degree,
            sh: Vec::with_capacity(count * per),
        };
        let has_dc = offsets.contains_key("f_dc_0");
        for row in data.chunks_exact(stride) {
            let get = |name: &str, fallback: f32| read(row, name).unwrap_or(fallback);
            splats.positions.push([get("x", 0.0), get("y", 0.0), get("z", 0.0)]);
            let q = Quat::from_xyzw(get("rot_1", 0.0), get("rot_2", 0.0), get("rot_3", 0.0), get("rot_0", 1.0));
            let q = if q.length_squared() > 0.0 { q.normalize() } else { Quat::IDENTITY };
            splats.rotations.push([q.w, q.x, q.y, q.z]);
            splats.scales.push([get("scale_0", 0.0).exp(), get("scale_1", 0.0).exp(), get("scale_2", 0.0).exp()]);
            let logit = read(row, "opacity");
            splats.opacities.push(logit.map_or(1.0, |l| 1.0 / (1.0 + (-l).exp())));
            splats.sh.push(if has_dc { [get("f_dc_0", 0.0), get("f_dc_1", 0.0), get("f_dc_2", 0.0)] } else { [0.0; 3] });
            // f_rest is channel-major: every red coefficient, then green, then blue.
            let others = per - 1;
            for k in 0..others {
                splats.sh.push([
                    get(&rest_names[k], 0.0),
                    get(&rest_names[others + k], 0.0),
                    get(&rest_names[2 * others + k], 0.0),
                ]);
            }
        }
        Ok(splats)
    }

    /// Read a splat file by its extension: a 3DGS .ply (`read_ply`) or an antimatter15 .splat (`parse_splat`).
    pub fn read(path: impl AsRef<Path>) -> Result<Splats, String> {
        let path = path.as_ref();
        if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("splat")) {
            return Splats::read_ply(path);
        }
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Splats::parse_splat(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// An antimatter15 .splat's bytes: 32 per splat, position (3 f32), linear scale (3 f32), sRGB color and opacity
    /// (4 u8, color = 0.5 + C0 * f_dc as 3DGS's degree 0), rotation (4 u8, w x y z, each 128 + 128 * q).
    pub fn parse_splat(bytes: &[u8]) -> Result<Splats, String> {
        if bytes.len() % 32 != 0 {
            return Err(format!("{} bytes is not a whole number of 32-byte splats", bytes.len()));
        }
        let f32_at = |b: &[u8], i: usize| f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let mut splats = Splats { degree: 0, ..Default::default() };
        for b in bytes.chunks_exact(32) {
            splats.positions.push([f32_at(b, 0), f32_at(b, 4), f32_at(b, 8)]);
            splats.scales.push([f32_at(b, 12), f32_at(b, 16), f32_at(b, 20)]);
            splats.sh.push([0, 1, 2].map(|c| (b[24 + c] as f32 / 255.0 - 0.5) / SH_C0));
            splats.opacities.push(b[27] as f32 / 255.0);
            let q = Quat::from_xyzw(b[29] as f32 - 128.0, b[30] as f32 - 128.0, b[31] as f32 - 128.0, b[28] as f32 - 128.0);
            let q = if q.length_squared() > 0.0 { q.normalize() } else { Quat::IDENTITY };
            splats.rotations.push([q.w, q.x, q.y, q.z]);
        }
        Ok(splats)
    }

    /// Write them as a 3DGS .ply (the inverse of `read_ply`).
    pub fn write_ply(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let path = path.as_ref();
        let per = self.coefficients();
        let mut header = format!("ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\n", self.len());
        for i in 0..3 {
            header += &format!("property float f_dc_{i}\n");
        }
        for i in 0..3 * (per - 1) {
            header += &format!("property float f_rest_{i}\n");
        }
        header += "property float opacity\n";
        for i in 0..3 {
            header += &format!("property float scale_{i}\n");
        }
        for i in 0..4 {
            header += &format!("property float rot_{i}\n");
        }
        header += "end_header\n";
        let mut out = header.into_bytes();
        for i in 0..self.len() {
            let mut row: Vec<f32> = self.positions[i].to_vec();
            let sh = &self.sh[i * per..(i + 1) * per];
            row.extend(sh[0]);
            for c in 0..3 {
                row.extend(sh[1..].iter().map(|k| k[c]));
            }
            let o = self.opacities[i].clamp(1e-7, 1.0 - 1e-7);
            row.push((o / (1.0 - o)).ln());
            row.extend(self.scales[i].map(f32::ln));
            row.extend(self.rotations[i]);
            out.extend(row.iter().flat_map(|v| v.to_le_bytes()));
        }
        std::fs::write(path, out).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// A splat's 3D covariance, R S Sᵀ Rᵀ, after `linear` (a cloud's frame).
    pub fn covariance(&self, i: usize, linear: Mat3) -> Mat3 {
        let [w, x, y, z] = self.rotations[i];
        let m = linear * Mat3::from_quat(Quat::from_xyzw(x, y, z, w).normalize()) * Mat3::from_diagonal(Vec3::from(self.scales[i]));
        m * m.transpose()
    }
}

/// A cloud placed in the stage: its splats (in their own frame) and the frame's world transform.
#[derive(Clone, Debug)]
pub struct SplatCloud {
    pub splats: Arc<Splats>,
    pub transform: Mat4,
    /// The .ply it was read from, None when it came inline in the USD.
    pub file: Option<String>,
}

/// The degree-0 spherical-harmonic basis, a constant.
pub const SH_C0: f32 = 0.282_094_8;

/// The 3DGS spherical-harmonic bases (Sloan's real SH with the reference implementation's signs) up to degree 3 along unit `d`.
pub fn sh_bases(d: Vec3) -> [f32; 16] {
    let (x, y, z) = (d.x, d.y, d.z);
    let (xx, yy, zz) = (x * x, y * y, z * z);
    const C1: f32 = 0.488_602_5;
    const C2: [f32; 5] = [1.092_548_4, -1.092_548_4, 0.315_391_57, -1.092_548_4, 0.546_274_2];
    const C3: [f32; 7] = [-0.590_043_6, 2.890_611_4, -0.457_045_8, 0.373_176_33, -0.457_045_8, 1.445_305_7, -0.590_043_6];
    [
        SH_C0,
        -C1 * y,
        C1 * z,
        -C1 * x,
        C2[0] * x * y,
        C2[1] * y * z,
        C2[2] * (2.0 * zz - xx - yy),
        C2[3] * x * z,
        C2[4] * (xx - yy),
        C3[0] * y * (3.0 * xx - yy),
        C3[1] * x * y * z,
        C3[2] * y * (4.0 * zz - xx - yy),
        C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
        C3[4] * x * (4.0 * zz - xx - yy),
        C3[5] * z * (xx - yy),
        C3[6] * x * (xx - 3.0 * yy),
    ]
}

/// A splat's color seen along `d` (from the eye to it, in its cloud's frame): 0.5 plus its coefficients over the bases, no lower than 0.
pub fn sh_color(coefficients: &[[f32; 3]], d: Vec3) -> Vec3 {
    let bases = sh_bases(d.normalize_or(Vec3::Z));
    let sum = coefficients.iter().zip(bases).fold(Vec3::ZERO, |sum, (c, b)| sum + Vec3::from(*c) * b);
    (sum + Vec3::splat(0.5)).max(Vec3::ZERO)
}

/// The low-pass gsplat and the reference rasterizer add to every projected covariance, px².
pub const LOW_PASS: f32 = 0.3;

/// EWA splatting: a 3D covariance (world) seen by a pinhole at `eye` with optical axes `optical` (x right, y down, z forward), as a 2D covariance in pixels (the low-pass added), its center in OpenCV pixels and its depth. The Jacobian is taken at the center clamped a little past the image (as gsplat does), so splats far off to the side do not smear across it.
pub fn project(
    center: Vec3,
    covariance: Mat3,
    eye: Vec3,
    optical: Mat3,
    lens: &crate::lens::Pinhole,
) -> ([f32; 3], [f32; 2], f32) {
    let t = optical.transpose() * (center - eye);
    let (w, h) = (lens.width as f32, lens.height as f32);
    let (tan_x, tan_y) = (0.5 * w / lens.fx, 0.5 * h / lens.fy);
    let tx = t.z * (t.x / t.z).clamp(-(lens.cx / lens.fx + 0.3 * tan_x), (w - lens.cx) / lens.fx + 0.3 * tan_x);
    let ty = t.z * (t.y / t.z).clamp(-(lens.cy / lens.fy + 0.3 * tan_y), (h - lens.cy) / lens.fy + 0.3 * tan_y);
    let row_x = lens.fx / t.z * optical.x_axis - lens.fx * tx / (t.z * t.z) * optical.z_axis;
    let row_y = lens.fy / t.z * optical.y_axis - lens.fy * ty / (t.z * t.z) * optical.z_axis;
    let cov = [
        row_x.dot(covariance * row_x) + LOW_PASS,
        row_x.dot(covariance * row_y),
        row_y.dot(covariance * row_y) + LOW_PASS,
    ];
    let pixel = [lens.fx * t.x / t.z + lens.cx, lens.fy * t.y / t.z + lens.cy];
    (cov, pixel, t.z)
}

/// Depth along the optical axis from a splat position pass: per pixel the premultiplied, blended `(position - low) / size` (bevy_gaussian_splatting's `RasterizeMode::Position`, `low` and `size` its cloud's Aabb) and alpha the coverage. Position is affine in each splat's color, so color / alpha is the opacity-weighted position, and its depth `(p - eye) . forward` the opacity-weighted depth. 0 where the splats cover less than half the pixel.
pub fn depth_from_positions(rgba: &[[f32; 4]], low: Vec3, size: Vec3, eye: Vec3, forward: Vec3) -> Vec<f32> {
    rgba.iter()
        .map(|p| if p[3] < 0.5 { 0.0 } else { (low + Vec3::new(p[0], p[1], p[2]) / p[3] * size - eye).dot(forward) })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ply_round_trips() {
        let splats = Splats {
            positions: vec![[1.0, 2.0, 3.0], [-1.0, 0.5, 0.25]],
            rotations: vec![[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]],
            scales: vec![[0.1, 0.2, 0.3], [1.0, 1.0, 0.01]],
            opacities: vec![0.25, 0.9],
            degree: 1,
            sh: (0..8).map(|i| [i as f32, i as f32 + 0.25, -(i as f32)]).collect(),
        };
        let path = std::env::temp_dir().join(format!("usdcam-splat-{}.ply", std::process::id()));
        splats.write_ply(&path).unwrap();
        let back = Splats::read_ply(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(back.degree, 1);
        assert_eq!(back.positions, splats.positions);
        assert_eq!(back.sh, splats.sh);
        for (a, b) in back.scales.iter().flatten().zip(splats.scales.iter().flatten()) {
            assert!((a - b).abs() < 1e-6 * b.max(1.0), "{a} {b}");
        }
        for (a, b) in back.opacities.iter().zip(&splats.opacities) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
        for (a, b) in back.rotations.iter().flatten().zip(splats.rotations.iter().flatten()) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
    }

    /// Real spherical harmonics from their textbook form in spherical coordinates (θ from +z, φ from +x), so the Cartesian bases are checked against an independent statement.
    fn textbook(l: i32, m: i32, theta: f64, phi: f64) -> f64 {
        use std::f64::consts::PI;
        let factorial = |n: i32| (1..=n).map(f64::from).product::<f64>();
        // Associated Legendre P_l^|m|(cos θ), Condon-Shortley phase included.
        let x = theta.cos();
        let am = m.abs();
        let mut pmm = 1.0;
        let s = (1.0 - x * x).sqrt();
        for i in 1..=am {
            pmm *= -(2.0 * f64::from(i) - 1.0) * s;
        }
        let p = if l == am {
            pmm
        } else {
            let mut pm1 = x * (2.0 * f64::from(am) + 1.0) * pmm;
            if l == am + 1 {
                pm1
            } else {
                let (mut a, mut b) = (pmm, pm1);
                for ll in am + 2..=l {
                    let c = (x * (2.0 * f64::from(ll) - 1.0) * b - f64::from(ll + am - 1) * a) / f64::from(ll - am);
                    a = b;
                    b = c;
                }
                pm1 = b;
                pm1
            }
        };
        let k = ((2.0 * f64::from(l) + 1.0) / (4.0 * PI) * factorial(l - am) / factorial(l + am)).sqrt();
        match m {
            0 => k * p,
            m if m > 0 => 2f64.sqrt() * k * (f64::from(m) * phi).cos() * p,
            _ => 2f64.sqrt() * k * (f64::from(am) * phi).sin() * p,
        }
    }

    #[test]
    fn sh_bases_match_the_textbook() {
        // The real harmonics with the Condon-Shortley phase, as 3DGS's signs have them.
        for (theta, phi) in [(0.3f64, 0.2f64), (1.2, -2.0), (2.5, 1.0), (1.5707, 3.0)] {
            let d = Vec3::new((theta.sin() * phi.cos()) as f32, (theta.sin() * phi.sin()) as f32, theta.cos() as f32);
            let bases = sh_bases(d);
            let mut k = 0;
            for l in 0..=3 {
                for m in -l..=l {
                    let expected = textbook(l, m, theta, phi);
                    assert!((f64::from(bases[k]) - expected).abs() < 1e-5, "l {l} m {m}: {} vs {expected}", bases[k]);
                    k += 1;
                }
            }
        }
    }

    #[test]
    fn sh_color_is_dc_plus_a_half_and_never_negative() {
        let c0 = 0.282_094_8;
        let dc = [[1.0, -1.0, 0.0]];
        let color = sh_color(&dc, Vec3::X);
        assert!((color.x - (0.5 + c0)).abs() < 1e-6 && (color.y - (0.5 - c0)).abs() < 1e-6 && (color.z - 0.5).abs() < 1e-6);
        assert_eq!(sh_color(&[[-10.0, 0.0, 0.0]], Vec3::Z).x, 0.0);
        // A degree-1 y term: brighter seen looking down -y (d = -y gives -C1 * -1).
        let mut coefficients = vec![[0.0; 3]; 4];
        coefficients[1] = [1.0, 1.0, 1.0];
        assert!(sh_color(&coefficients, Vec3::NEG_Y).x > sh_color(&coefficients, Vec3::Y).x);
    }

    fn lens() -> crate::lens::Pinhole {
        crate::lens::Pinhole { width: 640, height: 480, fx: 500.0, fy: 450.0, cx: 319.5, cy: 239.5 }
    }

    #[test]
    fn an_isotropic_splat_ahead_projects_to_f_sigma_over_z() {
        let (sigma, z) = (0.05, 4.0);
        let cov = Mat3::from_diagonal(Vec3::splat(sigma * sigma));
        let (c, pixel, depth) = project(Vec3::new(0.0, 0.0, z), cov, Vec3::ZERO, Mat3::IDENTITY, &lens());
        assert_eq!(depth, z);
        assert_eq!(pixel, [319.5, 239.5]);
        assert!((c[0] - ((500.0 * sigma / z).powi(2) + LOW_PASS)).abs() < 1e-4, "{c:?}");
        assert!((c[2] - ((450.0 * sigma / z).powi(2) + LOW_PASS)).abs() < 1e-4, "{c:?}");
        assert!(c[1].abs() < 1e-6);
    }

    /// The projected covariance against a numerical Jacobian of the pinhole, for a rotated, stretched splat off axis and a turned camera.
    #[test]
    fn projection_matches_a_numerical_jacobian() {
        let lens = lens();
        let optical = Mat3::from_quat(Quat::from_euler(glam::EulerRot::XYZ, 0.2, -0.3, 0.1));
        let eye = Vec3::new(0.5, -0.2, 0.3);
        let center = eye + optical * Vec3::new(0.4, -0.3, 3.0);
        let rotation = Mat3::from_quat(Quat::from_euler(glam::EulerRot::ZYX, 0.7, 0.4, -1.1));
        let m = rotation * Mat3::from_diagonal(Vec3::new(0.2, 0.03, 0.08));
        let cov = m * m.transpose();
        let (c, pixel, _) = project(center, cov, eye, optical, &lens);
        let to_pixel = |p: Vec3| {
            let t = optical.transpose() * (p - eye);
            glam::DVec2::new(f64::from(lens.fx * t.x / t.z + lens.cx), f64::from(lens.fy * t.y / t.z + lens.cy))
        };
        let h = 1e-3;
        let columns: Vec<glam::DVec2> = [Vec3::X, Vec3::Y, Vec3::Z]
            .iter()
            .map(|axis| (to_pixel(center + *axis * h) - to_pixel(center - *axis * h)) / (2.0 * f64::from(h)))
            .collect();
        let j = |r: usize, k: usize| if r == 0 { columns[k].x } else { columns[k].y };
        let cov_d = |a: usize, b: usize| f64::from(cov.col(b)[a]);
        let mut expected = [[0.0f64; 2]; 2];
        for (r, row) in expected.iter_mut().enumerate() {
            for (s, cell) in row.iter_mut().enumerate() {
                for a in 0..3 {
                    for b in 0..3 {
                        *cell += j(r, a) * cov_d(a, b) * j(s, b);
                    }
                }
            }
        }
        let center_px = to_pixel(center);
        assert!((f64::from(pixel[0]) - center_px.x).abs() < 1e-3 && (f64::from(pixel[1]) - center_px.y).abs() < 1e-3);
        let close = |a: f32, b: f64| (f64::from(a) - b).abs() < 1e-2 * b.abs().max(1.0);
        assert!(close(c[0] - LOW_PASS, expected[0][0]), "{c:?} vs {expected:?}");
        assert!(close(c[1], expected[0][1]), "{c:?} vs {expected:?}");
        assert!(close(c[2] - LOW_PASS, expected[1][1]), "{c:?} vs {expected:?}");
    }

    /// What a position pass blends for splats at `points` (front to back) with opacities `alphas`: premultiplied "over", back to front.
    fn blended(points: &[Vec3], alphas: &[f32], low: Vec3, size: Vec3) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        for (p, a) in points.iter().zip(alphas).rev() {
            let n = (*p - low) / size;
            for (c, v) in [n.x, n.y, n.z, 1.0].iter().enumerate() {
                out[c] = v * a + out[c] * (1.0 - a);
            }
        }
        out
    }

    #[test]
    fn a_position_pass_reads_back_as_depth() {
        let (low, size) = (Vec3::new(-10.0, -5.0, -2.0), Vec3::new(20.0, 10.0, 30.0));
        let (eye, forward) = (Vec3::new(1.0, 0.5, -4.0), Vec3::Z);
        // A splat on the plane z = 3 m, off axis: 7 m along the optical axis whatever its x and y.
        let depth = depth_from_positions(&[blended(&[Vec3::new(2.5, -1.0, 3.0)], &[0.9], low, size)], low, size, eye, forward)[0];
        assert!((depth - 7.0).abs() < 1e-5, "{depth}");
        // Two layers: the opacity-weighted depth (0.6 of the light at 5 m, 0.4 * 0.5 at 9 m).
        let pixel = blended(&[Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, 5.0)], &[0.6, 0.5], low, size);
        let expected = (0.6 * 5.0 + 0.4 * 0.5 * 9.0) / (0.6 + 0.4 * 0.5);
        let depth = depth_from_positions(&[pixel], low, size, eye, forward)[0];
        assert!((depth - expected).abs() < 1e-4, "{depth} vs {expected}");
        // A turned camera: depth is along its own axis.
        let forward = Vec3::new(1.0, 0.0, 1.0).normalize();
        let depth = depth_from_positions(&[blended(&[Vec3::new(3.0, 0.0, 2.0)], &[1.0], low, size)], low, size, Vec3::ZERO, forward)[0];
        assert!((depth - 5.0 / 2f32.sqrt()).abs() < 1e-4, "{depth}");
        // Less than half covered: nothing.
        assert_eq!(depth_from_positions(&[blended(&[Vec3::new(0.0, 0.0, 3.0)], &[0.3], low, size)], low, size, eye, Vec3::Z)[0], 0.0);
    }
}
