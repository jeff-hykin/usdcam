//! Gaussian splats read from USD: a `ParticleField3DGaussianSplat` (float and half attributes, the schema's defaults) and a prim whose `usdcam:splats` names a 3DGS .ply, each placed by its prim's transform, and kept in the scene cache.

use std::path::PathBuf;

use usdcam::glam::{Mat4, Quat, Vec3};
use usdcam::{Look, Splats, Stage};

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("splats");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// Deterministic splats in a 1 m box, degree 3.
fn cloud(n: usize) -> Splats {
    let mut seed = 7u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32) / (1u64 << 31) as f32
    };
    let mut s = Splats { degree: 3, ..Default::default() };
    for _ in 0..n {
        s.positions.push([next() - 0.5, next() - 0.5, next() - 0.5]);
        let q = Quat::from_xyzw(next() - 0.5, next() - 0.5, next() - 0.5, next() - 0.5).normalize();
        s.rotations.push([q.w, q.x, q.y, q.z]);
        s.scales.push([0.01 + 0.05 * next(), 0.01 + 0.05 * next(), 0.005 + 0.02 * next()]);
        s.opacities.push(0.2 + 0.8 * next());
        for k in 0..16 {
            let amount = if k == 0 { 1.5 } else { 0.3 };
            s.sh.push([amount * (next() - 0.5), amount * (next() - 0.5), amount * (next() - 0.5)]);
        }
    }
    s
}

fn list<const N: usize>(values: impl Iterator<Item = [f32; N]>) -> String {
    values.map(|v| format!("({})", v.map(|x| format!("{x:?}")).join(", "))).collect::<Vec<_>>().join(", ")
}

const XFORM: &str = "double3 xformOp:translate = (0.3, -0.2, 0.5)\n        float3 xformOp:rotateXYZ = (10, 35, -20)\n        float3 xformOp:scale = (1.5, 1.5, 1.5)\n        uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateXYZ\", \"xformOp:scale\"]";

fn expected_transform() -> Mat4 {
    let r = |d: f32| d.to_radians();
    // rotateXYZ turns about x first, then y, then z.
    let rotation = Quat::from_rotation_z(r(-20.0)) * Quat::from_rotation_y(r(35.0)) * Quat::from_rotation_x(r(10.0));
    Mat4::from_scale_rotation_translation(Vec3::splat(1.5), rotation, Vec3::new(0.3, -0.2, 0.5))
}

#[test]
fn a_particle_field_reads_as_its_ply_does() {
    let splats = cloud(50);
    splats.write_ply(scratch("cloud.ply")).unwrap();
    let inline = format!(
        "#usda 1.0\n\ndef Xform \"World\"\n{{\n    def ParticleField3DGaussianSplat \"Splats\"\n    {{\n        {XFORM}\n        point3f[] positions = [{}]\n        quatf[] orientations = [{}]\n        float3[] scales = [{}]\n        float[] opacities = [{}]\n        uniform int radiance:sphericalHarmonicsDegree = 3\n        float3[] radiance:sphericalHarmonicsCoefficients = [{}]\n    }}\n}}\n",
        list(splats.positions.iter().copied()),
        list(splats.rotations.iter().copied()),
        list(splats.scales.iter().copied()),
        splats.opacities.iter().map(|o| format!("{o:?}")).collect::<Vec<_>>().join(", "),
        list(splats.sh.iter().copied()),
    );
    let referenced = format!("#usda 1.0\n\ndef Xform \"World\"\n{{\n    def Xform \"Splats\"\n    {{\n        {XFORM}\n        asset usdcam:splats = @./cloud.ply@\n    }}\n}}\n");
    std::fs::write(scratch("inline.usda"), inline).unwrap();
    std::fs::write(scratch("referenced.usda"), referenced).unwrap();
    for _ in 0..2 {
        // The second open reads the scene cache.
        let a = Stage::open(scratch("inline.usda"), &Look::default(), &Default::default()).unwrap();
        let b = Stage::open(scratch("referenced.usda"), &Look::default(), &Default::default()).unwrap();
        assert_eq!(a.scene.splats.len(), 1);
        assert_eq!(b.scene.splats.len(), 1);
        let (a, b) = (&a.scene.splats[0], &b.scene.splats[0]);
        assert!(a.file.is_none());
        assert!(b.file.as_deref().is_some_and(|f| f.ends_with("cloud.ply")));
        assert!(a.transform.abs_diff_eq(expected_transform(), 1e-5), "{:?}", a.transform);
        assert!(b.transform.abs_diff_eq(expected_transform(), 1e-5), "{:?}", b.transform);
        assert_eq!(a.splats.positions, splats.positions);
        assert_eq!(a.splats.sh, splats.sh);
        assert_eq!(a.splats.degree, 3);
        for (x, y) in a.splats.scales.iter().flatten().zip(b.splats.scales.iter().flatten()) {
            assert!((x - y).abs() < 1e-6 * x.max(1.0));
        }
        for (x, y) in a.splats.rotations.iter().flatten().zip(b.splats.rotations.iter().flatten()) {
            assert!((x - y).abs() < 1e-6);
        }
        for (x, y) in a.splats.opacities.iter().zip(&b.splats.opacities) {
            assert!((x - y).abs() < 1e-6);
        }
    }
}

#[test]
fn half_attributes_and_the_schemas_defaults() {
    // Half positions; no orientations, scales or opacities (identity, 1, opaque); an unauthored degree (3) whose coefficients are one per splat (degree 0 by their count).
    let usda = "#usda 1.0\n\ndef ParticleField3DGaussianSplat \"Splats\"\n{\n    half3[] positionsh = [(0, 0, 1), (1, 0.5, 2)]\n    float3[] radiance:sphericalHarmonicsCoefficients = [(1, 0, 0), (0, 1, 0)]\n}\n\ndef ParticleField3DGaussianSplat \"Grey\"\n{\n    point3f[] positions = [(0, 0, 0)]\n    float[] opacities = [0.5, 0.25]\n}\n";
    std::fs::write(scratch("half.usda"), usda).unwrap();
    let stage = Stage::open(scratch("half.usda"), &Look::default(), &Default::default()).unwrap();
    let mut clouds = stage.scene.splats.clone();
    clouds.sort_by_key(|c| c.splats.len());
    let (grey, half) = (&clouds[0].splats, &clouds[1].splats);
    assert_eq!(half.positions, vec![[0.0, 0.0, 1.0], [1.0, 0.5, 2.0]]);
    assert_eq!(half.rotations, vec![[1.0, 0.0, 0.0, 0.0]; 2]);
    assert_eq!(half.scales, vec![[1.0; 3]; 2]);
    assert_eq!(half.opacities, vec![1.0; 2]);
    assert_eq!(half.degree, 0);
    assert_eq!(half.sh, vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    // Opacities longer than the positions are cut to them; no radiance is a mid grey (0.5, every coefficient 0).
    assert_eq!(grey.opacities, vec![0.5]);
    assert_eq!((grey.degree, grey.sh.clone()), (0, vec![[0.0; 3]]));
    assert!((usdcam::splat::sh_color(&grey.sh, Vec3::Z) - Vec3::splat(0.5)).length() < 1e-6);
}

#[test]
fn a_ply_is_a_stage_of_its_splats() {
    let splats = cloud(10);
    splats.write_ply(scratch("alone.ply")).unwrap();
    let stage = Stage::open(scratch("alone.ply"), &Look::default(), &Default::default()).unwrap();
    assert!(stage.scene.parts.is_empty() && stage.scene.meshes.is_empty());
    assert_eq!(stage.scene.splats.len(), 1);
    assert_eq!(stage.scene.splats[0].splats.positions, splats.positions);
    assert_eq!(stage.scene.splats[0].transform, Mat4::IDENTITY);
}

#[test]
fn a_stage_without_splats_has_none() {
    let stage = Stage::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/scene.usda"), &Look::default(), &Default::default()).unwrap();
    assert!(stage.scene.splats.is_empty());
}

/// A wall of opaque splats: a 2 m square at y = 0 facing -y, dense enough to cover every pixel it spans.
fn wall() -> Splats {
    let mut s = Splats { degree: 0, ..Default::default() };
    for i in 0..60 {
        for j in 0..60 {
            s.positions.push([-1.0 + 2.0 * i as f32 / 59.0, 0.0, -1.0 + 2.0 * j as f32 / 59.0]);
            s.rotations.push([1.0, 0.0, 0.0, 0.0]);
            s.scales.push([0.03, 0.002, 0.03]);
            s.opacities.push(0.99);
            // SH degree 0: a bright orange (3DGS's color is 0.5 + 0.2821 dc).
            s.sh.push([1.5, 0.3, -1.0]);
        }
    }
    s
}

#[test]
fn a_splat_cloud_draws_and_its_depth_joins_the_meshes() {
    let ply = scratch("wall.ply");
    wall().write_ply(&ply).unwrap();
    let stage = Stage::open(&ply, &Look::default(), &Default::default()).unwrap();
    let lens = usdcam::Lens::from_fovy(160, 120, 50.0);
    let pose = usdcam::Pose::look_at([0.0, -4.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let mut camera = usdcam::Camera::new(&stage, lens, Look::default()).unwrap();
    let image = camera.render(&pose).unwrap();
    let middle = ((60 * 160 + 80) * 3) as usize;
    let [r, g, b] = [image.data[middle], image.data[middle + 1], image.data[middle + 2]];
    assert!(r > 100 && r > g && g > b, "the wall's orange in the middle, got {:?}", [r, g, b]);
    let depth = camera.render_depth(&pose).unwrap();
    let m = depth.meters[60 * 160 + 80];
    assert!((m - 4.0).abs() < 0.05, "the wall is 4 m along the axis, got {m}");
    assert_eq!(depth.meters[0], 0.0, "nothing in the corner");
}

/// An antimatter15 .splat (32 bytes a splat) as its writer quantizes 3DGS's: color and opacity to 8 bits, the rotation to 8 bits a component.
fn splat_bytes(s: &Splats) -> Vec<u8> {
    let c0 = 0.282_094_8f32;
    let mut out = Vec::new();
    for i in 0..s.len() {
        for v in s.positions[i].iter().chain(s.scales[i].iter()) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let dc = s.sh[i * s.coefficients()];
        for c in dc {
            out.push(((0.5 + c0 * c).clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        out.push((s.opacities[i] * 255.0).round() as u8);
        for q in s.rotations[i] {
            out.push((q * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

#[test]
fn a_splat_file_reads_as_its_quantized_splats() {
    let splats = cloud(64);
    let path = scratch("cloud.splat");
    std::fs::write(&path, splat_bytes(&splats)).unwrap();
    let read = Splats::read(&path).unwrap();
    assert_eq!((read.len(), read.degree), (64, 0));
    let c0 = 0.282_094_8f32;
    for i in 0..64 {
        assert_eq!(read.positions[i], splats.positions[i]);
        assert_eq!(read.scales[i], splats.scales[i]);
        assert!((read.opacities[i] - splats.opacities[i]).abs() <= 0.5 / 255.0 + 1e-6);
        let (a, b) = (Quat::from_array([read.rotations[i][1], read.rotations[i][2], read.rotations[i][3], read.rotations[i][0]]), Quat::from_array([splats.rotations[i][1], splats.rotations[i][2], splats.rotations[i][3], splats.rotations[i][0]]));
        assert!(a.dot(b).abs() > 0.995, "rotation {i}: {a} vs {b}");
        for c in 0..3 {
            let (got, want) = (0.5 + c0 * read.sh[i][c], (0.5 + c0 * splats.sh[i * 16][c]).clamp(0.0, 1.0));
            assert!((got - want).abs() <= 0.5 / 255.0 + 1e-5, "color {i}.{c}: {got} vs {want}");
        }
    }
    // A stage of the .splat alone.
    let stage = Stage::open(path.to_str().unwrap(), &Look::default(), &Default::default()).unwrap();
    assert_eq!(stage.scene.splats[0].splats.len(), 64);
    assert!(Splats::parse_splat(&[0u8; 33]).is_err());
}

#[test]
fn splats_are_lit_as_surfaces_of_their_color() {
    let srgb = |c: f32| if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    let linear = |c: f32| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    let c0 = 0.282_094_8f32;
    let splats = cloud(8);
    // The light at a splat: brighter the further along x.
    let light = |p: Vec3| Vec3::new(0.5, 1.0, 2.0) * (1.0 + p.x);
    let placed = Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0));
    let lit = usdcam::gaussians::lit(&splats, placed, light);
    for i in 0..8 {
        let e = light(placed.transform_point3(Vec3::from(splats.positions[i])));
        for c in 0..3 {
            let base = 0.5 + c0 * splats.sh[i * 16][c];
            let shown = 0.5 + c0 * lit.sh[i * 16][c];
            if base > 1e-3 {
                // Its color seen from every way at once, in linear light, is its own times the light.
                assert!((linear(shown) - linear(base) * e[c]).abs() < 1e-4 * (1.0 + linear(base) * e[c]), "splat {i} channel {c}");
                // The view-dependent harmonics scale with it.
                let k = srgb(linear(base) * e[c]) / base;
                assert!((lit.sh[i * 16 + 5][c] - k * splats.sh[i * 16 + 5][c]).abs() < 1e-4);
            }
        }
    }
    // A light of one changes nothing.
    let same = usdcam::gaussians::lit(&splats, placed, |_| Vec3::ONE);
    for (a, b) in same.sh.iter().zip(&splats.sh) {
        for c in 0..3 {
            assert!((a[c] - b[c]).abs() < 1e-4);
        }
    }
}
