//! UsdPreviewSurface's PBR inputs (tests/fixtures/pbr.usda) seen from straight above: a normal map tilts the light the way its texture frame says, baked primvars:ao darkens the ambient, a varying displayColor is drawn per vertex, and a clamped texture does not repeat.

use usdcam::{Camera, Lens, Look, Pose, Stage};

fn stage() -> Stage {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/pbr.usda");
    Stage::open(path, &Look::default(), &Default::default()).unwrap()
}

/// The fixture from 8 m up, +x right and +y up in the image.
fn above() -> (Lens, Pose) {
    (Lens::from_fovy(640, 480, 60.0), Pose::look_at([0.0, 0.0, 8.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]))
}

/// The color at a point on the ground.
fn at(image: &usdcam::Rgb, lens: &Lens, pose: &Pose, x: f32, y: f32) -> [u16; 3] {
    let local = pose.optical.transpose() * (usdcam::glam::Vec3::new(x, y, 0.0) - pose.eye);
    let u = (lens.pinhole.cx + lens.pinhole.fx * local.x / local.z).round() as u32;
    let v = (lens.pinhole.cy + lens.pinhole.fy * local.y / local.z).round() as u32;
    let i = ((v * image.width + u) * 3) as usize;
    [image.data[i], image.data[i + 1], image.data[i + 2]].map(u16::from)
}

fn brightness(c: [u16; 3]) -> u32 {
    c.iter().map(|&v| u32::from(v)).sum()
}

fn render() -> (usdcam::Rgb, Lens, Pose) {
    let stage = stage();
    let (lens, pose) = above();
    let mut camera = Camera::new(&stage, lens.clone(), Look::default()).unwrap();
    (camera.render(&pose).unwrap(), lens, pose)
}

#[test]
fn reads_the_pbr_inputs() {
    let stage = stage();
    let materials = &stage.scene.materials;
    let tilted = materials.iter().filter(|m| m.normal_map.is_some()).count();
    assert_eq!(tilted, 2, "two normal mapped materials");
    let map = materials.iter().find_map(|m| m.normal_map.as_ref()).unwrap();
    assert_eq!((map.scale, map.bias, map.raw), ([2.0, 2.0, 2.0, 1.0], [-1.0, -1.0, -1.0, 0.0], true));
    assert!(materials.iter().any(|m| m.texture_wrap == [usdcam::scene::Wrap::Clamp; 2]));
    assert!(materials.iter().any(|m| m.vertex_color), "the unbound gprim's displayColor is per vertex");
    assert!(materials.iter().filter(|m| m.metallic == Some(0.0)).count() >= 3);
}

#[test]
fn a_normal_map_tilts_the_light_along_its_texture_frame() {
    let (image, lens, pose) = render();
    let flat = brightness(at(&image, &lens, &pose, -3.0, 1.5));
    // Tilted toward +u (+x, the sun's side): more light. Toward +v (+y): less.
    let toward_sun = brightness(at(&image, &lens, &pose, -1.0, 1.5));
    let aside = brightness(at(&image, &lens, &pose, 1.0, 1.5));
    assert!(toward_sun > flat + 30, "tilted toward the sun {toward_sun} vs flat {flat}");
    assert!(aside + 10 < flat, "tilted away {aside} vs flat {flat}");
}

#[test]
fn baked_occlusion_darkens_the_ambient() {
    let (image, lens, pose) = render();
    let occluded = brightness(at(&image, &lens, &pose, 3.0, 1.5));
    let open = brightness(at(&image, &lens, &pose, -3.0, -1.5));
    assert!(occluded + 15 < open, "occluded {occluded} vs open {open}");
}

#[test]
fn a_varying_display_color_is_drawn_per_vertex() {
    let (image, lens, pose) = render();
    let left = at(&image, &lens, &pose, -1.4, -1.5);
    let right = at(&image, &lens, &pose, -0.6, -1.5);
    assert!(left[0] > 2 * left[1], "left is red {left:?}");
    assert!(right[1] > 2 * right[0], "right is green {right:?}");
}

#[test]
fn a_clamped_texture_does_not_repeat() {
    let (image, lens, pose) = render();
    // st runs 0..2 across each quad: at u = 1.25 a repeated texture is red again, a clamped one stays green.
    let clamped = at(&image, &lens, &pose, 1.0 + 0.125, -1.5);
    let repeated = at(&image, &lens, &pose, 3.0 + 0.125, -1.5);
    assert!(clamped[1] > 2 * clamped[0], "clamped {clamped:?}");
    assert!(repeated[0] > 2 * repeated[1], "repeated {repeated:?}");
}

#[test]
fn an_emissive_texture_glows_where_its_texels_say() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/emissive.usda");
    let stage = Stage::open(path, &Look::default(), &Default::default()).unwrap();
    assert!(stage.scene.materials.iter().any(|m| m.emission_map.is_some()), "emissiveColor's texture read");
    let (lens, pose) = above();
    let image = Camera::new(&stage, lens.clone(), Look::default()).unwrap().render(&pose).unwrap();
    // The texture's left half red, its right half green; the quad is black and unlit, so only its glow shows.
    let (left, right) = (at(&image, &lens, &pose, -1.0, 0.0), at(&image, &lens, &pose, 1.0, 0.0));
    assert!(left[0] > 100 && left[0] > 3 * left[1], "left {left:?}");
    assert!(right[1] > 100 && right[1] > 3 * right[0], "right {right:?}");
}

#[test]
fn a_mirror_shows_the_stage_behind_the_camera_with_reflections_on() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/mirror.usda");
    let lens = Lens::from_fovy(320, 240, 40.0);
    let pose = Pose::look_at([0.0, -4.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
    let middle = |look: Look| {
        let stage = Stage::open(path, &look, &Default::default()).unwrap();
        let image = Camera::new(&stage, lens.clone(), look).unwrap().render(&pose).unwrap();
        let i = ((120 * image.width + 160) * 3) as usize;
        [image.data[i], image.data[i + 1], image.data[i + 2]].map(u16::from)
    };
    // The middle of the ball faces the camera, so it mirrors what is behind it: the red wall.
    let off = middle(Look { reflections: None, ..Look::default() });
    let on = middle(Look { reflections: Some(usdcam::look::Reflections::default()), ..Look::default() });
    assert!(on[0] > 80 && on[0] > 3 * on[1].max(on[2]), "with reflections {on:?}");
    assert!(off[0] < on[0] / 2, "without {off:?}, with {on:?}");
}

#[test]
fn reflections_are_drawn_ahead_of_a_camera_a_face_a_frame() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/mirror.usda");
    let look = Look { reflections: Some(usdcam::look::Reflections::default()), ..Look::default() };
    let stage = Stage::open(path, &look, &Default::default()).unwrap();
    let lens = Lens::from_fovy(320, 240, 40.0);
    let mut camera = Camera::new(&stage, lens, look).unwrap();
    // Two cells (24 m) off to the side first: only its own and the next cells' cubes are drawn before its first frame,
    // the ball's cell's a face a frame after.
    let away = Pose::look_at([-24.0, -4.0, 1.0], [-24.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
    for _ in 0..200 {
        camera.render(&away).unwrap();
    }
    // Then at the ball: its first frame mirrors the red wall behind the camera already.
    let image = camera.render(&Pose::look_at([0.0, -4.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0])).unwrap();
    let i = ((120 * image.width + 160) * 3) as usize;
    let middle = [image.data[i], image.data[i + 1], image.data[i + 2]].map(u16::from);
    assert!(middle[0] > 80 && middle[0] > 3 * middle[1].max(middle[2]), "{middle:?}");
}
