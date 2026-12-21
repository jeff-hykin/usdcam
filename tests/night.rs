//! Night lighting on tests/fixtures/night.usda: a lamp lights its pool through the clusters and fades out at its reach, a spot's shadow map shades what is behind a post, bloom spreads a bright light, and fog veils what is far.

use usdcam::{Camera, Lens, Look, Pose, Stage};

fn stage() -> Stage {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/night.usda");
    Stage::open(path, &Look::default(), &Default::default()).unwrap()
}

/// From 10 m up, a little to the side, looking at the lamp's pool.
fn view() -> (Lens, Pose) {
    (Lens::from_fovy(640, 480, 70.0), Pose::look_at([0.0, -6.0, 8.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]))
}

fn render(stage: &Stage) -> (usdcam::Rgb, Lens, Pose) {
    let (lens, pose) = view();
    let mut look = Look::default();
    look.samples = 1;
    let mut camera = Camera::new(stage, lens.clone(), look).unwrap();
    (camera.render(&pose).unwrap(), lens, pose)
}

fn at(image: &usdcam::Rgb, lens: &Lens, pose: &Pose, p: [f32; 3]) -> u32 {
    let local = pose.optical.transpose() * (usdcam::glam::Vec3::from(p) - pose.eye);
    let u = (lens.pinhole.cx + lens.pinhole.fx * local.x / local.z).round() as u32;
    let v = (lens.pinhole.cy + lens.pinhole.fy * local.y / local.z).round() as u32;
    let i = ((v * image.width + u) * 3) as usize;
    image.data[i..i + 3].iter().map(|&c| u32::from(c)).sum()
}

#[test]
fn a_lamp_lights_its_pool_and_not_past_its_reach() {
    let stage = stage();
    let (image, lens, pose) = render(&stage);
    let under = at(&image, &lens, &pose, [-0.5, -0.5, 0.0]);
    let far = at(&image, &lens, &pose, [-6.0, 4.0, 0.0]);
    assert!(under > far + 100, "under the lamp {under} vs far {far}");
}

#[test]
fn a_spot_shadows_what_is_behind_a_post() {
    let mut stage = stage();
    // Behind the post from the lamp: the post (x 0.85 to 1.15, 2 m tall) shades the ground from x 1.15 to about 2.5.
    let behind = [2.0, 0.0, 0.0];
    let open = [-2.0, 0.0, 0.0];
    let (image, lens, pose) = render(&stage);
    let (shadowed, lit) = (at(&image, &lens, &pose, behind), at(&image, &lens, &pose, open));
    assert!(shadowed + 60 < lit, "behind the post {shadowed} vs open {lit}");
    stage.scene.grade.night.lamp_shadows = 0;
    let (image, lens, pose) = render(&stage);
    let unshadowed = at(&image, &lens, &pose, behind);
    assert!(unshadowed > shadowed + 60, "without lamp shadows {unshadowed} vs {shadowed}");
}

#[test]
fn bloom_spreads_a_bright_light() {
    let mut stage = stage();
    let near_sign = [-3.0, 0.0, 1.25];
    let (image, lens, pose) = render(&stage);
    let plain = at(&image, &lens, &pose, near_sign);
    stage.scene.grade.night.bloom = 1.0;
    let (image, lens, pose) = render(&stage);
    let bloomed = at(&image, &lens, &pose, near_sign);
    assert!(bloomed > plain + 20, "beside the sign with bloom {bloomed} vs {plain}");
}

#[test]
fn fog_veils_what_is_far() {
    let mut stage = stage();
    stage.scene.grade.night.fog_density = 0.2;
    stage.scene.grade.night.fog_color = Some(usdcam::glam::Vec3::splat(0.6));
    let (image, lens, pose) = render(&stage);
    // The dark ground far away goes toward the fog's grey.
    let far = at(&image, &lens, &pose, [-6.0, 4.0, 0.0]);
    assert!(far > 300, "far ground in fog {far}");
}
