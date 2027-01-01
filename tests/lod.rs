//! A prim's coarser lod variants, read from its model alone, keep the model's own materials (painted through a primvar inherited from the placement) unless the stage binds the selected variant to materials of its own (tests/fixtures/lod.usda).

use usdcam::{Camera, Lens, Look, Pinhole, Pose, Stage};

fn pixel(image: &usdcam::Rgb, x: u32, y: u32) -> [u8; 3] {
    let at = ((y * image.width + x) * 3) as usize;
    [image.data[at], image.data[at + 1], image.data[at + 2]]
}

fn project(lens: &Pinhole, pose: &Pose, point: [f32; 3]) -> (u32, u32) {
    let local = pose.optical.transpose() * (usdcam::glam::Vec3::from(point) - pose.eye);
    (
        (lens.cx + lens.fx * local.x / local.z).round() as u32,
        (lens.cy + lens.fy * local.y / local.z).round() as u32,
    )
}

/// The colors at the front of each placement's body and tyre, drawn at the given lod threshold (huge: the coarsest variant).
fn colors(lod_pixels: f32) -> [[u8; 3]; 6] {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/lod.usda");
    let look = Look { lod_pixels, ..Look::default() };
    let stage = Stage::open(path, &look, &Default::default()).unwrap();
    let lens = Lens::from_fovy(320, 240, 60.0);
    let pinhole = lens.pinhole.clone();
    let mut camera = Camera::new(&stage, lens, look).unwrap();
    let pose = Pose::look_at([0.0, -8.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
    let image = camera.render(&pose).unwrap();
    [[-1.5, 1.5], [-1.5, 0.5], [1.5, 1.5], [1.5, 0.5], [4.5, 1.5], [4.5, 0.5]].map(|[x, z]| {
        let (u, v) = project(&pinhole, &pose, [x, -0.5, z]);
        pixel(&image, u, v)
    })
}

fn red(c: [u8; 3]) -> bool {
    c[0] > 60 && u16::from(c[0]) > 3 * u16::from(c[1].max(c[2]).max(10))
}

fn blue(c: [u8; 3]) -> bool {
    c[2] > 60 && u16::from(c[2]) > 2 * u16::from(c[0].max(c[1]).max(10))
}

fn dark(c: [u8; 3]) -> bool {
    c.iter().all(|&v| v < 40)
}

#[test]
fn a_painted_look_keeps_its_own_materials_at_every_lod() {
    for lod_pixels in [0.0, 1.0e6] {
        let [body, tyre, ..] = colors(lod_pixels);
        assert!(red(body), "lod_pixels {lod_pixels}: the body is painted red, got {body:?}");
        assert!(dark(tyre), "lod_pixels {lod_pixels}: the tyre keeps its own black, not the paint, got {tyre:?}");
    }
}

#[test]
fn a_look_the_stage_rebinds_draws_its_coarser_variants_with_the_stages_material() {
    let [_, _, body, tyre, _, _] = colors(0.0);
    assert!(blue(body) && dark(tyre), "the selected variant: the stage's blue body, the model's black tyre: {body:?} {tyre:?}");
    let [_, _, body, tyre, _, _] = colors(1.0e6);
    assert!(blue(body) && blue(tyre), "the coarser variant: all the stage's blue: {body:?} {tyre:?}");
}

#[test]
fn a_look_the_stage_binds_at_every_level_draws_each_coarser_part_with_its_own_binding() {
    let [.., body, tyre] = colors(1.0e6);
    assert!(blue(body) && green(tyre), "the coarser variant: the stage's blue body and green tyre, not one material for all: {body:?} {tyre:?}");
}

/// lod_moving.usda drawn with its Agent a moving body posed at `agent` (world from body), seen from `eye` looking at `target`.
fn moving(agent: usdcam::glam::Mat4, eye: [f32; 3], target: [f32; 3]) -> Vec<u8> {
    use std::collections::{BTreeSet, HashMap};
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/lod_moving.usda");
    let style = Default::default();
    let body_of = |p: &str| (p == "/World/Agent").then_some((0, true));
    let scene = usdcam::scene::load(path, &body_of, true, 4.0, &style).unwrap();
    let lens = Lens::from_fovy(320, 240, 60.0);
    let options = Look::default().options(&scene, lens.pinhole.clone(), &style);
    let mut renderer =
        usdcam::render::Renderer::new(&scene, &[0].into(), &BTreeSet::new(), &usdcam::Agx::builtin(), options).unwrap();
    let view = Pose::look_at(eye, target, [0.0, 0.0, 1.0]);
    renderer.render(view.eye, view.optical, &HashMap::from([(0, agent)])).unwrap()
}

fn count(image: &[u8], keep: fn([u8; 3]) -> bool) -> usize {
    image.chunks_exact(3).filter(|p| keep([p[0], p[1], p[2]])).count()
}

fn green(c: [u8; 3]) -> bool {
    c[1] > 60 && u16::from(c[1]) > 3 * u16::from(c[0].max(c[2]).max(10))
}

#[test]
fn a_moving_body_changes_level_by_where_it_is_posed() {
    use usdcam::glam::{Mat4, Vec3};
    // authored 100 m out, posed 2 m from the camera (90 pixels across, past the 60 of the finest level; at 3 m it
    // was 60.0 to the rounding, a level apart on x86 and ARM): drawn as near (the most detailed level)
    let near = moving(Mat4::from_translation(Vec3::new(0.0, 0.0, 0.0)), [-2.0, 0.0, 0.5], [0.0, 0.0, 0.5]);
    assert!(count(&near, green) > 1000 && count(&near, red) < 50, "near: green {} red {}", count(&near, green), count(&near, red));
    // posed far away: the coarser level
    let far = moving(Mat4::from_translation(Vec3::new(40.0, 0.0, 0.0)), [-3.0, 0.0, 0.5], [40.0, 0.0, 0.5]);
    assert!(count(&far, red) > 0 && count(&far, green) == 0, "far: green {} red {}", count(&far, green), count(&far, red));
}

#[test]
fn an_extents_hint_sizes_its_lod_prim() {
    use usdcam::glam::{Mat4, Vec3};
    // Hinted, 25 m away, is a few pixels across, but its hint makes it 200 m across: the most detailed level
    let image = moving(Mat4::from_translation(Vec3::new(1000.0, 0.0, 0.0)), [0.0, 75.0, 0.5], [0.0, 100.0, 0.5]);
    assert!(count(&image, green) > 0 && count(&image, red) == 0, "green {} red {}", count(&image, green), count(&image, red));
}
