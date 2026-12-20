//! A moving body whose gprims share a mesh (drawn instanced) is drawn where its pose puts it (tests/fixtures/moving.usda).

use std::collections::{BTreeSet, HashMap};

use usdcam::glam::{Mat4, Vec3};
use usdcam::render::Renderer;
use usdcam::{Agx, Lens, Look, Pose};

fn draw(moves: bool, pose: Option<Mat4>) -> Vec<u8> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/moving.usda");
    let style = Default::default();
    let body_of = |p: &str| (p == "/World/Car").then_some((0, moves));
    let scene = usdcam::scene::load(path, &body_of, true, 4.0, &style).unwrap();
    assert!(scene.placements.iter().all(|p| p.body == Some(0)) && !scene.placements.is_empty(), "the cubes are placed on the body");
    let lens = Lens::from_fovy(320, 240, 60.0);
    let options = Look::default().options(&scene, lens.pinhole.clone(), &style);
    let moving: BTreeSet<usize> = if moves { [0].into() } else { BTreeSet::new() };
    let mut renderer = Renderer::new(&scene, &moving, &BTreeSet::new(), &Agx::builtin(), options).unwrap();
    let view = Pose::look_at([0.0, -6.0, 3.0], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]);
    let poses: HashMap<usize, Mat4> = pose.map(|p| (0, p)).into_iter().collect();
    renderer.render(view.eye, view.optical, &poses).unwrap()
}

fn red(image: &[u8]) -> usize {
    image.chunks_exact(3).filter(|p| u16::from(p[0]) > 2 * u16::from(p[1].max(p[2]).max(20))).count()
}

/// Mean column of the red pixels (320 wide).
fn red_column(image: &[u8]) -> f32 {
    let columns: Vec<usize> = image.chunks_exact(3).enumerate().filter(|(_, p)| u16::from(p[0]) > 2 * u16::from(p[1].max(p[2]).max(20))).map(|(i, _)| i % 320).collect();
    columns.iter().sum::<usize>() as f32 / columns.len().max(1) as f32
}

#[test]
fn a_moving_body_at_its_rest_pose_matches_it_still() {
    let still = draw(false, None);
    let rest = draw(true, Some(Mat4::from_translation(Vec3::new(0.0, 0.0, 0.5))));
    assert!(red(&still) > 1000, "the still car is drawn ({} red pixels)", red(&still));
    assert_eq!(red(&rest), red(&still), "the moving car at rest covers what the still one does");
}

#[test]
fn a_moving_body_goes_where_it_is_posed() {
    let rest = draw(true, Some(Mat4::from_translation(Vec3::new(0.0, 0.0, 0.5))));
    let moved = draw(true, Some(Mat4::from_translation(Vec3::new(2.0, 0.0, 0.5))));
    assert!(red(&moved) > 1000, "the moved car is drawn");
    assert!(red_column(&moved) > red_column(&rest) + 30.0, "2 m to the right: {} vs {}", red_column(&moved), red_column(&rest));
}

