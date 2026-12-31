//! Drawing at a time from timestamped states (`interp::Timeline`) matches drawing the states carried there directly.

use std::collections::{BTreeSet, HashMap};

use usdcam::glam::{DQuat, DVec3, Mat3, Vec3};
use usdcam::interp::{extrapolate, Kind, Predict, Stamped, State, Timeline};
use usdcam::render::Renderer;
use usdcam::{Agx, Lens, Look, Pose};

fn renderer() -> Renderer {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/moving.usda");
    let style = Default::default();
    let body_of = |p: &str| (p == "/World/Car").then_some((0, true));
    let scene = usdcam::scene::load(path, &body_of, true, 4.0, &style).unwrap();
    let lens = Lens::from_fovy(160, 120, 60.0);
    let options = Look::default().options(&scene, lens.pinhole.clone(), &style);
    Renderer::new(&scene, &[0].into(), &BTreeSet::new(), &Agx::builtin(), options).unwrap()
}

fn red(image: &[u8]) -> usize {
    image.chunks_exact(3).filter(|p| u16::from(p[0]) > 2 * u16::from(p[1].max(p[2]).max(20))).count()
}

#[test]
fn states_at_40_hz_drawn_at_120_hz_match_their_poses_carried_linearly() {
    let mut renderer = renderer();
    let mut timeline = Timeline::default();
    // The car drives along x and turns; the camera backs away along y, looking at it.
    let (car_v, car_w) = (DVec3::new(4.0, 0.0, 0.0), DVec3::new(0.0, 0.0, 1.5));
    let camera_v = DVec3::new(0.0, -2.0, 0.5);
    let start = Pose::look_at([0.0, -6.0, 3.0], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]);
    let camera_q = State::of_pose(&start).rotation;
    let car = |t: f64| State::moving(DVec3::new(-1.0, 0.0, 0.5) + car_v * t, DQuat::from_scaled_axis(car_w * t), car_v, car_w);
    let camera = |t: f64| State::moving(start.eye.as_dvec3() + camera_v * t, camera_q, camera_v, DVec3::ZERO);
    let mut last = (Stamped { time: 0.0, state: car(0.0) }, Stamped { time: 0.0, state: camera(0.0) });
    // Warmed up once, as the first frame of a renderer may be drawn otherwise.
    renderer.render(start.eye, start.optical, &HashMap::new()).unwrap();
    let mut differing = Vec::new();
    for frame in 0..12 {
        let now = frame as f64 / 120.0;
        if frame % 3 == 0 {
            timeline.update_body(now, 0, car(now));
            timeline.update_camera(now, 0, camera(now));
            last = (Stamped { time: now, state: car(now) }, Stamped { time: now, state: camera(now) });
        }
        let through_timeline = renderer.render_at(&mut timeline, 0, now).unwrap();
        let (car_at, camera_at) = (extrapolate(Predict::Linear, None, &last.0, now - last.0.time), extrapolate(Predict::Linear, None, &last.1, now - last.1.time));
        let body = usdcam::glam::Mat4::from_rotation_translation(car_at.1.as_quat(), car_at.0.as_vec3());
        let eye: Vec3 = camera_at.0.as_vec3();
        let direct = renderer.render(eye, Mat3::from_quat(camera_at.1.as_quat()), &[(0, body)].into()).unwrap();
        assert!(red(&direct) > 200, "frame {frame}: the car is in sight ({} red pixels)", red(&direct));
        if through_timeline != direct {
            differing.push(frame);
        }
        let motion = timeline.motion(Kind::Body, 0).unwrap();
        assert!((motion.velocity - car_v).length() < 1e-9 && (motion.angular_velocity - car_w).length() < 1e-9, "frame {frame}: {motion:?}");
        assert!((timeline.motion(Kind::Camera, 0).unwrap().velocity - camera_v).length() < 1e-9);
    }
    assert!(differing.is_empty(), "frames drawn otherwise through the timeline: {differing:?}");
}
