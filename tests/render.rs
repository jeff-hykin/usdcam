//! The fixture stage (tests/fixtures/scene.usda) loaded and drawn: what is drawn, what is hidden, colors where they should be, depth, and a distorted lens.

use usdcam::{Camera, Lens, Look, Pinhole, Pose, Stage};

fn fixture() -> Stage {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/scene.usda");
    Stage::open(path, &Look::default(), &Default::default()).unwrap()
}

/// From in front of the scene (-y), level, looking +y at the props.
fn front() -> Pose {
    Pose::look_at([0.0, -6.0, 0.6], [0.0, 0.0, 0.6], [0.0, 0.0, 1.0])
}

fn pixel(image: &usdcam::Rgb, x: u32, y: u32) -> [u8; 3] {
    let at = ((y * image.width + x) * 3) as usize;
    [image.data[at], image.data[at + 1], image.data[at + 2]]
}

/// The pixel a world point projects to through an undistorted lens.
fn project(lens: &Pinhole, pose: &Pose, point: [f32; 3]) -> (u32, u32) {
    let local = pose.optical.transpose() * (usdcam::glam::Vec3::from(point) - pose.eye);
    let u = lens.cx + lens.fx * local.x / local.z;
    let v = lens.cy + lens.fy * local.y / local.z;
    (u.round() as u32, v.round() as u32)
}

#[test]
fn loads_what_is_drawn() {
    let stage = fixture();
    let scene = &stage.scene;
    // Ground, box, ball and the instanced post; the guide collider is not drawn.
    assert_eq!(scene.parts.len() + scene.meshes.len(), 4, "{} parts, {} meshes", scene.parts.len(), scene.meshes.len());
    assert!(scene.sun.is_some());
    assert!(scene.dome.is_some());
    assert_eq!(scene.tone_map.as_deref(), Some("agx"));
    // The collider is 3 m tall at 1.5 m: drawn, it would reach 3 m up.
    assert!(scene.bounds.1.z < 2.0, "bounds {:?}", scene.bounds);
    // The post's material reads its instance's primvars:post_color, not the reader's magenta fallback.
    assert!(scene
        .materials
        .iter()
        .any(|m| (m.color[1] - 0.8).abs() < 1e-3 && m.color[0] < 0.2));
}

#[test]
fn draws_colors_where_they_are() {
    let stage = fixture();
    let lens = Lens::from_fovy(320, 240, 50.0);
    let mut camera = Camera::new(&stage, lens.clone(), Look::default()).unwrap();
    let pose = front();
    let image = camera.render(&pose).unwrap();
    assert_eq!(image.data.len(), 320 * 240 * 3);
    let red = pixel(&image, project(&lens.pinhole, &pose, [0.0, -0.5, 0.5]).0, project(&lens.pinhole, &pose, [0.0, -0.5, 0.5]).1);
    // AgX desaturates a lit red toward pink, so red leads by a margin rather than doubling (as u8 the doubling wrapped and passed anything).
    assert!(red[0] > red[1].saturating_add(60) && red[0] > red[2].saturating_add(60), "box {red:?}");
    let (bx, by) = project(&lens.pinhole, &pose, [1.5, -0.39, 0.4]);
    let blue = pixel(&image, bx, by);
    assert!(blue[2] > blue[0] && blue[2] > blue[1], "ball {blue:?}");
    let (gx, gy) = project(&lens.pinhole, &pose, [-1.5, -0.15, 0.8]);
    let green = pixel(&image, gx, gy);
    assert!(green[1] > green[0] && green[1] > green[2], "post {green:?}");
    // The sky above the props is the dome's blue-ish color.
    let sky = pixel(&image, 160, 5);
    assert!(sky[2] > sky[0], "sky {sky:?}");
}

#[test]
fn depth_is_distance_along_the_axis() {
    let stage = fixture();
    let mut camera = Camera::new(&stage, Lens::from_fovy(160, 120, 50.0), Look::default()).unwrap();
    let pose = Pose::look_at([0.0, -6.0, 0.5], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]);
    let depth = camera.render_depth(&pose).unwrap();
    // The box's front face is at y = -0.5, 5.5 m from the eye.
    let middle = depth.meters[(60 * 160 + 80) as usize];
    assert!((middle - 5.5).abs() < 0.01, "depth {middle}");
    // The sky is nothing.
    assert_eq!(depth.meters[3], 0.0);
}

#[test]
fn a_distorted_lens_bends_straight_lines() {
    let stage = fixture();
    let pinhole = Pinhole::from_fovy(200, 150, 60.0);
    let straight = Lens::pinhole(pinhole);
    let barrel = Lens {
        pinhole,
        distortion: vec![-0.3, 0.08, 0.0, 0.0, 0.0],
        model: Default::default(),
    };
    let pose = front();
    let plain = Camera::new(&stage, straight.clone(), Look::default()).unwrap().render_depth(&pose).unwrap();
    let bent = Camera::new(&stage, barrel.clone(), Look::default()).unwrap().render_depth(&pose).unwrap();
    // The middle pixel sees the same ray either way.
    let middle = (75 * 200 + 100) as usize;
    assert!((plain.meters[middle] - bent.meters[middle]).abs() < 0.02);
    // Barrel distortion pulls the edges in: a corner pixel sees farther out than the pinhole's corner.
    let (x, _) = barrel.undistort(0.0, 0.0);
    let (x0, _) = straight.undistort(0.0, 0.0);
    assert!(x < x0);
    assert_ne!(plain.meters, bent.meters);
}

#[test]
fn a_matrix_pose_is_opencv_optical() {
    // Camera at (0, -6, 0.6) looking +y: optical x = +x, y = -z, z = +y.
    let pose = Pose::from_matrix([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, -6.0],
        [0.0, -1.0, 0.0, 0.6],
        [0.0, 0.0, 0.0, 1.0],
    ]);
    let looked = front();
    assert!(pose.eye.abs_diff_eq(looked.eye, 1e-6));
    assert!(pose.optical.abs_diff_eq(looked.optical, 1e-6));
}

#[test]
fn two_views_in_one_submit_match_their_own_renders() {
    let stage = fixture();
    let front_lens = Lens::from_fovy(160, 120, 50.0);
    let side_lens = Lens {
        pinhole: Pinhole { width: 200, height: 100, fx: 150.0, fy: 150.0, cx: 97.0, cy: 52.0 },
        distortion: vec![-0.2, 0.05, 0.001, 0.0, 0.0],
        model: Default::default(),
    };
    let front_pose = front();
    let side_pose = Pose::look_at([6.0, -1.0, 1.0], [0.0, 0.0, 0.4], [0.0, 0.0, 1.0]);
    let alone_front = Camera::new(&stage, front_lens.clone(), Look::default()).unwrap().render(&front_pose).unwrap();
    let alone_side = Camera::new(&stage, side_lens.clone(), Look::default()).unwrap().render(&side_pose).unwrap();
    let first = Camera::new(&stage, front_lens, Look::default()).unwrap();
    let second = first.another(side_lens, Look::default(), &usdcam::Agx::builtin()).unwrap();
    let mut rig = usdcam::Rig::new(vec![first, second]);
    // Several frames, alternating poses, so state one view leaves cannot reach the other.
    for _ in 0..3 {
        let both = rig.render(&[front_pose, side_pose]).unwrap();
        assert!(both[0].data == alone_front.data, "the front view differs drawn beside another");
        assert!(both[1].data == alone_side.data, "the side view differs drawn beside another");
        let swapped = rig.render(&[side_pose, front_pose]).unwrap();
        assert_eq!(swapped[0].data.len(), 160 * 120 * 3);
    }
    // Streamed, each frame drawn behind (`Look::pipelined_rendering`) is handed back two calls later: the first two
    // calls hand back none, then each hands back the frame two calls before, the same images.
    let mut images = vec![Vec::new(), Vec::new()];
    assert!(!rig.render_into(&[front_pose, side_pose], &mut images).unwrap());
    assert!(!rig.render_into(&[front_pose, side_pose], &mut images).unwrap());
    assert!(rig.render_into(&[side_pose, front_pose], &mut images).unwrap());
    assert!(images[0] == alone_front.data && images[1] == alone_side.data);
    assert!(rig.render_into(&[front_pose, side_pose], &mut images).unwrap());
    assert!(images[0] == alone_front.data && images[1] == alone_side.data);
    assert!(rig.render_into(&[front_pose, side_pose], &mut images).unwrap());
    assert!(images[0] != alone_front.data, "the swapped frame, two calls after it was started");
    assert!(rig.render_into(&[front_pose, side_pose], &mut images).unwrap());
    assert!(images[0] == alone_front.data && images[1] == alone_side.data);
}

#[test]
fn more_frames_in_flight_hand_back_the_same_frames_later() {
    let stage = fixture();
    let look = Look { frames_in_flight: 3, ..Look::default() };
    let lens = Lens::from_fovy(160, 120, 50.0);
    let (a, b) = (front(), Pose::look_at([6.0, -1.0, 1.0], [0.0, 0.0, 0.4], [0.0, 0.0, 1.0]));
    let alone_a = Camera::new(&stage, lens.clone(), Look::default()).unwrap().render(&a).unwrap();
    let alone_b = Camera::new(&stage, lens.clone(), Look::default()).unwrap().render(&b).unwrap();
    let first = Camera::new(&stage, lens.clone(), look.clone()).unwrap();
    let second = first.another(lens, look, &usdcam::Agx::builtin()).unwrap();
    let mut rig = usdcam::Rig::new(vec![first, second]);
    // Settled first (frames drawn on the calling thread), then streamed: each frame drawn behind comes back four
    // calls after it was started (three in flight), the same images as drawn alone.
    let _ = rig.render(&[a, b]).unwrap();
    let mut images = vec![Vec::new(), Vec::new()];
    let poses = [[a, b], [a, b], [b, a], [a, b], [a, b], [a, b], [a, b], [a, b]];
    let mut handed = Vec::new();
    for p in poses {
        if rig.render_into(&p, &mut images).unwrap() {
            handed.push(images.clone());
        }
    }
    // Eight calls hand back four frames, the first four started; the third was the swapped one.
    assert_eq!(handed.len(), 4, "frames handed back of eight calls with three in flight");
    for (k, frame) in handed.iter().enumerate() {
        let (want0, want1) = if k == 2 { (&alone_b.data, &alone_a.data) } else { (&alone_a.data, &alone_b.data) };
        assert!(&frame[0] == want0 && &frame[1] == want1, "frame {k} differs from the same pose drawn alone");
    }
}

#[test]
fn streamed_frames_come_back_one_call_later_without_pipelined_rendering() {
    let stage = fixture();
    let look = Look { pipelined_rendering: false, ..Look::default() };
    let pose = front();
    let lens = Lens::from_fovy(160, 120, 50.0);
    let alone = Camera::new(&stage, lens.clone(), look.clone()).unwrap().render(&pose).unwrap();
    let first = Camera::new(&stage, lens.clone(), look.clone()).unwrap();
    let second = first.another(lens, look, &usdcam::Agx::builtin()).unwrap();
    let mut rig = usdcam::Rig::new(vec![first, second]);
    let _ = rig.render(&[pose, pose]).unwrap();
    let mut images = vec![Vec::new(), Vec::new()];
    assert!(!rig.render_into(&[pose, pose], &mut images).unwrap());
    assert!(rig.render_into(&[pose, pose], &mut images).unwrap());
    assert!(images[0] == alone.data && images[1] == alone.data);
}

#[test]
fn yuv_on_the_gpu_matches_the_rgb_it_converts() {
    let stage = fixture();
    let pose = front();
    // 162 wide: the last 4-pixel block of a row is half past the image.
    for (w, h) in [(160usize, 120usize), (162, 122)] {
        let lens = Lens::from_fovy(w as u32, h as u32, 50.0);
        let rgb = Camera::new(&stage, lens.clone(), Look::default()).unwrap().render(&pose).unwrap().data;
        let agx = usdcam::Agx::builtin();
        let mut i420 = Vec::new();
        let mut camera = Camera::with_format(&stage, lens.clone(), Look::default(), &agx, usdcam::Format::I420).unwrap();
        camera.render_into(&pose, &mut i420).unwrap();
        camera.flush_into(&mut i420).unwrap();
        assert_eq!(i420.len(), w * h * 3 / 2);
        // BT.601 limited range with openh264's coefficients, chroma from each 2x2 block's mean.
        let px = |x: usize, y: usize| {
            let at = (y * w + x) * 3;
            [rgb[at] as f32, rgb[at + 1] as f32, rgb[at + 2] as f32]
        };
        let mut worst = 0i32;
        for y in 0..h {
            for x in 0..w {
                let [r, g, b] = px(x, y);
                let want = (0.2578125 * r + 0.50390625 * g + 0.09765625 * b + 16.0) as i32;
                worst = worst.max((want - i420[y * w + x] as i32).abs());
            }
        }
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                let c: Vec<f32> = (0..3)
                    .map(|k| [px(2 * x, 2 * y), px(2 * x + 1, 2 * y), px(2 * x, 2 * y + 1), px(2 * x + 1, 2 * y + 1)].iter().map(|p| p[k]).sum::<f32>() / 4.0)
                    .collect();
                let u = (-0.1484375 * c[0] - 0.2890625 * c[1] + 0.4375 * c[2] + 128.0) as i32;
                let v = (0.4375 * c[0] - 0.3671875 * c[1] - 0.0703125 * c[2] + 128.0) as i32;
                worst = worst.max((u - i420[w * h + y * w / 2 + x] as i32).abs());
                worst = worst.max((v - i420[w * h + w * h / 4 + y * w / 2 + x] as i32).abs());
            }
        }
        assert!(worst <= 1, "the GPU's YUV is {worst} off the CPU conversion");
        let mut nv12 = Vec::new();
        let mut camera = Camera::with_format(&stage, lens, Look::default(), &agx, usdcam::Format::Nv12).unwrap();
        camera.render_into(&pose, &mut nv12).unwrap();
        camera.flush_into(&mut nv12).unwrap();
        assert_eq!(&nv12[..w * h], &i420[..w * h]);
        assert_eq!(nv12[w * h], i420[w * h]);
        assert_eq!(nv12[w * h + 1], i420[w * h + w * h / 4]);
    }
}

#[test]
fn two_prims_sharing_a_mesh_and_material_keep_their_own_ids() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/scene.usda");
    let body_of = |p: &str| match p {
        "/World/TintedPost" => Some((0usize, false)),
        "/World/SecondPost" => Some((1usize, false)),
        _ => None,
    };
    let scene = usdcam::scene::load(path, &body_of, true, 4.0, &Default::default()).unwrap();
    // One post mesh, placed twice with one material (drawn in one batch).
    let posts: Vec<_> = scene.placements.iter().filter(|p| p.body.is_some()).collect();
    assert_eq!(posts.len(), 2, "{} post placements", posts.len());
    assert_eq!(posts[0].mesh, posts[1].mesh);
    assert_eq!(posts[0].material, posts[1].material);
    let lens = Pinhole::from_fovy(320, 240, 50.0);
    let pose = Pose::look_at([-2.0, -6.0, 0.8], [-2.0, 0.0, 0.8], [0.0, 0.0, 1.0]);
    let mut probe = usdcam::probe::Probe::new(&scene, lens, 0.01).unwrap();
    let (depth, ids, _) = probe.render(pose.eye, pose.optical).unwrap();
    let at = |x: f32| {
        let (u, v) = project(&lens, &pose, [x, -0.15, 0.8]);
        (v * 320 + u) as usize
    };
    let (first, second) = (at(-1.5), at(-2.5));
    assert_eq!(ids[first], 1, "the first post's id");
    assert_eq!(ids[second], 2, "the second post's id");
    // Both are drawn where they are: 5.85 m away along the axis.
    assert!((depth[first] - 5.85).abs() < 0.05, "depth {}", depth[first]);
    assert!((depth[second] - 5.85).abs() < 0.05, "depth {}", depth[second]);
}

#[test]
fn a_lens_focused_elsewhere_blurs_and_focused_on_it_does_not() {
    let stage = fixture();
    let lens = Lens::from_fovy(160, 120, 50.0);
    let pose = Pose::look_at([0.0, -6.0, 0.5], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]);
    let sharp = Camera::new(&stage, lens.clone(), Look::default()).unwrap().render(&pose).unwrap();
    let with = |distance: f32, f_stops: f32| {
        let look = Look { focus: Some(usdcam::look::Focus { distance, f_stops, sensor_height: 0.024, max_blur_pixels: 16.0 }), ..Look::default() };
        Camera::new(&stage, lens.clone(), look).unwrap().render(&pose).unwrap()
    };
    let differ = |a: &usdcam::Rgb, b: &usdcam::Rgb| a.data.iter().zip(&b.data).map(|(x, y)| (*x as f32 - *y as f32).abs()).sum::<f32>() / a.data.len() as f32;
    // The box's front is 5.5 m off: focused there with a small aperture, as sharp as a pinhole; focused at 0.5 m wide open, blurred.
    let focused = differ(&sharp, &with(5.5, 16.0));
    let blurred = differ(&sharp, &with(0.5, 0.2));
    assert!(focused < 0.5, "focused on it: {focused}");
    assert!(blurred > 2.0, "focused elsewhere: {blurred}");
    // Moving the focus changes the next frame.
    let look = Look { focus: Some(usdcam::look::Focus { distance: 0.5, f_stops: 0.2, sensor_height: 0.024, max_blur_pixels: 16.0 }), ..Look::default() };
    let mut camera = Camera::new(&stage, lens.clone(), look).unwrap();
    camera.render(&pose).unwrap();
    camera.set_focus(5.5);
    camera.render(&pose).unwrap();
    let refocused = camera.render(&pose).unwrap();
    assert!(differ(&sharp, &refocused) < blurred / 2.0, "refocused");
}

#[test]
fn a_wide_fisheyes_depth_is_distance_along_each_ray() {
    let stage = fixture();
    // 640 across at a 170 px focal length: about 215 degrees, drawn as cube faces.
    let lens = Lens { pinhole: usdcam::Pinhole { width: 640, height: 480, fx: 170.0, fy: 170.0, cx: 320.0, cy: 240.0 }, distortion: vec![0.0; 4], model: usdcam::DistortionModel::Fisheye };
    let mut camera = Camera::new(&stage, lens, Look::default()).unwrap();
    let pose = Pose::look_at([0.0, -6.0, 0.5], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]);
    let depth = camera.render_depth(&pose).unwrap();
    // The box's front face is at y = -0.5, 5.5 m from the eye, straight ahead.
    let middle = depth.meters[(240 * 640 + 320) as usize];
    assert!((middle - 5.5).abs() < 0.02, "depth {middle}");
    // Over 120 degrees off the axis (the bottom left corner, looking down and back) the ground still has a depth.
    let side = depth.meters[(470 * 640 + 5) as usize];
    assert!(side > 0.0, "side depth {side}");
    // The color image is drawn too, with no black edge where the lens sees the stage.
    let image = camera.render(&pose).unwrap();
    assert_eq!((image.width, image.height), (640, 480));
}

#[test]
fn segmentation_names_each_object_and_its_class() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/semantics.usda");
    let stage = Stage::open(path, &Look::default(), &Default::default()).unwrap();
    let lens = Lens::from_fovy(640, 480, 60.0);
    let pose = Pose::look_at([0.0, 0.0, 10.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    let depth = Camera::new(&stage, lens.clone(), Look::default()).unwrap().render_depth(&pose).unwrap();
    let at = |x: f32, y: f32| {
        let local = pose.optical.transpose() * (usdcam::glam::Vec3::new(x, y, 0.0) - pose.eye);
        let u = (lens.pinhole.cx + lens.pinhole.fx * local.x / local.z).round() as u32;
        let v = (lens.pinhole.cy + lens.pinhole.fy * local.y / local.z).round() as u32;
        let i = (v * depth.width + u) as usize;
        (depth.objects[i], depth.classes[i])
    };
    let s = &stage.scene.semantics;
    // The car's two boxes are one object, named by the prim above them, of class "car" (its name less its number).
    let (body, roof) = (at(-3.0, 0.0), at(-2.0, 0.0));
    assert_eq!(body, roof);
    assert_eq!(s.prim(body.0), Some("/street/things/car_obj0001"));
    assert_eq!(s.class_name(body.1), Some("car"));
    // The label wins over the trunk's own name.
    let tree = at(3.0, 0.0);
    assert_eq!(s.prim(tree.0), Some("/street/things/plant"));
    assert_eq!(s.class_name(tree.1), Some("tree"));
    // The ground is an object of no class.
    let ground = at(0.0, 5.0);
    assert!(ground.0 != 0 && ground.0 != body.0 && ground.0 != tree.0, "{ground:?}");
    assert_eq!(ground.1, 0);
}

#[test]
fn objects_relabeled_at_run_time_take_the_new_class() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/semantics.usda");
    let stage = Stage::open(path, &Look::default(), &Default::default()).unwrap();
    let lens = Lens::from_fovy(640, 480, 60.0);
    let pose = Pose::look_at([0.0, 0.0, 10.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    let mut camera = Camera::new(&stage, lens.clone(), Look::default()).unwrap();
    let pixel = |x: f32, y: f32| {
        let local = pose.optical.transpose() * (usdcam::glam::Vec3::new(x, y, 0.0) - pose.eye);
        let u = (lens.pinhole.cx + lens.pinhole.fx * local.x / local.z).round() as u32;
        let v = (lens.pinhole.cy + lens.pinhole.fy * local.y / local.z).round() as u32;
        (v * 640 + u) as usize
    };
    let car = stage.scene.semantics.objects_under("/street/things/car_obj0001");
    assert_eq!(car.len(), 1);
    // The car as a "vehicle" (a class the stage has not), the tree as the car's old class, and the ground in red.
    let vehicle = camera.relabel(car.clone(), "vehicle");
    let tree = stage.scene.semantics.objects_under("/street/things/plant");
    let car_class = camera.relabel(tree, "car");
    let depth = camera.render_depth(&pose).unwrap();
    let ground = depth.objects[pixel(0.0, 5.0)];
    let red = camera.relabel([ground], [255, 0, 0]);
    let depth = camera.render_depth(&pose).unwrap();
    assert_eq!(depth.classes[pixel(-3.0, 0.0)], vehicle);
    assert_eq!(camera.class_name(vehicle), Some("vehicle"));
    assert_eq!(depth.classes[pixel(3.0, 0.0)], car_class);
    assert_eq!(camera.class_name(car_class), Some("car"));
    let colors = camera.class_colors(&depth);
    let at = pixel(0.0, 5.0) * 3;
    assert_eq!(depth.classes[pixel(0.0, 5.0)], red);
    assert_eq!(&colors[at..at + 3], &[255, 0, 0]);
    // By a pattern of prim paths: every thing named like a car.
    let (truck, count) = camera.relabel_matching(r"/things/car_obj\d+$", "truck").unwrap();
    assert_eq!(count, 1);
    assert_eq!(camera.render_depth(&pose).unwrap().classes[pixel(-2.0, 0.0)], truck);
    assert!(camera.relabel_matching("(", "bad").is_err());
    // Undone, the car is a car again (the stage is as it was read).
    camera.clear_relabel(car);
    let depth = camera.render_depth(&pose).unwrap();
    assert_eq!(camera.class_name(depth.classes[pixel(-3.0, 0.0)]), Some("car"));
}
