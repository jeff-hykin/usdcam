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

/// The ground just under a slab, over the ground in the open beside it, with the look's contact occlusion and without.
fn under_over_open(contact: f32, slab_x: f32) -> f32 {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/contact.usda");
    let mut stage = Stage::open(path, &Look::default(), &Default::default()).unwrap();
    stage.scene.grade.occlusion = usdcam::ao::Occlusion { strength: 0.0, radius: 1.0, contact, contact_distance: 1.5, ..Default::default() };
    // Low and in front, so the ground under each slab's near edge shows.
    let lens = Lens::from_fovy(640, 480, 60.0);
    let pose = Pose::look_at([slab_x, -6.0, 1.5], [slab_x, 0.0, 0.2], [0.0, 0.0, 1.0]);
    let look = Look { samples: 1, contact_shadows: true, ..Look::default() };
    let image = Camera::new(&stage, lens.clone(), look).unwrap().render(&pose).unwrap();
    let under = at(&image, &lens, &pose, [slab_x, -0.3, 0.0]) as f32;
    let open = at(&image, &lens, &pose, [slab_x + 1.5, -0.3, 0.0]) as f32;
    under / open.max(1.0)
}

#[test]
fn contact_occlusion_darkens_most_where_no_lamp_reaches() {
    // Contact occlusion takes only ambient light: under the lit slab the lamp still reaches the ground, under the dark
    // one the faint dome is all the light there is.
    let (lit_off, lit_on) = (under_over_open(0.0, 0.0), under_over_open(1.0, 0.0));
    let (dark_off, dark_on) = (under_over_open(0.0, 9.0), under_over_open(1.0, 9.0));
    let (lit, dark) = (lit_on / lit_off, dark_on / dark_off);
    assert!(dark < 0.5, "under the dark slab with contact occlusion {dark_on} vs without {dark_off}");
    assert!(lit > dark + 0.3, "kept under the lit slab {lit} vs under the dark one {dark}");
}

#[test]
fn a_baked_lamp_near_the_camera_takes_its_live_shadow_without_doubling_its_light() {
    // Baked, the post's shadow is the bake's (no lamp shadows) or the lamp's live shadow map (the nearest lamp casts
    // one, a shadowmask); either way the open ground takes the lamp's light once.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/night_baked.usda");
    let mut stage = Stage::open(path, &Look::default(), &Default::default()).unwrap();
    stage.scene.grade.bake = true;
    let (behind, open) = ([2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]);
    stage.scene.grade.night.lamp_shadows = 0;
    let (image, lens, pose) = render(&stage);
    let (baked_shadow, baked_open) = (at(&image, &lens, &pose, behind), at(&image, &lens, &pose, open));
    stage.scene.grade.night.lamp_shadows = 1;
    let (image, lens, pose) = render(&stage);
    let (live_shadow, live_open) = (at(&image, &lens, &pose, behind), at(&image, &lens, &pose, open));
    assert!(baked_shadow + 60 < baked_open, "baked: behind the post {baked_shadow} vs open {baked_open}");
    assert!(live_shadow + 60 < live_open, "live: behind the post {live_shadow} vs open {live_open}");
    assert!(live_open.abs_diff(baked_open) < 15, "open ground live {live_open} vs baked {baked_open}");
}

#[test]
fn something_at_the_lens_does_not_darken_the_ground_ahead() {
    // A robot's own shell a few centimeters from its lens is in the depth buffer; the contact ray from the ground a
    // meter ahead passes it on screen and, without `Look::contact_near`, took it as an overhang (a dark patch in its
    // shape, fixed in the image).
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/contact_lens.usda");
    let ground = |shell: bool, contact_near: f32| {
        let mut stage = Stage::open(path, &Look::default(), &Default::default()).unwrap();
        stage.scene.grade.occlusion = usdcam::ao::Occlusion { strength: 0.0, radius: 2.0, contact: 1.0, contact_distance: 2.0, ..Default::default() };
        if !shell {
            stage.scene.parts.retain(|p| !p.prims.iter().any(|(prim, _)| prim.ends_with("/Shell")));
            stage.scene.placements.retain(|p| !p.prim.ends_with("/Shell"));
        }
        let lens = Lens::from_fovy(640, 480, 60.0);
        let pose = Pose::look_at([0.0, 0.0, 0.5], [0.0, 1.2, 0.0], [0.0, 0.0, 1.0]);
        let look = Look { samples: 1, contact_shadows: true, contact_near, reflections: None, ..Look::default() };
        let image = Camera::new(&stage, lens.clone(), look).unwrap().render(&pose).unwrap();
        at(&image, &lens, &pose, [0.0, 1.0, 0.0])
    };
    let clear = ground(false, 0.3);
    let kept = ground(true, 0.3);
    let old = ground(true, 0.0);
    assert!(kept.abs_diff(clear) <= 3, "with the shell {kept} vs without {clear}");
    assert!(old + 20 < clear, "the shell taken as an occluder (contact_near 0) should darken it: {old} vs {clear}");
}

#[test]
fn cameras_at_one_pose_draw_the_same_first_frame_under_a_baked_moon() {
    // A baked night street under a moon, a lamp drawing its live shadow, nothing moving: every camera at one pose draws the same first frame, rig after rig.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/night_baked.usda");
    let mut stage = Stage::open(path, &Look::default(), &Default::default()).unwrap();
    stage.scene.grade.bake = true;
    stage.scene.grade.night.lamp_shadows = 1;
    stage.scene.grade.night.moon_shadows = 1;
    stage.scene.sun = Some(usdcam::scene::Sun { direction: [0.3, 0.2, -1.0].into(), irradiance: [0.05, 0.05, 0.06].into(), shadows: true });
    let (lens, pose) = view();
    let look = Look { samples: 1, ..Look::default() };
    let mut first: Option<Vec<u8>> = None;
    for _ in 0..3 {
        let camera = Camera::new(&stage, lens.clone(), look.clone()).unwrap();
        let mut cameras = camera.others((1..6).map(|_| (lens.clone(), look.clone())).collect(), &usdcam::Agx::builtin()).unwrap();
        cameras.insert(0, camera);
        let mut rig = usdcam::Rig::new(cameras);
        let images = rig.render(&[pose; 6]).unwrap();
        let reference = first.get_or_insert_with(|| images[0].data.clone());
        for (k, image) in images.iter().enumerate() {
            assert!(image.data == *reference, "camera {k}'s first frame differs from the first rig's camera 0");
        }
    }
}

#[test]
fn a_lamp_fades_in_as_the_camera_nears_inside_the_lamp_distance() {
    let stage = stage();
    let (lens, pose) = view();
    // The camera is about 7.8 m from the lamp (0, 0, 3); it fades in over 4 m inside the lamp distance.
    let pool = |lamp_distance: f32| {
        let mut look = Look::default();
        look.samples = 1;
        look.lamp_distance = lamp_distance;
        look.lamp_fade = 4.0;
        let mut camera = Camera::new(&stage, lens.clone(), look).unwrap();
        // Toward the pool's edge, where even its full light does not clip to white.
        at(&camera.render(&pose).unwrap(), &lens, &pose, [-4.5, -2.25, 0.0])
    };
    let (out, halfway, full) = (pool(7.0), pool(9.8), pool(13.0));
    assert!(out + 30 < halfway && halfway + 30 < full, "out {out}, halfway {halfway}, full {full}");
}
