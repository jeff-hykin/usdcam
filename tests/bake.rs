//! Light baked onto still geometry: a lamp's light where it reaches, the shadow of what stands in its way, and the
//! sky a surface sees, on a ground and a box under a downlight.

use usdcam::bake::{bake, Baked, Light, Settings, TILE};
use usdcam::glam::{Mat4, Vec3};
use usdcam::scene::{Lamp, Mesh, Part, Placement, Scene, Vertex};

fn quad(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Vec<Vertex> {
    let n = (b - a).cross(c - a).normalize();
    [a, b, c, a, c, d].iter().map(|p| Vertex::new(*p, n, usdcam::glam::Vec2::ZERO)).collect()
}

/// A unit box (corners 0 and 1), its faces outward.
fn unit_box() -> Vec<Vertex> {
    let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
    [
        quad(v(0., 0., 1.), v(1., 0., 1.), v(1., 1., 1.), v(0., 1., 1.)),
        quad(v(0., 0., 0.), v(0., 1., 0.), v(1., 1., 0.), v(1., 0., 0.)),
        quad(v(0., 0., 0.), v(1., 0., 0.), v(1., 0., 1.), v(0., 0., 1.)),
        quad(v(1., 1., 0.), v(0., 1., 0.), v(0., 1., 1.), v(1., 1., 1.)),
        quad(v(1., 0., 0.), v(1., 1., 0.), v(1., 1., 1.), v(1., 0., 1.)),
        quad(v(0., 1., 0.), v(0., 0., 0.), v(0., 0., 1.), v(0., 1., 1.)),
    ]
    .concat()
}

/// A 20 m ground at z = 0 (a part), a 2 m box standing at x 4..6 (a placement), a downlight 6 m above the origin.
fn stage() -> (Scene, Lamp) {
    let ground = quad(Vec3::new(-10., -10., 0.), Vec3::new(10., -10., 0.), Vec3::new(10., 10., 0.), Vec3::new(-10., 10., 0.));
    let lamp = Lamp { position: Vec3::new(0., 0., 6.), axis: Vec3::NEG_Z, intensity: Vec3::splat(36.0), omni: false, cone: 80f32.to_radians().cos(), softness: 0.0 };
    let scene = Scene {
        shadowless: Default::default(),
        materials: Vec::new(),
        parts: vec![Part { body: None, material: 0, vertices: ground, prims: Vec::new(), lod: None }],
        meshes: vec![Mesh { vertices: unit_box(), low: Vec3::ZERO, high: Vec3::ONE }],
        placements: vec![Placement { mesh: 0, material: 0, body: None, transform: Mat4::from_scale_rotation_translation(Vec3::new(2., 2., 2.), Default::default(), Vec3::new(4., -1., 0.)), lod: None, prim: String::new() }],
        lods: Vec::new(),
        sun: None,
        fill_suns: Vec::new(),
        dome: None,
        lamps: vec![lamp.clone()],
        tone_map: None,
        scene_lamps: None,
        grade: Default::default(),
        bounds: (Vec3::splat(-10.), Vec3::splat(10.)),
        splats: Vec::new(),
        semantics: Default::default(),
    };
    (scene, lamp)
}

/// A lamp's cone and range fade at `at`, as the renderer shapes a slot's lamp (world.rs `lamp_shaping`, Bevy's fade).
fn shaped(lamp: &Lamp, at: Vec3) -> f32 {
    let to = at - lamp.position;
    let off_axis = to.normalize().dot(lamp.axis.normalize());
    let shaping = if lamp.omni {
        1.0
    } else if lamp.cone <= -1.0 {
        off_axis.max(0.0)
    } else {
        let blend = (1.0 - lamp.cone) * lamp.softness.clamp(0.0, 1.0);
        if blend <= 0.0 {
            if off_axis > lamp.cone { 1.0 } else { 0.0 }
        } else {
            let f = ((off_axis - lamp.cone) / blend).clamp(0.0, 1.0);
            f * f * (3.0 - 2.0 * f)
        }
    };
    let reach2 = lamp.intensity.max_element() * 255.0 * 12.92;
    shaping * (1.0 - (to.length_squared() / reach2).powi(2)).clamp(0.0, 1.0).powi(2)
}

/// The baked light at a point of the ground (a part): its texel, found in the tile holding the triangle under it.
fn ground_light(baked: &Baked, scene: &Scene, at: Vec3) -> Vec3 {
    let vertices = &scene.parts[0].vertices;
    for tile in &baked.parts[0] {
        for (k, &t) in tile.triangles.iter().enumerate() {
            let t = t as usize;
            let p: Vec<Vec3> = (0..3).map(|c| Vec3::from(vertices[3 * t + c].position)).collect();
            let area = (p[1] - p[0]).cross(p[2] - p[0]).z;
            let b = [(p[1] - at).cross(p[2] - at).z / area, (p[2] - at).cross(p[0] - at).z / area, (p[0] - at).cross(p[1] - at).z / area];
            if b.iter().all(|&x| x >= -1e-6) {
                let uv = (0..3).fold([0.0f32; 2], |acc, c| [acc[0] + b[c] * tile.uvs[3 * k + c][0], acc[1] + b[c] * tile.uvs[3 * k + c][1]]);
                let (slot, page) = (tile.slot, baked.page_size as f32);
                let x = ((slot.rect[0] + uv[0] * (slot.rect[2] - slot.rect[0])) * page) as usize;
                let y = ((slot.rect[1] + uv[1] * (slot.rect[3] - slot.rect[1])) * page) as usize;
                let at_texel = y * baked.page_size as usize + x;
                let v = baked.pages[slot.page as usize][at_texel];
                // Plus its slots' lamps, as the renderer lights them (the ground faces up).
                let slots = baked.slots[slot.page as usize][at_texel];
                let mut light = Vec3::new(v[0].to_f32(), v[1].to_f32(), v[2].to_f32());
                for k in 0..usdcam::bake::MAX_SLOTS {
                    if slots[2 * k] > 0 {
                        let lamp = &scene.lamps[slots[2 * k] as usize - 1];
                        let to = lamp.position - at;
                        let unshadowed = slots[2 * k + 1] as f32 / 255.0;
                        light += lamp.intensity * unshadowed * shaped(lamp, at) * to.normalize().z.max(0.0) / to.length_squared();
                    }
                }
                return light;
            }
        }
    }
    panic!("{at} is off the baked ground");
}

#[test]
fn a_street_long_part_keeps_its_texel_size() {
    // A 400 m strip of ground as one part: its tiles, not one squeezed layout.
    let ground = quad(Vec3::new(-200., -2., 0.), Vec3::new(200., -2., 0.), Vec3::new(200., 2., 0.), Vec3::new(-200., 2., 0.));
    let mut many = Vec::new();
    for k in 0..40 {
        let x = -200.0 + 10.0 * k as f32;
        many.extend(quad(Vec3::new(x, -2., 0.), Vec3::new(x + 10., -2., 0.), Vec3::new(x + 10., 2., 0.), Vec3::new(x, 2., 0.)));
    }
    let _ = ground;
    let (mut scene, _) = stage();
    scene.parts[0].vertices = many;
    scene.meshes.clear();
    scene.placements.clear();
    let sky = |_: Vec3| Vec3::ONE;
    let settings = Settings { texels_per_meter: 4.0, page_size: 256, sky_rays: 1, lamp_near: 0.1, bounce_rays: 0, second_bounce_rays: 0, bounces: 2, stream_pages: false, slot_lamps: 4, ..Default::default() };
    let baked = bake(&scene, &|_| true, &Light { lamps: &[], sky: &sky, moon: None }, &settings);
    assert!(baked.parts[0].len() >= 12, "{} tiles", baked.parts[0].len());
    for tile in &baked.parts[0] {
        let r = tile.slot.rect;
        let meters = 4.0 + 2.0 * TILE;
        // Each tile's rectangle is about its size at 4 texels a meter (not shrunk to fit).
        assert!((r[2] - r[0]) * 256.0 <= meters * 4.0 + 8.0 && (r[2] - r[0]).max(r[3] - r[1]) * 256.0 >= 15.0, "{r:?}");
    }
}

#[test]
fn a_lamp_lights_the_ground_and_the_box_shadows_it() {
    let (scene, lamp) = stage();
    let sky = |_: Vec3| Vec3::ZERO;
    let settings = Settings { texels_per_meter: 8.0, page_size: 512, sky_rays: 16, lamp_near: 0.1, bounce_rays: 0, second_bounce_rays: 0, bounces: 2, stream_pages: false, slot_lamps: 4, ..Default::default() };
    let baked = bake(&scene, &|_| true, &Light { lamps: std::slice::from_ref(&lamp), sky: &sky, moon: None }, &settings);
    // Straight under it: I / d^2.
    let under = ground_light(&baked, &scene, Vec3::new(0.0, 0.0, 0.0));
    assert!((under.x - 1.0).abs() < 0.05, "under the lamp {under}");
    // 3 m out on the open side, well inside the cone (Blender's spot: full intensity there): I cos / d^2.
    let open = ground_light(&baked, &scene, Vec3::new(-3.0, 0.0, 0.0));
    let expected = 36.0 * (6.0 / 45f32.sqrt()) / 45.0;
    assert!((open.x - expected).abs() < 0.05 * expected, "open ground {open} vs {expected}");
    // Behind the box (x 4..6, 2 m tall, from a lamp 6 m up): its shadow reaches from x = 6 to 9.
    let shadowed = ground_light(&baked, &scene, Vec3::new(7.5, 0.0, 0.0));
    assert!(shadowed.x < 1e-3, "in the box's shadow {shadowed}");
    // The same distance out on the other side is lit.
    let mirrored = ground_light(&baked, &scene, Vec3::new(-7.5, 0.0, 0.0));
    assert!(mirrored.x > 0.05, "the open side {mirrored}");
}

#[test]
fn the_sky_lights_what_sees_it() {
    let (scene, _) = stage();
    let sky = |_: Vec3| Vec3::splat(0.5);
    let settings = Settings { texels_per_meter: 8.0, page_size: 512, sky_rays: 256, lamp_near: 0.1, bounce_rays: 0, second_bounce_rays: 0, bounces: 2, stream_pages: false, slot_lamps: 4, ..Default::default() };
    let baked = bake(&scene, &|_| true, &Light { lamps: &[], sky: &sky, moon: None }, &settings);
    // Open ground sees the whole sky: 0.5.
    let open = ground_light(&baked, &scene, Vec3::new(-8.0, 5.0, 0.0));
    assert!((open.x - 0.5).abs() < 0.02, "open {open}");
    // Right at the box's foot about half the sky is gone.
    let foot = ground_light(&baked, &scene, Vec3::new(3.9, 0.0, 0.0));
    assert!(foot.x < 0.4 && foot.x > 0.15, "at the foot {foot}");
}

#[test]
fn what_moves_is_not_baked() {
    let (mut scene, lamp) = stage();
    scene.placements[0].body = Some(3);
    let sky = |_: Vec3| Vec3::ZERO;
    let settings = Settings { texels_per_meter: 8.0, page_size: 512, sky_rays: 4, lamp_near: 0.1, bounce_rays: 0, second_bounce_rays: 0, bounces: 2, stream_pages: false, slot_lamps: 4, ..Default::default() };
    let baked = bake(&scene, &|body| body.is_none(), &Light { lamps: std::slice::from_ref(&lamp), sky: &sky, moon: None }, &settings);
    assert!(baked.placements[0].is_none() && baked.mesh_uvs[0].is_none());
    // Nor does it shadow the ground: the live renderer casts what moves.
    let behind = ground_light(&baked, &scene, Vec3::new(7.5, 0.0, 0.0));
    assert!(behind.x > 0.05, "{behind}");
}

#[test]
fn where_a_moving_body_stands_does_not_change_the_bake_key() {
    let (mut scene, lamp) = stage();
    scene.placements[0].body = Some(3);
    let sky = |_: Vec3| Vec3::ZERO;
    let settings = Settings { texels_per_meter: 8.0, page_size: 512, sky_rays: 4, lamp_near: 0.1, bounce_rays: 0, second_bounce_rays: 0, bounces: 2, stream_pages: false, slot_lamps: 4, ..Default::default() };
    let light = Light { lamps: std::slice::from_ref(&lamp), sky: &sky, moon: None };
    let still = |body: Option<usize>| body.is_none();
    let before = usdcam::bake::key(&scene, &still, &light, &settings);
    scene.placements[0].transform = Mat4::from_translation(Vec3::new(-3., 2., 0.1));
    assert_eq!(before, usdcam::bake::key(&scene, &still, &light, &settings), "a robot spawned elsewhere must reuse the bake");
    // A still placement moving does change it.
    scene.placements[0].body = None;
    let still_here = usdcam::bake::key(&scene, &still, &light, &settings);
    scene.placements[0].transform = Mat4::from_translation(Vec3::new(5., 2., 0.1));
    assert_ne!(still_here, usdcam::bake::key(&scene, &still, &light, &settings));
}

#[test]
fn a_cone_lamp_shapes_light_as_a_blender_spot() {
    // Cycles' spot mask (intern/cycles/kernel/light/spot.h): smoothstep((cos - cos_half) / ((1 - cos_half) blend)).
    let cos_half = 60f32.to_radians().cos();
    let blender = |cos: f32, blend: f32| {
        let x = ((cos - cos_half) / ((1.0 - cos_half) * blend)).clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    for blend in [0.15f32, 0.5, 1.0] {
        let mut lamp = Lamp { position: Vec3::new(0., 0., 10.), axis: Vec3::NEG_Z, intensity: Vec3::splat(100.0), omni: false, cone: cos_half, softness: blend };
        // Ground in 5 m quads (a triangle longer than a tile is left to the live lights).
        let ground: Vec<Vertex> = (0..12)
            .flat_map(|k| {
                let x = -30.0 + 5.0 * k as f32;
                quad(Vec3::new(x, -1., 0.), Vec3::new(x + 5., -1., 0.), Vec3::new(x + 5., 1., 0.), Vec3::new(x, 1., 0.))
            })
            .collect();
        let (mut scene, _) = stage();
        scene.parts[0].vertices = ground;
        scene.placements.clear();
        scene.meshes.clear();
        lamp.position = Vec3::new(0., 0., 10.);
        // The slots name the bake's lamps, which `ground_light` reads from the stage.
        scene.lamps = vec![lamp.clone()];
        let sky = |_: Vec3| Vec3::ZERO;
        let settings = Settings { texels_per_meter: 4.0, page_size: 512, sky_rays: 1, lamp_near: 0.1, bounce_rays: 0, second_bounce_rays: 0, bounces: 2, stream_pages: false, slot_lamps: 4, ..Default::default() };
        let baked = bake(&scene, &|_| true, &Light { lamps: std::slice::from_ref(&lamp), sky: &sky, moon: None }, &settings);
        let want = |x: f32| {
            let d2 = Vec3::new(x, 0.0, 0.0).distance_squared(lamp.position);
            let cos = 10.0 / d2.sqrt();
            let range = (100.0f32 * 255.0 * 12.92).sqrt();
            let window = (1.0 - (d2 / (range * range)).powi(2)).clamp(0.0, 1.0).powi(2);
            100.0 * blender(cos, blend) * window * cos / d2
        };
        for x in [0.0f32, 8.0, 14.0, 16.0, 17.0, 20.0] {
            let got = ground_light(&baked, &scene, Vec3::new(x, 0.0, 0.0)).x;
            // The texel holding x is a quarter meter wide: Blender's light anywhere across it, give or take 2%.
            let span: Vec<f32> = (0..=10).map(|k| want(x - 0.3 + 0.06 * k as f32)).collect();
            let (low, high) = (span.iter().cloned().fold(f32::MAX, f32::min), span.iter().cloned().fold(0.0, f32::max));
            assert!(got >= low * 0.98 - 1e-4 && got <= high * 1.02 + 1e-4, "blend {blend} x {x}: {got} not in {low}..{high}");
        }
    }
}

#[test]
fn the_marks_say_which_prims_the_bake_holds() {
    let (mut scene, lamp) = stage();
    let triangles = scene.parts[0].vertices.len() as u32;
    scene.parts[0].prims = vec![("/World/ground".into(), triangles)];
    scene.placements[0].prim = "/World/box".into();
    let sky = |_: Vec3| Vec3::ONE;
    let settings = Settings { texels_per_meter: 4.0, page_size: 256, sky_rays: 1, lamp_near: 0.1, bounce_rays: 0, second_bounce_rays: 0, bounces: 2, stream_pages: false, slot_lamps: 4, ..Default::default() };
    let baked = bake(&scene, &|_| true, &Light { lamps: std::slice::from_ref(&lamp), sky: &sky, moon: None }, &settings);
    let marks = usdcam::bake::baked_prims(&scene, &baked);
    assert_eq!(marks["/World/ground"], (triangles / 3, triangles / 3));
    assert_eq!(marks["/World/box"].1, 12);
    let layer = usdcam::bake::marks_usda(&scene, &baked, 7, &settings, std::slice::from_ref(&lamp));
    assert!(layer.contains("over \"World\""), "{layer}");
    assert!(layer.contains("over \"ground\""), "{layer}");
    assert!(layer.contains("custom bool dimos:bake:baked = 1"), "{layer}");
    assert!(layer.contains("dimos:bake:sourceHash = \"0000000000000007\""), "{layer}");
}

#[test]
fn a_texel_keeps_as_many_of_its_lamps_apart_as_asked() {
    // Three lamps over the open ground: kept apart up to the setting (the rest baked in), the same light either way.
    let (mut scene, lamp) = stage();
    scene.placements.clear();
    scene.meshes.clear();
    scene.lamps = [-1.0f32, 0.0, 1.0].iter().map(|&x| Lamp { position: Vec3::new(x, 0., 6.), ..lamp.clone() }).collect();
    let sky = |_: Vec3| Vec3::ZERO;
    let at = Vec3::new(-6.0, 3.0, 0.0);
    let mut lights = Vec::new();
    for keep in [1u32, 2, 4] {
        let settings = Settings { texels_per_meter: 4.0, page_size: 256, sky_rays: 1, lamp_near: 0.1, bounce_rays: 0, second_bounce_rays: 0, bounces: 2, stream_pages: false, slot_lamps: keep, ..Default::default() };
        let baked = bake(&scene, &|_| true, &Light { lamps: &scene.lamps, sky: &sky, moon: None }, &settings);
        let named = baked.slots.iter().flatten().map(|s| (0..4).filter(|&k| s[2 * k] > 0).count()).max().unwrap();
        assert_eq!(named, keep.min(3) as usize, "lamps kept apart with {keep}");
        lights.push(ground_light(&baked, &scene, at));
    }
    for l in &lights[1..] {
        assert!((l.x - lights[0].x).abs() < 0.03 * lights[0].x, "{lights:?}");
    }
}

#[test]
fn streamed_pages_keep_their_density_an_area_a_page() {
    // A 2 km strip 20 m wide in 10 m squares (diagonals under a tile): its 32 m tiles at 8 texels a meter fit three
    // a 512-texel page, so it needs about 21 pages, more than MAX_PAGES.
    let mut many = Vec::new();
    for k in 0..200 {
        let x = -1000.0 + 10.0 * k as f32;
        many.extend(quad(Vec3::new(x, -10., 0.), Vec3::new(x + 10., -10., 0.), Vec3::new(x + 10., 10., 0.), Vec3::new(x, 10., 0.)));
    }
    let (mut scene, _) = stage();
    scene.parts[0].vertices = many;
    scene.meshes.clear();
    scene.placements.clear();
    let sky = |_: Vec3| Vec3::ONE;
    let settings = Settings { texels_per_meter: 8.0, page_size: 512, sky_rays: 1, lamp_near: 0.1, bounce_rays: 0, second_bounce_rays: 0, bounces: 2, stream_pages: true, slot_lamps: 4, ..Default::default() };
    let baked = bake(&scene, &|_| true, &Light { lamps: &[], sky: &sky, moon: None }, &settings);
    assert!(baked.pages.len() > usdcam::bake::MAX_PAGES as usize, "{} pages", baked.pages.len());
    assert_eq!(baked.page_bounds.len(), baked.pages.len());
    // Each page holds one stretch of the strip, not tiles from all along it.
    for b in &baked.page_bounds {
        assert!(b[2] - b[0] < 600.0, "a page spans {} m", b[2] - b[0]);
    }
    // Handed over as lit, a few at once, the pages come in order and match the whole bake's.
    for at_once in [1, 3] {
        let mut handed = Vec::new();
        let mut sink = |page: u32, texels: Vec<[half::f16; 4]>, slots: Vec<[u8; 2 * usdcam::bake::MAX_SLOTS]>, bounds: [f32; 4]| handed.push((page, texels, slots, bounds));
        let streamed = usdcam::bake::bake_into(&scene, &|_| true, &Light { lamps: &[], sky: &sky, moon: None }, &Settings { pages_at_once: at_once, ..settings }, Some(&mut sink));
        assert!(streamed.pages.is_empty() && streamed.slots.is_empty());
        assert_eq!(handed.len(), baked.pages.len());
        for (k, (page, texels, slots, bounds)) in handed.into_iter().enumerate() {
            assert_eq!(page as usize, k);
            assert!(texels == baked.pages[k] && slots == baked.slots[k] && bounds == baked.page_bounds[k], "page {k} differs");
        }
    }
}

#[test]
fn the_gpu_lights_texels_as_the_cpu_does() {
    if !usdcam::bake::gpu_available() {
        eprintln!("no GPU with ray queries: skipped");
        return;
    }
    let (mut scene, lamp) = stage();
    // A gray material, so light bounces.
    scene.materials = vec![usdcam::scene::Material {
        color: [0.5; 3],
        texture: None,
        roughness: 0.5,
        clearcoat: 0.0,
        clearcoat_roughness: 0.01,
        opacity: 1.0,
        emission: [0.0; 3],
        texture_scale: [1.0; 4],
        texture_bias: [0.0; 4],
        texture_wrap: [usdcam::scene::Wrap::Repeat; 2],
        normal_map: None,
        emission_map: None,
        occlusion_map: None,
        roughness_map: None,
        metallic: None,
        metallic_map: None,
        st_transform: None,
        vertex_color: false,
        opacity_from_texture: false,
        alpha_cutoff: None,
    }];
    let sky = |d: Vec3| Vec3::new(0.2, 0.3, 0.5) * (0.5 + 0.5 * d.z.max(0.0));
    let moon_light = Some((Vec3::new(0.3, 0.2, -1.0).normalize(), Vec3::new(0.05, 0.06, 0.1)));
    let black = |_: Vec3| Vec3::ZERO;
    let lamps = [lamp];
    // Each light alone, then all: (name, lamps, sky, moon, bounce rays).
    let cases: [(&str, &[Lamp], &(dyn Fn(Vec3) -> Vec3 + Sync), Option<(Vec3, Vec3)>, u32); 5] = [
        ("lamp", &lamps, &black, None, 0),
        ("sky", &[], &sky, None, 0),
        ("moon", &[], &black, moon_light, 0),
        ("lamp bounce", &lamps, &black, None, 64),
        ("all", &lamps, &sky, moon_light, 64),
    ];
    let mut worst = 0.0f32;
    for (name, lamps, sky, moon, bounce_rays) in cases {
        let light = Light { lamps, sky, moon };
        let cpu = Settings { texels_per_meter: 4.0, page_size: 512, sky_rays: 256, bounce_rays, ..Default::default() };
        let gpu = Settings { gpu: true, ..cpu };
        let (a, b) = (bake(&scene, &|_| true, &light, &cpu), bake(&scene, &|_| true, &light, &gpu));
        let (mut sum_a, mut sum_b, mut same_slots, mut covered) = (Vec3::ZERO, Vec3::ZERO, 0usize, 0usize);
        for (page, (page_a, page_b)) in a.pages.iter().zip(&b.pages).enumerate() {
            for (k, (ta, tb)) in page_a.iter().zip(page_b).enumerate() {
                if ta[3].to_f32() == 0.0 {
                    continue;
                }
                covered += 1;
                sum_a += Vec3::new(ta[0].to_f32(), ta[1].to_f32(), ta[2].to_f32());
                sum_b += Vec3::new(tb[0].to_f32(), tb[1].to_f32(), tb[2].to_f32());
                same_slots += usize::from(a.slots[page][k] == b.slots[page][k]);
            }
        }
        let ratio = (sum_b + 1e-6) / (sum_a + 1e-6);
        eprintln!("{name}: covered {covered}, cpu light {sum_a}, gpu/cpu {ratio}, same slots {:.3}", same_slots as f32 / covered as f32);
        worst = worst.max((ratio - Vec3::ONE).abs().max_element());
        assert!(same_slots as f32 / covered as f32 > 0.97, "{name}: slots differ");
    }
    let ratio = Vec3::splat(1.0 + worst);
    assert!((ratio - Vec3::ONE).abs().max_element() < 0.02, "gpu/cpu light {ratio}");
}

