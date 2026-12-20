//! The Bevy spike: usdcam's scene (its USD reader and cache) drawn by headless Bevy 0.20, two 1080p cameras to
//! textures with CPU readback, timed like examples/stream_bench.rs.
//!
//!     usdcam_bevy_spike <stage.usda> <poses.jsonl> [frames] [cameras] [--shadows] [--ssao] [--save DIR]
//!
//! Poses are T_world_cam lines; camera i looks the opposite way of camera 0 when i is odd (a rear camera).

mod splats;

use std::collections::HashMap;
use std::io::BufRead;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use bevy::{
    app::SubApps,
    asset::RenderAssetUsages,
    camera::{
        primitives::Aabb,
        visibility::{NoAutoAabb, VisibilityRange},
        Exposure, Hdr, RenderTarget,
    },
    core_pipeline::tonemapping::Tonemapping,
    image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    light::{DirectionalLightShadowMap, GeneratedEnvironmentMapLight, GlobalAmbientLight, Skybox},
    mesh::{Indices, PrimitiveTopology},
    pbr::ScreenSpaceAmbientOcclusion,
    prelude::*,
    render::{
        view::{ColorGrading, ColorGradingGlobal, ColorGradingSection},
        gpu_readback::{Readback, ReadbackComplete},
        render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages},
        renderer::RenderDevice,
        RenderPlugin,
    },
    window::ExitCondition,
    winit::WinitPlugin,
};

/// The image size and focal length (pixels): 1080p by default, SIZE=WxH and FY=f to match another lens (a centred pinhole).
fn lens() -> (u32, u32, f32) {
    let size = std::env::var("SIZE").ok().and_then(|s| s.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))));
    let (w, h) = size.unwrap_or((1920, 1080));
    (w, h, std::env::var("FY").ok().and_then(|f| f.parse().ok()).unwrap_or(919.1364))
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// A texture file and its mip chain as one Bevy image (`raw`: linear, else sRGB); `green_from_red` puts a
/// grey map's red in green (Bevy reads roughness from a metallic-roughness texture's green).
fn load_image(path: &str, raw: bool, green_from_red: bool, wrap: [usdcam::scene::Wrap; 2]) -> Option<Image> {
    let mut level = image::open(path).ok()?.to_rgba8();
    if green_from_red {
        for p in level.pixels_mut() {
            p[1] = p[0];
        }
    }
    let (w, h) = level.dimensions();
    let levels = 32 - w.max(h).leading_zeros();
    let mut data = Vec::new();
    for _ in 0..levels {
        data.extend_from_slice(level.as_raw());
        let (nw, nh) = ((level.width() / 2).max(1), (level.height() / 2).max(1));
        level = image::imageops::resize(&level, nw, nh, image::imageops::FilterType::Triangle);
    }
    let mut out = Image::new(
        Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        if raw { TextureFormat::Rgba8Unorm } else { TextureFormat::Rgba8UnormSrgb },
        RenderAssetUsages::RENDER_WORLD,
    );
    out.texture_descriptor.mip_level_count = levels;
    let address = |w: usdcam::scene::Wrap| match w {
        usdcam::scene::Wrap::Repeat => ImageAddressMode::Repeat,
        usdcam::scene::Wrap::Mirror => ImageAddressMode::MirrorRepeat,
        _ => ImageAddressMode::ClampToEdge,
    };
    out.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: address(wrap[0]),
        address_mode_v: address(wrap[1]),
        ..ImageSamplerDescriptor::linear()
    });
    Some(out)
}

/// A Bevy mesh from usdcam's triangle soup (positions, normals, uvs with v flipped to Bevy's top-left origin), indexed by exact vertex.
fn mesh_of(vertices: &[usdcam::scene::Vertex], tangents: bool) -> Mesh {
    let mut index: HashMap<[u32; 9], u32> = HashMap::new();
    let (mut p, mut n, mut uv, mut ix) = (Vec::new(), Vec::new(), Vec::new(), Vec::with_capacity(vertices.len()));
    for v in vertices {
        let key: [u32; 9] = bytemuck::cast(*v);
        let at = *index.entry(key).or_insert_with(|| {
            p.push(v.position);
            n.push(v.normal);
            uv.push([v.uv[0], 1.0 - v.uv[1]]);
            p.len() as u32 - 1
        });
        ix.push(at);
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD);
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, p);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, n);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
    mesh.insert_indices(Indices::U32(ix));
    if tangents {
        let _ = mesh.generate_tangents();
    }
    mesh
}

/// A read-back RGBA8 image (rows padded to wgpu's alignment) saved as an RGB PNG.
fn save_rgba(data: &[u8], width: u32, height: u32, path: &str) -> Result<(), String> {
    if data.len() < (width * height * 4) as usize {
        return Err(format!("{path}: no frame read back"));
    }
    let row = data.len() / height as usize;
    let mut rgb = image::RgbImage::new(width, height);
    for (y, line) in data.chunks(row).take(height as usize).enumerate() {
        for x in 0..width as usize {
            rgb.put_pixel(x as u32, y as u32, image::Rgb([line[4 * x], line[4 * x + 1], line[4 * x + 2]]));
        }
    }
    rgb.save(path).map_err(|e| e.to_string())
}

fn to_mat4(m: usdcam::glam::Mat4) -> Mat4 {
    Mat4::from_cols_array(&m.to_cols_array())
}

/// A camera pose (eye, optical axes: x right, y down, z forward) as a Bevy transform (it looks down -z, y up).
fn camera_transform(pose: &usdcam::Pose) -> Transform {
    let o = pose.optical;
    let m = Mat4::from_cols(
        Vec3::from_array(o.x_axis.to_array()).extend(0.0),
        (-Vec3::from_array(o.y_axis.to_array())).extend(0.0),
        (-Vec3::from_array(o.z_axis.to_array())).extend(0.0),
        Vec3::from_array(pose.eye.to_array()).extend(1.0),
    );
    Transform::from_matrix(m)
}

#[derive(Component)]
struct CameraIndex(usize);

/// The dome as a cubemap (half floats, linear, in usdcam's radiance units): its latlong texture above the horizon
/// (looked up as usdcam's sky pass does, through its world-to-dome rotation), and below it a ground of
/// `groundAlbedo` (look layer) lit by the sky's mean, in place of the texture's lower half (often a bright band
/// added to carry ambient light, which shiny surfaces would otherwise reflect). One image serves both the skybox
/// and the generated environment light. None without a textured dome.
fn sky_cubemap(world: &mut World, scene: &usdcam::Scene) -> (Option<Handle<Image>>, Option<Handle<Image>>) {
    let Some(dome) = &scene.dome else { return (None, None) };
    let Some((file, dome_from_world)) = &dome.texture else { return (None, None) };
    let Ok(img) = image::open(file) else { return (None, None) };
    let img = img.to_rgb32f();
    let (w, h) = img.dimensions();
    let radiance = Vec3::from_array(dome.radiance.to_array());
    let look = |d: Vec3| -> Vec3 {
        let v = Mat3::from_cols_array(&dome_from_world.to_cols_array()) * d;
        let u = (v.z.atan2(v.x) + 0.5 * std::f32::consts::PI) / (2.0 * std::f32::consts::PI);
        let t = v.y.clamp(-1.0, 1.0).acos() / std::f32::consts::PI;
        let (x, y) = (((u.rem_euclid(1.0)) * w as f32) as u32 % w, ((t * h as f32) as u32).min(h - 1));
        let p = img.get_pixel(x, y);
        radiance * Vec3::new(p[0], p[1], p[2])
    };
    // The sky's mean over the upper hemisphere (cosine weighted: what lights a ground facing up).
    let mut sum = Vec3::ZERO;
    let mut weight = 0.0;
    for j in 0..64 {
        for i in 0..128 {
            let theta = (j as f32 + 0.5) / 64.0 * std::f32::consts::FRAC_PI_2;
            let phi = (i as f32 + 0.5) / 128.0 * std::f32::consts::TAU;
            let d = Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos());
            let wgt = theta.cos() * theta.sin();
            sum += look(d) * wgt;
            weight += wgt;
        }
    }
    let albedo = scene.grade.ground_albedo.map_or(Vec3::ZERO, |a| Vec3::from_array(a.to_array()));
    let ground = albedo * sum / weight.max(1e-6);
    let size = 256u32;
    let mut data: Vec<u8> = Vec::with_capacity((size * size * 6 * 8) as usize);
    // wgpu's cube faces: +X, -X, +Y, -Y, +Z, -Z, each looking from the centre with its own (u, v) axes.
    let faces: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::NEG_Z, Vec3::NEG_Y),
        (Vec3::NEG_X, Vec3::Z, Vec3::NEG_Y),
        (Vec3::Y, Vec3::X, Vec3::Z),
        (Vec3::NEG_Y, Vec3::X, Vec3::NEG_Z),
        (Vec3::Z, Vec3::X, Vec3::NEG_Y),
        (Vec3::NEG_Z, Vec3::NEG_X, Vec3::NEG_Y),
    ];
    for (forward, right, down) in faces {
        for y in 0..size {
            for x in 0..size {
                let (s, t) = ((x as f32 + 0.5) / size as f32 * 2.0 - 1.0, (y as f32 + 0.5) / size as f32 * 2.0 - 1.0);
                let d = (forward + right * s + down * t).normalize();
                let c = if d.z < 0.0 && albedo.max_element() > 0.0 { ground } else { look(d) };
                for v in [c.x, c.y, c.z, 1.0] {
                    data.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                }
            }
        }
    }
    let mut cube = Image::new(
        Extent3d { width: size, height: size, depth_or_array_layers: 6 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::RENDER_WORLD,
    );
    cube.texture_view_descriptor = Some(bevy::render::render_resource::TextureViewDescriptor {
        dimension: Some(bevy::render::render_resource::TextureViewDimension::Cube),
        ..default()
    });
    let handle = world.resource_mut::<Assets<Image>>().add(cube);
    (Some(handle.clone()), Some(handle))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |f: &str| args.iter().any(|a| a == f);
    let positional: Vec<&String> = args.iter().skip(1).filter(|a| !a.starts_with("--")).collect();
    let save = args.iter().position(|a| a == "--save").map(|i| args[i + 1].clone());
    let frames: usize = positional.get(2).and_then(|s| s.parse().ok()).unwrap_or(300);
    let cameras: usize = positional.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);
    let poses: Vec<usdcam::Pose> = std::io::BufReader::new(std::fs::File::open(positional[1]).map_err(|e| e.to_string())?)
        .lines()
        .map_while(Result::ok)
        .filter_map(|l| {
            let v: serde_json::Value = serde_json::from_str(&l).ok()?;
            let m: [[f32; 4]; 4] = serde_json::from_value(v["T_world_cam"].clone()).ok()?;
            Some(usdcam::Pose::from_matrix(m))
        })
        .collect();

    let (width, height, fy) = lens();
    let started = Instant::now();
    let stage = usdcam::Stage::open(positional[0], &usdcam::Look::default(), &Default::default())?;
    let scene = &stage.scene;
    let loaded_scene = started.elapsed().as_secs_f64();

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() })
            .set(RenderPlugin { synchronous_pipeline_compilation: true, ..default() })
            .disable::<WinitPlugin>(),
    );
    splats::add(&mut app);
    app.finish();
    app.cleanup();
    let mut sub = std::mem::take(app.sub_apps_mut());
    let world = sub.main.world_mut();

    // Textures, decoded on every core.
    let mut wanted: Vec<(String, bool, bool, [usdcam::scene::Wrap; 2])> = Vec::new();
    for m in &scene.materials {
        if let Some((f, raw)) = &m.texture {
            wanted.push((f.clone(), *raw, false, m.texture_wrap));
        }
        if let Some(n) = &m.normal_map {
            wanted.push((n.file.clone(), true, false, n.wrap));
        }
        if let Some(r) = &m.roughness_map {
            wanted.push((r.file.clone(), true, true, r.wrap));
        }
    }
    wanted.sort_by(|a, b| a.0.cmp(&b.0).then(a.2.cmp(&b.2)));
    wanted.dedup_by(|a, b| a.0 == b.0 && a.2 == b.2);
    let decoded: Vec<Option<Image>> = std::thread::scope(|s| {
        let chunks: Vec<_> = wanted.chunks(wanted.len().div_ceil(16).max(1)).collect();
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|chunk| s.spawn(move || chunk.iter().map(|(f, raw, g, w)| load_image(f, *raw, *g, *w)).collect::<Vec<_>>()))
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let mut images: HashMap<(String, bool), Handle<Image>> = HashMap::new();
    {
        let mut assets = world.resource_mut::<Assets<Image>>();
        for ((f, _, g, _), img) in wanted.iter().zip(decoded) {
            if let Some(img) = img {
                images.insert((f.clone(), *g), assets.add(img));
            }
        }
    }

    // Materials.
    let materials: Vec<Handle<StandardMaterial>> = {
        let mut assets = world.resource_mut::<Assets<StandardMaterial>>();
        scene
            .materials
            .iter()
            .map(|m| {
                let tex = m.texture.as_ref().and_then(|(f, _)| images.get(&(f.clone(), false)).cloned());
                let s = if tex.is_some() { m.texture_scale } else { [1.0; 4] };
                assets.add(StandardMaterial {
                    base_color: Color::linear_rgba(m.color[0] * s[0], m.color[1] * s[1], m.color[2] * s[2], m.opacity),
                    base_color_texture: tex,
                    normal_map_texture: m.normal_map.as_ref().and_then(|n| images.get(&(n.file.clone(), false)).cloned()),
                    metallic_roughness_texture: m.roughness_map.as_ref().and_then(|r| images.get(&(r.file.clone(), true)).cloned()),
                    perceptual_roughness: if m.roughness_map.is_some() { 1.0 } else { m.roughness },
                    metallic: m.metallic.unwrap_or(0.0),
                    emissive: LinearRgba::rgb(m.emission[0], m.emission[1], m.emission[2]),
                    alpha_mode: match (m.opacity_from_texture, m.alpha_cutoff) {
                        (true, Some(cut)) => AlphaMode::Mask(cut),
                        (true, None) => AlphaMode::Blend,
                        _ if m.opacity < 1.0 => AlphaMode::Blend,
                        _ => AlphaMode::Opaque,
                    },
                    double_sided: true,
                    cull_mode: None,
                    ..default()
                })
            })
            .collect()
    };

    // Geometry: baked parts once each; shared meshes once, an entity per placement (Bevy batches them), each lod
    // level shown over the distances usdcam's screen-size rule gives it (a level coarser each time the size halves below 60 px).
    let mut mesh_assets = Vec::new();
    {
        let mut assets = world.resource_mut::<Assets<Mesh>>();
        for part in &scene.parts {
            let tangents = scene.materials[part.material].normal_map.is_some();
            mesh_assets.push((assets.add(mesh_of(&part.vertices, tangents)), part.material));
        }
    }
    let shared: Vec<Handle<Mesh>> = {
        let mut uses_normal = vec![false; scene.meshes.len()];
        for p in &scene.placements {
            uses_normal[p.mesh] |= scene.materials[p.material].normal_map.is_some();
        }
        let mut assets = world.resource_mut::<Assets<Mesh>>();
        scene.meshes.iter().zip(&uses_normal).map(|(m, t)| assets.add(mesh_of(&m.vertices, *t))).collect()
    };
    for (mesh, material) in mesh_assets {
        world.spawn((Mesh3d(mesh), MeshMaterial3d(materials[material].clone()), Transform::IDENTITY));
    }
    let lod_pixels = 60.0f32;
    for p in &scene.placements {
        let mut e = world.spawn((
            Mesh3d(shared[p.mesh].clone()),
            MeshMaterial3d(materials[p.material].clone()),
            Transform::from_matrix(to_mat4(p.transform)),
        ));
        if let Some((group, level)) = p.lod {
            let g = &scene.lods[group as usize];
            let near_of = |k: u8| if k == 0 { 0.0 } else { g.radius * fy / (lod_pixels / 2f32.powi(i32::from(k) - 1)) };
            let start = near_of(level);
            let end = if level + 1 >= g.levels { f32::MAX / 4.0 } else { near_of(level + 1) };
            // Bevy measures from the entity's Aabb centre: make it the group's bounding sphere (in the placement's frame), as usdcam's rule does.
            let inv = to_mat4(p.transform).inverse();
            let c = Vec3::from_array(g.center.to_array());
            let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for k in 0..8 {
                let corner = c + g.radius * Vec3::new(if k & 1 == 0 { -1.0 } else { 1.0 }, if k & 2 == 0 { -1.0 } else { 1.0 }, if k & 4 == 0 { -1.0 } else { 1.0 });
                let local = inv.transform_point3(corner);
                lo = lo.min(local);
                hi = hi.max(local);
            }
            e.insert((VisibilityRange { start_margin: start..start, end_margin: end..end, use_aabb: true }, Aabb::from_min_max(lo, hi), NoAutoAabb));
        }
    }

    // Light, in usdcam's units (a Lambert surface facing a light of irradiance E shows albedo * E) with the exposure
    // at 1 (ev100 = -log2 1.2): Bevy's diffuse is albedo / pi times luminance, so lux = pi E and lumens = 4 pi^2 I.
    let pi = std::f32::consts::PI;
    let (sky, env) = sky_cubemap(world, scene);
    world.insert_resource(GlobalAmbientLight {
        color: Color::WHITE,
        brightness: if env.is_some() { 0.0 } else { scene.dome.as_ref().map_or(0.3, |d| d.radiance.length() / 3f32.sqrt()) },
        ..default()
    });
    if let Some(sun) = &scene.sun {
        world.insert_resource(DirectionalLightShadowMap { size: 4096 });
        let d = Vec3::from_array(sun.direction.to_array());
        world.spawn((
            DirectionalLight {
                illuminance: pi * sun.irradiance.length() / 3f32.sqrt(),
                color: Color::linear_rgb(sun.irradiance.x, sun.irradiance.y, sun.irradiance.z),
                shadow_maps_enabled: flag("--shadows") && sun.shadows,
                ..default()
            },
            Transform::IDENTITY.looking_to(d, if d.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z }),
        ));
    }
    let lamps_on = scene.scene_lamps.unwrap_or(false);
    for (k, l) in scene.lamps.iter().enumerate().filter(|_| lamps_on) {
        let peak = l.intensity.max_element().max(1e-6);
        let color = Color::linear_rgb(l.intensity.x / peak, l.intensity.y / peak, l.intensity.z / peak);
        let lumens = 4.0 * pi * pi * peak;
        // Its reach: where its light falls to usdcam's lamp cutoff (0.01).
        let range = (peak / 0.01).sqrt();
        let at = Transform::from_translation(Vec3::from_array(l.position.to_array()));
        let shadows = flag("--lamp-shadows") && k < 2;
        if l.omni || l.cone <= -1.0 {
            world.spawn((PointLight { intensity: lumens, color, range, shadow_maps_enabled: shadows, ..default() }, at));
        } else {
            let outer = l.cone.clamp(-1.0, 1.0).acos();
            let axis = Vec3::from_array(l.axis.to_array());
            world.spawn((
                SpotLight { intensity: lumens, color, range, outer_angle: outer, inner_angle: outer * (1.0 - l.softness), shadow_maps_enabled: shadows, ..default() },
                at.looking_to(axis, if axis.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z }),
            ));
        }
    }

    // Cameras, each to an image read back every frame.
    let received = Arc::new(Mutex::new(vec![0usize; cameras]));
    let latest: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(vec![Vec::new(); cameras]));
    let projection = Projection::Perspective(PerspectiveProjection {
        fov: 2.0 * ((height as f32 / 2.0) / fy).atan(),
        aspect_ratio: width as f32 / height as f32,
        near: 0.01,
        ..default()
    });
    let mut camera_entities = Vec::new();
    for c in 0..cameras {
        let mut target = Image::new_target_texture(width, height, TextureFormat::Rgba8UnormSrgb, None);
        target.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        target.asset_usage = RenderAssetUsages::RENDER_WORLD;
        let handle = world.resource_mut::<Assets<Image>>().add(target);
        let mut cam = world.spawn((
            Camera3d::default(),
            RenderTarget::from(handle.clone()),
            projection.clone(),
            Hdr,
            Tonemapping::AgX,
            Exposure { ev100: -(1.2f32.log2()) },
            Camera { order: c as isize, ..default() },
            ColorGrading {
                global: ColorGradingGlobal::default(),
                shadows: ColorGradingSection { saturation: scene.grade.saturation, contrast: scene.grade.contrast, ..default() },
                midtones: ColorGradingSection { saturation: scene.grade.saturation, contrast: scene.grade.contrast, ..default() },
                highlights: ColorGradingSection { saturation: scene.grade.saturation, contrast: scene.grade.contrast, ..default() },
            },
            Transform::IDENTITY,
            CameraIndex(c),
        ));
        if let Some(sky) = &sky {
            cam.insert(Skybox { image: Some(sky.clone()), brightness: 1.0, ..default() });
        }
        if let Some(env) = &env {
            cam.insert(GeneratedEnvironmentMapLight { environment_map: env.clone(), intensity: 1.0, ..default() });
        }
        if flag("--ssao") {
            cam.insert((Msaa::Off, ScreenSpaceAmbientOcclusion::default()));
        } else {
            cam.insert(Msaa::Sample4);
        }
        camera_entities.push(cam.id());
        let (r, l) = (received.clone(), latest.clone());
        world.spawn(Readback::texture(handle)).observe(move |ev: On<ReadbackComplete>| {
            r.lock().unwrap()[c] += 1;
            l.lock().unwrap()[c] = ev.data.clone();
        });
    }
    // Gaussian splat clouds, and the cameras made the splat plugin's (nothing when the stage has none).
    splats::spawn(world, scene, &camera_entities);

    let set_poses = |sub: &mut SubApps, i: usize| {
        let t = i as f32 / frames as f32 * (poses.len() - 1) as f32;
        let (a, b) = (poses[t as usize], poses[(t as usize + 1).min(poses.len() - 1)]);
        let f = t.fract();
        let ahead = usdcam::Pose { eye: a.eye.lerp(b.eye, f), optical: if f < 0.5 { a.optical } else { b.optical } };
        let behind = usdcam::Pose {
            eye: ahead.eye,
            optical: usdcam::glam::Mat3::from_cols(-ahead.optical.x_axis, ahead.optical.y_axis, -ahead.optical.z_axis),
        };
        let world = sub.main.world_mut();
        let mut q = world.query::<(&CameraIndex, &mut Transform)>();
        for (c, mut tr) in q.iter_mut(world) {
            *tr = camera_transform(if c.0 % 2 == 0 { &ahead } else { &behind });
        }
    };

    // Warm up: everything uploaded and every pipeline compiled before timing.
    let warm = Instant::now();
    for i in 0..5 {
        set_poses(&mut sub, i);
        sub.update();
    }
    let ready = loaded_scene + warm.elapsed().as_secs_f64() + 0.0;
    let mut times = Vec::new();
    let before = received.lock().unwrap().clone();
    let begun = Instant::now();
    for i in 0..frames {
        set_poses(&mut sub, i);
        let t = Instant::now();
        sub.update();
        // Map callbacks run on a poll; never block on the GPU here.
        let _ = sub.main.world().resource::<RenderDevice>().wgpu_device().poll(bevy::render::render_resource::PollType::Poll);
        times.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let wall = begun.elapsed().as_secs_f64();
    let got: Vec<usize> = received.lock().unwrap().iter().zip(&before).map(|(a, b)| a - b).collect();
    let mut sorted = times[10..].to_vec();
    sorted.sort_by(f64::total_cmp);
    println!(
        "bevy {} camera(s) {}x{} {}{}: {:.1} fps per camera (by readbacks {:?} in {:.1} s), update p50 {:.2} ms, p99 {:.2} ms, max {:.2} ms; scene {:.1} s, to first frame {:.1} s; {} entities",
        cameras,
        width,
        height,
        if flag("--ssao") { "ssao" } else { "msaa4" },
        if flag("--shadows") { " shadows" } else { "" },
        got.iter().copied().min().unwrap_or(0) as f64 / wall,
        got,
        wall,
        percentile(&sorted, 0.5),
        percentile(&sorted, 0.99),
        sorted[sorted.len() - 1],
        loaded_scene,
        ready,
        scene.parts.len() + scene.placements.len()
    );
    if let Some(dir) = &save {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        for (c, data) in latest.lock().unwrap().iter().enumerate() {
            save_rgba(data, width, height, &format!("{dir}/camera{c}.png"))?;
        }
    }
    // --views FILE: each pose (with its name) drawn by camera 0 and saved as <dir>/<name>.png, for side-by-sides.
    if let (Some(views), Some(dir)) = (args.iter().position(|a| a == "--views").map(|i| args[i + 1].clone()), &save) {
        for line in std::fs::read_to_string(&views).map_err(|e| e.to_string())?.lines() {
            let v: serde_json::Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
            let m: [[f32; 4]; 4] = serde_json::from_value(v["T_world_cam"].clone()).map_err(|e| e.to_string())?;
            let pose = usdcam::Pose::from_matrix(m);
            let name = v["name"].as_str().unwrap_or("view").to_string();
            let target = received.lock().unwrap()[0] + 3;
            for _ in 0..30 {
                {
                    let world = sub.main.world_mut();
                    let mut q = world.query::<(&CameraIndex, &mut Transform)>();
                    for (c, mut tr) in q.iter_mut(world) {
                        if c.0 == 0 {
                            *tr = camera_transform(&pose);
                        }
                    }
                }
                sub.update();
                let _ = sub.main.world().resource::<RenderDevice>().wgpu_device().poll(bevy::render::render_resource::PollType::Wait { submission_index: None, timeout: None });
                if received.lock().unwrap()[0] >= target {
                    break;
                }
            }
            save_rgba(&latest.lock().unwrap()[0], width, height, &format!("{dir}/{name}.png"))?;
        }
    }
    Ok(())
}
