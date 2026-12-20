//! The Bevy spike: usdcam's scene (its USD reader and cache) drawn by headless Bevy 0.20, two 1080p cameras to
//! textures with CPU readback, timed like examples/stream_bench.rs.
//!
//!     usdcam_bevy_spike <stage.usda> <poses.jsonl> [frames] [cameras] [--shadows] [--ssao] [--save DIR]
//!
//! Poses are T_world_cam lines; camera i looks the opposite way of camera 0 when i is odd (a rear camera).

use std::collections::HashMap;
use std::io::BufRead;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use bevy::{
    app::SubApps,
    asset::RenderAssetUsages,
    camera::{visibility::VisibilityRange, Exposure, Hdr, RenderTarget},
    core_pipeline::tonemapping::Tonemapping,
    image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    light::{DirectionalLightShadowMap, GlobalAmbientLight},
    mesh::{Indices, PrimitiveTopology},
    pbr::ScreenSpaceAmbientOcclusion,
    prelude::*,
    render::{
        gpu_readback::{Readback, ReadbackComplete},
        render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages},
        renderer::RenderDevice,
        RenderPlugin,
    },
    window::ExitCondition,
    winit::WinitPlugin,
};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const FY: f32 = 919.1364;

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
                    alpha_mode: if m.opacity < 1.0 { AlphaMode::Blend } else { AlphaMode::Opaque },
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
            let near_of = |k: u8| if k == 0 { 0.0 } else { g.radius * FY / (lod_pixels / 2f32.powi(i32::from(k) - 1)) };
            let start = near_of(level);
            let end = if level + 1 >= g.levels { f32::MAX / 4.0 } else { near_of(level + 1) };
            e.insert(VisibilityRange { start_margin: start..start, end_margin: end..end, use_aabb: false });
        }
    }

    // Light: the dome's mean as ambient, a dim moon with cascaded shadows when asked.
    let dome = scene.dome.as_ref().map_or(usdcam::glam::Vec3::splat(0.3), |d| d.radiance);
    world.insert_resource(GlobalAmbientLight { color: Color::linear_rgb(1.0, 1.0, 1.0), brightness: dome.length() / 3f32.sqrt(), ..default() });
    if flag("--shadows") {
        world.insert_resource(DirectionalLightShadowMap { size: 4096 });
        world.spawn((
            DirectionalLight { illuminance: 2.0, shadow_maps_enabled: true, ..default() },
            Transform::from_xyz(0.0, 0.0, 0.0).looking_to(Vec3::new(0.4, 0.3, -1.0), Vec3::Z),
        ));
    }

    // Cameras, each to an image read back every frame.
    let received = Arc::new(Mutex::new(vec![0usize; cameras]));
    let latest: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(vec![Vec::new(); cameras]));
    let projection = Projection::Perspective(PerspectiveProjection {
        fov: 2.0 * ((HEIGHT as f32 / 2.0) / FY).atan(),
        aspect_ratio: WIDTH as f32 / HEIGHT as f32,
        near: 0.01,
        ..default()
    });
    for c in 0..cameras {
        let mut target = Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb, None);
        target.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        target.asset_usage = RenderAssetUsages::RENDER_WORLD;
        let handle = world.resource_mut::<Assets<Image>>().add(target);
        let mut cam = world.spawn((
            Camera3d::default(),
            RenderTarget::from(handle.clone()),
            projection.clone(),
            Hdr,
            Tonemapping::AgX,
            Exposure { ev100: 0.0 },
            Transform::IDENTITY,
            CameraIndex(c),
        ));
        if flag("--ssao") {
            cam.insert((Msaa::Off, ScreenSpaceAmbientOcclusion::default()));
        } else {
            cam.insert(Msaa::Sample4);
        }
        let (r, l) = (received.clone(), latest.clone());
        world.spawn(Readback::texture(handle)).observe(move |ev: On<ReadbackComplete>| {
            r.lock().unwrap()[c] += 1;
            l.lock().unwrap()[c] = ev.data.clone();
        });
    }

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
        WIDTH,
        HEIGHT,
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
    if let Some(dir) = save {
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        for (c, data) in latest.lock().unwrap().iter().enumerate() {
            if data.len() >= (WIDTH * HEIGHT * 4) as usize {
                let row = data.len() / HEIGHT as usize;
                let mut rgb = image::RgbImage::new(WIDTH, HEIGHT);
                for (y, line) in data.chunks(row).take(HEIGHT as usize).enumerate() {
                    for x in 0..WIDTH as usize {
                        rgb.put_pixel(x as u32, y as u32, image::Rgb([line[4 * x], line[4 * x + 1], line[4 * x + 2]]));
                    }
                }
                rgb.save(format!("{dir}/camera{c}.png")).map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}
