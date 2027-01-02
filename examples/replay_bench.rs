//! A live camera drawn again offline: `replay_bench <scene.usda> <dump.jsonl> [options]` replays a recorded run's
//! camera views and moving-body poses as fast as the GPU goes, then prints the frame rate (median, p10, p90 over the
//! timed frames) and the Look it drew with.
//!
//! The dump is JSON lines. Its first line says how the run drew: `bodies_key` (the world's body names, which bodies
//! are welded to the world (0) or move, and the robots' prim paths, Rust-debug printed one after the other),
//! `moving` and `hidden` (body indices: posed each frame, left out), and `camera` (`width`, `height`, `fovy`, `look`,
//! `mujoco`: the camera's Look and Style). Every other line is a frame: `e` (each view's eye, xyz), `a` (each view's
//! optical axes, a column-major 3x3: x right, y down, z forward) and `b` (`[body, world-from-body column-major 4x4]`
//! for each moving body).
//! A prim belongs to the body named by its path, or else, under a robot's prim, to `<robot>/<prim name>` (how the
//! simulator's world shortens a robot's prim paths), as the live camera assigns them.
//!
//! Options:
//!   --cameras N        cameras drawn together on one engine (1); camera i draws the dump's view i modulo its views
//!   --width W --height H   each camera's image size (the dump's)
//!   --frames N         timed frames, after warm-up (1000); the dump loops when shorter
//!   --warmup N         frames drawn before timing (120)
//!   --format nv12|rgb  frames handed back as (the dump's)
//!   --look FILE        the Look as JSON, in place of the dump's (missing fields take the defaults)
//!   --look-json JSON   merged over the Look (`{"samples":1}`)
//!   --grade JSON       merged over the stage's grade (`{"occlusion":{"contact":0},"night":{"moon_cascades":1}}`)
//!   --night JSON       merged over the stage's night grade alone (`{"lamp_shadows":1}`)
//!   --agx FILE         the AgX LUT (.npz) the camera tones with (the built-in one)
//!   --views FILE       camera poses from FILE in place of the dump's views: `{"T_world_cam": 4x4 rows}` lines
//!                      (OpenCV optical axes), frame k at line k modulo its lines, odd cameras looking back
//!   --no-bodies        the moving bodies left out
//!   --still            the bodies held at the first frame's poses
//!   --save DIR --save-at I,J,..  the first camera's images of those dump frames as DIR/frame_<I>.png (RGB), drawn
//!                      after the timed frames
//! USDCAM_GPU_TIMING=1 (Vulkan, DX12) also prints each render pass's GPU time a frame.

use std::collections::{BTreeSet, HashMap};
use std::io::BufRead;
use std::path::Path;
use std::time::Instant;

use usdcam::glam::{Mat3, Mat4, Vec3};
use usdcam::render::Renderer;
use usdcam::{Agx, Format, Look, Pinhole, Style};

struct Frame {
    views: Vec<(Vec3, Mat3)>,
    bodies: HashMap<usize, Mat4>,
}

fn merge(base: &mut serde_json::Value, over: &serde_json::Value) {
    match (base, over) {
        (serde_json::Value::Object(b), serde_json::Value::Object(o)) => {
            for (k, v) in o {
                merge(b.entry(k.clone()).or_insert(serde_json::Value::Null), v);
            }
        }
        (b, o) => *b = o.clone(),
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// The world's body names, welds and robot prim paths from a dump's `bodies_key` (three debug-printed lists).
fn bodies_of_key(key: &str) -> Result<(Vec<String>, Vec<i64>, Vec<String>), String> {
    let mut lists = serde_json::Deserializer::from_str(key).into_iter::<serde_json::Value>();
    let mut next = |what: &str| -> Result<serde_json::Value, String> { lists.next().ok_or(format!("bodies_key: no {what}"))?.map_err(|e| format!("bodies_key {what}: {e}")) };
    let names = serde_json::from_value(next("names")?).map_err(|e| e.to_string())?;
    let welds = serde_json::from_value(next("welds")?).map_err(|e| e.to_string())?;
    let robots = serde_json::from_value(next("robots")?).map_err(|e| e.to_string())?;
    Ok((names, welds, robots))
}

fn parse<T: std::str::FromStr>(flag: &str, value: Option<&String>) -> Result<T, String> {
    value.and_then(|v| v.parse().ok()).ok_or(format!("{flag}: a value"))
}

fn main() -> Result<(), String> {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).with_writer(std::io::stderr).init();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        return Err("replay_bench <scene.usda> <dump.jsonl> [options] (see the example's doc comment)".into());
    }
    let (scene_path, dump_path) = (&args[1], &args[2]);
    let (mut cameras, mut width, mut height, mut timed, mut warmup) = (1usize, None, None, 1000usize, 120usize);
    let (mut format_arg, mut look_file, mut look_json, mut night_json, mut agx_file) = (None, None, None, None, None);
    let mut grade_json = None;
    let (mut no_bodies, mut still, mut save_dir, mut save_at, mut views_file) = (false, false, None, Vec::new(), None);
    let mut i = 3;
    while i < args.len() {
        let value = args.get(i + 1);
        let used = match args[i].as_str() {
            "--cameras" => (cameras = parse("--cameras", value)?, 2).1,
            "--width" => (width = Some(parse::<u32>("--width", value)?), 2).1,
            "--height" => (height = Some(parse::<u32>("--height", value)?), 2).1,
            "--frames" => (timed = parse("--frames", value)?, 2).1,
            "--warmup" => (warmup = parse("--warmup", value)?, 2).1,
            "--format" => (format_arg = value.cloned(), 2).1,
            "--look" => (look_file = value.cloned(), 2).1,
            "--look-json" => (look_json = value.cloned(), 2).1,
            "--night" => (night_json = value.cloned(), 2).1,
            "--grade" => (grade_json = value.cloned(), 2).1,
            "--agx" => (agx_file = value.cloned(), 2).1,
            "--views" => (views_file = value.cloned(), 2).1,
            "--save" => (save_dir = value.cloned(), 2).1,
            "--save-at" => (save_at = value.ok_or("--save-at: frames")?.split(',').filter_map(|s| s.trim().parse::<usize>().ok()).collect(), 2).1,
            "--no-bodies" => (no_bodies = true, 1).1,
            "--still" => (still = true, 1).1,
            other => return Err(format!("unknown option {other}")),
        };
        i += used;
    }

    let file = std::fs::File::open(dump_path).map_err(|e| format!("{dump_path}: {e}"))?;
    let mut lines = std::io::BufReader::new(file).lines().map_while(Result::ok);
    let header: serde_json::Value = serde_json::from_str(&lines.next().ok_or("empty dump")?).map_err(|e| e.to_string())?;
    let mut frames: Vec<Frame> = Vec::new();
    for line in lines {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else { continue };
        let e: Vec<[f32; 3]> = serde_json::from_value(v["e"].clone()).map_err(|e| e.to_string())?;
        let a: Vec<[f32; 9]> = serde_json::from_value(v["a"].clone()).map_err(|e| e.to_string())?;
        let b: Vec<(usize, [f32; 16])> = serde_json::from_value(v["b"].clone()).map_err(|e| e.to_string())?;
        frames.push(Frame {
            views: e.iter().zip(&a).map(|(e, a)| (Vec3::from(*e), Mat3::from_cols_array(a))).collect(),
            bodies: b.into_iter().map(|(k, m)| (k, Mat4::from_cols_array(&m))).collect(),
        });
    }
    if frames.is_empty() {
        return Err("the dump has no frames".into());
    }
    if let Some(path) = &views_file {
        let poses: Vec<usdcam::Pose> = std::io::BufReader::new(std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?)
            .lines()
            .map_while(Result::ok)
            .filter_map(|l| serde_json::from_value(serde_json::from_str::<serde_json::Value>(&l).ok()?["T_world_cam"].clone()).ok())
            .map(usdcam::Pose::from_matrix)
            .collect();
        if poses.is_empty() {
            return Err(format!("{path}: no T_world_cam lines"));
        }
        for (k, frame) in frames.iter_mut().enumerate() {
            let p = &poses[k % poses.len()];
            let back = Mat3::from_cols(-p.optical.x_axis, p.optical.y_axis, -p.optical.z_axis);
            frame.views = vec![(p.eye, p.optical), (p.eye, back)];
        }
    }

    let camera = &header["camera"];
    let mut look_value = match &look_file {
        Some(path) => serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| format!("{path}: {e}"))?,
        None => camera["look"].clone(),
    };
    if let Some(json) = &look_json {
        merge(&mut look_value, &serde_json::from_str(json).map_err(|e| format!("--look-json: {e}"))?);
    }
    let look: Look = serde_json::from_value(look_value).map_err(|e| format!("look: {e}"))?;
    let style: Style = serde_json::from_value(camera["mujoco"].clone()).unwrap_or_default();
    let width = width.or(camera["width"].as_u64().map(|w| w as u32)).unwrap_or(1920);
    let height = height.or(camera["height"].as_u64().map(|h| h as u32)).unwrap_or(1080);
    let fovy = camera["fovy"].as_f64().unwrap_or(60.0) as f32;
    let mut format = match format_arg.as_deref() {
        Some("nv12") => Format::Nv12,
        Some("rgb") => Format::Rgb,
        Some(other) => return Err(format!("--format {other}: nv12 or rgb")),
        None if header["nv12"].as_bool().unwrap_or(false) => Format::Nv12,
        None => Format::Rgb,
    };
    if save_dir.is_some() {
        format = Format::Rgb;
    }

    let (names, welds, robots) = bodies_of_key(header["bodies_key"].as_str().ok_or("the dump's header has no bodies_key")?)?;
    let body_named = |name: &str| names.iter().position(|n| n == name);
    let shortened = |path: &str| -> Option<String> {
        let tail = path.rsplit('/').next()?;
        robots.iter().find(|r| path.contains(&format!("/{r}/")) || path.starts_with(&format!("{r}/"))).map(|r| format!("{r}/{tail}"))
    };
    let body_of = |path: &str| {
        let body = body_named(path).or_else(|| shortened(path).and_then(|n| body_named(&n)))?;
        Some((body, welds.get(body).is_some_and(|&w| w != 0)))
    };
    let bodies_key = header["bodies_key"].as_str().unwrap_or_default();
    let mut moving: BTreeSet<usize> = serde_json::from_value(header["moving"].clone()).map_err(|e| format!("moving: {e}"))?;
    let mut hidden: BTreeSet<usize> = serde_json::from_value(header["hidden"].clone()).map_err(|e| format!("hidden: {e}"))?;
    if no_bodies {
        hidden.extend(moving.iter().copied());
        moving.clear();
    }

    let opened = Instant::now();
    let mut scene = usdcam::cache::load(scene_path, &body_of, bodies_key, look.textures, look.sun_strength, &style)?;
    let mut over = serde_json::json!({});
    if let Some(json) = &grade_json {
        merge(&mut over, &serde_json::from_str(json).map_err(|e| format!("--grade: {e}"))?);
    }
    if let Some(json) = &night_json {
        merge(&mut over, &serde_json::json!({"night": serde_json::from_str::<serde_json::Value>(json).map_err(|e| format!("--night: {e}"))?}));
    }
    let mut grade = serde_json::to_value(scene.grade).map_err(|e| e.to_string())?;
    merge(&mut grade, &over);
    scene.grade = serde_json::from_value(grade).map_err(|e| format!("grade: {e}"))?;
    let loaded = opened.elapsed().as_secs_f64();
    let agx = match &agx_file {
        Some(path) => Agx::read(Path::new(path))?,
        None => Agx::builtin(),
    };
    let lens = Pinhole::from_fovy(width, height, fovy);
    let mut options = look.options(&scene, lens, &style);
    options.format = format;
    let mut renderers = vec![Renderer::new(&scene, &moving, &hidden, &agx, options.clone())?];
    if cameras > 1 {
        let more = renderers[0].views(&scene, &agx, vec![options.clone(); cameras - 1])?;
        renderers.extend(more);
    }
    let views_at = |f: &Frame| -> Vec<(Vec3, Mat3)> { (0..cameras).map(|c| f.views[c % f.views.len()]).collect() };
    let empty = HashMap::new();
    let bodies_at = |k: usize| if no_bodies { &empty } else if still { &frames[0].bodies } else { &frames[k % frames.len()].bodies };
    let mut images = vec![Vec::new(); cameras];

    let warm_started = Instant::now();
    {
        let mut all: Vec<&mut Renderer> = renderers.iter_mut().collect();
        while !Renderer::render_all_into(&mut all, &views_at(&frames[0]), bodies_at(0), &mut images)? {}
        for k in 0..warmup {
            Renderer::render_all_into(&mut all, &views_at(&frames[k % frames.len()]), bodies_at(k), &mut images)?;
        }
    }
    let warm = warm_started.elapsed().as_secs_f64();

    let mut times = Vec::with_capacity(timed);
    // Frames drawn again before they were handed back (and why), which also keeps them from drawing behind.
    let (mut redrawn, mut why) = (0usize, std::collections::BTreeMap::new());
    let mut part_sums: std::collections::BTreeMap<String, f64> = Default::default();
    let started = Instant::now();
    {
        let mut all: Vec<&mut Renderer> = renderers.iter_mut().collect();
        for n in 0..timed {
            let k = warmup + n;
            let begun = Instant::now();
            Renderer::render_all_into(&mut all, &views_at(&frames[k % frames.len()]), bodies_at(k), &mut images)?;
            times.push(begun.elapsed().as_secs_f64());
            let (parts, redraws, unsteady, _) = usdcam::render::last_frame();
            for (name, ms) in parts { *part_sums.entry(name.to_string()).or_insert(0.0) += ms; }
            redrawn += redraws as usize;
            for u in unsteady {
                *why.entry(u).or_insert(0usize) += 1;
            }
        }
    }
    let wall = started.elapsed().as_secs_f64();
    let passes = usdcam::render::gpu_passes();

    let mut fps: Vec<f64> = times.iter().map(|t| 1.0 / t).collect();
    fps.sort_by(f64::total_cmp);
    let moving_parts = scene.parts.iter().filter(|p| p.body.is_some_and(|b| moving.contains(&b) && !hidden.contains(&b))).count();
    println!("scene {scene_path} (loaded in {loaded:.1} s, warm in {warm:.1} s): {} moving bodies ({moving_parts} of {} parts), {} hidden", moving.len(), scene.parts.len(), hidden.len());
    println!("{cameras} camera(s) {width}x{height} {format:?}, {timed} timed frames after {warmup} warm-up, dump of {} frames", frames.len());
    println!(
        "fps (each camera, frames drawn together): median {:.1}  p10 {:.1}  p90 {:.1}  mean {:.1}",
        percentile(&fps, 0.5),
        percentile(&fps, 0.1),
        percentile(&fps, 0.9),
        timed as f64 / wall
    );
    let slowest = &fps[..(fps.len() / 20).max(1)];
    println!("slowest 5% of frames: p5 {:.1} fps, their mean {:.1} fps", percentile(&fps, 0.05), slowest.len() as f64 / slowest.iter().map(|f| 1.0 / f).sum::<f64>());
    println!("parts ms/frame: {}", part_sums.iter().map(|(k, v)| format!("{k} {:.2}", v / timed as f64)).collect::<Vec<_>>().join(", "));
    println!("redraws {redrawn} over {timed} frames; unsteady by cause {why:?}");
    println!("look {}", serde_json::to_string(&look).unwrap_or_default());
    println!("grade {}", serde_json::to_string(&scene.grade).unwrap_or_default());
    if !passes.is_empty() {
        let total: f64 = passes.iter().filter(|(name, _)| !name.contains('/')).map(|(_, ms)| ms).sum();
        println!("GPU ms a frame by pass (smoothed, the largest first; top-level total {total:.2}):");
        for (name, ms) in &passes {
            println!("  {ms:7.3}  {name}");
        }
    }

    if let Some(dir) = save_dir {
        std::fs::create_dir_all(&dir).map_err(|e| format!("{dir}: {e}"))?;
        let mut all: Vec<&mut Renderer> = renderers.iter_mut().collect();
        let last = save_at.iter().copied().max().unwrap_or(0).min(frames.len() - 1);
        let (mut pending, mut saved) = (std::collections::VecDeque::new(), BTreeSet::new());
        for k in 0..=last + 4 {
            let frame = k.min(last);
            pending.push_back(frame);
            if Renderer::render_all_into(&mut all, &views_at(&frames[frame]), bodies_at(frame), &mut images)? {
                let drawn = pending.pop_front().unwrap_or(frame);
                if save_at.contains(&drawn) && saved.insert(drawn) {
                    let path = format!("{dir}/frame_{drawn:05}.png");
                    image::save_buffer(&path, &images[0], width, height, image::ExtendedColorType::Rgb8).map_err(|e| format!("{path}: {e}"))?;
                    eprintln!("saved {path}");
                }
            }
        }
    }
    Ok(())
}
