//! A camera rig streaming a stage at 1920x1080 through sim_live's distorted lens (scaled): `stream_bench <stage.usda> <poses.jsonl> [frames] [cameras] [sync|pipelined]`. Poses are T_world_cam lines; camera i looks the opposite way of camera 0 when i is odd (a rear camera).
//! USDCAM_BENCH_PACED=<hz>: `frames` slots of a wall-clock schedule as dimos's camera ticks (sleeps of an eighth of
//! what is left, missed slots skipped, the route followed by slot), each frame over a slot logged by part, then fps,
//! slots missed and draw p50/p95/p99 (also per 5 s, as dimos logs them).

use std::io::BufRead;
use std::time::Instant;

use usdcam::{Agx, Camera, Lens, Look, Pinhole, Pose, Rig, Stage};

// USDCAM_BENCH_MIMALLOC builds: mimalloc for every allocation (Bevy and wgpu allocate many small things a frame,
// which glibc's allocator is slow at).
#[cfg(feature_mimalloc_bench)]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn main() -> Result<(), String> {
    tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).with_writer(std::io::stderr).init();
    let args: Vec<String> = std::env::args().collect();
    let frames: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(300);
    let cameras: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
    let pipelined = args.get(5).is_none_or(|m| m != "sync");
    let poses: Vec<Pose> = std::io::BufReader::new(std::fs::File::open(&args[2]).map_err(|e| e.to_string())?)
        .lines()
        .map_while(Result::ok)
        .filter_map(|l| {
            let v: serde_json::Value = serde_json::from_str(&l).ok()?;
            let m: [[f32; 4]; 4] = serde_json::from_value(v["T_world_cam"].clone()).ok()?;
            Some(Pose::from_matrix(m))
        })
        .collect();
    // LOOK: any of the look's fields as JSON (`{"memory": {"stream_distance": 40}}`), the rest their defaults.
    let mut look: Look = match std::env::var("LOOK") {
        Ok(json) => serde_json::from_str(&json).map_err(|e| format!("LOOK: {e}"))?,
        Err(_) => Look::default(),
    };
    if let Ok(samples) = std::env::var("SAMPLES") {
        look.samples = samples.parse().map_err(|_| "SAMPLES")?;
    }
    let opened = Instant::now();
    let stage = Stage::open(&args[1], &look, &Default::default())?;
    let scene_seconds = opened.elapsed().as_secs_f64();
    let mut lens = Lens {
        pinhole: Pinhole { width: 1920, height: 1080, fx: 919.2276, fy: 919.1364, cx: 969.6527, cy: 549.2398 },
        distortion: vec![-0.032877057790756226, 0.035838861018419266, 0.00036155316047370434, 0.0004377869772724807, -0.012687630951404572],
        model: Default::default(),
    };
    if std::env::var("PINHOLE").is_ok_and(|v| !v.is_empty()) {
        lens.distortion.clear();
    }
    // LENS: the lens as JSON (`{"width":1920,...,"distortion":[...],"model":"equidistant"}`), in place of sim_live's.
    if let Ok(json) = std::env::var("LENS") {
        lens = serde_json::from_str(&json).map_err(|e| format!("LENS: {e}"))?;
    }
    let agx = Agx::builtin();
    // USDCAM_BENCH_FORMAT=nv12|i420: frames handed back as YUV for a video encoder (as dimos's h264 camera asks).
    let format = match std::env::var("USDCAM_BENCH_FORMAT").as_deref() {
        Ok("nv12") => usdcam::Format::Nv12,
        Ok("i420") => usdcam::Format::I420,
        _ => usdcam::Format::Rgb,
    };
    let first = Camera::with_format(&stage, lens.clone(), look.clone(), &agx, format)?;
    let mut all = first.others((1..cameras).map(|_| (lens.clone(), look.clone())).collect(), &agx)?;
    all.insert(0, first);
    // USDCAM_BENCH_DETACHED=dx,dy,dz: a second robot that far from the first, its one camera drawn in a call of its
    // own (as two robots' rigs are), its frames captured as B_<n>.jpg: what each sees is streamed for it too.
    let detached: Option<usdcam::glam::Vec3> = std::env::var("USDCAM_BENCH_DETACHED").ok().and_then(|v| {
        let p: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
        (p.len() == 3).then(|| usdcam::glam::Vec3::new(p[0], p[1], p[2]))
    });
    let mut other = match detached {
        Some(_) => Some(Rig::new(vec![all[0].another(lens.clone(), look.clone(), &agx)?])),
        None => None,
    };
    let mut rig = Rig::new(all);
    // The first frame (everything uploaded, every pipeline made) counts toward loading, not the frame times.
    let warm: Vec<Pose> = (0..cameras).map(|_| poses[0]).collect();
    let warmed = rig.render(&warm)?;
    // The first frame's images too (warm<camera>.png): every camera sees the same pose, so they should match.
    if let Some(dir) = std::env::var_os("USDCAM_BENCH_CAPTURE").map(std::path::PathBuf::from) {
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        for (k, image) in warmed.iter().enumerate() {
            image::save_buffer(dir.join(format!("warm{k}.png")), &image.data, image.width, image.height, image::ColorType::Rgb8).map_err(|e| e.to_string())?;
        }
    }
    if let (Some(o), Some(d)) = (other.as_mut(), detached) {
        o.render(&[Pose { eye: poses[0].eye + d, optical: poses[0].optical }])?;
    }
    let ready_seconds = opened.elapsed().as_secs_f64();
    let mut images = vec![Vec::new(); cameras];
    let capture = std::env::var_os("USDCAM_BENCH_CAPTURE").map(std::path::PathBuf::from);
    if let Some(dir) = &capture {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let mut times = Vec::new();
    if let Some(hz) = std::env::var("USDCAM_BENCH_PACED").ok().and_then(|v| v.parse::<f64>().ok()) {
        return paced(&mut rig, &poses, frames, cameras, hz, &mut images);
    }
    let started = Instant::now();
    // USDCAM_BENCH_HZ=<rate>: a frame started on each tick of that rate, as a sim's camera does, the GPU idle between.
    let tick = std::env::var("USDCAM_BENCH_HZ").ok().and_then(|v| v.parse::<f64>().ok()).map(|hz| std::time::Duration::from_secs_f64(1.0 / hz));
    for i in 0..frames {
        if let Some(tick) = tick {
            let next = started + tick * i as u32;
            if let Some(wait) = next.checked_duration_since(Instant::now()) {
                std::thread::sleep(wait);
            }
        }
        let t = i as f32 / frames as f32 * (poses.len() - 1) as f32;
        let (a, b) = (poses[t as usize], poses[(t as usize + 1).min(poses.len() - 1)]);
        let f = t.fract();
        let ahead = Pose { eye: a.eye.lerp(b.eye, f), optical: if f < 0.5 { a.optical } else { b.optical } };
        let behind = Pose {
            eye: ahead.eye,
            optical: usdcam::glam::Mat3::from_cols(-ahead.optical.x_axis, ahead.optical.y_axis, -ahead.optical.z_axis),
        };
        let views: Vec<Pose> = (0..cameras).map(|c| if c % 2 == 0 { ahead } else { behind }).collect();
        let begun = Instant::now();
        let mut handed = true;
        if pipelined {
            handed = rig.render_into(&views, &mut images)?;
        } else {
            for (rgb, image) in rig.render(&views)?.into_iter().zip(images.iter_mut()) {
                *image = rgb.data;
            }
        }
        // Diagnostic capture only: encoding is included in timing, so do not use
        // captured runs as throughput benchmarks.
        if let Some(dir) = capture.as_ref().filter(|_| handed && !images[0].is_empty()) {
            image::save_buffer(dir.join(format!("{i:05}.jpg")), &images[0], 1920, 1080, image::ColorType::Rgb8)
                .map_err(|e| e.to_string())?;
        }
        if let (Some(o), Some(d)) = (other.as_mut(), detached) {
            let far = o.render(&[Pose { eye: ahead.eye + d, optical: ahead.optical }])?;
            if let Some(dir) = capture.as_ref() {
                image::save_buffer(dir.join(format!("B_{i:05}.jpg")), &far[0].data, 1920, 1080, image::ColorType::Rgb8).map_err(|e| e.to_string())?;
            }
        }
        std::hint::black_box(&images);
        times.push(begun.elapsed().as_secs_f64() * 1000.0);
        // USDCAM_BENCH_SLOW=<ms>: each frame slower than that, by index, to find what makes the spikes.
        if let Some(slow) = std::env::var("USDCAM_BENCH_SLOW").ok().and_then(|v| v.parse::<f64>().ok()) {
            if times[times.len() - 1] > slow {
                eprintln!("slow frame {i}: {:.1} ms", times[times.len() - 1]);
            }
        }
    }
    let wall = started.elapsed().as_secs_f64();
    // Past the first ten frames (warming up), or all of a shorter run.
    let mut warm = times[10.min(times.len() - 1)..].to_vec();
    warm.sort_by(f64::total_cmp);
    println!(
        "{} camera(s) 1920x1080 {} {} samples={}: {:.1} fps per camera, p50 {:.2} ms, p95 {:.2} ms, p99 {:.2} ms, max {:.2} ms; scene {:.1} s, first frame at {:.1} s",
        cameras,
        if lens.distorted() { "distorted" } else { "pinhole" },
        if pipelined { "pipelined" } else { "sync" },
        look.samples,
        frames as f64 / wall,
        percentile(&warm, 0.5),
        percentile(&warm, 0.95),
        percentile(&warm, 0.99),
        warm[warm.len() - 1],
        scene_seconds,
        ready_seconds
    );
    Ok(())
}

/// The camera's view of route position `t` (in poses), and its rear camera's.
fn views_at(poses: &[Pose], t: f32, cameras: usize) -> Vec<Pose> {
    let (a, b) = (poses[t as usize], poses[(t as usize + 1).min(poses.len() - 1)]);
    let f = t.fract();
    let ahead = Pose { eye: a.eye.lerp(b.eye, f), optical: if f < 0.5 { a.optical } else { b.optical } };
    let behind = Pose { eye: ahead.eye, optical: usdcam::glam::Mat3::from_cols(-ahead.optical.x_axis, ahead.optical.y_axis, -ahead.optical.z_axis) };
    (0..cameras).map(|c| if c % 2 == 0 { ahead } else { behind }).collect()
}

/// USDCAM_BENCH_PACED: `slots` ticks at `hz` as dimos's `Ticks` makes them, a frame drawn on each one reached.
fn paced(rig: &mut Rig, poses: &[Pose], slots: usize, cameras: usize, hz: f64, images: &mut [Vec<u8>]) -> Result<(), String> {
    let period = std::time::Duration::from_secs_f64(1.0 / hz);
    let shortest = std::time::Duration::from_micros(500);
    let started = Instant::now();
    let mut due = started;
    let (mut draws, mut window, mut window_start, mut missed) = (Vec::new(), Vec::new(), started, 0usize);
    let mut window_p95 = Vec::new();
    loop {
        while let Some(remaining) = due.checked_duration_since(Instant::now()) {
            if remaining.is_zero() {
                break;
            }
            std::thread::sleep((remaining / 8).max(shortest));
        }
        let slot = ((due - started).as_secs_f64() * hz).round() as usize;
        if slot >= slots {
            break;
        }
        let t = slot as f32 / slots as f32 * (poses.len() - 1) as f32;
        let views = views_at(poses, t, cameras);
        let begun = Instant::now();
        rig.render_into(&views, images)?;
        let ms = begun.elapsed().as_secs_f64() * 1000.0;
        std::hint::black_box(&*images);
        if ms > period.as_secs_f64() * 1000.0 && slot > 10 {
            let (parts, redraws, unsteady, images) = usdcam::render::last_frame();
            let line: Vec<String> = parts.iter().filter(|p| p.1 >= 0.05).map(|(name, ms)| format!("{name} {ms:.1}")).collect();
            eprintln!("slow slot {slot} ({:.1} s): {ms:.1} ms; {}{}{}", (begun - started).as_secs_f64(), line.join(", "), if redraws > 0 { format!(", redrawn {redraws}x for {}", unsteady.join("+")) } else { String::new() }, images.iter().map(|(what, n)| format!("; {n} {what}")).collect::<String>());
        }
        if slot > 10 {
            draws.push(ms);
            window.push(ms);
        }
        if window_start.elapsed().as_secs_f64() >= 5.0 && !window.is_empty() {
            window.sort_by(f64::total_cmp);
            window_p95.push(percentile(&window, 0.95));
            window.clear();
            window_start = Instant::now();
        }
        due += period;
        if let Some(late) = Instant::now().checked_duration_since(due) {
            let skipped = late.as_nanos().div_ceil(period.as_nanos()) as u32;
            missed += skipped as usize;
            due += period * skipped;
        }
    }
    let wall = started.elapsed().as_secs_f64();
    draws.sort_by(f64::total_cmp);
    let windows: Vec<String> = window_p95.iter().map(|p| format!("{p:.1}")).collect();
    println!(
        "paced {hz} Hz, {cameras} camera(s): {:.1} fps, {missed} of {slots} slots missed, draw p50 {:.2} p95 {:.2} p99 {:.2} max {:.2} ms; p95 per 5 s: {}",
        (slots - missed) as f64 / wall,
        percentile(&draws, 0.5),
        percentile(&draws, 0.95),
        percentile(&draws, 0.99),
        draws[draws.len() - 1],
        windows.join(" ")
    );
    Ok(())
}
