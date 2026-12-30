//! A camera's three views of a stage, side by side for checking: `views <stage.usda> <poses.jsonl> <out dir> [frames]`.
//! Per pose, `<n>_rgb.png`, `<n>_depth.png` (meters along the optical axis, near bright to far dark, nothing black) and
//! `<n>_bodies.png`, `<n>_objects.png` and `<n>_classes.png` (which body, object and class each pixel shows, a
//! color each, nothing black; the classes' colors are printed). LENS: the lens as JSON
//! (`{"width":1920,...,"model":"equidistant"}`), else a 1280x720 pinhole 60° tall. DEPTH_FAR: the depth shown darkest,
//! meters (30). LOOK: any of the look's fields as JSON, the rest their defaults.

use std::io::BufRead;

use usdcam::{Camera, Lens, Look, Pose, Stage};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let [_, stage, poses, out, ..] = &args[..] else {
        return Err("views <stage.usda> <poses.jsonl> <out dir> [frames]".into());
    };
    let frames: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let poses: Vec<Pose> = std::io::BufReader::new(std::fs::File::open(poses).map_err(|e| e.to_string())?)
        .lines()
        .map_while(Result::ok)
        .filter_map(|l| {
            let v: serde_json::Value = serde_json::from_str(&l).ok()?;
            let m: [[f32; 4]; 4] = serde_json::from_value(v["T_world_cam"].clone()).ok()?;
            Some(Pose::from_matrix(m))
        })
        .take(frames)
        .collect();
    let lens: Lens = match std::env::var("LENS") {
        Ok(json) => serde_json::from_str(&json).map_err(|e| format!("LENS: {e}"))?,
        Err(_) => Lens::from_fovy(1280, 720, 60.0),
    };
    let far: f32 = std::env::var("DEPTH_FAR").ok().and_then(|v| v.parse().ok()).unwrap_or(30.0);
    let look: Look = match std::env::var("LOOK") {
        Ok(json) => serde_json::from_str(&json).map_err(|e| format!("LOOK: {e}"))?,
        Err(_) => Look::default(),
    };
    let stage = Stage::open(stage, &look, &Default::default())?;
    let mut camera = Camera::new(&stage, lens.clone(), look)?;
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let (w, h) = (lens.pinhole.width, lens.pinhole.height);
    for (n, pose) in poses.iter().enumerate() {
        camera.render(pose)?.save_png(format!("{out}/{n:03}_rgb.png"))?;
        let depth = camera.render_depth(pose)?;
        let shade = |m: f32| if m <= 0.0 { [0, 0, 0] } else { turbo(1.0 - (m / far).clamp(0.0, 1.0)) };
        let pixels: Vec<u8> = depth.meters.iter().flat_map(|&m| shade(m)).collect();
        image::RgbImage::from_raw(w, h, pixels).ok_or("depth size")?.save(format!("{out}/{n:03}_depth.png")).map_err(|e| e.to_string())?;
        for (name, ids) in [("bodies", &depth.bodies), ("objects", &depth.objects), ("classes", &depth.classes)] {
            let pixels: Vec<u8> = ids.iter().zip(&depth.meters).flat_map(|(&b, &m)| if m <= 0.0 { [0, 0, 0] } else { body_color(b) }).collect();
            image::RgbImage::from_raw(w, h, pixels).ok_or("ids size")?.save(format!("{out}/{n:03}_{name}.png")).map_err(|e| e.to_string())?;
        }
    }
    let semantics = &stage.scene.semantics;
    for (id, name) in semantics.classes.iter().enumerate() {
        let color = body_color(id as u32 + 1);
        println!("class {} {name} rgb({},{},{})", id + 1, color[0], color[1], color[2]);
    }
    println!("{} objects", semantics.objects.len());
    println!("{} poses into {out}", poses.len());
    Ok(())
}

/// A bright, well-spread color for a body id (the same id the same color every time).
fn body_color(id: u32) -> [u8; 3] {
    let mut x = id.wrapping_mul(2_654_435_761) ^ 0x9e37_79b9;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2c1b_3c6d);
    x ^= x >> 12;
    let hue = (x % 360) as f32;
    hsv(hue, 0.75, 0.95)
}

fn hsv(h: f32, s: f32, v: f32) -> [u8; 3] {
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let (r, g, b) = match (h / 60.0) as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = v - c;
    [r, g, b].map(|t| ((t + m) * 255.0) as u8)
}

/// Google's Turbo colormap (its polynomial fit), t from 0 (dark blue) to 1 (dark red).
fn turbo(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let r = 0.13572138 + t * (4.6153926 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
    let g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
    let b = 0.1066733 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
    [r, g, b].map(|c| (c.clamp(0.0, 1.0) * 255.0) as u8)
}
