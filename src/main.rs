//! usdcam's CLI: render a USD stage from one pose, or from many poses read from stdin.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use serde::Deserialize;
use usdcam::{Agx, Camera, Lens, Look, Pinhole, Pose, Stage, Style};

#[derive(Parser)]
#[command(version, about = "Render a USD stage from a camera pose (wgpu, offscreen)")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// One image from one pose.
    Render {
        #[command(flatten)]
        setup: Setup,
        /// The camera's eye, "x,y,z".
        #[arg(long, value_parser = triple, allow_hyphen_values = true)]
        eye: Option<[f32; 3]>,
        /// The point it looks at, "x,y,z" (with --eye).
        #[arg(long, value_parser = triple, allow_hyphen_values = true)]
        target: Option<[f32; 3]>,
        /// Up in the image, "x,y,z" (with --eye).
        #[arg(long, value_parser = triple, allow_hyphen_values = true, default_value = "0,0,1")]
        up: [f32; 3],
        /// The world-from-camera transform instead, as JSON: 4x4 row-major, OpenCV optical axes (x right, y down, z forward).
        #[arg(long)]
        matrix: Option<String>,
        /// The RGB PNG to write.
        #[arg(short, long, default_value = "render.png")]
        out: PathBuf,
        /// Also write depth as a 16-bit PNG in millimeters.
        #[arg(long)]
        depth: Option<PathBuf>,
    },
    /// One image per line of stdin: {"T_world_cam": 4x4} or {"eye", "optical": [x, y, z axes]} or {"eye", "target", "up"?}, each with an optional "name".
    Poses {
        #[command(flatten)]
        setup: Setup,
        /// Where PNGs go (<name or line number>.png, and _depth.png with --depth). Without it, raw RGB8 (then f32 depth with --depth) goes to stdout per pose.
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long)]
        depth: bool,
    },
}

#[derive(Args)]
struct Setup {
    /// The USD stage (.usda, .usdc, .usdz).
    stage: PathBuf,
    #[arg(long, default_value_t = 1280)]
    width: u32,
    #[arg(long, default_value_t = 720)]
    height: u32,
    /// Vertical field of view, degrees (a centered pinhole).
    #[arg(long, default_value_t = 60.0)]
    fovy: f32,
    /// Intrinsics "fx,fy,cx,cy" (OpenCV pixels) instead of --fovy.
    #[arg(long, value_parser = quad)]
    intrinsics: Option<[f32; 4]>,
    /// OpenCV distortion "k1,k2,p1,p2[,k3[,k4,k5,k6]]".
    #[arg(long, allow_hyphen_values = true)]
    distortion: Option<String>,
    /// A ROS CameraInfo as JSON (width, height, K, D) for the lens instead.
    #[arg(long)]
    camera_info: Option<PathBuf>,
    /// The look as JSON (any of usdcam::Look's fields; the rest default), inline or a file.
    #[arg(long)]
    look: Option<String>,
    /// The drawing style as JSON (usdcam::Style), inline or a file.
    #[arg(long)]
    style: Option<String>,
    /// Blender's AgX tables (.npz of lut, rec709_to_egamut, log2_range) instead of the built-in fit.
    #[arg(long)]
    agx_lut: Option<PathBuf>,
}

fn numbers(text: &str) -> Result<Vec<f32>, String> {
    text.split(',')
        .map(|v| v.trim().parse::<f32>().map_err(|e| format!("{v}: {e}")))
        .collect()
}

fn triple(text: &str) -> Result<[f32; 3], String> {
    numbers(text)?
        .try_into()
        .map_err(|_| "three numbers, x,y,z".to_string())
}

fn quad(text: &str) -> Result<[f32; 4], String> {
    numbers(text)?
        .try_into()
        .map_err(|_| "four numbers, fx,fy,cx,cy".to_string())
}

/// JSON given inline or as a file's path.
fn json<T: for<'de> Deserialize<'de>>(text: &str) -> Result<T, String> {
    let text = if text.trim_start().starts_with('{') {
        text.to_string()
    } else {
        std::fs::read_to_string(text).map_err(|e| format!("{text}: {e}"))?
    };
    serde_json::from_str(&text).map_err(|e| e.to_string())
}

#[derive(Deserialize)]
struct CameraInfo {
    width: u32,
    height: u32,
    #[serde(alias = "k")]
    #[serde(rename = "K")]
    k: serde_json::Value,
    #[serde(alias = "d", rename = "D", default)]
    d: Vec<f64>,
    #[serde(default)]
    distortion_model: String,
}

impl Setup {
    fn lens(&self) -> Result<Lens, String> {
        if let Some(path) = &self.camera_info {
            let info: CameraInfo = json(&path.to_string_lossy())?;
            let k: Vec<f32> = match &info.k {
                serde_json::Value::Array(rows) if rows.iter().all(|r| r.is_array()) => rows
                    .iter()
                    .flat_map(|r| r.as_array().into_iter().flatten())
                    .filter_map(|v| v.as_f64().map(|v| v as f32))
                    .collect(),
                other => serde_json::from_value::<Vec<f32>>(other.clone()).map_err(|e| e.to_string())?,
            };
            let [fx, _, cx, _, fy, cy, ..] = k[..] else {
                return Err("K is not 3x3".into());
            };
            return Ok(Lens {
                pinhole: Pinhole {
                    width: info.width,
                    height: info.height,
                    fx,
                    fy,
                    cx,
                    cy,
                },
                distortion: info.d,
                model: usdcam::lens::DistortionModel::from_ros(&info.distortion_model),
            });
        }
        let pinhole = match self.intrinsics {
            Some([fx, fy, cx, cy]) => Pinhole {
                width: self.width,
                height: self.height,
                fx,
                fy,
                cx,
                cy,
            },
            None => Pinhole::from_fovy(self.width, self.height, self.fovy),
        };
        let distortion = match &self.distortion {
            Some(text) => numbers(text)?.into_iter().map(f64::from).collect(),
            None => Vec::new(),
        };
        Ok(Lens {
            pinhole,
            distortion,
            model: Default::default(),
        })
    }

    fn open(&self) -> Result<(Stage, Lens, Look, Agx), String> {
        let look: Look = self.look.as_deref().map(json).transpose()?.unwrap_or_default();
        let style: Style = self.style.as_deref().map(json).transpose()?.unwrap_or_default();
        let agx = match &self.agx_lut {
            Some(path) => Agx::read(path)?,
            None => Agx::builtin(),
        };
        let started = Instant::now();
        let stage = Stage::open(&self.stage, &look, &style)?;
        eprintln!(
            "loaded {} in {:.2} s: {} parts, {} materials",
            self.stage.display(),
            started.elapsed().as_secs_f64(),
            stage.scene.parts.len(),
            stage.scene.materials.len()
        );
        Ok((stage, self.lens()?, look, agx))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Line {
    name: Option<String>,
    #[serde(alias = "T_map_cam")]
    #[serde(rename = "T_world_cam")]
    matrix: Option<[[f32; 4]; 4]>,
    eye: Option<[f32; 3]>,
    optical: Option<[[f32; 3]; 3]>,
    target: Option<[f32; 3]>,
    up: Option<[f32; 3]>,
}

impl Line {
    fn pose(&self) -> Result<Pose, String> {
        if let Some(m) = self.matrix {
            return Ok(Pose::from_matrix(m));
        }
        let eye = self.eye.ok_or("a pose needs T_world_cam, or eye with optical or target")?;
        if let Some([x, y, z]) = self.optical {
            return Ok(Pose {
                eye: eye.into(),
                optical: usdcam::glam::Mat3::from_cols(x.into(), y.into(), z.into()),
            });
        }
        let target = self.target.ok_or("eye needs optical or target")?;
        Ok(Pose::look_at(eye, target, self.up.unwrap_or([0.0, 0.0, 1.0])))
    }
}

fn camera<'s>(stage: &'s Stage, lens: Lens, look: Look, agx: &Agx) -> Result<Camera<'s>, String> {
    let started = Instant::now();
    let camera = Camera::with_agx(stage, lens, look, agx)?;
    eprintln!(
        "ready to draw on {} ({:?}) in {:.2} s",
        camera.adapter().name,
        camera.adapter().backend,
        started.elapsed().as_secs_f64()
    );
    Ok(camera)
}

fn run() -> Result<(), String> {
    match Cli::parse().command {
        Command::Render {
            setup,
            eye,
            target,
            up,
            matrix,
            out,
            depth,
        } => {
            let pose = match (matrix, eye, target) {
                (Some(m), _, _) => Pose::from_matrix(json(&m)?),
                (None, Some(eye), Some(target)) => Pose::look_at(eye, target, up),
                _ => return Err("give --matrix, or --eye and --target".into()),
            };
            let (stage, lens, look, agx) = setup.open()?;
            let mut camera = camera(&stage, lens, look, &agx)?;
            let started = Instant::now();
            camera.render(&pose)?.save_png(&out)?;
            eprintln!("drew {} in {:.3} s", out.display(), started.elapsed().as_secs_f64());
            if let Some(path) = depth {
                camera.render_depth(&pose)?.save_png(&path)?;
            }
            Ok(())
        }
        Command::Poses {
            setup,
            out_dir,
            depth,
        } => {
            let (stage, lens, look, agx) = setup.open()?;
            let mut camera = camera(&stage, lens, look, &agx)?;
            if let Some(dir) = &out_dir {
                std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            }
            let mut stdout = std::io::stdout().lock();
            for (number, line) in std::io::stdin().lock().lines().enumerate() {
                let line = line.map_err(|e| e.to_string())?;
                if line.trim().is_empty() {
                    continue;
                }
                let line: Line = serde_json::from_str(&line).map_err(|e| format!("line {}: {e}", number + 1))?;
                let pose = line.pose()?;
                let started = Instant::now();
                let rgb = camera.render(&pose)?;
                let drawn = started.elapsed().as_secs_f64();
                let name = line.name.clone().unwrap_or_else(|| format!("{:04}", number + 1));
                match &out_dir {
                    Some(dir) => {
                        let path = Path::new(dir).join(format!("{name}.png"));
                        rgb.save_png(&path)?;
                        if depth {
                            camera
                                .render_depth(&pose)?
                                .save_png(Path::new(dir).join(format!("{name}_depth.png")))?;
                        }
                        eprintln!("{} drawn in {drawn:.3} s", path.display());
                    }
                    None => {
                        stdout.write_all(&rgb.data).map_err(|e| e.to_string())?;
                        if depth {
                            let d = camera.render_depth(&pose)?;
                            stdout
                                .write_all(bytemuck::cast_slice(&d.meters))
                                .map_err(|e| e.to_string())?;
                        }
                        stdout.flush().map_err(|e| e.to_string())?;
                    }
                }
            }
            Ok(())
        }
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("usdcam: {error}");
        std::process::exit(1)
    }
}
