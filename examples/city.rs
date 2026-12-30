//! A procedural city for testing large maps: `city <out dir> [blocks across] [block meters] [detail]`. Writes
//! `city.usda` with one layer per block as a payload (`blocks/b_<x>_<y>.usda`: a large map's regions), each block's own textures (`tex/`), and a drive
//! along the streets (`drive.jsonl`, T_world_cam lines at 30 Hz, 1.25 m up, 10 m/s). Nothing is shared between
//! blocks: each has its own building meshes (sizes, floors and a jitter of its own) and its own facade, ground and
//! lot textures, so a renderer cannot draw a large city by reusing one block's. Its light is baked, as a real map's
//! is (`dimos:look:bake`).

use std::fmt::Write as _;

/// A small seeded random source (splitmix64), the same city every run.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in [low, high).
    fn range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Quads (4 corners each, counter-clockwise seen from outside) and their texture coordinates, as a USD mesh.
#[derive(Default)]
struct Mesh {
    points: Vec<[f32; 3]>,
    st: Vec<[f32; 2]>,
}

impl Mesh {
    fn quad(&mut self, corners: [[f32; 3]; 4], st: [[f32; 2]; 4]) {
        self.points.extend(corners);
        self.st.extend(st);
    }

    fn usda(&self, name: &str, material: &str, out: &mut String) {
        let quads = self.points.len() / 4;
        let list = |v: &[[f32; 3]]| v.iter().map(|p| format!("({:.3}, {:.3}, {:.3})", p[0], p[1], p[2])).collect::<Vec<_>>().join(", ");
        let st = self.st.iter().map(|p| format!("({:.4}, {:.4})", p[0], p[1])).collect::<Vec<_>>().join(", ");
        let _ = write!(
            out,
            "    def Mesh \"{name}\" (\n        prepend apiSchemas = [\"MaterialBindingAPI\"]\n    )\n    {{\n        int[] faceVertexCounts = [{}]\n        int[] faceVertexIndices = [{}]\n        point3f[] points = [{}]\n        texCoord2f[] primvars:st = [{st}] (interpolation = \"faceVarying\")\n        rel material:binding = <{material}>\n    }}\n\n",
            vec!["4"; quads].join(", "),
            (0..quads * 4).map(|i| i.to_string()).collect::<Vec<_>>().join(", "),
            list(&self.points),
        );
    }
}

/// A box's walls split into bays and floors (and its roof), texture coordinates in meters over the facade's 4x4
/// windows (16 m x 12 m).
/// `detail`: each bay of each floor split into that many pieces on a side (1: one quad).
fn building(mesh: &mut Mesh, low: [f32; 3], high: [f32; 3], bay: f32, floor: f32, detail: usize) {
    let corners = [[low[0], low[1]], [high[0], low[1]], [high[0], high[1]], [low[0], high[1]]];
    for side in 0..4 {
        let (a, b) = (corners[side], corners[(side + 1) % 4]);
        let length = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        let bays = (length / bay).ceil().max(1.0) as usize;
        let floors = ((high[2] - low[2]) / floor).ceil().max(1.0) as usize;
        for i in 0..bays {
            for j in 0..floors {
                let (t0, t1) = (i as f32 / bays as f32, (i + 1) as f32 / bays as f32);
                let (z0, z1) = (low[2] + (high[2] - low[2]) * j as f32 / floors as f32, low[2] + (high[2] - low[2]) * (j + 1) as f32 / floors as f32);
                let at = |t: f32| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                for si in 0..detail {
                    for sj in 0..detail {
                        let (ta, tb) = (t0 + (t1 - t0) * si as f32 / detail as f32, t0 + (t1 - t0) * (si + 1) as f32 / detail as f32);
                        let (za, zb) = (z0 + (z1 - z0) * sj as f32 / detail as f32, z0 + (z1 - z0) * (sj + 1) as f32 / detail as f32);
                        let (p0, p1) = (at(ta), at(tb));
                        let (u0, u1) = (ta * length / 16.0, tb * length / 16.0);
                        let (v0, v1) = ((za - low[2]) / 12.0, (zb - low[2]) / 12.0);
                        mesh.quad([[p0[0], p0[1], za], [p1[0], p1[1], za], [p1[0], p1[1], zb], [p0[0], p0[1], zb]], [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]);
                    }
                }
            }
        }
    }
    let z = high[2];
    mesh.quad([[low[0], low[1], z], [high[0], low[1], z], [high[0], high[1], z], [low[0], high[1], z]], [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
}

/// A facade texture: a 4x4 grid of windows, the wall in the block's hue, some windows lit, all from `seed`.
fn facade(seed: u64, size: u32) -> image::RgbImage {
    let mut r = Random(seed);
    let wall = [r.range(0.35, 0.8), r.range(0.3, 0.7), r.range(0.25, 0.65)];
    let lit: Vec<bool> = (0..16).map(|_| r.next() % 3 == 0).collect();
    image::RgbImage::from_fn(size, size, |x, y| {
        let (cx, cy) = (x * 4 / size, y * 4 / size);
        let (fx, fy) = ((x * 4 % size) as f32 / size as f32, (y * 4 % size) as f32 / size as f32);
        let window = (0.2..0.8).contains(&fx) && (0.25..0.75).contains(&fy);
        let noise = ((x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ seed as u32) % 32) as f32 / 255.0;
        let c = if window {
            if lit[(cy * 4 + cx) as usize] { [0.95, 0.85, 0.55] } else { [0.12, 0.15, 0.2] }
        } else {
            wall
        };
        image::Rgb(c.map(|v| ((v + noise).clamp(0.0, 1.0) * 255.0) as u8))
    })
}

/// A ground texture: asphalt in the block's shade with lane marks at its edges, from `seed`.
fn ground(seed: u64, size: u32) -> image::RgbImage {
    let mut r = Random(seed);
    let base = r.range(0.18, 0.32);
    image::RgbImage::from_fn(size, size, |x, y| {
        let edge = x < size / 64 || y < size / 64;
        let noise = ((x.wrapping_mul(83_492_791) ^ y.wrapping_mul(2_654_435_761) ^ (seed as u32).rotate_left(7)) % 40) as f32 / 255.0;
        let v = if edge { 0.85 } else { base + noise };
        image::Rgb([v, v, v * 0.97].map(|c| (c.clamp(0.0, 1.0) * 255.0) as u8))
    })
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let out = std::path::PathBuf::from(args.get(1).ok_or("city <out dir> [blocks across] [block meters]")?);
    let across: i32 = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(10);
    let pitch: f32 = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(100.0);
    let detail: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let road = 20.0;
    std::fs::create_dir_all(out.join("blocks")).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(out.join("tex")).map_err(|e| e.to_string())?;
    let mut refs = String::new();
    let mut triangles = 0usize;
    for bx in 0..across {
        for by in 0..across {
            let seed = (bx as u64) << 32 | by as u64;
            let mut r = Random(seed ^ 0x5eed);
            let name = format!("b_{bx}_{by}");
            facade(seed, 512).save(out.join(format!("tex/{name}_facade.png"))).map_err(|e| e.to_string())?;
            ground(seed, 512).save(out.join(format!("tex/{name}_ground.png"))).map_err(|e| e.to_string())?;
            let (x0, y0) = (bx as f32 * pitch, by as f32 * pitch);
            // The street around the block: a grid of 2 m quads, each corner jittered a few millimeters (its own mesh).
            let mut street = Mesh::default();
            let tile = 2.0 / detail as f32;
            let n = (pitch / tile) as usize;
            let jitter = |r: &mut Random| r.range(-0.004, 0.004);
            for i in 0..n {
                for j in 0..n {
                    let (a, b) = (x0 + i as f32 * tile, y0 + j as f32 * tile);
                    let z = [jitter(&mut r), jitter(&mut r), jitter(&mut r), jitter(&mut r)];
                    let st = [[a / 8.0, b / 8.0], [(a + tile) / 8.0, b / 8.0], [(a + tile) / 8.0, (b + tile) / 8.0], [a / 8.0, (b + tile) / 8.0]];
                    street.quad([[a, b, z[0]], [a + tile, b, z[1]], [a + tile, b + tile, z[2]], [a, b + tile, z[3]]], st);
                }
            }
            // The lot (a slab 15 cm up) and 4 to 9 buildings on it, each its own size.
            let (l0, l1) = ([x0 + road / 2.0, y0 + road / 2.0], [x0 + pitch - road / 2.0, y0 + pitch - road / 2.0]);
            let mut lot = Mesh::default();
            building(&mut lot, [l0[0], l0[1], 0.0], [l1[0], l1[1], 0.15], 1e6, 1e6, 1);
            let mut buildings = Mesh::default();
            let count = 4 + (r.next() % 6) as usize;
            let side = (l1[0] - l0[0]) / 3.0;
            for k in 0..count {
                let (cx, cy) = ((k % 3) as f32, (k / 3) as f32);
                let w = r.range(0.45, 0.9) * side;
                let d = r.range(0.45, 0.9) * side;
                let h = r.range(8.0, 60.0);
                let (ox, oy) = (l0[0] + cx * side + r.range(0.02, 0.98 - w / side) * side, l0[1] + cy * side + r.range(0.02, 0.98 - d / side) * side);
                building(&mut buildings, [ox, oy, 0.15], [ox + w, oy + d, 0.15 + h], r.range(3.6, 4.4), r.range(2.9, 3.3), detail);
            }
            triangles += (street.points.len() + lot.points.len() + buildings.points.len()) / 2;
            let looks = format!("/{name}/Looks");
            let material = |m: &str, texture: Option<&str>, color: [f32; 3]| {
                let diffuse = match texture {
                    Some(_) => format!("color3f inputs:diffuseColor.connect = <{looks}/{m}/Image.outputs:rgb>"),
                    None => format!("color3f inputs:diffuseColor = ({:.3}, {:.3}, {:.3})", color[0], color[1], color[2]),
                };
                let shaders = match texture {
                    Some(file) => format!(
                        "            def Shader \"Uv\"\n            {{\n                uniform token info:id = \"UsdPrimvarReader_float2\"\n                string inputs:varname = \"st\"\n                float2 outputs:result\n            }}\n\n            def Shader \"Image\"\n            {{\n                uniform token info:id = \"UsdUVTexture\"\n                asset inputs:file = @../tex/{file}@\n                token inputs:sourceColorSpace = \"sRGB\"\n                float2 inputs:st.connect = <{looks}/{m}/Uv.outputs:result>\n                float3 outputs:rgb\n            }}\n"
                    ),
                    None => String::new(),
                };
                format!(
                    "        def Material \"{m}\"\n        {{\n            token outputs:surface.connect = <{looks}/{m}/Surface.outputs:surface>\n\n            def Shader \"Surface\"\n            {{\n                uniform token info:id = \"UsdPreviewSurface\"\n                {diffuse}\n                float inputs:roughness = 0.8\n                token outputs:surface\n            }}\n\n{shaders}        }}\n\n"
                )
            };
            let mut body = String::new();
            street.usda("street", &format!("{looks}/Ground"), &mut body);
            lot.usda("lot", &format!("{looks}/Lot"), &mut body);
            buildings.usda("buildings", &format!("{looks}/Facade"), &mut body);
            let lot_color = [r.range(0.4, 0.6), r.range(0.4, 0.6), r.range(0.38, 0.55)];
            let layer = format!(
                "#usda 1.0\n(\n    defaultPrim = \"{name}\"\n    metersPerUnit = 1\n    upAxis = \"Z\"\n)\n\ndef Xform \"{name}\"\n{{\n{body}    def Scope \"Looks\"\n    {{\n{}{}{}    }}\n}}\n",
                material("Ground", Some(&format!("{name}_ground.png")), [0.0; 3]),
                material("Facade", Some(&format!("{name}_facade.png")), [0.0; 3]),
                material("Lot", None, lot_color),
            );
            std::fs::write(out.join(format!("blocks/{name}.usda")), layer).map_err(|e| e.to_string())?;
            let _ = write!(refs, "    def Xform \"{name}\" (\n        prepend payload = @./blocks/{name}.usda@\n    )\n    {{\n    }}\n\n");
        }
    }
    let city = format!(
        "#usda 1.0\n(\n    defaultPrim = \"city\"\n    metersPerUnit = 1\n    upAxis = \"Z\"\n    doc = \"A procedural city of {across}x{across} blocks of {pitch} m, every block its own meshes and textures (examples/city.rs)\"\n)\n\ndef Xform \"city\"\n{{\n{refs}    def DistantLight \"sun\"\n    {{\n        float inputs:intensity = 3\n        float3 xformOp:rotateXYZ = (50, 0, 35)\n        uniform token[] xformOpOrder = [\"xformOp:rotateXYZ\"]\n    }}\n\n    def DomeLight \"sky\"\n    {{\n        float inputs:intensity = 0.6\n        color3f inputs:color = (0.6, 0.75, 1.0)\n    }}\n\n    def RenderSettings \"look\"\n    {{\n        custom bool dimos:look:bake = true\n    }}\n}}\n"
    );
    std::fs::write(out.join("city.usda"), city).map_err(|e| e.to_string())?;
    // The drive: along each street running x, then back along the next, the camera looking ahead.
    let mut drive = String::new();
    let step = 10.0 / 30.0;
    let length = across as f32 * pitch;
    let mut points: Vec<[f32; 2]> = Vec::new();
    for row in 0..across.min(4) {
        let y = row as f32 * pitch + 2.5;
        let forward = row % 2 == 0;
        let mut x = 0.0;
        while x <= length {
            points.push([if forward { x } else { length - x }, y]);
            x += step;
        }
    }
    for w in points.windows(2) {
        let (p, q) = (w[0], w[1]);
        let f = [q[0] - p[0], q[1] - p[1]];
        let n = (f[0] * f[0] + f[1] * f[1]).sqrt().max(1e-6);
        let f = [f[0] / n, f[1] / n, 0.0];
        // OpenCV optical axes: x right, y down, z forward (columns), the camera 1.25 m up.
        let (xr, yd, zf) = ([f[1], -f[0], 0.0], [0.0, 0.0, -1.0], f);
        let m = [[xr[0], yd[0], zf[0], p[0]], [xr[1], yd[1], zf[1], p[1]], [xr[2], yd[2], zf[2], 1.25], [0.0, 0.0, 0.0, 1.0]];
        let _ = writeln!(drive, "{{\"T_world_cam\": {}}}", serde_json::to_string(&m).map_err(|e| e.to_string())?);
    }
    std::fs::write(out.join("drive.jsonl"), drive).map_err(|e| e.to_string())?;
    println!("{} blocks, {:.1} M triangles, {} textures, {} drive poses into {}", across * across, triangles as f64 / 1e6, across * across * 2, points.len().saturating_sub(1), out.display());
    Ok(())
}
