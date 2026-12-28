//! A crop of a stage's bake, for checking it against another baker (Blender's Cycles):
//! `bake_export <stage.usda> <out dir> <x> <y> <radius> [texels per meter]`.
//!
//! Writes, for the still instances baked within `radius` (meters, horizontally) of (`x`, `y`):
//! - `crop.obj`: their world triangles, each corner's uv its lightmap texel center (u right, v up, in its page);
//!   one object per page (`page_N`).
//! - `sky.f32` and `lamp.f32` with `meta.json`: our bake of the whole stage under a uniform sky of 1 alone (what a
//!   surface sees of the sky, cosine weighted: ambient occlusion without a distance) and under the lamp nearest the crop
//!   alone, made to shine every way (intensity over distance squared times the cosine, where unshadowed);
//!   for each page, the rgb of the texels in the crop's box on it, rows from the top.
use std::io::Write;

use usdcam::bake::{bake, Light, Settings};
use usdcam::glam::{Mat4, Vec3};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize| args.get(i).ok_or("bake_export <stage.usda> <out dir> <x> <y> <radius> [texels per meter]");
    let (path, out) = (arg(1)?, std::path::PathBuf::from(arg(2)?));
    let num = |i: usize| -> Result<f32, String> { arg(i)?.parse::<f32>().map_err(|e| e.to_string()) };
    let (cx, cy, radius) = (num(3)?, num(4)?, num(5)?);
    let mut settings = Settings::default();
    if let Some(d) = args.get(6).and_then(|s| s.parse().ok()) {
        settings.texels_per_meter = d;
    }
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let stage = usdcam::Stage::open(path, &Default::default(), &Default::default())?;
    // Cut-out and see-through surfaces let all light through here (Cycles is given none of them).
    let mut clear = stage.scene.clone();
    for m in clear.materials.iter_mut().filter(|m| m.opacity_from_texture || m.opacity < 0.5) {
        m.opacity = 0.0;
    }
    let scene = &clear;
    // The lamp nearest the crop (horizontally), so the crop is in its light.
    let mut lamp = scene
        .lamps
        .iter()
        .min_by(|a, b| {
            let d = |l: &usdcam::scene::Lamp| (l.position.x - cx).powi(2) + (l.position.y - cy).powi(2);
            d(a).total_cmp(&d(b))
        })
        .cloned()
        .ok_or("the stage has no lamp")?;
    lamp.omni = true;
    let one = |_: Vec3| Vec3::ONE;
    let none = |_: Vec3| Vec3::ZERO;
    let sky = bake(scene, &|_| true, &Light { lamps: &[], sky: &one, moon: None }, &settings);
    let lit = bake(scene, &|_| true, &Light { lamps: std::slice::from_ref(&lamp), sky: &none, moon: None }, &settings);
    // The layout is the same for both (it depends on the geometry and settings alone).
    let page = sky.page_size as f32;
    let near = |v: Vec3| (v.x - cx).hypot(v.y - cy) <= radius;
    let mut obj = std::io::BufWriter::new(std::fs::File::create(out.join("crop.obj")).map_err(|e| e.to_string())?);
    let mut boxes: std::collections::BTreeMap<u32, [u32; 4]> = std::collections::BTreeMap::new();
    let mut groups: std::collections::BTreeMap<u32, Vec<[(Vec3, [f32; 2]); 3]>> = std::collections::BTreeMap::new();
    // Which triangles went into the crop (by owner and triangle), so the occluders leave them out.
    let mut taken: std::collections::HashSet<(bool, usize, usize)> = std::collections::HashSet::new();
    // `numbers`: each triangle's index in its owner, when `vertices` is a subset of it (a part's tile).
    let mut add = |slot: &usdcam::bake::Slot, uvs: &[[f32; 2]], vertices: &[usdcam::scene::Vertex], transform: Mat4, owner: (bool, usize), numbers: Option<&[u32]>| {
        for (t, tri) in vertices.chunks_exact(3).enumerate() {
            let p: Vec<Vec3> = tri.iter().map(|v| transform.transform_point3(Vec3::from(v.position))).collect();
            if !p.iter().any(|&q| near(q)) {
                continue;
            }
            taken.insert((owner.0, owner.1, numbers.map_or(t, |n| n[t] as usize)));
            let corner = |k: usize| {
                let uv = uvs[3 * t + k];
                let x = slot.rect[0] + uv[0] * (slot.rect[2] - slot.rect[0]);
                let y = slot.rect[1] + uv[1] * (slot.rect[3] - slot.rect[1]);
                (p[k], [x, y])
            };
            let triangle = [corner(0), corner(1), corner(2)];
            let b = boxes.entry(slot.page).or_insert([u32::MAX, u32::MAX, 0, 0]);
            for (_, [x, y]) in &triangle {
                b[0] = b[0].min((x * page).floor() as u32);
                b[1] = b[1].min((y * page).floor() as u32);
                b[2] = b[2].max((x * page).ceil() as u32);
                b[3] = b[3].max((y * page).ceil() as u32);
            }
            groups.entry(slot.page).or_default().push(triangle);
        }
    };
    for (i, p) in scene.placements.iter().enumerate() {
        if let (Some(slot), Some(uvs)) = (&sky.placements[i], &sky.mesh_uvs[p.mesh]) {
            add(slot, uvs, &scene.meshes[p.mesh].vertices, p.transform, (true, i), None);
        }
    }
    for (i, part) in scene.parts.iter().enumerate() {
        for tile in &sky.parts[i] {
            let soup: Vec<usdcam::scene::Vertex> = tile.triangles.iter().flat_map(|&t| part.vertices[3 * t as usize..3 * t as usize + 3].iter().copied()).collect();
            add(&tile.slot, &tile.uvs, &soup, Mat4::IDENTITY, (false, i), Some(&tile.triangles));
        }
    }
    let mut index = 1;
    for (page_index, triangles) in &groups {
        writeln!(obj, "o page_{page_index}").map_err(|e| e.to_string())?;
        for tri in triangles {
            for (p, [x, y]) in tri {
                writeln!(obj, "v {} {} {}", p.x, p.y, p.z).map_err(|e| e.to_string())?;
                // OBJ's v runs up; the page's rows run down.
                writeln!(obj, "vt {} {}", x, 1.0 - y).map_err(|e| e.to_string())?;
            }
            writeln!(obj, "f {0}/{0} {1}/{1} {2}/{2}", index, index + 1, index + 2).map_err(|e| e.to_string())?;
            index += 3;
        }
    }
    // Everything still that could block light to the crop (its finest lod level), occluding only.
    let mut occ = std::io::BufWriter::new(std::fs::File::create(out.join("occluders.obj")).map_err(|e| e.to_string())?);
    writeln!(occ, "o occluders").map_err(|e| e.to_string())?;
    let mut count = 1;
    let reach = |v: Vec3| (v.x - cx).hypot(v.y - cy) <= radius + 60.0;
    let mut put = |vertices: &[usdcam::scene::Vertex], transform: Mat4, masked: bool, owner: (bool, usize)| -> Result<(), String> {
        for (t, tri) in vertices.chunks_exact(3).enumerate() {
            let p: Vec<Vec3> = tri.iter().map(|v| transform.transform_point3(Vec3::from(v.position))).collect();
            if masked || taken.contains(&(owner.0, owner.1, t)) || !p.iter().any(|&q| reach(q)) {
                continue;
            }
            for q in &p {
                writeln!(occ, "v {} {} {}", q.x, q.y, q.z).map_err(|e| e.to_string())?;
            }
            writeln!(occ, "f {} {} {}", count, count + 1, count + 2).map_err(|e| e.to_string())?;
            count += 3;
        }
        Ok(())
    };
    // Cut-out (texture-masked) and see-through surfaces are left out here and in the comparison bake below.
    let cut = |m: usize| scene.materials[m].opacity_from_texture || scene.materials[m].opacity < 0.5;
    for (i, p) in scene.placements.iter().enumerate().filter(|(_, p)| p.lod.is_none_or(|(_, l)| l == 0)) {
        put(&scene.meshes[p.mesh].vertices, p.transform, cut(p.material), (true, i))?;
    }
    for (i, part) in scene.parts.iter().enumerate() {
        put(&part.vertices, Mat4::IDENTITY, cut(part.material), (false, i))?;
    }
    drop(occ);
    let mut meta = serde_json::json!({ "page_size": sky.page_size, "lamp": { "position": lamp.position.to_array(), "intensity": lamp.intensity.to_array() }, "pages": [] });
    for (name, baked) in [("sky", &sky), ("lamp", &lit)] {
        let mut f = std::io::BufWriter::new(std::fs::File::create(out.join(format!("{name}.f32"))).map_err(|e| e.to_string())?);
        for (page_index, b) in &boxes {
            let texels = &baked.pages[*page_index as usize];
            for y in b[1]..=b[3].min(sky.page_size - 1) {
                for x in b[0]..=b[2].min(sky.page_size - 1) {
                    let t = texels[(y * sky.page_size + x) as usize];
                    for c in 0..3 {
                        f.write_all(&t[c].to_f32().to_le_bytes()).map_err(|e| e.to_string())?;
                    }
                }
            }
        }
    }
    for (page_index, b) in &boxes {
        meta["pages"].as_array_mut().unwrap().push(serde_json::json!({ "page": page_index, "box": b }));
    }
    std::fs::write(out.join("meta.json"), serde_json::to_vec_pretty(&meta).unwrap()).map_err(|e| e.to_string())?;
    println!("{} triangles on {} pages around ({cx}, {cy}) within {radius} m -> {}", index / 3, groups.len(), out.display());
    Ok(())
}
