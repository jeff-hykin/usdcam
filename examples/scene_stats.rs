//! What a stage loads into: `scene_stats <stage.usda>`.
fn main() -> Result<(), String> {
    tracing_subscriber_init();
    let path = std::env::args().nth(1).ok_or("a stage")?;
    let started = std::time::Instant::now();
    let stage = usdcam::Stage::open(&path, &Default::default(), &Default::default())?;
    let s = &stage.scene;
    let baked: usize = s.parts.iter().map(|p| p.vertices.len() / 3).sum();
    let mesh_tris: usize = s.meshes.iter().map(|m| m.vertices.len() / 3).sum();
    let tris = |keep: &dyn Fn(&usdcam::scene::Placement) -> bool| -> usize {
        s.placements.iter().filter(|p| keep(p)).map(|p| s.meshes[p.mesh].vertices.len() / 3).sum()
    };
    let top = tris(&|p| p.lod.is_none_or(|(_, l)| l == 0));
    let lowest = tris(&|p| p.lod.is_none_or(|(g, l)| l + 1 == s.lods[g as usize].levels));
    let lod_placed = s.placements.iter().filter(|p| p.lod.is_some()).count();
    println!(
        "loaded in {:.1} s: {} baked parts ({} tris), {} shared meshes ({} tris), {} placements ({} with a lod), {} tris at full detail, {} at the lowest, {} lod groups, {} materials",
        started.elapsed().as_secs_f64(), s.parts.len(), baked, s.meshes.len(), mesh_tris, s.placements.len(), lod_placed, top, lowest, s.lods.len(), s.materials.len()
    );
    // USDCAM_PRIM=<text>: the material of each part holding a gprim whose path contains it.
    if let Ok(want) = std::env::var("USDCAM_PRIM") {
        for part in s.parts.iter().filter(|p| p.prims.iter().any(|(prim, _)| prim.contains(&want))) {
            let m = &s.materials[part.material];
            println!("part material {}: texture {:?} normal {:?} physical {}", part.material, m.texture, m.normal_map.as_ref().map(|n| n.file.clone()), m.physical());
        }
    }
    if std::env::var_os("USDCAM_MATERIALS").is_some() {
        let mut shown = std::collections::HashMap::new();
        for m in s.materials.iter().filter(|m| m.physical()) {
            let key = format!(
                "metal {:?} rough {:.2} normal {} roughmap {:?} metalmap {} tex {} scale {:?} bias {:?}",
                m.metallic,
                m.roughness,
                m.normal_map.is_some(),
                m.roughness_map.as_ref().map(|r| (r.channel, r.scale[0], r.bias[0], r.file.rsplit('/').nth(1).unwrap_or("").to_string())),
                m.metallic_map.is_some(),
                m.texture.as_ref().map_or("-".into(), |t| t.0.rsplit('/').take(2).collect::<Vec<_>>().join("<")),
                m.texture_scale,
                m.texture_bias
            );
            *shown.entry(key).or_insert(0) += 1;
        }
        let mut list: Vec<_> = shown.into_iter().collect();
        list.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        for (k, n) in list.iter().take(std::env::var("USDCAM_MATERIALS_ALL").map_or(60, |_| usize::MAX)) {
            println!("{n:5} {k}");
        }
    }
    if std::env::var_os("USDCAM_AO").is_some() {
        // Geometry whose primvars:ao (vertex alpha) is authored, i.e. occlusion already baked into the stage.
        let occluded = |v: &[usdcam::scene::Vertex]| v.iter().filter(|x| x.color[3] < 255).count();
        let meshes: Vec<(usize, usize)> = s.meshes.iter().enumerate().map(|(i, m)| (i, occluded(&m.vertices))).filter(|(_, n)| *n > 0).collect();
        let placed = s.placements.iter().filter(|p| meshes.iter().any(|(i, _)| *i == p.mesh)).count();
        let parts: usize = s.parts.iter().map(|p| occluded(&p.vertices)).sum();
        println!("primvars:ao: {} shared meshes ({} placements), {} part vertices", meshes.len(), placed, parts);
        let dark = s.materials.iter().filter(|m| m.vertex_color).count();
        println!("materials with displayColor: {dark}");
    }
    if std::env::var_os("USDCAM_LAMPS").is_some() {
        println!("dome {:?} sun {:?}", s.dome.as_ref().map(|d| d.radiance), s.sun.as_ref().map(|x| x.irradiance));
        for l in &s.lamps {
            println!("lamp at {:?} intensity {:?} omni {} cone {:.3}", l.position, l.intensity, l.omni, l.cone);
        }
    }
    if std::env::var_os("USDCAM_DEBUG").is_some() {
        for p in s.placements.iter().take(40) {
            println!("mesh {} ({} tris) lod {:?} at {:?}", p.mesh, s.meshes[p.mesh].vertices.len() / 3, p.lod, p.transform.w_axis);
        }
        println!("{:?}", s.lods);
    }
    Ok(())
}

fn tracing_subscriber_init() {}
