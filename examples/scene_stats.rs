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
    if std::env::var_os("USDCAM_DEBUG").is_some() {
        for p in s.placements.iter().take(40) {
            println!("mesh {} ({} tris) lod {:?} at {:?}", p.mesh, s.meshes[p.mesh].vertices.len() / 3, p.lod, p.transform.w_axis);
        }
        println!("{:?}", s.lods);
    }
    Ok(())
}

fn tracing_subscriber_init() {}
