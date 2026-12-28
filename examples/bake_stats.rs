//! How long a stage's bake takes and how large it is: `bake_stats <stage.usda> [texels per meter] [sky rays]` (under a uniform sky, every body still).
fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).ok_or("a stage")?;
    let mut settings = usdcam::bake::Settings::default();
    if let Some(d) = args.get(2).and_then(|s| s.parse().ok()) {
        settings.texels_per_meter = d;
    }
    if let Some(n) = args.get(3).and_then(|s| s.parse().ok()) {
        settings.sky_rays = n;
    }
    let stage = usdcam::Stage::open(path, &Default::default(), &Default::default())?;
    let started = std::time::Instant::now();
    let sky = |_: usdcam::glam::Vec3| usdcam::glam::Vec3::splat(0.1);
    let baked = usdcam::bake::bake(&stage.scene, &|_| true, &usdcam::bake::Light { lamps: &stage.scene.lamps, sky: &sky, moon: None }, &settings);
    let covered: usize = baked.pages.iter().map(|p| p.iter().filter(|t| t[3].to_f32() >= 1.0).count()).sum();
    println!(
        "baked in {:.1} s: {} pages of {}^2, {} covered texels ({:.1} M), {} placements and {} parts, {} texels/m, {} sky rays",
        started.elapsed().as_secs_f64(),
        baked.pages.len(),
        baked.page_size,
        covered,
        covered as f64 / 1e6,
        baked.placements.iter().flatten().count(),
        baked.parts.iter().flatten().count(),
        settings.texels_per_meter,
        settings.sky_rays
    );
    Ok(())
}
