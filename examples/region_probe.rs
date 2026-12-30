//! Payload regions of a stage, and what composing one alone takes: `region_probe <stage.usda>`.
use openusd::usd;
use std::time::Instant;

fn main() -> Result<(), String> {
    let path = std::env::args().nth(1).ok_or("a stage")?;
    let t = Instant::now();
    let stage = usd::Stage::builder().load(usd::InitialLoadSet::LoadNone).open(&path).map_err(|e| e.to_string())?;
    let opened = t.elapsed().as_secs_f64();
    let mut prims = 0;
    let mut regions = Vec::new();
    // Unloaded prims too: a region is a prim whose payload is not loaded under one that is.
    let unloaded_too = usd::PrimPredicate::new(usd::PrimStatus::ACTIVE.union(usd::PrimStatus::DEFINED), usd::PrimStatus::ABSTRACT).with_instance_proxies(true);
    stage
        .traverse(unloaded_too, |p| {
            prims += 1;
            let loaded = |path: &openusd::sdf::Path| stage.prim(path.clone()).ok().and_then(|prim| prim.is_loaded().ok()).unwrap_or(true);
            if !loaded(p) && p.parent().is_none_or(|parent| loaded(&parent)) {
                regions.push(p.clone());
            }
        })
        .map_err(|e| e.to_string())?;
    let traversed = t.elapsed().as_secs_f64();
    println!("payloads unloaded: {prims} prims, {} regions; opened {opened:.2} s, traversed {traversed:.2} s, found {:.2} s", regions.len(), t.elapsed().as_secs_f64());
    for r in regions.iter().take(2) {
        let t = Instant::now();
        let mask = usd::StagePopulationMask::new([r.to_string()]).map_err(|e| e.to_string())?;
        let one = usd::Stage::builder().mask(mask).open(&path).map_err(|e| e.to_string())?;
        let mut n = 0;
        one.traverse(usd::PrimPredicate::DEFAULT_PROXIES, |_| n += 1).map_err(|e| e.to_string())?;
        println!("region {r}: {n} prims, {:.2} s", t.elapsed().as_secs_f64());
    }
    Ok(())
}
