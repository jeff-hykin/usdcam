//! A large map in cells (tests/fixtures/partition: a 4 x 4 grid of payloads, each a labeled box and pole, and a road
//! through every cell in the root layer) is read whole, cooked into cells kept on disk, and split into a grid.

use std::collections::BTreeMap;

use usdcam::scene::{self, Scene, Style};

const WORLD: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/partition/world.usda");

/// This test binary's own cache directory, so its cooks never read another run's files.
fn private_cache() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let dir = std::env::temp_dir().join(format!("usdcam-partition-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::env::set_var("USDCAM_CACHE", &dir);
    });
}

/// Every triangle a scene draws: its parts' and each placement's mesh.
fn triangles(scene: &Scene) -> usize {
    let parts: usize = scene.parts.iter().map(|p| p.vertices.len() / 3).sum();
    let placed: usize = scene.placements.iter().map(|p| scene.meshes[p.mesh].vertices.len() / 3).sum();
    parts + placed
}

/// Each gprim's object and class, by name.
fn labels(scene: &Scene) -> BTreeMap<String, (String, Option<String>)> {
    let s = &scene.semantics;
    s.object_of
        .iter()
        .map(|(gprim, &object)| {
            let class = s.class_name(s.class_of(object)).map(str::to_string);
            (gprim.clone(), (s.prim(object).unwrap_or_default().to_string(), class))
        })
        .collect()
}

#[test]
fn the_partition_fixture_has_sixteen_regions() {
    let regions = scene::regions(WORLD).unwrap();
    assert_eq!(regions.len(), 16);
    assert!(regions.contains(&"/World/c_0_0".to_string()), "{regions:?}");
    assert!(regions.contains(&"/World/c_3_3".to_string()), "{regions:?}");
}

#[test]
fn a_large_map_loads_by_its_regions_as_it_reads_whole() {
    private_cache();
    let style = Style::default();
    let by_regions = usdcam::cache::load(WORLD, &|_| None, "", true, 1.0, &style).unwrap();
    let whole = scene::load(WORLD, &|_| None, true, 1.0, &style).unwrap();
    // 16 boxes, 16 poles and the road's 7 quads.
    assert_eq!(triangles(&by_regions), triangles(&whole));
    assert_eq!(triangles(&by_regions), 16 * 12 + 16 * triangles_of_a_pole(&whole) + 7 * 2);
    assert_eq!(labels(&by_regions), labels(&whole));
    assert_eq!(by_regions.semantics.objects.len(), 16 * 2 + 1);
    assert_eq!(by_regions.semantics.classes.len(), 2);
    assert!(by_regions.sun.is_some() && by_regions.dome.is_some());
    // Read back from the cache, the same scene.
    let again = usdcam::cache::load(WORLD, &|_| None, "", true, 1.0, &style).unwrap();
    assert_eq!(triangles(&again), triangles(&by_regions));
    assert_eq!(labels(&again), labels(&by_regions));
}

/// A pole's triangles (a cylinder's, however finely it is cut).
fn triangles_of_a_pole(scene: &Scene) -> usize {
    let pole = "/World/c_0_0/pole/Shape";
    let in_part = scene.parts.iter().flat_map(|p| p.prims.iter()).find(|(gprim, _)| gprim == pole).map(|(_, vertices)| *vertices as usize / 3);
    let placed = scene.placements.iter().find(|p| p.prim == pole).map(|p| scene.meshes[p.mesh].vertices.len() / 3);
    in_part.or(placed).expect("the first cell's pole is drawn")
}
