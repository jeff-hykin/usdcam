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

/// The fixture cooked into cells (its index and the scene of each piece).
fn cook(path: &str) -> usdcam::cache::RegionIndex {
    private_cache();
    usdcam::cache::cook(path, &|_| None, "", true, 1.0, &Style::default(), &usdcam::look::Partition { grid_cell: 10.0, ..Default::default() }).unwrap()
}

/// Each gprim's object id over the base and the cells read in `order` (an index into the index's cells).
fn ids_over(index: &usdcam::cache::RegionIndex, order: impl Iterator<Item = usize>) -> BTreeMap<String, u32> {
    let mut ids: BTreeMap<String, u32> = BTreeMap::new();
    let base = usdcam::cache::cooked(&index.base).expect("the base reads back");
    ids.extend(base.semantics.object_of);
    for i in order {
        let cell = usdcam::cache::cooked(&index.cells[i].file).expect("a cell reads back");
        ids.extend(cell.semantics.object_of);
    }
    ids
}

#[test]
fn a_cooked_index_reads_back_as_it_was_written() {
    let index = cook(WORLD);
    let file = usdcam::cache::index_file(WORLD, "", true, 1.0, &Style::default(), &usdcam::look::Partition { grid_cell: 10.0, ..Default::default() }).unwrap();
    let back = usdcam::cache::read_index(&file).expect("the index is on disk");
    assert_eq!(serde_json::to_string(&back).unwrap(), serde_json::to_string(&index).unwrap());
    // Cooked again with nothing changed, the same index.
    assert_eq!(serde_json::to_string(&cook(WORLD)).unwrap(), serde_json::to_string(&index).unwrap());
    assert_eq!(index.cells.len(), 16);
    // On a 10 m grid each cell is next to the cells around it: 3 at a corner, 5 on an edge, 8 inside.
    assert!((index.cell_size - 10.0).abs() < 1e-3, "{}", index.cell_size);
    let mut counts: Vec<usize> = index.cells.iter().map(|c| c.neighbors.len()).collect();
    counts.sort();
    assert_eq!(counts, [vec![3; 4], vec![5; 8], vec![8; 4]].concat());
    // The base's and each cell's lamps are the index's (the fixture's are its sun and dome alone).
    assert!(index.lamps.is_empty());
    assert_eq!(index.semantics.classes, ["box", "pole"]);
    assert_eq!(index.semantics.objects.len(), 16 * 2 + 1);
    assert!(index.semantics.object_of.is_empty());
}

#[test]
fn the_road_through_every_cell_is_drawn_with_the_base() {
    let index = cook(WORLD);
    let base = usdcam::cache::cooked(&index.base).unwrap();
    assert!(base.sun.is_some() && base.dome.is_some());
    assert!(base.semantics.object_of.contains_key("/World/Road"));
    for cell in &index.cells {
        let scene = usdcam::cache::cooked(&cell.file).unwrap();
        assert!(!scene.semantics.object_of.contains_key("/World/Road"));
        // Each cell holds its own box and pole.
        assert_eq!(scene.semantics.object_of.len(), 2, "{}", cell.key);
        assert!(scene.semantics.object_of.contains_key(&format!("{}/box/Shape", cell.key)));
    }
}

#[test]
fn cells_read_in_any_order_name_objects_alike_and_as_a_whole_load_does() {
    let index = cook(WORLD);
    let forward = ids_over(&index, 0..index.cells.len());
    let backward = ids_over(&index, (0..index.cells.len()).rev());
    assert_eq!(forward, backward);
    assert_eq!(forward.len(), 16 * 2 + 1);
    let loaded = usdcam::cache::load(WORLD, &|_| None, "", true, 1.0, &Style::default()).unwrap();
    let loaded: BTreeMap<String, u32> = loaded.semantics.object_of.into_iter().collect();
    assert_eq!(forward, loaded);
    // Each id names its object's prim and class in the index.
    let s = &index.semantics;
    assert_eq!(s.class_name(s.class_of(forward["/World/c_2_1/pole/Shape"])), Some("pole"));
    assert_eq!(s.prim(forward["/World/c_2_1/box/Shape"]), Some("/World/c_2_1/box"));
}

#[test]
fn a_region_cooked_again_keeps_every_id() {
    let (dir, world) = copy_of_the_fixture("recook");
    let before = cook(&world);
    let ids_before = ids_over(&before, 0..before.cells.len());
    // A sign added to one cell: the map's other ids stay, and the sign takes a new one.
    let cell = dir.join("cells/c_1_1.usda");
    let sign = "\n    def Xform \"sign\" (\n        prepend apiSchemas = [\"SemanticsLabelsAPI:class\"]\n    )\n    {\n        token[] semantics:labels:class = [\"sign\"]\n\n        def Cube \"Shape\"\n        {\n            double3 xformOp:translate = (17, 17, 0.5)\n            uniform token[] xformOpOrder = [\"xformOp:translate\"]\n        }\n    }\n";
    add_to_cell(&cell, sign);
    let after = cook(&world);
    let ids_after = ids_over(&after, 0..after.cells.len());
    for (gprim, id) in &ids_before {
        assert_eq!(ids_after.get(gprim), Some(id), "{gprim}");
    }
    let sign = ids_after["/World/c_1_1/sign/Shape"];
    assert!(ids_before.values().all(|&id| id != sign));
    assert_eq!(after.semantics.class_name(after.semantics.class_of(sign)), Some("sign"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_stage_cut_into_a_grid_keeps_every_triangle() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/scene.usda");
    let whole = scene::load(path, &|_| None, true, 1.0, &Style::default()).unwrap();
    let count = triangles(&whole);
    let gprims = whole.semantics.object_of.len();
    let (base, cells) = scene::split_grid(whole, 2.0);
    assert!(cells.len() >= 3, "{} cells", cells.len());
    assert_eq!(triangles(&base) + cells.iter().map(|(_, c)| triangles(c)).sum::<usize>(), count);
    // The 20 m ground is larger than a cell: the base's.
    assert!(base.parts.iter().any(|p| p.prims.iter().any(|(g, _)| g == "/World/Ground")));
    // Every gprim keeps its object, named by the base.
    assert_eq!(base.semantics.object_of.len() + cells.iter().map(|(_, c)| c.semantics.object_of.len()).sum::<usize>(), gprims);
    assert!(cells.iter().all(|(_, c)| c.semantics.objects.is_empty() && c.lamps.is_empty() && c.sun.is_none()));
}

/// A copy of the fixture in its own directory (so its cells can change), and its root layer's path.
fn copy_of_the_fixture(name: &str) -> (std::path::PathBuf, String) {
    private_cache();
    let dir = std::env::temp_dir().join(format!("usdcam-partition-{name}-{}", std::process::id()));
    let fixture = std::path::Path::new(WORLD).parent().unwrap();
    std::fs::create_dir_all(dir.join("cells")).unwrap();
    std::fs::copy(WORLD, dir.join("world.usda")).unwrap();
    for entry in std::fs::read_dir(fixture.join("cells")).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), dir.join("cells").join(entry.file_name())).unwrap();
    }
    let world = dir.join("world.usda").to_string_lossy().into_owned();
    (dir, world)
}

/// `prims` (usda) added inside a cell's top prim.
fn add_to_cell(cell: &std::path::Path, prims: &str) {
    let text = std::fs::read_to_string(cell).unwrap();
    let at = text.rfind('}').unwrap();
    std::fs::write(cell, format!("{}{prims}}}\n", &text[..at])).unwrap();
}

#[test]
fn a_region_far_larger_than_the_rest_is_drawn_with_the_base_and_a_cells_lamp_is_the_indexs() {
    let (dir, world) = copy_of_the_fixture("fold");
    let field = "\n    def Mesh \"Field\"\n    {\n        int[] faceVertexCounts = [4]\n        int[] faceVertexIndices = [0, 1, 2, 3]\n        point3f[] points = [(-100, -100, -1), (100, -100, -1), (100, 100, -1), (-100, 100, -1)]\n    }\n";
    add_to_cell(&dir.join("cells/c_3_3.usda"), field);
    let lamp = "\n    def SphereLight \"Lamp\"\n    {\n        float inputs:intensity = 50\n        float inputs:radius = 0.1\n        double3 xformOp:translate = (5, 5, 4)\n        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }\n";
    add_to_cell(&dir.join("cells/c_0_0.usda"), lamp);
    let index = cook(&world);
    assert_eq!(index.cells.len(), 15);
    assert!(index.cells.iter().all(|c| c.key != "/World/c_3_3"));
    let base = usdcam::cache::cooked(&index.base).unwrap();
    assert!(base.semantics.object_of.contains_key("/World/c_3_3/Field"));
    assert!(base.semantics.object_of.contains_key("/World/c_3_3/box/Shape"));
    // The lamp is lit as a whole load lights it, once.
    let loaded = usdcam::cache::load(&world, &|_| None, "", true, 1.0, &Style::default()).unwrap();
    assert_eq!(index.lamps.len(), 1);
    assert_eq!(loaded.lamps.len(), 1);
    assert_eq!(index.lamps[0].intensity, loaded.lamps[0].intensity);
    assert!(base.lamps.is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Looking over the whole grid from above one corner: every cell, the road and their shadows.
fn overlook() -> usdcam::Pose {
    usdcam::Pose::look_at([-12.0, -12.0, 25.0], [20.0, 20.0, 0.0], [0.0, 0.0, 1.0])
}

fn streaming(loading_range: f32) -> usdcam::Look {
    usdcam::Look { partition: Some(usdcam::look::Partition { loading_range, ..Default::default() }), ..usdcam::Look::default() }
}

#[test]
fn every_cell_in_range_draws_as_the_whole_map_does() {
    private_cache();
    let whole = usdcam::Stage::open(WORLD, &usdcam::Look::default(), &Style::default()).unwrap();
    assert!(whole.partition.is_none(), "16 regions are read whole by default");
    let look = streaming(1000.0);
    let streamed = usdcam::Stage::open(WORLD, &look, &Style::default()).unwrap();
    assert!(streamed.partition.is_some());
    assert_eq!(streamed.scene.bounds, whole.scene.bounds);
    let lens = usdcam::Lens::from_fovy(160, 120, 60.0);
    let mut merged = usdcam::Camera::new(&whole, lens.clone(), usdcam::Look::default()).unwrap();
    let mut cells = usdcam::Camera::new(&streamed, lens, look).unwrap();
    let (a, b) = (merged.render(&overlook()).unwrap(), cells.render(&overlook()).unwrap());
    assert_eq!(cells.loaded_cells().len(), 16);
    let differing = a.data.chunks(3).zip(b.data.chunks(3)).filter(|(p, q)| p != q).count();
    assert_eq!(differing, 0, "pixels differing from the whole map's");
    // Depth, and each pixel's object and class, as the whole map's.
    let (a, b) = (merged.render_depth(&overlook()).unwrap(), cells.render_depth(&overlook()).unwrap());
    assert_eq!(a.meters, b.meters);
    assert_eq!(a.objects, b.objects);
    assert_eq!(a.classes, b.classes);
    let seen: std::collections::BTreeSet<u32> = b.objects.iter().copied().filter(|&o| o != 0).collect();
    assert!(seen.len() > 16, "{} objects seen", seen.len());
}

#[test]
fn a_depth_image_waits_for_the_cells_in_range_of_its_pose() {
    private_cache();
    let look = streaming(4.0);
    let stage = usdcam::Stage::open(WORLD, &look, &Style::default()).unwrap();
    let index = stage.partition.clone().unwrap();
    let mut camera = usdcam::Camera::new(&stage, usdcam::Lens::from_fovy(64, 48, 60.0), look).unwrap();
    let pose = usdcam::Pose::look_at([25.0, 15.0, 3.0], [26.0, 15.0, 0.0], [0.0, 0.0, 1.0]);
    let depth = camera.render_depth(&pose).unwrap();
    let near: std::collections::BTreeSet<String> = index
        .cells
        .iter()
        .filter(|c| {
            let at = usdcam::glam::Vec2::new(25.0, 15.0);
            at.clamp(c.bounds.0.truncate(), c.bounds.1.truncate()).distance(at) <= 4.0
        })
        .map(|c| c.key.clone())
        .collect();
    assert!(!near.is_empty());
    assert_eq!(camera.loaded_cells().into_iter().collect::<std::collections::BTreeSet<_>>(), near);
    // Its objects are those of the base and the cells near.
    let s = &stage.scene.semantics;
    for &object in depth.objects.iter().filter(|&&o| o != 0) {
        let prim = s.prim(object).unwrap();
        assert!(prim == "/World/Road" || near.iter().any(|k| prim.starts_with(k.as_str())), "{prim}");
    }
}

/// RGB pixels' mean absolute difference, per channel.
fn mean_difference(a: &[u8], b: &[u8]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs()).sum::<f64>() / a.len() as f64
}

#[test]
fn far_away_the_cells_proxies_draw_the_blocks_as_the_whole_map_does() {
    private_cache();
    let whole = usdcam::Stage::open(WORLD, &usdcam::Look::default(), &Style::default()).unwrap();
    let with = streaming(1.0);
    let mut without = streaming(1.0);
    without.partition.as_mut().unwrap().proxies = false;
    let (proxied, bare) = (usdcam::Stage::open(WORLD, &with, &Style::default()).unwrap(), usdcam::Stage::open(WORLD, &without, &Style::default()).unwrap());
    let lens = usdcam::Lens::from_fovy(160, 120, 60.0);
    let far = usdcam::Pose::look_at([-45.0, -45.0, 40.0], [20.0, 20.0, 0.0], [0.0, 0.0, 1.0]);
    let merged = usdcam::Camera::new(&whole, lens.clone(), usdcam::Look::default()).unwrap().render(&far).unwrap();
    let mut camera = usdcam::Camera::new(&proxied, lens.clone(), with).unwrap();
    let proxies = camera.render(&far).unwrap();
    assert!(camera.loaded_cells().is_empty(), "every cell is past the loading range");
    let base = usdcam::Camera::new(&bare, lens, without).unwrap().render(&far).unwrap();
    // The blocks: where the base alone is not what the whole map draws.
    let blocks: Vec<usize> = (0..merged.data.len() / 3).filter(|&i| (0..3).any(|c| merged.data[3 * i + c].abs_diff(base.data[3 * i + c]) > 24)).collect();
    assert!(blocks.len() > 100, "{} pixels of blocks", blocks.len());
    let shown = blocks.iter().filter(|&&i| (0..3).all(|c| merged.data[3 * i + c].abs_diff(proxies.data[3 * i + c]) <= 24)).count();
    let (to_proxies, to_base) = (mean_difference(&merged.data, &proxies.data), mean_difference(&merged.data, &base.data));
    eprintln!("blocks {} shown by proxies {shown}; mean difference from the whole map: proxies {to_proxies:.2}, base {to_base:.2}", blocks.len());
    assert!(shown * 4 > blocks.len() * 3, "{shown} of {} block pixels drawn as the whole map", blocks.len());
    assert!(to_proxies < to_base / 3.0, "proxies {to_proxies:.2}, base {to_base:.2}");
}
