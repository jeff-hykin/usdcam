//! Every drawn triangle keeps the gprim it came from: a placement its prim's path, a part (gprims merged by body and
//! material) each gprim's path and how many of its vertices are that gprim's (tests/fixtures/night.usda).

use usdcam::{Look, Stage};

#[test]
fn every_vertex_knows_its_prim() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/night.usda");
    let stage = Stage::open(path, &Look::default(), &Default::default()).unwrap();
    let scene = &stage.scene;
    assert!(!scene.parts.is_empty());
    for part in &scene.parts {
        let counted: u32 = part.prims.iter().map(|(_, n)| n).sum();
        assert_eq!(counted as usize, part.vertices.len());
        assert!(part.prims.iter().all(|(prim, n)| prim.starts_with('/') && n % 3 == 0), "{:?}", part.prims);
    }
    assert!(scene.placements.iter().all(|p| p.prim.starts_with('/')));
}
