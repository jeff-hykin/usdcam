//! A cell baked while the GPU is out of memory (forced: `USDCAM_TEST_BAKE_OOM`) joins with its light baked on the CPU.

use usdcam::{Camera, Lens, Look, Pose, Stage};

const WORLD: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/partition/world.usda");

/// The partition fixture with a gray ground in every cell and a lamp over cell 1,1, in a directory of its own.
fn fixture(dir: &std::path::Path) -> String {
    let cells = std::path::Path::new(WORLD).parent().unwrap().join("cells");
    std::fs::create_dir_all(dir.join("cells")).unwrap();
    std::fs::copy(WORLD, dir.join("world.usda")).unwrap();
    for entry in std::fs::read_dir(cells).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().to_string_lossy().into_owned();
        let mut at = name.trim_end_matches(".usda").split('_').skip(1).map(|n| n.parse::<f32>().unwrap() * 10.0);
        let (x, y) = (at.next().unwrap(), at.next().unwrap());
        let mut extra = format!(
            "\n    def Mesh \"Ground\"\n    {{\n        int[] faceVertexCounts = [4]\n        int[] faceVertexIndices = [0, 1, 2, 3]\n        point3f[] points = [({x}, {y}, 0), ({}, {y}, 0), ({}, {}, 0), ({x}, {}, 0)]\n        normal3f[] normals = [(0, 0, 1)] (interpolation = \"constant\")\n        color3f[] primvars:displayColor = [(0.5, 0.5, 0.5)]\n    }}\n",
            x + 10.0,
            x + 10.0,
            y + 10.0,
            y + 10.0
        );
        if name == "c_1_1.usda" {
            extra += "\n    def SphereLight \"Lamp\"\n    {\n        float inputs:intensity = 300\n        float inputs:radius = 0.05\n        double3 xformOp:translate = (13, 15, 2.8)\n        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }\n";
        }
        let text = std::fs::read_to_string(entry.path()).unwrap();
        let end = text.rfind('}').unwrap();
        std::fs::write(dir.join("cells").join(&name), format!("{}{extra}}}\n", &text[..end])).unwrap();
    }
    dir.join("world.usda").to_string_lossy().into_owned()
}

fn look() -> Look {
    let partition = usdcam::look::Partition { loading_range: 60.0, ..Default::default() };
    let bake = usdcam::look::Bake { sky_rays: 256, bounce_rays: 32, second_bounce_rays: 4, page_size: 512, ..Default::default() };
    Look { partition: Some(partition), reflections: None, scene_lamps: Some(true), tone_map: usdcam::look::ToneMap::Linear, samples: 1, bake, ..Look::default() }
}

/// The fixture streamed by its cells and baked at night, drawn once (every cell joins the first frame), cached in `cache`.
fn render(cache: &std::path::Path, world: &str) -> (usdcam::Rgb, Vec<String>) {
    std::env::set_var("USDCAM_CACHE", cache);
    let mut stage = Stage::open(world, &look(), &Default::default()).unwrap();
    stage.scene.grade.bake = true;
    stage.scene.grade.night.lamp_shadows = 0;
    stage.scene.sun = None;
    if let Some(dome) = stage.scene.dome.as_mut() {
        dome.radiance *= 0.05;
    }
    let mut camera = Camera::new(&stage, Lens::from_fovy(160, 120, 70.0), look()).unwrap();
    let image = camera.render(&Pose::look_at([5.0, 2.0, 6.0], [20.0, 15.0, 0.0], [0.0, 0.0, 1.0])).unwrap();
    (image, camera.loaded_cells())
}

/// How far two images are apart: on the mean of their channels, and the most any of their 8 x 8 blocks' means differ.
fn apart(a: &usdcam::Rgb, b: &usdcam::Rgb) -> (f32, f32) {
    let mean = a.data.iter().zip(&b.data).map(|(&x, &y)| (f32::from(x) - f32::from(y)).abs()).sum::<f32>() / a.data.len() as f32;
    let block = |image: &usdcam::Rgb, bx: u32, by: u32| {
        (0..64).map(|k| {
            let at = (((by * 8 + k / 8) * image.width + bx * 8 + k % 8) * 3) as usize;
            image.data[at..at + 3].iter().map(|&c| f32::from(c)).sum::<f32>()
        }).sum::<f32>() / 192.0
    };
    let mut worst = 0.0f32;
    for by in 0..a.height / 8 {
        for bx in 0..a.width / 8 {
            worst = worst.max((block(a, bx, by) - block(b, bx, by)).abs());
        }
    }
    (mean, worst)
}

#[test]
fn a_cell_baked_while_the_gpu_is_out_of_memory_joins_with_its_light_baked_on_the_cpu() {
    if !usdcam::bake::gpu_available() {
        eprintln!("no GPU with ray queries: skipped");
        return;
    }
    let root = std::env::temp_dir().join(format!("usdcam-bake-oom-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let world = fixture(&root.join("map"));
    std::env::remove_var("USDCAM_TEST_BAKE_OOM");
    let (gpu, cells) = render(&root.join("gpu"), &world);
    assert_eq!(cells.len(), 16);
    let mean: f32 = gpu.data.iter().map(|&c| f32::from(c)).sum::<f32>() / gpu.data.len() as f32;
    assert!(mean > 10.0, "the GPU's bake lights the view: mean {mean}");
    // Out of memory building the GPU's rays (each cell's bake), then lighting each batch of texels: both go to the CPU.
    for at in ["build", "light"] {
        std::env::set_var("USDCAM_TEST_BAKE_OOM", at);
        let before = usdcam::bake::cpu_fallbacks();
        let (cpu, cells) = render(&root.join(at), &world);
        std::env::remove_var("USDCAM_TEST_BAKE_OOM");
        assert!(usdcam::bake::cpu_fallbacks() >= before + 16, "every cell's bake went to the CPU ({at})");
        assert_eq!(cells.len(), 16, "every cell joined ({at})");
        // CPU and GPU rays are their own noise, averaged out in 8 x 8 blocks; a cell lit live or dark is tens apart there.
        let (mean, worst) = apart(&cpu, &gpu);
        eprintln!("{at}: CPU-baked vs GPU-baked, mean {mean:.2}, worst 8x8 block {worst:.1}");
        assert!(mean < 2.0 && worst < 16.0, "{at}: mean {mean}, worst block {worst}");
    }
    std::fs::remove_dir_all(&root).unwrap();
}
