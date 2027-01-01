//! UsdLux lights as Blender 5.1 imports and Cycles renders them: a grey ground (albedo 0.5) lit by one light, seen
//! from (1, -6, 8) at the ground point (1, 0, 0); the references are Cycles' linear radiance there (direct light only).

use usdcam::{Camera, Lens, Look, Pose, Stage};

fn ground_lit_by(name: &str, light: &str) -> f32 {
    let usda = format!(
        r#"#usda 1.0
(
    defaultPrim = "world"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "world"
{{
    def Mesh "ground"
    {{
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-20, -20, 0), (20, -20, 0), (20, 20, 0), (-20, 20, 0)]
        normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)] (interpolation = "vertex")
        rel material:binding = </world/grey>
    }}
    def Material "grey"
    {{
        token outputs:surface.connect = </world/grey/s.outputs:surface>
        def Shader "s"
        {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.5, 0.5, 0.5)
            float inputs:roughness = 1
            int inputs:useSpecularWorkflow = 1
            color3f inputs:specularColor = (0, 0, 0)
            token outputs:surface
        }}
    }}
{light}
}}
"#
    );
    let path = std::env::temp_dir().join(format!("usdcam_usd_lights_{}_{name}.usda", std::process::id()));
    std::fs::write(&path, usda).unwrap();
    let mut look: Look = serde_json::from_str(r#"{"tone_map":"none","shadows":false,"samples":1}"#).unwrap();
    look.lamp_distance = 0.0;
    let stage = Stage::open(path.to_str().unwrap(), &look, &Default::default()).unwrap();
    let lens = Lens::from_fovy(320, 180, 60.0);
    let mut camera = Camera::new(&stage, lens.clone(), look).unwrap();
    let image = camera.render(&Pose::look_at([1.0, -6.0, 8.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0])).unwrap();
    let _ = std::fs::remove_file(&path);
    let (u, v) = (lens.pinhole.cx.round() as u32, lens.pinhole.cy.round() as u32);
    let code = f32::from(image.data[((v * image.width + u) * 3) as usize]) / 255.0;
    if code <= 0.04045 { code / 12.92 } else { ((code + 0.055) / 1.055).powf(2.4) }
}

fn lamp(kind: &str, size: &str, normalize: bool) -> String {
    format!("    def {kind} \"L\"\n    {{\n        float inputs:intensity = 10\n        bool inputs:normalize = {}\n        bool inputs:shadow:enable = 0\n        {size}\n        double3 xformOp:translate = (0, 0, 3)\n        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }}", u8::from(normalize))
}

fn near(name: &str, got: f32, cycles: f32) {
    assert!((got / cycles - 1.0).abs() < 0.12, "{name}: usdcam {got:.4} vs Cycles {cycles:.4}");
}

#[test]
fn lamps_light_as_cycles_lights_them() {
    near("sphere", ground_lit_by("sphere", &lamp("SphereLight", "float inputs:radius = 0.16", false)), 0.01194);
    near("normalized sphere", ground_lit_by("sphere_n", &lamp("SphereLight", "float inputs:radius = 0.16", true)), 0.03711);
    near("normalized disk", ground_lit_by("disk_n", &lamp("DiskLight", "float inputs:radius = 0.16", true)), 0.14036);
    near("rect", ground_lit_by("rect", &lamp("RectLight", "float inputs:width = 1\n        float inputs:height = 1", false)), 0.13741);
}

#[test]
fn every_distant_light_lights_the_stage() {
    let sun = |name: &str, intensity: f32, rotate: &str| format!("    def DistantLight \"{name}\"\n    {{\n        float inputs:intensity = {intensity}\n        bool inputs:normalize = 1\n        bool inputs:shadow:enable = 0\n        float3 xformOp:rotateXYZ = ({rotate})\n        uniform token[] xformOpOrder = [\"xformOp:rotateXYZ\"]\n    }}");
    // One overhead sun of 1 (Cycles 0.6358), and the same split between two.
    let one = ground_lit_by("one_sun", &sun("a", 1.0, "0, 0, 0"));
    let two = ground_lit_by("two_suns", &format!("{}\n{}", sun("a", 0.5, "0, 0, 0"), sun("b", 0.5, "0, 0, 0")));
    near("one sun", one, 0.6358);
    near("two suns", two, 0.6358);
}
