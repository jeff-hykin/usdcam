// Copyright 2026 Dimensional Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! What a camera draws of a composed USD stage, read with openusd (no pxr): its drawn gprims as triangles with their UsdPreviewSurface materials, each on the body that carries it, and its lights in the units lights.py gives MuJoCo.

use std::collections::{HashMap, HashSet};
use std::f32::consts::{PI, TAU};

use glam::{DMat4, DVec3, Mat3, Vec2, Vec3};
use std::borrow::Cow;
use std::cell::RefCell;

use openusd::{ar, gf, sdf, tf, usd, vt};
use openusd_schemas::shade::{read_preview_surface, Channel, MaterialBindingAPI, ReadPreviewSurface};

/// How the renderer draws, in the manner of MuJoCo's own renderer: its headlight, a material's specular, the `mjc:group`s it shows and how finely a round gprim (Sphere, Cylinder, Capsule) is tessellated. The defaults are MuJoCo's.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Style {
    pub headlight_ambient: f32,
    pub headlight_diffuse: f32,
    pub specular: f32,
    /// Whether each `mjc:group` (index) is drawn; a gprim with no group is in group 0.
    pub drawn_groups: Vec<bool>,
    pub slices: usize,
    pub stacks: usize,
}

impl Default for Style {
    fn default() -> Self {
        Style {
            headlight_ambient: 0.1,
            headlight_diffuse: 0.4,
            specular: 0.5,
            drawn_groups: vec![true, true, true, false, false, false],
            slices: 28,
            stacks: 16,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Per-vertex `primvars:displayColor` (when not constant) in rgb and `primvars:ao` in alpha, 8-bit; white where unauthored.
    pub color: [u8; 4],
}

impl Vertex {
    pub fn new(position: Vec3, normal: Vec3, uv: Vec2) -> Vertex {
        Vertex { position: position.into(), normal: normal.into(), uv: uv.into(), color: [255; 4] }
    }
}

/// A UsdUVTexture's wrap mode along one axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Default, serde::Serialize, serde::Deserialize)]
pub enum Wrap {
    #[default]
    Repeat,
    Clamp,
    Mirror,
    /// Black outside [0, 1].
    Black,
}

/// A UsdUVTexture read by one UsdPreviewSurface input: its file, the output channel it feeds (0-3 r g b a, 4 rgb), its scale and bias, and its wrap modes.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Map {
    pub file: String,
    /// Decoded as stored (raw) rather than from sRGB.
    pub raw: bool,
    pub channel: u8,
    pub scale: [f32; 4],
    pub bias: [f32; 4],
    pub wrap: [Wrap; 2],
}

/// A UsdPreviewSurface as the camera shades it.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Material {
    pub color: [f32; 3],
    /// A texture file multiplying `color`, decoded from sRGB unless its shader says raw.
    pub texture: Option<(String, bool)>,
    pub roughness: f32,
    /// UsdPreviewSurface clearcoat weight and perceptual roughness.
    #[serde(default)]
    pub clearcoat: f32,
    #[serde(default)]
    pub clearcoat_roughness: f32,
    pub opacity: f32,
    pub emission: [f32; 3],
    /// The diffuse texture's UsdUVTexture scale and bias (rgb, alpha) and wrap modes.
    #[serde(default = "ones")]
    pub texture_scale: [f32; 4],
    #[serde(default)]
    pub texture_bias: [f32; 4],
    #[serde(default)]
    pub texture_wrap: [Wrap; 2],
    /// A tangent-space normal map (UsdPreviewSurface `normal`).
    #[serde(default)]
    pub normal_map: Option<Map>,
    /// emissiveColor's texture: the glow per texel (times its scale).
    pub emission_map: Option<Map>,
    /// occlusion's texture: how much of the ambient light reaches each texel (1 all of it).
    pub occlusion_map: Option<Map>,
    #[serde(default)]
    pub roughness_map: Option<Map>,
    /// `metallic` as a value, None when unauthored.
    #[serde(default)]
    pub metallic: Option<f32>,
    #[serde(default)]
    pub metallic_map: Option<Map>,
    /// A UsdTransform2d on the texture coordinates, as the rows of a 2x3 matrix (u' = a.x u + a.y v + a.z, v' likewise).
    #[serde(default)]
    pub st_transform: Option<[[f32; 3]; 2]>,
    /// The gprim's per-vertex displayColor multiplies its diffuse color (a gprim with no material).
    #[serde(default)]
    pub vertex_color: bool,
    /// Opacity read from the diffuse texture's alpha (UsdPreviewSurface opacity connected to its `a` output).
    #[serde(default)]
    pub opacity_from_texture: bool,
    /// `opacityThreshold` with a texture opacity: below it a pixel is cut out (an alpha mask); None blends.
    #[serde(default)]
    pub alpha_cutoff: Option<f32>,
}

fn ones() -> [f32; 4] {
    [1.0; 4]
}

impl Material {
    /// Shaded physically (GGX specular, metallic): it authors a metallic value or any PBR texture. Others keep MuJoCo's Phong.
    pub fn physical(&self) -> bool {
        self.metallic.is_some() || self.normal_map.is_some() || self.roughness_map.is_some() || self.metallic_map.is_some()
    }
}

/// One mesh's triangles in its own frame, shared by every gprim that draws the same authored geometry (a library model placed many times).
#[derive(Clone, Debug)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub low: Vec3,
    pub high: Vec3,
}

/// A shared mesh placed once: its material, the body carrying it, and its frame in that body's (the world's when none).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Placement {
    pub mesh: usize,
    pub material: usize,
    pub body: Option<usize>,
    pub transform: glam::Mat4,
    /// Its level of detail: the group (a prim with a `lod` variant set) and the level, 0 the most detailed.
    pub lod: Option<(u32, u8)>,
    /// The gprim it draws, by path (what a bake written back into the stage is authored on).
    #[serde(default)]
    pub prim: String,
}

/// A prim with a `lod` variant set: each of its variants is a level, drawn by how large the prim looks.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LodGroup {
    /// The bounding sphere of its most detailed level, in the world (in its body's frame when a body carries it).
    pub center: Vec3,
    pub radius: f32,
    pub levels: u8,
    /// The body that carries it (a moving agent's look): its size on screen is judged where that body is posed.
    #[serde(default)]
    pub body: Option<usize>,
}

/// Triangles of one material, in the frame of the body that carries them (the world's when none moves them).
#[derive(Clone, Debug)]
pub struct Part {
    /// The body (by the caller's index) the gprims ride, None for the world's own.
    pub body: Option<usize>,
    pub material: usize,
    pub vertices: Vec<Vertex>,
    /// The gprims its vertices came from, in order: each one's path and how many vertices it gave.
    pub prims: Vec<(String, u32)>,
    /// Its level of detail, as `Placement::lod`: a body's lod model is merged per level and material too.
    pub lod: Option<(u32, u8)>,
}

/// A sun: light travelling along `direction`, a Lambert surface facing it lit `irradiance` (MuJoCo's diffuse).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Sun {
    pub direction: Vec3,
    pub irradiance: Vec3,
    pub shadows: bool,
}

/// A lamp (RectLight, DiskLight, SphereLight) as a point at its center: radiant intensity `intensity` along its axis; off it, `world::lamp_shaping` (Blender's spot mask with a cone, cos(angle) without one) unless it shines every way.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Lamp {
    pub position: Vec3,
    /// The way it faces (its -Z), unused when `omni`.
    pub axis: Vec3,
    pub intensity: Vec3,
    pub omni: bool,
    /// UsdLux shaping: the cosine of the cone's half-angle (-1: no cone), and the share of it that fades (softness).
    pub cone: f32,
    pub softness: f32,
}

/// A dome (DomeLight): radiance `radiance` from every way, times its latlong texture's along the way when it has one.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Dome {
    pub radiance: Vec3,
    /// The texture file and the rotation taking a world direction into its frame: Hydra Storm's latlong, +Y its top row and +Z its middle column.
    pub texture: Option<(String, Mat3)>,
}

/// The look a stage's RenderSettings grade it with: an AgX look's contrast (about middle grey) and saturation, a vignette's darkening at the corners, and a night grade on the shown image (shadows and highlights tinted, the darks desaturated, a black point, grain).
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Grade {
    pub contrast: f32,
    pub saturation: f32,
    pub vignette: f32,
    pub shadow_tint: Vec3,
    pub highlight_tint: Vec3,
    pub shadow_saturation: f32,
    pub black_point: f32,
    pub grain: f32,
    /// Ambient occlusion and contact shadows (`dimos:look:ao`, `aoRadius`, `contactShadow`, `contactDistance`).
    pub occlusion: crate::ao::Occlusion,
    /// `dimos:look:groundAlbedo`: what lies below the horizon in reflections and lights downward faces (a ground of this albedo under the sky), in place of the dome texture's lower half.
    #[serde(default)]
    pub ground_albedo: Option<Vec3>,
    /// Keep the dome's directional irradiance instead of legacy uniform ambient.
    #[serde(default)]
    pub directional_sky: bool,
    /// Optional ambient fill as a fraction of the dome mean, for indirect-light approximation.
    #[serde(default)]
    pub ambient_fill: f32,
    /// `dimos:look:bake`: bake the lamps' and the sky's light onto still geometry (`crate::bake`), lighting only
    /// what moves live.
    #[serde(default)]
    pub bake: bool,
    /// `dimos:look:normalMaps`: shade with the materials' normal maps (on by default; off to compare without them).
    #[serde(default = "default_normal_maps")]
    pub normal_maps: bool,
    /// `dimos:look:bakeTexelsPerMeter`: the bake's lightmap texels per meter of surface.
    #[serde(default = "default_bake_texels")]
    pub bake_texels_per_meter: f32,
    /// `dimos:look:bakeLampsPerTexel`: how many of the lamps lighting a texel the bake keeps apart for the renderer to
    /// light per pixel (1 to 4, `bake::Settings::slot_lamps`).
    #[serde(default = "default_bake_lamps")]
    pub bake_lamps_per_texel: u32,
    /// The lamps at night, bloom and fog (`dimos:look:*`, see `Night`).
    #[serde(default)]
    pub night: Night,
}

fn default_normal_maps() -> bool {
    true
}

fn default_bake_texels() -> f32 {
    crate::bake::Settings::default().texels_per_meter
}

fn default_bake_lamps() -> u32 {
    crate::bake::Settings::default().slot_lamps
}

/// How a night is lit beyond the lamps themselves: the few lamps that cast shadows, bright light blooming, and fog thickening toward the ground (`dimos:look:*` on the RenderSettings).
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Night {
    /// `lampShadows`: how many lamps (the brightest at the camera) cast shadows, 0 none.
    pub lamp_shadows: u32,
    /// `lampShadowSize`: texels on a side of each face of a point lamp's shadow map.
    pub lamp_shadow_size: u32,
    /// `spotShadowSize`: texels on a side of a spot lamp's shadow map. Its one view spans the whole cone (a street
    /// lamp's is about 145 degrees), so it takes more texels than a point lamp's 90-degree faces for as sharp a shadow.
    pub spot_shadow_size: u32,
    /// `spotShadowWeight` (0 to 1): how much darker a kept still lamp shadow's partly shadowed points are drawn (its
    /// gradient kept), so a small `spotShadowSize`'s wider soft edge stays as heavy as a large one's.
    pub spot_shadow_weight: f32,
    /// `moonShadows`: in a baked stage, what casts the sun's (a moon's) shadow: 0 nothing, 1 what moves (within
    /// `lampShadowRange` of the camera), 2 everything (still geometry too, its shadow drawn live every frame), 3 what
    /// moves live and still geometry's shadow baked (a slot of the bake's, where the moon outshines the lamps). 2 by
    /// default: a baked stage's sun shadows everything, as before moons.
    pub moon_shadows: u32,
    /// `moonStrength`: the sun's (a night stage's moon's) light, times this.
    pub moon_strength: f32,
    /// `lampShadowRange`: in a baked stage, how far from a lamp casting a live shadow that shadow reaches, meters (only
    /// what lies within casts it; the bake's shadow beyond, where the lamp is dim). It does not clamp lamp ranges.
    pub lamp_shadow_range: f32,
    /// `moonCascades`: how many shadow maps the sun's (a moon's) live shadow is split into across its reach, each a
    /// shadow view drawn every frame for every camera. In a baked stage the moon's live shadow reaches only what moves
    /// near the camera; 2 by default: live on the night street (2 cameras, traffic) the slowest 5% of frames ran
    /// ~45 fps with 2 against ~39 with Bevy's 4 (1 lost the near detail: ~31).
    pub moon_cascades: u32,
    /// `bloom`: how much of the light above the threshold spreads around it (0: none).
    pub bloom: f32,
    /// `bloomThreshold`: the linear light it starts at.
    pub bloom_threshold: f32,
    /// `fogDensity`: extinction per meter at `fogBase` height (0: no fog).
    pub fog_density: f32,
    /// `fogFalloff`: per meter of height, how fast the fog thins above `fogBase`.
    pub fog_falloff: f32,
    /// `fogBase`: meters.
    pub fog_base: f32,
    /// `fogColor`: the fog's radiance; None: the mean of the dome's sky.
    pub fog_color: Option<Vec3>,
    /// `volumetric`: the density of a haze filling the stage that the shadowed lamps light (light shafts and halos; 0: none).
    pub volumetric: f32,
    /// `exposure`: stops added to the camera's light before the tone curve.
    pub exposure: f32,
    /// `autoExposure`: the camera adapts its exposure to the scene's light over frames, as an eye or a video camera does (a streaming camera; one still frame is not adapted).
    pub auto_exposure: bool,
    /// `temperature` and `tint`: white balance, warmer (positive) or cooler, and toward magenta (positive) or green.
    pub temperature: f32,
    pub tint: f32,
}

impl Default for Night {
    fn default() -> Self {
        Night {
            lamp_shadows: 2,
            lamp_shadow_size: 1024,
            spot_shadow_size: 1024,
            spot_shadow_weight: 1.0,
            moon_shadows: 2,
            moon_strength: 1.0,
            lamp_shadow_range: 30.0,
            moon_cascades: 2,
            bloom: 0.0,
            bloom_threshold: 1.0,
            fog_density: 0.0,
            fog_falloff: 0.0,
            fog_base: 0.0,
            fog_color: None,
            volumetric: 0.0,
            exposure: 0.0,
            auto_exposure: false,
            temperature: 0.0,
            tint: 0.0,
        }
    }
}

impl Default for Grade {
    fn default() -> Self {
        Grade {
            contrast: 1.0,
            saturation: 1.0,
            vignette: 0.0,
            shadow_tint: Vec3::ONE,
            highlight_tint: Vec3::ONE,
            shadow_saturation: 1.0,
            black_point: 0.0,
            grain: 0.0,
            occlusion: crate::ao::Occlusion::default(),
            ground_albedo: None,
            directional_sky: false,
            ambient_fill: 0.0,
            bake: false,
            normal_maps: true,
            bake_texels_per_meter: default_bake_texels(),
            bake_lamps_per_texel: default_bake_lamps(),
            night: Night::default(),
        }
    }
}

#[derive(Clone)]
pub struct Scene {
    pub materials: Vec<Material>,
    /// Geometry drawn once, baked into its body's frame.
    pub parts: Vec<Part>,
    /// Geometry drawn more than once, or with levels of detail: each mesh once, placed by `placements`.
    pub meshes: Vec<Mesh>,
    pub placements: Vec<Placement>,
    pub lods: Vec<LodGroup>,
    pub sun: Option<Sun>,
    /// The stage's other DistantLights, unshadowed (`sun` is its brightest).
    pub fill_suns: Vec<Sun>,
    /// The dome: the ambient light on every surface and the sky behind them.
    pub dome: Option<Dome>,
    pub lamps: Vec<Lamp>,
    /// The tone curve the stage's RenderSettings name , None when it names none.
    pub tone_map: Option<String>,
    /// Whether the stage's RenderSettings say its lamps light it (`dimos:look:sceneLamps`), None when they say nothing.
    pub scene_lamps: Option<bool>,
    /// `dimos:look:agxContrast`, `dimos:look:agxSaturation` and `dimos:look:vignette` on the RenderSettings.
    pub grade: Grade,
    /// The world's bounds over every drawn part, at rest.
    pub bounds: (Vec3, Vec3),
    /// The gprims that cast no shadow (`primvars:doNotCastShadows`, on them or a prim above), by path.
    pub shadowless: std::collections::HashSet<String>,
    /// Gaussian splat clouds: `ParticleField3DGaussianSplat` prims, and prims whose `usdcam:splats` names a 3DGS .ply.
    pub splats: Vec<crate::splat::SplatCloud>,
    /// The objects and classes a camera's segmentation names (`Depth::objects`, `Depth::classes`).
    pub semantics: Semantics,
}

/// What segmentation names. An object is a prim and every gprim below it: the nearest prim above a gprim (or itself)
/// with a class label (UsdSemantics' `semantics:labels:class`, or Isaac Sim's older `semantic:Semantics`), else
/// the nearest of `kind` component (below the topmost prim, which a stage may mark one too), else the outermost
/// below the stage's root named as a thing and its number (`car_obj0272`, `trash_can_12`: `name_class`), else the
/// gprim itself. Its class is its label, else the name without the number (`car`): a guess from the name, which a
/// label always overrides.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Semantics {
    /// Each object (its id less one): its prim's path and its class (the class id less one), None for none.
    pub objects: Vec<(String, Option<u32>)>,
    /// Each class's name (its id less one).
    pub classes: Vec<String>,
    /// Each gprim's object id, by the gprim's path.
    pub object_of: HashMap<String, u32>,
}

impl Semantics {
    /// The object a gprim belongs to (0 for none).
    pub fn object(&self, gprim: &str) -> u32 {
        self.object_of.get(gprim).copied().unwrap_or(0)
    }

    /// An object's class id (0 for none or no object).
    pub fn class_of(&self, object: u32) -> u32 {
        object.checked_sub(1).and_then(|i| self.objects.get(i as usize)).and_then(|o| o.1).map_or(0, |c| c + 1)
    }

    /// The objects whose prim is `prim` or below it (`/street/things` names every thing under it).
    pub fn objects_under(&self, prim: &str) -> Vec<u32> {
        let below = format!("{}/", prim.trim_end_matches('/'));
        self.objects.iter().enumerate().filter(|(_, o)| o.0 == prim || o.0.starts_with(&below)).map(|(i, _)| i as u32 + 1).collect()
    }

    /// The objects whose prim path matches `pattern` (a regular expression, anywhere in the path unless anchored:
    /// `car_obj\d+$`, `^/street/things/(car|truck)_`).
    pub fn objects_matching(&self, pattern: &str) -> Result<Vec<u32>, String> {
        let re = regex::Regex::new(pattern).map_err(|e| e.to_string())?;
        Ok(self.objects.iter().enumerate().filter(|(_, o)| re.is_match(&o.0)).map(|(i, _)| i as u32 + 1).collect())
    }

    /// An object's prim path.
    pub fn prim(&self, object: u32) -> Option<&str> {
        object.checked_sub(1).and_then(|i| self.objects.get(i as usize)).map(|o| o.0.as_str())
    }

    /// A class's name.
    pub fn class_name(&self, class: u32) -> Option<&str> {
        class.checked_sub(1).and_then(|i| self.classes.get(i as usize)).map(String::as_str)
    }
    /// `other`'s objects and classes taken in (a large map's next region): an object or class already here keeps its id.
    pub(crate) fn merge(&mut self, mut other: Semantics) {
        let object = self.take_in(&mut other, false);
        for (gprim, id) in other.object_of {
            self.object_of.insert(gprim, object[id as usize - 1]);
        }
    }

    /// `other`'s objects and classes taken in as `merge` does, but its gprims left with it, renamed to the ids here
    /// (a cooked cell's, whose objects and classes the map's index holds): a known object keeps its id and takes the
    /// class `other` gives it now.
    pub(crate) fn adopt(&mut self, other: &mut Semantics) {
        let object = self.take_in(other, true);
        for id in other.object_of.values_mut() {
            *id = object[*id as usize - 1];
        }
    }

    /// Takes `other`'s classes and objects (leaving it none), and gives the id here of each of its objects in order.
    fn take_in(&mut self, other: &mut Semantics, relabel: bool) -> Vec<u32> {
        let class: Vec<u32> = std::mem::take(&mut other.classes)
            .into_iter()
            .map(|c| match self.classes.iter().position(|k| *k == c) {
                Some(i) => i as u32,
                None => {
                    self.classes.push(c);
                    self.classes.len() as u32 - 1
                }
            })
            .collect();
        let mut known: HashMap<String, u32> = self.objects.iter().enumerate().map(|(i, o)| (o.0.clone(), i as u32 + 1)).collect();
        std::mem::take(&mut other.objects)
            .into_iter()
            .map(|(prim, c)| {
                let c = c.map(|c| class[c as usize]);
                let id = *known.entry(prim.clone()).or_insert_with(|| {
                    self.objects.push((prim, c));
                    self.objects.len() as u32
                });
                if relabel {
                    self.objects[id as usize - 1].1 = c;
                }
                id
            })
            .collect()
    }
}

/// A prim's class label (UsdSemantics `semantics:labels:class`, or Isaac Sim's `semantic:Semantics` of type class).
fn class_label(prim: &usd::Prim) -> Option<String> {
    let labels = prim.attribute("semantics:labels:class");
    if let Ok(Some(v)) = labels.get::<Vec<tf::Token>>() {
        if let Some(first) = v.first() {
            return Some(first.as_str().to_string());
        }
    }
    if let Ok(Some(v)) = labels.get::<Vec<String>>() {
        if let Some(first) = v.first() {
            return Some(first.clone());
        }
    }
    if token(prim, "semantic:Semantics:params:semanticType").is_some_and(|t| t == "class") {
        return token(prim, "semantic:Semantics:params:semanticData").filter(|d| !d.is_empty());
    }
    None
}

/// A thing's name without its number (`car_obj0272` -> `car`, `trash_can_12` -> `trash_can`): letters (and
/// underscores) then `_obj` or `_` and a number; None for any other name (`k4892758145`, `ceiling8_003`, `pillar0`).
pub(crate) fn name_class(name: &str) -> Option<String> {
    let stem = name.trim_end_matches(|c: char| c.is_ascii_digit());
    if stem.len() == name.len() {
        return None;
    }
    let stem = stem.strip_suffix("_obj").or_else(|| stem.strip_suffix('_'))?;
    let letters = stem.chars().filter(|c| c.is_ascii_alphabetic()).count();
    (letters >= 2 && stem.chars().all(|c| c.is_ascii_alphabetic() || c == '_')).then(|| stem.to_string())
}

#[cfg(test)]
mod name_class_tests {
    use super::name_class;

    #[test]
    fn only_a_word_and_its_number_names_a_class() {
        assert_eq!(name_class("car_obj0272").as_deref(), Some("car"));
        assert_eq!(name_class("street_lamp_obj0021").as_deref(), Some("street_lamp"));
        assert_eq!(name_class("trash_can_12").as_deref(), Some("trash_can"));
        for name in ["k4892758145", "kcd12398454", "l00001", "ceiling8_003_014", "pillar0", "dimpi5_loop", "Body"] {
            assert_eq!(name_class(name), None, "{name}");
        }
    }
}

/// What an ancestor says of the objects below it (read once per prim).
#[derive(Clone)]
struct Ancestor {
    label: Option<String>,
    component: bool,
}

/// The objects found so far, and what each prim above a gprim says (`Semantics`).
#[derive(Default)]
struct Objects {
    semantics: Semantics,
    roots: HashMap<String, u32>,
    ancestors: HashMap<String, Ancestor>,
}

impl Objects {
    /// The object `prim` (a gprim) belongs to, found and named the first time.
    fn of(&mut self, prim: &usd::Prim) -> u32 {
        let path = prim.path().to_string();
        if let Some(&id) = self.semantics.object_of.get(&path) {
            return id;
        }
        let mut chain = vec![prim.clone()];
        let mut at = prim.parent();
        while let Some(here) = at {
            if here.path().to_string() == "/" {
                break;
            }
            at = here.parent();
            chain.push(here);
        }
        let mut said = Vec::with_capacity(chain.len());
        for p in &chain {
            let key = p.path().to_string();
            let a = self.ancestors.entry(key.clone()).or_insert_with(|| Ancestor { label: class_label(p), component: p.is_component().unwrap_or(false) }).clone();
            said.push((key, a));
        }
        let name = |key: &str| key.rsplit('/').next().unwrap_or(key).to_string();
        let (root, class) = if let Some((key, a)) = said.iter().find(|(_, a)| a.label.is_some()) {
            (key.clone(), a.label.clone())
        } else if let Some((key, _)) = said.iter().take(said.len().saturating_sub(1)).find(|(_, a)| a.component) {
            (key.clone(), name_class(&name(key)))
        } else if let Some((key, class)) = said.iter().rev().skip(1).find_map(|(key, _)| name_class(&name(key)).map(|c| (key, c))) {
            (key.clone(), Some(class))
        } else {
            (path.clone(), None)
        };
        let id = match self.roots.get(&root) {
            Some(&id) => id,
            None => {
                let class = class.map(|c| match self.semantics.classes.iter().position(|k| *k == c) {
                    Some(i) => i as u32,
                    None => {
                        self.semantics.classes.push(c);
                        self.semantics.classes.len() as u32 - 1
                    }
                });
                self.semantics.objects.push((root.clone(), class));
                let id = self.semantics.objects.len() as u32;
                self.roots.insert(root, id);
                id
            }
        };
        self.semantics.object_of.insert(path, id);
        id
    }
}

/// A float3 attribute, or its half twin when the float one is empty (the ParticleField schemas author one of each pair).
fn float3s(prim: &usd::Prim, name: &str) -> Vec<[f32; 3]> {
    if let Some(v) = prim.attribute(name).get::<Vec<gf::Vec3f>>().ok().flatten().filter(|v| !v.is_empty()) {
        return v.iter().map(|p| [p.x, p.y, p.z]).collect();
    }
    prim.attribute(&format!("{name}h"))
        .get::<Vec<gf::Vec3h>>()
        .ok()
        .flatten()
        .map(|v| v.iter().map(|p| [p.x.to_f32(), p.y.to_f32(), p.z.to_f32()]).collect())
        .unwrap_or_default()
}

/// A `ParticleField3DGaussianSplat`'s splats (UsdVol): linear scales and opacities, quaternions, and SH coefficients as 3DGS stores them (the color 0.5 plus their sum). An attribute shorter than the positions is ignored and one longer truncated, as the schema says; what is missing takes the schema's default.
pub(crate) fn particle_field(prim: &usd::Prim) -> crate::splat::Splats {
    let positions = float3s(prim, "positions");
    let n = positions.len();
    let mut rotations: Vec<[f32; 4]> = prim
        .attribute("orientations")
        .get::<Vec<gf::Quatf>>()
        .ok()
        .flatten()
        .filter(|v| !v.is_empty())
        .map(|v| v.iter().map(|q| [q.w, q.x, q.y, q.z]).collect())
        .or_else(|| {
            prim.attribute("orientationsh").get::<Vec<gf::Quath>>().ok().flatten().map(|v| {
                v.iter().map(|q| [q.w.to_f32(), q.x.to_f32(), q.y.to_f32(), q.z.to_f32()]).collect()
            })
        })
        .unwrap_or_default();
    for q in &mut rotations {
        let unit = glam::Quat::from_xyzw(q[1], q[2], q[3], q[0]);
        let unit = if unit.length_squared() > 0.0 { unit.normalize() } else { glam::Quat::IDENTITY };
        *q = [unit.w, unit.x, unit.y, unit.z];
    }
    let mut scales = float3s(prim, "scales");
    let mut opacities: Vec<f32> = prim
        .attribute("opacities")
        .get::<Vec<f32>>()
        .ok()
        .flatten()
        .filter(|v| !v.is_empty())
        .or_else(|| {
            prim.attribute("opacitiesh").get::<Vec<gf::f16>>().ok().flatten().map(|v| v.iter().map(|o| o.to_f32()).collect())
        })
        .unwrap_or_default();
    fn fit<T: Clone>(v: &mut Vec<T>, n: usize, fallback: T) {
        if v.len() < n {
            *v = vec![fallback; n];
        }
        v.truncate(n);
    }
    fit(&mut rotations, n, [1.0, 0.0, 0.0, 0.0]);
    fit(&mut scales, n, [1.0; 3]);
    fit(&mut opacities, n, 1.0);
    let coefficients = float3s(prim, "radiance:sphericalHarmonicsCoefficients");
    let authored = number(prim, "radiance:sphericalHarmonicsDegree").map_or(3, |d| d.clamp(0.0, 3.0) as u32);
    // The authored degree (3 when unauthored), else the degree the array's length says, else none: a mid grey.
    let degree = std::iter::once(authored)
        .chain((0..=3).rev())
        .find(|d| n > 0 && coefficients.len() >= n * ((d + 1) * (d + 1)) as usize && (*d == authored || coefficients.len() == n * ((d + 1) * (d + 1)) as usize));
    let (degree, sh) = match degree {
        Some(d) => {
            let mut sh = coefficients;
            sh.truncate(n * ((d + 1) * (d + 1)) as usize);
            (d, sh)
        }
        None => (0, vec![[0.0; 3]; n]),
    };
    crate::splat::Splats { positions, rotations, scales, opacities, degree, sh }
}

/// The splat cloud a prim brings: a `ParticleField3DGaussianSplat`'s own splats, or the 3DGS .ply its `usdcam:splats` asset names, in the prim's world frame. A .ply read is added to `files`.
fn splat_cloud(
    prim: &usd::Prim,
    kind: &str,
    placed: glam::Mat4,
    files: &mut Vec<String>,
) -> Option<crate::splat::SplatCloud> {
    let file = prim
        .attribute("usdcam:splats")
        .get::<sdf::AssetPath>()
        .ok()
        .flatten()
        .filter(|f| !f.is_empty())
        .map(|f| f.resolved_path().unwrap_or(f.asset_path()).to_string());
    let splats = match &file {
        Some(file) => match crate::splat::Splats::read(file) {
            Ok(splats) => {
                files.push(file.clone());
                splats
            }
            Err(error) => {
                tracing::warn!(%error, prim = %prim.path(), "its splats could not be read");
                return None;
            }
        },
        None if kind == "ParticleField3DGaussianSplat" => particle_field(prim),
        None => return None,
    };
    (!splats.is_empty()).then(|| crate::splat::SplatCloud { splats: std::sync::Arc::new(splats), transform: placed, file })
}

impl Scene {
    /// A stage of splats alone (no meshes or lights): the 3DGS .ply at `path`, unmoved.
    pub fn of_splats(path: &str) -> Result<Scene, String> {
        let splats = crate::splat::Splats::read(path)?;
        let (low, high) = splats.positions.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(low, high), p| {
            (low.min(Vec3::from(*p)), high.max(Vec3::from(*p)))
        });
        Ok(Scene {
            shadowless: Default::default(),
            materials: Vec::new(),
            parts: Vec::new(),
            meshes: Vec::new(),
            placements: Vec::new(),
            lods: Vec::new(),
            sun: None,
            fill_suns: Vec::new(),
            dome: None,
            lamps: Vec::new(),
            tone_map: None,
            scene_lamps: None,
            grade: Grade::default(),
            bounds: (low, high),
            splats: vec![crate::splat::SplatCloud {
                splats: std::sync::Arc::new(splats),
                transform: glam::Mat4::IDENTITY,
                file: Some(path.to_string()),
            }],
            semantics: Default::default(),
        })
    }
}

/// How a gprim's prim path relates to the world's bodies: None when the prim is no body, else the body (and whether it moves).
pub type BodyOf<'a> = dyn Fn(&str) -> Option<(usize, bool)> + 'a;

fn token(prim: &usd::Prim, name: &str) -> Option<String> {
    let attribute = prim.attribute(name);
    if let Ok(Some(value)) = attribute.get::<tf::Token>() {
        return Some(value.as_str().to_string());
    }
    attribute.get::<String>().ok().flatten()
}

fn number(prim: &usd::Prim, name: &str) -> Option<f64> {
    match prim.attribute(name).get::<vt::Value>().ok().flatten()? {
        vt::Value::Double(v) => Some(v),
        vt::Value::Float(v) => Some(f64::from(v)),
        vt::Value::Half(v) => Some(f64::from(v.to_f32())),
        vt::Value::Int(v) => Some(f64::from(v)),
        _ => None,
    }
}

fn color(prim: &usd::Prim, name: &str) -> Option<Vec3> {
    match prim.attribute(name).get::<vt::Value>().ok().flatten()? {
        vt::Value::Vec3f(v) => Some(Vec3::new(v.x, v.y, v.z)),
        vt::Value::Vec3d(v) => Some(Vec3::new(v.x as f32, v.y as f32, v.z as f32)),
        _ => None,
    }
}

fn flag(prim: &usd::Prim, name: &str) -> Option<bool> {
    prim.attribute(name).get::<bool>().ok().flatten()
}

fn interpolation(attribute: &usd::Attribute) -> String {
    attribute
        .metadata::<tf::Token>("interpolation")
        .ok()
        .flatten()
        .map_or_else(|| "vertex".to_string(), |t| t.as_str().to_string())
}

/// Not drawn: a guide or proxy, invisible, or in an `mjc:group` the style does not draw. `hidden` remembers each prim's answer for the prims below it.
fn undrawn(prim: &usd::Prim, style: &Style, hidden: &mut HashMap<sdf::Path, bool>) -> bool {
    let group = number(prim, "mjc:group").map_or(0, |group| group as usize);
    if !style.drawn_groups.get(group).copied().unwrap_or(false) {
        return true;
    }
    hidden_below(prim, hidden)
}

/// Whether `prim` or a prim above it is a guide or proxy, or invisible.
fn hidden_below(prim: &usd::Prim, hidden: &mut HashMap<sdf::Path, bool>) -> bool {
    let path = prim.path().clone();
    if let Some(&known) = hidden.get(&path) {
        return known;
    }
    let here = matches!(token(prim, "purpose").as_deref(), Some("guide" | "proxy"))
        || token(prim, "visibility").as_deref() == Some("invisible")
        || prim.parent().is_some_and(|parent| hidden_below(&parent, hidden));
    hidden.insert(path, here);
    here
}

/// A gprim's triangles in its own frame.
fn shape(prim: &usd::Prim, kind: &str, style: &Style) -> Option<Vec<Vertex>> {
    let (slices, stacks) = (style.slices.max(3), style.stacks.max(2));
    let size = |name: &str, fallback: f64| number(prim, name).unwrap_or(fallback) as f32;
    Some(match kind {
        "Mesh" => mesh(prim)?,
        "Cube" => cuboid(Vec3::splat(size("size", 2.0) / 2.0)),
        "Cylinder" => along(
            cylinder(size("radius", 1.0), size("height", 2.0) / 2.0, slices),
            token(prim, "axis"),
        ),
        "Capsule" => along(
            sphere(
                size("radius", 0.5),
                size("height", 1.0) / 2.0,
                slices,
                stacks,
            ),
            token(prim, "axis"),
        ),
        "Sphere" => sphere(size("radius", 1.0), 0.0, slices, stacks),
        "Plane" => along(
            plane(size("width", 2.0) / 2.0, size("length", 2.0) / 2.0),
            token(prim, "axis"),
        ),
        _ => return None,
    })
}

fn along(mut vertices: Vec<Vertex>, axis: Option<String>) -> Vec<Vertex> {
    let turn = match axis.as_deref() {
        Some("X") => Mat3::from_cols(Vec3::Z, Vec3::Y, -Vec3::X),
        Some("Y") => Mat3::from_cols(Vec3::X, Vec3::Z, -Vec3::Y),
        _ => return vertices,
    };
    for vertex in &mut vertices {
        vertex.position = (turn * Vec3::from(vertex.position)).into();
        vertex.normal = (turn * Vec3::from(vertex.normal)).into();
    }
    vertices
}

fn plane(half_width: f32, half_length: f32) -> Vec<Vertex> {
    let corner = |x: f32, y: f32| Vertex {
        position: [x * half_width, y * half_length, 0.0],
        normal: [0.0, 0.0, 1.0],
        uv: [(x + 1.0) / 2.0, (y + 1.0) / 2.0],
        color: [255; 4],
    };
    let quad = [
        corner(-1.0, -1.0),
        corner(1.0, -1.0),
        corner(1.0, 1.0),
        corner(-1.0, 1.0),
    ];
    [0, 1, 2, 0, 2, 3].iter().map(|&i| quad[i]).collect()
}

fn cuboid(half: Vec3) -> Vec<Vertex> {
    let mut out = Vec::new();
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let mut normal = Vec3::ZERO;
            normal[axis] = sign;
            let (u, w) = ((axis + 1) % 3, (axis + 2) % 3);
            let corner = |a: f32, b: f32| {
                let mut position = normal * half;
                position[u] = a * half[u];
                position[w] = b * half[w];
                Vertex {
                    position: position.into(),
                    normal: normal.into(),
                    uv: [(a + 1.0) / 2.0, (b + 1.0) / 2.0],
                    color: [255; 4],
                }
            };
            let quad = [
                corner(-1.0, -1.0),
                corner(1.0, -1.0),
                corner(1.0, 1.0),
                corner(-1.0, 1.0),
            ];
            let order = if sign > 0.0 {
                [0, 1, 2, 0, 2, 3]
            } else {
                [0, 2, 1, 0, 3, 2]
            };
            out.extend(order.iter().map(|&i| quad[i]));
        }
    }
    out
}

fn cylinder(radius: f32, half: f32, slices: usize) -> Vec<Vertex> {
    let mut out = Vec::new();
    let around = |i: usize| {
        let angle = i as f32 / slices as f32 * TAU;
        (angle.cos(), angle.sin(), i as f32 / slices as f32)
    };
    for i in 0..slices {
        let ((c0, s0, u0), (c1, s1, u1)) = (around(i), around(i + 1));
        let side = |c: f32, s: f32, z: f32, u: f32| Vertex {
            position: [radius * c, radius * s, z],
            normal: [c, s, 0.0],
            uv: [u, (z / half + 1.0) / 2.0],
            color: [255; 4],
        };
        out.extend([
            side(c0, s0, -half, u0),
            side(c1, s1, -half, u1),
            side(c1, s1, half, u1),
        ]);
        out.extend([
            side(c0, s0, -half, u0),
            side(c1, s1, half, u1),
            side(c0, s0, half, u0),
        ]);
        for (z, up) in [(half, 1.0f32), (-half, -1.0)] {
            let cap = |c: f32, s: f32| Vertex {
                position: [radius * c, radius * s, z],
                normal: [0.0, 0.0, up],
                uv: [(c + 1.0) / 2.0, (s + 1.0) / 2.0],
                color: [255; 4],
            };
            let fan = [cap(0.0, 0.0), cap(c0, s0), cap(c1, s1)];
            out.extend(if up > 0.0 {
                fan
            } else {
                [fan[0], fan[2], fan[1]]
            });
        }
    }
    out
}

/// A sphere, or a capsule when its halves sit `half` apart along z.
fn sphere(radius: f32, half: f32, slices: usize, stacks: usize) -> Vec<Vertex> {
    let mut out = Vec::new();
    let at = |i: usize, j: usize| {
        let around = i as f32 / slices as f32 * TAU;
        let up = j as f32 / stacks as f32 * PI - PI / 2.0;
        let normal = Vec3::new(up.cos() * around.cos(), up.cos() * around.sin(), up.sin());
        let shift = if normal.z >= 0.0 { half } else { -half };
        Vertex {
            position: (normal * radius + Vec3::Z * shift).into(),
            normal: normal.into(),
            uv: [i as f32 / slices as f32, j as f32 / stacks as f32],
            color: [255; 4],
        }
    };
    for i in 0..slices {
        for j in 0..stacks {
            out.extend([
                at(i, j),
                at(i + 1, j),
                at(i + 1, j + 1),
                at(i, j),
                at(i + 1, j + 1),
                at(i, j + 1),
            ]);
        }
    }
    out
}

/// The element a primvar of `interpolation` holds for one corner of one face.
fn element(interpolation: &str, corner: usize, point: usize, face: usize) -> usize {
    match interpolation {
        "faceVarying" => corner,
        "uniform" => face,
        "constant" => 0,
        _ => point,
    }
}

fn mesh(prim: &usd::Prim) -> Option<Vec<Vertex>> {
    let points = prim.attribute("points").get::<Vec<gf::Vec3f>>().ok()??;
    let counts = prim
        .attribute("faceVertexCounts")
        .get::<Vec<i32>>()
        .ok()??;
    let indices = prim
        .attribute("faceVertexIndices")
        .get::<Vec<i32>>()
        .ok()??;
    let left_handed = token(prim, "orientation").as_deref() == Some("leftHanded");
    let st = prim.attribute("primvars:st");
    let uvs = st.get::<Vec<gf::Vec2f>>().ok().flatten();
    let uv_indices = prim
        .attribute("primvars:st:indices")
        .get::<Vec<i32>>()
        .ok()
        .flatten();
    let uv_interpolation = interpolation(&st);
    let normal_attribute = prim.attribute("normals");
    let normals = normal_attribute.get::<Vec<gf::Vec3f>>().ok().flatten();
    let normal_interpolation = interpolation(&normal_attribute);
    let point = |i: usize| {
        points
            .get(i)
            .map_or(Vec3::ZERO, |v| Vec3::new(v.x, v.y, v.z))
    };
    let uv = |corner: usize, vertex: usize, face: usize| {
        let Some(uvs) = &uvs else { return Vec2::ZERO };
        let at = element(&uv_interpolation, corner, vertex, face);
        let at = uv_indices.as_ref().map_or(Some(at), |ix| {
            ix.get(at).and_then(|&i| usize::try_from(i).ok())
        });
        at.and_then(|at| uvs.get(at))
            .map_or(Vec2::ZERO, |v| Vec2::new(v.x, v.y))
    };
    let authored_normal = |corner: usize, vertex: usize, face: usize| {
        let normals = normals.as_ref()?;
        normals
            .get(element(&normal_interpolation, corner, vertex, face))
            .map(|v| Vec3::new(v.x, v.y, v.z))
    };
    // Per-vertex color: displayColor when it varies over the mesh, ambient occlusion from primvars:ao (1 unoccluded).
    let colors = varying_colors(prim);
    let ao_attribute = prim.attribute("primvars:ao");
    let ao_values = ao_attribute.get::<Vec<f32>>().ok().flatten().filter(|v| !v.is_empty());
    let ao_indices = prim.attribute("primvars:ao:indices").get::<Vec<i32>>().ok().flatten();
    let ao_interpolation = interpolation(&ao_attribute);
    let unit = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
    let vertex_color = |corner: usize, vertex: usize, face: usize| -> [u8; 4] {
        let mut out = [255u8; 4];
        if let Some((values, indices, interpolation)) = &colors {
            if let Some(c) = primvar_at(values, indices.as_deref(), interpolation, corner, vertex, face) {
                out[..3].copy_from_slice(&[unit(c.x), unit(c.y), unit(c.z)]);
            }
        }
        if let Some(values) = &ao_values {
            if let Some(a) = primvar_at(values, ao_indices.as_deref(), &ao_interpolation, corner, vertex, face) {
                out[3] = unit(*a);
            }
        }
        out
    };
    let mut out = Vec::with_capacity(indices.len() * 2);
    let mut start = 0usize;
    for (face, &count) in counts.iter().enumerate() {
        let count = usize::try_from(count).unwrap_or(0);
        // A polygon as a fan from its first corner.
        for k in 1..count.saturating_sub(1) {
            let mut corners = [start, start + k, start + k + 1];
            if left_handed {
                corners.swap(1, 2);
            }
            let vertices = corners.map(|c| {
                indices
                    .get(c)
                    .and_then(|&i| usize::try_from(i).ok())
                    .unwrap_or(0)
            });
            let positions = vertices.map(point);
            let flat = (positions[1] - positions[0])
                .cross(positions[2] - positions[0])
                .normalize_or_zero();
            for j in 0..3 {
                let normal = authored_normal(corners[j], vertices[j], face).map_or(flat, |n| {
                    if left_handed {
                        -n
                    } else {
                        n
                    }
                });
                out.push(Vertex {
                    position: positions[j].into(),
                    normal: normal.into(),
                    uv: uv(corners[j], vertices[j], face).into(),
                    color: vertex_color(corners[j], vertices[j], face),
                });
            }
        }
        start += count;
    }
    Some(out)
}

/// A primvar's element for one corner of one face, through its indices when it has them.
fn primvar_at<'a, T>(values: &'a [T], indices: Option<&[i32]>, interpolation: &str, corner: usize, vertex: usize, face: usize) -> Option<&'a T> {
    let at = element(interpolation, corner, vertex, face);
    let at = match indices {
        Some(ix) => usize::try_from(*ix.get(at)?).ok()?,
        None => at,
    };
    values.get(at)
}

/// displayColor when it varies over a gprim (vertex, varying, faceVarying or uniform, more than one value): its values, indices and interpolation.
fn varying_colors(prim: &usd::Prim) -> Option<(Vec<gf::Vec3f>, Option<Vec<i32>>, String)> {
    let attribute = prim.attribute("primvars:displayColor");
    let how = interpolation(&attribute);
    if how == "constant" {
        return None;
    }
    let values = attribute.get::<Vec<gf::Vec3f>>().ok().flatten().filter(|v| v.len() > 1)?;
    let indices = prim.attribute("primvars:displayColor:indices").get::<Vec<i32>>().ok().flatten();
    Some((values, indices, how))
}

fn display_color(prim: &usd::Prim) -> Option<Vec3> {
    let colors = prim
        .attribute("primvars:displayColor")
        .get::<Vec<gf::Vec3f>>()
        .ok()
        .flatten()?;
    colors.first().map(|c| Vec3::new(c.x, c.y, c.z))
}

/// A value an input is connected to (a material's interface input), as read_preview_surface leaves it unset.
fn connected(stage: &usd::Stage, shader: &usd::Prim, input: &str) -> Option<vt::Value> {
    let target = shader
        .attribute(input)
        .connections()
        .ok()?
        .into_iter()
        .next()?;
    stage
        .attribute(target)
        .ok()?
        .get::<vt::Value>()
        .ok()
        .flatten()
}

/// Whether the UsdUVTexture feeding `shader`'s diffuseColor declares its file raw (linear) rather than sRGB or auto.
fn raw_texture(stage: &usd::Stage, shader: &usd::Prim) -> bool {
    let Some(target) = shader
        .attribute("inputs:diffuseColor")
        .connections()
        .ok()
        .and_then(|c| c.into_iter().next())
    else {
        return false;
    };
    let Ok(texture) = stage.prim(target.prim_path()) else {
        return false;
    };
    token(&texture, "inputs:sourceColorSpace").as_deref() == Some("raw")
}

/// The UsdUVTexture an input of `shader` is connected to, and the output it reads ("rgb", "r", ...).
fn uv_texture(stage: &usd::Stage, shader: &usd::Prim, input: &str) -> Option<(usd::Prim, String)> {
    let target = shader.attribute(input).connections().ok()?.into_iter().next()?;
    let texture = stage.prim(target.prim_path()).ok()?;
    let output = target.as_str().rsplit(':').next().unwrap_or("rgb").to_string();
    (token(&texture, "info:id").as_deref() == Some("UsdUVTexture")).then_some((texture, output))
}

fn vec4(prim: &usd::Prim, name: &str) -> Option<[f32; 4]> {
    match prim.attribute(name).get::<vt::Value>().ok().flatten()? {
        vt::Value::Vec4f(v) => Some([v.x, v.y, v.z, v.w]),
        vt::Value::Vec4d(v) => Some([v.x as f32, v.y as f32, v.z as f32, v.w as f32]),
        _ => None,
    }
}

fn vec2(prim: &usd::Prim, name: &str) -> Option<Vec2> {
    match prim.attribute(name).get::<vt::Value>().ok().flatten()? {
        vt::Value::Vec2f(v) => Some(Vec2::new(v.x, v.y)),
        vt::Value::Vec2d(v) => Some(Vec2::new(v.x as f32, v.y as f32)),
        _ => None,
    }
}

fn wrap(texture: &usd::Prim, name: &str) -> Wrap {
    match token(texture, name).as_deref() {
        Some("clamp") => Wrap::Clamp,
        Some("mirror") => Wrap::Mirror,
        Some("black") => Wrap::Black,
        _ => Wrap::Repeat,
    }
}

/// A UsdUVTexture's scale, bias (constant values; a connected scale is the primvar tint's) and wrap modes.
fn texture_terms(texture: &usd::Prim) -> ([f32; 4], [f32; 4], [Wrap; 2]) {
    (
        vec4(texture, "inputs:scale").unwrap_or([1.0; 4]),
        vec4(texture, "inputs:bias").unwrap_or([0.0; 4]),
        [wrap(texture, "inputs:wrapS"), wrap(texture, "inputs:wrapT")],
    )
}

/// The map a non-color input (normal, roughness, metallic) reads: raw unless its texture says sRGB.
fn map_of(stage: &usd::Stage, shader: &usd::Prim, input: &str, file: &sdf::AssetPath) -> Option<Map> {
    let (texture, output) = uv_texture(stage, shader, input)?;
    let (scale, bias, wrap) = texture_terms(&texture);
    let channel = match output.as_str() {
        "r" => 0,
        "g" => 1,
        "b" => 2,
        "a" => 3,
        _ => 4,
    };
    Some(Map {
        file: file.resolved_path().unwrap_or(file.asset_path()).to_string(),
        raw: token(&texture, "inputs:sourceColorSpace").as_deref() != Some("sRGB"),
        channel,
        scale,
        bias,
        wrap,
    })
}

/// The UsdTransform2d between a texture's `st` and its primvar reader, as the rows of a 2x3 matrix: result = rotate(in * scale) + translation.
fn st_transform(stage: &usd::Stage, texture: &usd::Prim) -> Option<[[f32; 3]; 2]> {
    let target = texture.attribute("inputs:st").connections().ok()?.into_iter().next()?;
    let transform = stage.prim(target.prim_path()).ok()?;
    if token(&transform, "info:id").as_deref() != Some("UsdTransform2d") {
        return None;
    }
    let scale = vec2(&transform, "inputs:scale").unwrap_or(Vec2::ONE);
    let turn = (number(&transform, "inputs:rotation").unwrap_or(0.0) as f32).to_radians();
    let shift = vec2(&transform, "inputs:translation").unwrap_or(Vec2::ZERO);
    let (sin, cos) = turn.sin_cos();
    Some([[scale.x * cos, -scale.y * sin, shift.x], [scale.x * sin, scale.y * cos, shift.y]])
}

/// A color primvar's value on `prim` or the nearest ancestor authoring it (a placed copy's reaches its meshes).
fn inherited_color(prim: &usd::Prim, name: &str) -> Option<Vec3> {
    let mut at = Some(prim.clone());
    while let Some(here) = at {
        let attribute = here.attribute(name);
        if let Some(c) = color(&here, name) {
            return Some(c);
        }
        if let Ok(Some(values)) = attribute.get::<Vec<gf::Vec3f>>() {
            if let Some(c) = values.first() {
                return Some(Vec3::new(c.x, c.y, c.z));
            }
        }
        at = here.parent();
    }
    None
}

/// The color a UsdPrimvarReader feeding the shader's `input` (directly or as its UsdUVTexture's scale) reads for `gprim`: diffuseColor's tint, or emissiveColor's glow (a car's lamps lit only where its placement sets the primvar).
fn primvar_tint(
    stage: &usd::Stage,
    shader: &usd::Prim,
    gprim: &usd::Prim,
    outer: Option<&usd::Prim>,
    input: &str,
) -> Option<Vec3> {
    let source = |prim: &usd::Prim, input: &str| {
        let target = prim
            .attribute(input)
            .connections()
            .ok()?
            .into_iter()
            .next()?;
        stage.prim(target.prim_path()).ok()
    };
    let mut reader = source(shader, input)?;
    if token(&reader, "info:id").as_deref() == Some("UsdUVTexture") {
        reader = source(&reader, "inputs:scale")?;
    }
    if !token(&reader, "info:id").is_some_and(|id| id.starts_with("UsdPrimvarReader")) {
        return None;
    }
    let varname = token(&reader, "inputs:varname")?;
    let name = format!("primvars:{varname}");
    inherited_color(gprim, &name)
        .or_else(|| outer.and_then(|o| inherited_color(o, &name)))
        .or_else(|| color(&reader, "inputs:fallback"))
}

struct Materials<'a> {
    stage: &'a usd::Stage,
    /// A prim of another stage a primvar reader also looks up to (a model read in a stage of its own, placed under it).
    outer: Option<usd::Prim>,
    /// What keys this stage's materials apart from another stage's with the same paths.
    prefix: String,
    textures: bool,
    known: HashMap<String, usize>,
    list: Vec<Material>,
    /// Each material's bound material prim, by its index in `list` (none for a displayColor).
    bound: HashMap<usize, sdf::Path>,
    /// Each bound material's UsdPreviewSurface, read once (reading one resolves its texture's asset path on disk).
    surfaces: HashMap<sdf::Path, Option<ReadPreviewSurface>>,
}

impl Materials<'_> {

    fn surface(&mut self, material: &sdf::Path) -> Option<ReadPreviewSurface> {
        let stage = self.stage;
        self.surfaces
            .entry(material.clone())
            .or_insert_with(|| read_preview_surface(stage, material).ok().flatten())
            .clone()
    }

    /// The material a gprim is drawn with: its bound UsdPreviewSurface, else its displayColor.
    fn of(&mut self, prim: &usd::Prim) -> usize {
        let bound = MaterialBindingAPI::from_prim_unchecked(prim.clone())
            .bound_material("", true)
            .ok()
            .flatten();
        self.of_bound(prim, bound)
    }

    /// `of` with the material already found (a coarser lod level's gprim, bound by the stage's looks).
    fn of_bound(&mut self, prim: &usd::Prim, bound: Option<openusd_schemas::shade::Material>) -> usize {
        // A displayColor varying over the gprim is drawn per vertex, so the material's own color is white.
        let varying = bound.is_none() && varying_colors(prim).is_some();
        let shown = if varying { Vec3::ONE } else { display_color(prim).unwrap_or(Vec3::splat(0.5)) };
        // displayOpacity is a primvar array (one value, or one per element): its first value, as displayColor's.
        let opacity = prim
            .attribute("primvars:displayOpacity")
            .get::<Vec<f32>>()
            .ok()
            .flatten()
            .and_then(|values| values.first().copied())
            .or_else(|| number(prim, "primvars:displayOpacity").map(|v| v as f32))
            .unwrap_or(1.0);
        let surface = bound.as_ref().and_then(|material| self.surface(material.path()));
        let surface_shader = surface
            .as_ref()
            .and_then(|surface| self.stage.prim(surface.shader.clone()).ok());
        let tint = surface_shader
            .as_ref()
            .and_then(|shader| primvar_tint(self.stage, shader, prim, self.outer.as_ref(), "inputs:diffuseColor"));
        let glow = surface_shader
            .as_ref()
            .and_then(|shader| primvar_tint(self.stage, shader, prim, self.outer.as_ref(), "inputs:emissiveColor"));
        let key = self.prefix.clone() + &match &bound {
            Some(material) => format!("{} {tint:?} {glow:?}", material.path()),
            None => format!("{shown:?} {opacity} {varying}"),
        };
        if let Some(&index) = self.known.get(&key) {
            return index;
        }
        let mut material = Material {
            color: shown.into(),
            texture: None,
            roughness: 0.5,
            clearcoat: 0.0,
            clearcoat_roughness: 0.01,
            opacity,
            emission: [0.0; 3],
            texture_scale: [1.0; 4],
            texture_bias: [0.0; 4],
            texture_wrap: [Wrap::Repeat; 2],
            normal_map: None,
            emission_map: None,
            occlusion_map: None,
            roughness_map: None,
            metallic: None,
            metallic_map: None,
            st_transform: None,
            vertex_color: varying,
            opacity_from_texture: false,
            alpha_cutoff: None,
        };
        if bound.is_some() {
            if let Some(mut surface) = surface {
                let shader = self.stage.prim(surface.shader.clone()).ok();
                if let Some(shader) = &shader {
                    material.clearcoat = number(shader, "inputs:clearcoat").unwrap_or(0.0).clamp(0.0, 1.0) as f32;
                    material.clearcoat_roughness = number(shader, "inputs:clearcoatRoughness").unwrap_or(0.01).clamp(0.0, 1.0) as f32;
                    if !surface.diffuse_color.is_set() {
                        if let Some(vt::Value::Vec3f(c)) =
                            connected(self.stage, shader, "inputs:diffuseColor")
                        {
                            surface.diffuse_color = Channel::Value(c);
                        }
                    }
                    for (input, channel) in [
                        ("inputs:roughness", &mut surface.roughness),
                        ("inputs:opacity", &mut surface.opacity),
                    ] {
                        if let (false, Some(vt::Value::Float(v))) =
                            (channel.is_set(), connected(self.stage, shader, input))
                        {
                            *channel = Channel::Value(v);
                        }
                    }
                }
                match &surface.diffuse_color {
                    Channel::Value(c) => material.color = [c.x, c.y, c.z],
                    Channel::Texture(file) if self.textures => {
                        material.color = [1.0; 3];
                        let raw = shader.as_ref().is_some_and(|s| raw_texture(self.stage, s));
                        material.texture = Some((
                            file.resolved_path()
                                .unwrap_or(file.asset_path())
                                .to_string(),
                            raw,
                        ));
                    }
                    // A texture not drawn, as MuJoCo's mjVIS_TEXTURE off: the material's own color, white.
                    Channel::Texture(_) => material.color = [1.0; 3],
                    // UsdPreviewSurface's own default.
                    Channel::Unset => material.color = [0.18; 3],
                }
                if let Some(tint) = tint {
                    material.color = tint.into();
                }
                if let Channel::Value(v) = surface.roughness {
                    material.roughness = v;
                }
                if let Channel::Value(v) = surface.opacity {
                    material.opacity = v;
                }
                // Opacity from a texture's alpha (glTF MASK/BLEND as scene_toolkit writes them): a cut-out with a threshold, else blended.
                if let (Channel::Texture(_), Some(shader)) = (&surface.opacity, &shader) {
                    if uv_texture(self.stage, shader, "inputs:opacity").is_some_and(|(_, out)| out == "a") {
                        material.opacity_from_texture = true;
                        material.alpha_cutoff = number(shader, "inputs:opacityThreshold")
                            .map(|v| v as f32)
                            .or_else(|| match connected(self.stage, shader, "inputs:opacityThreshold") {
                                Some(vt::Value::Float(v)) => Some(v),
                                _ => None,
                            })
                            .filter(|t| *t > 0.0);
                    }
                }
                if let Channel::Value(c) = surface.emissive_color {
                    material.emission = [c.x, c.y, c.z];
                }
                if let Some(c) = glow {
                    material.emission = [c.x, c.y, c.z];
                }
                if let Some(shader) = &shader {
                    let stage = self.stage;
                    if material.texture.is_some() {
                        if let Some((texture, _)) = uv_texture(stage, shader, "inputs:diffuseColor") {
                            (material.texture_scale, material.texture_bias, material.texture_wrap) = texture_terms(&texture);
                        }
                    }
                    if let Channel::Value(v) = surface.metallic {
                        material.metallic = Some(v);
                    } else if let Some(vt::Value::Float(v)) = connected(stage, shader, "inputs:metallic") {
                        material.metallic = Some(v);
                    }
                    if self.textures {
                        for (channel, input, slot) in [
                            (&surface.normal, "inputs:normal", &mut material.normal_map),
                            (&surface.emissive_color, "inputs:emissiveColor", &mut material.emission_map),
                        ] {
                            if let Channel::Texture(file) = channel {
                                *slot = map_of(stage, shader, input, file);
                            }
                        }
                        for (channel, input, slot) in [
                            (&surface.roughness, "inputs:roughness", &mut material.roughness_map),
                            (&surface.metallic, "inputs:metallic", &mut material.metallic_map),
                            (&surface.occlusion, "inputs:occlusion", &mut material.occlusion_map),
                        ] {
                            if let Channel::Texture(file) = channel {
                                *slot = map_of(stage, shader, input, file);
                            }
                        }
                    }
                    // The texture coordinates' transform: the first textured input's (one primvar reader feeds them all).
                    material.st_transform = ["inputs:diffuseColor", "inputs:normal", "inputs:roughness", "inputs:metallic"]
                        .iter()
                        .filter_map(|input| uv_texture(stage, shader, input))
                        .find_map(|(texture, _)| st_transform(stage, &texture));
                }
            }
        }
        self.list.push(material);
        if let Some(bound) = &bound {
            self.bound.insert(self.list.len() - 1, bound.path().clone());
        }
        self.known.insert(key, self.list.len() - 1);
        self.list.len() - 1
    }
}

/// A light's radiance: color times intensity times 2^exposure.
fn radiance(prim: &usd::Prim) -> Vec3 {
    if flag(prim, "inputs:enableColorTemperature").unwrap_or(false) {
        tracing::warn!(light = %prim.path(), "a light's color temperature is not applied; it shines its color");
    }
    let tint = color(prim, "inputs:color").unwrap_or(Vec3::ONE);
    let intensity = number(prim, "inputs:intensity").unwrap_or(1.0) as f32;
    let exposure = number(prim, "inputs:exposure").unwrap_or(0.0) as f32;
    tint * intensity * exposure.exp2()
}

/// The linear exposure of the camera a RenderSettings renders through (UsdGeomCamera's ComputeLinearExposureScale), else 1.
fn exposure_scale(stage: &usd::Stage, settings: &usd::Prim) -> f32 {
    let Some(camera) = settings
        .relationship("camera")
        .targets()
        .ok()
        .and_then(|t| t.into_iter().next())
    else {
        return 1.0;
    };
    let Ok(camera) = stage.prim(camera) else {
        return 1.0;
    };
    let get = |name: &str, fallback: f64| number(&camera, name).unwrap_or(fallback);
    (get("exposure:time", 1.0)
        * get("exposure:iso", 100.0)
        * get("exposure", 0.0).exp2()
        * get("exposure:responsivity", 1.0)
        / (100.0 * get("exposure:fStop", 1.0).powi(2))) as f32
}

/// The tone curve a RenderSettings names.
fn tone_map(settings: &usd::Prim) -> Option<String> {
    let rtx = number(settings, "omni:rtx:post:tonemap:op").and_then(|op| match op as i32 {
        0 => Some("none"),
        1 => Some("linear"),
        4 | 5 => Some("filmic"),
        _ => None,
    });
    let named = token(settings, "dimos:look:toneMap")
        .map(|name| name.to_lowercase())
        .and_then(|name| match name.as_str() {
            "agx" => Some("agx"),
            "neutral" => Some("neutral"),
            "filmic" | "aces" | "acesfilmic" => Some("filmic"),
            "linear" => Some("linear"),
            "none" => Some("none"),
            _ => None,
        });
    rtx.or(named).map(str::to_string)
}

/// A matrix without its scale or shear: the rigid frame a body is posed by.
fn rigid(matrix: &DMat4) -> DMat4 {
    let (_, rotation, translation) = matrix.to_scale_rotation_translation();
    DMat4::from_rotation_translation(rotation.normalize(), translation)
}

fn usd_error(error: impl std::fmt::Display) -> String {
    error.to_string()
}

/// The filesystem resolver, each identifier and resolution remembered: a stage resolves the same texture and layer paths thousands of times, each a realpath on disk.
struct Memo {
    inner: ar::DefaultResolver,
    identifiers: RefCell<HashMap<(String, Option<ar::ResolvedPath>), String>>,
    resolved: RefCell<HashMap<String, Option<ar::ResolvedPath>>>,
}

impl ar::Resolver for Memo {
    fn create_identifier(&self, asset_path: &str, anchor: Option<&ar::ResolvedPath>) -> String {
        let key = (asset_path.to_string(), anchor.cloned());
        if let Some(known) = self.identifiers.borrow().get(&key) {
            return known.clone();
        }
        let made = self.inner.create_identifier(asset_path, anchor);
        self.identifiers.borrow_mut().insert(key, made.clone());
        made
    }

    fn resolve(&self, asset_path: &str) -> Option<ar::ResolvedPath> {
        if let Some(known) = self.resolved.borrow().get(asset_path) {
            return known.clone();
        }
        let found = self.inner.resolve(asset_path);
        self.resolved
            .borrow_mut()
            .insert(asset_path.to_string(), found.clone());
        found
    }

    fn resolve_for_new_asset(&self, asset_path: &str) -> Option<ar::ResolvedPath> {
        self.inner.resolve_for_new_asset(asset_path)
    }

    fn open_asset(&self, resolved_path: &ar::ResolvedPath) -> std::io::Result<Box<dyn ar::Asset>> {
        self.inner.open_asset(resolved_path)
    }

    fn extension<'a>(&self, asset_path: &'a str) -> &'a str {
        self.inner.extension(asset_path)
    }

    fn uri_schemes(&self) -> &[&str] {
        self.inner.uri_schemes()
    }

    fn is_context_dependent_path(&self, asset_path: &str) -> bool {
        self.inner.is_context_dependent_path(asset_path)
    }

    fn in_memory_identifier<'a>(&self, asset_path: &'a str) -> Cow<'a, str> {
        self.inner.in_memory_identifier(asset_path)
    }

    fn asset_info(&self, asset_path: &str, resolved_path: &ar::ResolvedPath) -> ar::AssetInfo {
        self.inner.asset_info(asset_path, resolved_path)
    }

    fn modification_timestamp(
        &self,
        asset_path: &str,
        resolved_path: &ar::ResolvedPath,
    ) -> Option<std::time::SystemTime> {
        self.inner.modification_timestamp(asset_path, resolved_path)
    }

    fn identity(&self) -> String {
        self.inner.identity()
    }

    fn cache_id(&self) -> Option<u64> {
        self.inner.cache_id()
    }
}


/// A prim's `lod` variant set when it has two or more variants: the selected one and all their names.
fn lod_variants(prim: &usd::Prim) -> Option<(String, Vec<String>)> {
    let sets = prim.variant_sets();
    if !sets.contains("lod").ok()? {
        return None;
    }
    let set = sets.get("lod");
    let names = set.names().ok()?;
    let selected = set.selection().ok()??;
    (names.len() > 1 && names.contains(&selected)).then_some((selected, names))
}

/// What a gprim's geometry is read from: the layer and spec of each attribute that shapes it, or its implicit shape's sizes. Two gprims with one key draw the same triangles in their own frames.
fn mesh_key(prim: &usd::Prim, kind: &str) -> String {
    if kind != "Mesh" {
        let size = |name: &str| number(prim, name).map_or(String::new(), |v| v.to_string());
        return format!(
            "{kind} {} {} {} {} {} {:?}",
            size("size"),
            size("radius"),
            size("height"),
            size("width"),
            size("length"),
            token(prim, "axis")
        );
    }
    let mut key = String::from("Mesh");
    for name in [
        "points",
        "faceVertexCounts",
        "faceVertexIndices",
        "normals",
        "primvars:st",
        "primvars:st:indices",
        "orientation",
        "primvars:ao",
        "primvars:ao:indices",
        "primvars:displayColor",
        "primvars:displayColor:indices",
    ] {
        // A constant displayColor is the material's, not the geometry's: placements tinted apart still share the mesh.
        if name.starts_with("primvars:displayColor") && varying_colors(prim).is_none() {
            continue;
        }
        match prim.attribute(name).resolve_info() {
            Ok(info) => match info.spec_site() {
                Some(site) => {
                    key.push_str(&format!(" {}@{}", site.layer.identifier(), site.path));
                }
                None => key.push_str(" -"),
            },
            // Unknown: this gprim's own.
            Err(_) => return format!("Mesh {}", prim.path()),
        }
    }
    key
}

/// A model (the asset a lod group's prim references) composed alone with one of its `lod` variants selected: its root and every gprim under it.
struct Model {
    stage: usd::Stage,
    root: usd::Prim,
    gprims: Vec<usd::Prim>,
}

impl Model {
    fn open(layer: &str, spec: &str, variant: &str) -> Result<Model, String> {
        let stage = usd::Stage::builder()
            .schema_registry(openusd_schemas::schema_registry())
            .open(layer)
            .map_err(usd_error)?;
        let path = sdf::Path::new(spec).map_err(usd_error)?;
        let root = stage.prim(path).map_err(usd_error)?;
        root.variant_sets()
            .get("lod")
            .set_selection(variant)
            .map_err(usd_error)?;
        let mut paths = Vec::new();
        stage
            .traverse(usd::PrimPredicate::DEFAULT_PROXIES, |p| paths.push(p.clone()))
            .map_err(usd_error)?;
        let under = format!("{spec}/");
        let gprims: Vec<usd::Prim> = paths
            .into_iter()
            .filter(|p| p.to_string().starts_with(&under))
            .filter_map(|p| stage.prim(p).ok())
            .collect();
        Ok(Model { stage, root, gprims })
    }
}

/// The material path a layer of `sites` (strongest first) binds at `prim`'s place under the stage's lod prim `root`, `prim` being a gprim of that group's `model_root` read alone.
fn stage_binding(sites: &[usd::SpecSite], model_root: &usd::Prim, root: &usd::Prim, prim: &usd::Prim) -> Option<sdf::Path> {
    let relative = prim.path().make_relative(model_root.path());
    let binding = root.path().append_path(relative).ok()?.append_property("material:binding").ok()?;
    sites.iter().find_map(|site| {
        let list = site.layer.relationship(binding.clone()).ok().flatten()?.target_path_list().ok().flatten()?;
        let found = [list.explicit_items(), list.prepended_items(), list.added_items(), list.appended_items()]
            .into_iter()
            .find_map(|items| items.first().cloned());
        found
    })
}

/// The model a lod group's prim references: the layer and root spec in its stack that declares the `lod` variant set (the referenced asset's default prim).
fn model_of(prim: &usd::Prim) -> Option<(String, String)> {
    let stack = prim.prim_stack().ok()?;
    stack
        .iter()
        .filter(|site| site.path.to_string().matches('/').count() == 1)
        .find(|site| {
            site.layer
                .prim(site.path.clone())
                .ok()
                .flatten()
                .and_then(|spec| spec.variant_set_names().ok().flatten())
                .is_some_and(|names| names.iter().any(|n| n == "lod"))
        })
        .and_then(|site| {
            let layer = site.layer.resolved_path().map(str::to_string)?;
            Some((layer, site.path.to_string()))
        })
}

/// What reading a gprim needs from the load around it.
struct Context<'a, 'w> {
    style: &'a Style,
    body_of: &'a BodyOf<'a>,
    world: &'w dyn Fn(&usd::Prim) -> Result<DMat4, String>,
    materials: &'a mut Materials<'w>,
    bodies: &'a mut HashMap<String, Option<(usize, bool, DMat4)>>,
    hidden: &'a mut HashMap<sdf::Path, bool>,
    /// For a gprim of another lod level's model, read from its own file: the stage's lod prim, whose object it is of.
    outer: Option<&'a usd::Prim>,
}

/// The gprims read so far: each distinct geometry once, and where each gprim places it.
#[derive(Default)]
struct Gather {
    keys: HashMap<String, Option<usize>>,
    meshes: Vec<Mesh>,
    placements: Vec<Placement>,
    shadowless: std::collections::HashSet<String>,
    objects: Objects,
}

impl Gather {
    fn gprim(
        &mut self,
        prim: &usd::Prim,
        kind: &str,
        lod: Option<(u32, u8)>,
        cx: &mut Context,
    ) -> Result<(), String> {
        self.gprim_carried(prim, kind, lod, None, cx)
    }

    /// `gprim`, carried by `carrier` (the body and its rest frame) when given rather than the body its prim's path names, and drawn with `material` when given.
    fn gprim_carried(
        &mut self,
        prim: &usd::Prim,
        kind: &str,
        lod: Option<(u32, u8)>,
        carrier: Option<Option<(usize, bool, DMat4)>>,
        cx: &mut Context,
    ) -> Result<(), String> {
        self.gprim_full(prim, kind, lod, carrier, None, cx)
    }

    fn gprim_full(
        &mut self,
        prim: &usd::Prim,
        kind: &str,
        lod: Option<(u32, u8)>,
        carrier: Option<Option<(usize, bool, DMat4)>>,
        material: Option<usize>,
        cx: &mut Context,
    ) -> Result<(), String> {
        if !matches!(kind, "Mesh" | "Cube" | "Cylinder" | "Capsule" | "Sphere" | "Plane") {
            return Ok(());
        }
        if undrawn(prim, cx.style, cx.hidden) {
            return Ok(());
        }
        let key = mesh_key(prim, kind);
        let mesh = match self.keys.get(&key) {
            Some(known) => *known,
            None => {
                let mesh = shape(prim, kind, cx.style).filter(|v| !v.is_empty()).map(|vertices| {
                    let (low, high) = vertices.iter().fold(
                        (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)),
                        |(l, h), v| (l.min(Vec3::from(v.position)), h.max(Vec3::from(v.position))),
                    );
                    self.meshes.push(Mesh { vertices, low, high });
                    self.meshes.len() - 1
                });
                self.keys.insert(key, mesh);
                mesh
            }
        };
        let Some(mesh) = mesh else {
            return Ok(());
        };
        // The nearest prim, itself or above, that is a body of the world.
        let given = carrier.is_some();
        let mut carrier = carrier.flatten();
        let mut at = (!given).then(|| prim.clone());
        while let Some(here) = at {
            let key = here.path().to_string();
            if !cx.bodies.contains_key(&key) {
                let found = (cx.body_of)(&key)
                    .map(|(body, moves)| (cx.world)(&here).map(|placed| (body, moves, rigid(&placed))))
                    .transpose()?;
                cx.bodies.insert(key.clone(), found);
            }
            if let Some(found) = cx.bodies.get(&key).copied().flatten() {
                carrier = Some(found);
                break;
            }
            at = here.parent();
        }
        let placed = (cx.world)(prim)?;
        let (body, frame) = match carrier {
            Some((body, true, rest)) => (Some(body), rest.inverse() * placed),
            Some((body, false, _)) => (Some(body), placed),
            None => (None, placed),
        };
        let material = match material {
            Some(m) => m,
            None => cx.materials.of(prim),
        };
        // A primvar holds for the prims below it unless one of them authors its own.
        let mut at = Some(prim.clone());
        while let Some(here) = at {
            if let Some(no) = flag(&here, "primvars:doNotCastShadows") {
                if no {
                    self.shadowless.insert(prim.path().to_string());
                }
                break;
            }
            at = here.parent();
        }
        self.objects.of(cx.outer.unwrap_or(prim));
        self.placements.push(Placement {
            mesh,
            material,
            body,
            transform: frame.as_mat4(),
            lod,
            prim: prim.path().to_string(),
        });
        Ok(())
    }

    /// The geometry drawn once baked into parts (by body and material, as before), the rest kept placed, and each lod group's levels ordered most detailed first; `low`/`high` take in the world bounds of what is drawn.
    fn finish(
        self,
        authored: &[u8],
        low: &mut Vec3,
        high: &mut Vec3,
    ) -> (Vec<Part>, Vec<Mesh>, Vec<Placement>, Vec<LodGroup>) {
        let groups = authored.len();
        let Gather { meshes, mut placements, .. } = self;
        // Each group's levels by their triangles, most first; the authored level's world bounds.
        let mut triangles = vec![HashMap::<u8, usize>::new(); groups];
        for p in &placements {
            if let Some((group, level)) = p.lod {
                *triangles[group as usize].entry(level).or_default() += meshes[p.mesh].vertices.len() / 3;
            }
        }
        // The variant the stage selects is the most detailed drawn (it alone has the stage's own looks over it), then the variants with fewer triangles, most first; one with more is never drawn.
        let rank: Vec<HashMap<u8, u8>> = triangles
            .iter()
            .zip(authored)
            .map(|(levels, &selected)| {
                let most = levels.get(&selected).copied().unwrap_or(usize::MAX);
                let mut order: Vec<(u8, usize)> = levels
                    .iter()
                    .map(|(&l, &t)| (l, t))
                    .filter(|&(l, t)| l != selected && t < most)
                    .collect();
                order.sort_by_key(|&(l, t)| (std::cmp::Reverse(t), l));
                std::iter::once(selected)
                    .chain(order.iter().map(|&(l, _)| l))
                    .enumerate()
                    .map(|(rank, l)| (l, rank as u8))
                    .collect()
            })
            .collect();
        placements.retain(|p| p.lod.is_none_or(|(group, level)| rank[group as usize].contains_key(&level)));
        let mut bounds = vec![(Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)); groups];
        let mut carriers: Vec<Option<usize>> = vec![None; groups];
        for p in &mut placements {
            if let Some((group, level)) = p.lod.as_mut() {
                *level = rank[*group as usize].get(level).copied().unwrap_or(0);
            }
            let mesh = &meshes[p.mesh];
            let (l, h) = corners(&p.transform, mesh.low, mesh.high);
            if p.lod.is_none_or(|(_, level)| level == 0) {
                *low = low.min(l);
                *high = high.max(h);
            }
            if let Some((group, 0)) = p.lod {
                let b = &mut bounds[group as usize];
                *b = (b.0.min(l), b.1.max(h));
                carriers[group as usize] = p.body;
            }
        }
        let lods = bounds
            .iter()
            .zip(&rank)
            .zip(&carriers)
            .map(|((&(l, h), levels), &body)| LodGroup {
                center: (l + h) / 2.0,
                radius: ((h - l).length() / 2.0).max(0.0),
                levels: levels.len().max(1) as u8,
                body,
            })
            .collect();
        // A group with one level has nothing to choose between.
        for p in &mut placements {
            if p.lod.is_some_and(|(group, _)| rank[group as usize].len() < 2) {
                p.lod = None;
            }
        }
        let mut uses = vec![0usize; meshes.len()];
        for p in &placements {
            uses[p.mesh] += 1;
        }
        let mut grouped: HashMap<(Option<usize>, usize, Option<(u32, u8)>), (Vec<Vertex>, Vec<(String, u32)>)> = HashMap::new();
        let mut kept = Vec::new();
        for p in placements {
            // A body's lod model (a car, a walker) is merged per level and material, as one placed once is: a
            // model of thousands of meshes would otherwise be thousands of entities, each moved every frame. The
            // world's own lod models stay placed (instanced, a bench's meshes shared by every bench).
            let merged = if p.lod.is_some() { p.body.is_some() && std::env::var_os("USDCAM_TMP_NO_LOD_MERGE").is_none() } else { uses[p.mesh] == 1 };
            if !merged {
                kept.push(p);
                continue;
            }
            let frame = p.transform.as_dmat4();
            let normals = frame.inverse().transpose();
            let (out, prims) = grouped.entry((p.body, p.material, p.lod)).or_default();
            prims.push((p.prim.clone(), meshes[p.mesh].vertices.len() as u32));
            for vertex in &meshes[p.mesh].vertices {
                out.push(Vertex {
                    position: frame
                        .transform_point3(DVec3::from(Vec3::from(vertex.position)))
                        .as_vec3()
                        .into(),
                    normal: normals
                        .transform_vector3(DVec3::from(Vec3::from(vertex.normal)))
                        .normalize_or_zero()
                        .as_vec3()
                        .into(),
                    uv: vertex.uv,
                    color: vertex.color,
                });
            }
        }
        let mut parts: Vec<Part> = grouped
            .into_iter()
            .map(|((body, material, lod), (vertices, prims))| Part { body, material, vertices, prims, lod })
            .collect();
        parts.sort_by_key(|p| (p.body, p.material, p.lod));
        // Only meshes still placed are kept, renumbered.
        let mut renumber = vec![usize::MAX; meshes.len()];
        let mut shared = Vec::new();
        for (index, mesh) in meshes.into_iter().enumerate() {
            if kept.iter().any(|p| p.mesh == index) {
                renumber[index] = shared.len();
                shared.push(mesh);
            }
        }
        for p in &mut kept {
            p.mesh = renumber[p.mesh];
        }
        (parts, shared, kept, lods)
    }
}

/// The world box around a mesh box moved by `transform`.
fn corners(transform: &glam::Mat4, low: Vec3, high: Vec3) -> (Vec3, Vec3) {
    (0..8).fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(l, h), i| {
        let corner = Vec3::new(
            if i & 1 == 0 { low.x } else { high.x },
            if i & 2 == 0 { low.y } else { high.y },
            if i & 4 == 0 { low.z } else { high.z },
        );
        let at = transform.transform_point3(corner);
        (l.min(at), h.max(at))
    })
}

/// Read the stage at `path`: each drawn gprim on the body `body_of` names for its nearest prim that is one (in that body's rest frame when it moves, the world's otherwise), and its lights with the sun `sun_strength` times its USD irradiance.
pub fn load(
    path: &str,
    body_of: &BodyOf,
    textures: bool,
    sun_strength: f32,
    style: &Style,
) -> Result<Scene, String> {
    Ok(load_with_layers(path, body_of, textures, sun_strength, style)?.0)
}

/// `load`, and the files of every layer the stage composed (what a cached copy of it depends on).
pub fn load_with_layers(
    path: &str,
    body_of: &BodyOf,
    textures: bool,
    sun_strength: f32,
    style: &Style,
) -> Result<(Scene, Vec<String>), String> {
    let (scene, layers, _, _) = load_portion(path, Portion::Whole, None, body_of, textures, sun_strength, style)?;
    Ok((scene, layers))
}

/// Which of a stage `load_portion` reads: all of it, all but its payloads (a large map's regions), or one region.
#[derive(Clone, Copy)]
pub(crate) enum Portion<'a> {
    Whole,
    Base,
    Region(&'a str),
}

/// A large map's regions: its prims whose payload is unloaded under a loaded parent, found with every payload left
/// unloaded (a stage of none is read whole).
pub fn regions(path: &str) -> Result<Vec<String>, String> {
    let stage = usd::Stage::builder()
        .schema_registry(openusd_schemas::schema_registry())
        .load(usd::InitialLoadSet::LoadNone)
        .open(path)
        .map_err(usd_error)?;
    // Unloaded prims too: the default traversal (loaded prims only) never reaches them.
    let unloaded_too = usd::PrimPredicate::new(usd::PrimStatus::ACTIVE.union(usd::PrimStatus::DEFINED), usd::PrimStatus::ABSTRACT).with_instance_proxies(true);
    let loaded = |path: &sdf::Path| stage.prim(path.clone()).ok().and_then(|prim| prim.is_loaded().ok()).unwrap_or(true);
    let mut found = Vec::new();
    stage
        .traverse(unloaded_too, |p| {
            if !loaded(p) && p.parent().is_none_or(|parent| loaded(&parent)) {
                found.push(p.to_string());
            }
        })
        .map_err(usd_error)?;
    Ok(found)
}

/// The layers a large map's portions are read through: stages on one share each layer, read once (each region
/// references the same model and street layers), while one of them is held (`load_portion` hands its stage back).
pub(crate) fn shared_layers() -> sdf::LayerRegistry {
    sdf::LayerRegistry::new(Box::new(Memo { inner: ar::DefaultResolver::new(), identifiers: RefCell::default(), resolved: RefCell::default() }))
}

/// `load_with_layers` of a `portion` of the stage (through `layers`, shared with other portions, when given), the
/// exposure its lights were scaled by (a region has no RenderSettings of its own: `Merged::add` scales its lights by
/// the base's), and the stage itself (held, it keeps its layers read for the next portion).
pub(crate) fn load_portion(
    path: &str,
    portion: Portion,
    layers: Option<&sdf::LayerRegistry>,
    body_of: &BodyOf,
    textures: bool,
    sun_strength: f32,
    style: &Style,
) -> Result<(Scene, Vec<String>, f32, usd::Stage), String> {
    let builder = usd::Stage::builder().schema_registry(openusd_schemas::schema_registry());
    let builder = match layers {
        Some(layers) => builder.registry(layers.clone()),
        None => builder.resolver(Memo { inner: ar::DefaultResolver::new(), identifiers: RefCell::default(), resolved: RefCell::default() }),
    };
    let builder = match portion {
        Portion::Whole => builder,
        Portion::Base => builder.load(usd::InitialLoadSet::LoadNone),
        Portion::Region(region) => builder.mask(usd::StagePopulationMask::new([region.to_string()]).map_err(usd_error)?),
    };
    let stage = builder.open(path).map_err(usd_error)?;
    let mut paths = Vec::new();
    stage
        // Into instances too: a placed copy is often an instanceable reference.
        .traverse(usd::PrimPredicate::DEFAULT_PROXIES, |p| {
            paths.push(p.clone())
        })
        .map_err(usd_error)?;
    let xforms = RefCell::new(openusd_schemas::geom::XformCache::new(None));
    let world = |prim: &usd::Prim| -> Result<DMat4, String> {
        Ok(DMat4::from_cols_array(
            &xforms
                .borrow_mut()
                .local_to_world_transform(prim)
                .map_err(usd_error)?
                .0,
        ))
    };
    let mut materials = Materials {
        stage: &stage,
        outer: None,
        prefix: String::new(),
        textures,
        known: HashMap::new(),
        list: Vec::new(),
        bound: HashMap::new(),
        surfaces: HashMap::new(),
    };
    let mut gather = Gather::default();
    let (mut low, mut high) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    // The prims with a `lod` variant set the traversal is inside, innermost last: (path, group).
    let mut lod_roots: Vec<(String, u32)> = Vec::new();
    // Each group's root prim, its authored variant and every variant's name.
    let mut lod_prims: Vec<(usd::Prim, String, Vec<String>)> = Vec::new();
    let (mut suns, mut dome, mut lamps) = (Vec::new(), None, Vec::new());
    let mut settings = None;
    let mut bodies: HashMap<String, Option<(usize, bool, DMat4)>> = HashMap::new();
    let mut hidden = HashMap::new();
    let (mut splats, mut splat_files) = (Vec::new(), Vec::new());
    for path in &paths {
        let prim = stage.prim(path.clone()).map_err(usd_error)?;
        let kind = prim
            .type_name()
            .ok()
            .flatten()
            .map(|t| t.as_str().to_string())
            .unwrap_or_default();
        let here = path.to_string();
        while lod_roots
            .last()
            .is_some_and(|(root, _)| !here.starts_with(&format!("{root}/")))
        {
            lod_roots.pop();
        }
        if let Some((selected, names)) = lod_variants(&prim) {
            let group = lod_prims.len() as u32;
            lod_prims.push((prim.clone(), selected, names));
            lod_roots.push((here.clone(), group));
        }
        if matches!(kind.as_str(), "ParticleField3DGaussianSplat" | "Xform" | "Scope" | "") {
            if !undrawn(&prim, style, &mut hidden) {
                let placed = world(&prim)?.as_mat4();
                splats.extend(splat_cloud(&prim, &kind, placed, &mut splat_files));
            }
            if kind == "ParticleField3DGaussianSplat" {
                continue;
            }
        }
        match kind.as_str() {
            "RenderSettings" => {
                settings.get_or_insert(prim);
                continue;
            }
            "DistantLight" | "DomeLight" | "DomeLight_1" | "RectLight" | "DiskLight"
            | "SphereLight" => {
                if undrawn(&prim, style, &mut hidden) {
                    continue;
                }
                let placed = world(&prim)?;
                let light = radiance(&prim);
                let diffuse = number(&prim, "inputs:diffuse").unwrap_or(1.0) as f32;
                let normalized = flag(&prim, "inputs:normalize").unwrap_or(false);
                match kind.as_str() {
                    "DistantLight" => {
                        let direction =
                            placed.transform_vector3(DVec3::NEG_Z).normalize().as_vec3();
                        // Unnormalized, a sun is a disc of half-angle inputs:angle of that radiance.
                        let disc = if normalized {
                            1.0
                        } else {
                            PI * (number(&prim, "inputs:angle").unwrap_or(0.53) as f32)
                                .to_radians()
                                .sin()
                                .powi(2)
                        };
                        let irradiance = light * sun_strength * disc / PI * diffuse;
                        let shadows = flag(&prim, "inputs:shadow:enable").unwrap_or(true);
                        suns.push(Sun {
                            direction,
                            irradiance,
                            shadows,
                        });
                    }
                    "RectLight" | "DiskLight" | "SphereLight" => {
                        let (scale, _, _) = placed.to_scale_rotation_translation();
                        let area = match kind.as_str() {
                            "RectLight" => {
                                number(&prim, "inputs:width").unwrap_or(1.0)
                                    * number(&prim, "inputs:height").unwrap_or(1.0)
                                    * scale.x
                                    * scale.y
                            }
                            _ => {
                                std::f64::consts::PI
                                    * (number(&prim, "inputs:radius").unwrap_or(0.5) * scale.x)
                                        .powi(2)
                            }
                        } as f32;
                        // A Lambert emitter's intensity is its radiance times the area it shows; normalized (as Cycles), its power is the same whatever its size: a sphere's radiance over its whole surface, four times the disc it shows.
                        let shown = match (normalized, kind.as_str()) {
                            (false, _) => area,
                            (true, "SphereLight") => 0.25,
                            (true, _) => 1.0,
                        };
                        lamps.push(Lamp {
                            position: placed.transform_point3(DVec3::ZERO).as_vec3(),
                            axis: placed.transform_vector3(DVec3::NEG_Z).normalize().as_vec3(),
                            // Over pi: the share of it a Lambert surface sends back toward the camera, as Cycles lights the same stage.
                            intensity: light * shown * diffuse / PI,
                            omni: kind == "SphereLight",
                            cone: number(&prim, "inputs:shaping:cone:angle")
                                .filter(|a| *a < 90.0)
                                .map_or(-1.0, |a| (a as f32).to_radians().cos()),
                            softness: number(&prim, "inputs:shaping:cone:softness")
                                .unwrap_or(0.0)
                                .clamp(0.0, 1.0) as f32,
                        });
                    }
                    _ => {
                        let file = prim
                            .attribute("inputs:texture:file")
                            .get::<sdf::AssetPath>()
                            .ok()
                            .flatten()
                            .filter(|f| !f.is_empty());
                        let format = token(&prim, "inputs:texture:format");
                        let texture = match file {
                            // Without textures (MuJoCo's mjVIS_TEXTURE off) a dome is its color alone.
                            Some(_) if !textures => None,
                            Some(_)
                                if !matches!(
                                    format.as_deref(),
                                    None | Some("automatic" | "latlong")
                                ) =>
                            {
                                tracing::warn!(dome = %path, ?format, "only a latlong dome texture is drawn; this dome is its color");
                                None
                            }
                            Some(file) => {
                                // DomeLight's top pole is its +Y; DomeLight_1's is the poleAxis it names, the stage's up axis for "scene".
                                let pole_z = kind == "DomeLight_1"
                                    && match token(&prim, "poleAxis").as_deref() {
                                        Some("Z") => true,
                                        Some("Y") => false,
                                        _ => openusd_schemas::geom::stage_up_axis(&stage)
                                            .is_ok_and(|a| a == openusd_schemas::geom::UpAxis::Z),
                                    };
                                let pole = if pole_z {
                                    Mat3::from_rotation_x(-PI / 2.0)
                                } else {
                                    Mat3::IDENTITY
                                };
                                let (_, rotation, _) = placed.to_scale_rotation_translation();
                                let world_from_dome =
                                    Mat3::from_quat(rotation.normalize().as_quat());
                                Some((
                                    file.resolved_path()
                                        .unwrap_or(file.asset_path())
                                        .to_string(),
                                    pole * world_from_dome.transpose(),
                                ))
                            }
                            None => None,
                        };
                        // Blender's World strength is sky radiance L, and a Lambert surface sends back a·L.
                        dome.get_or_insert(Dome {
                            radiance: light * diffuse,
                            texture,
                        });
                    }
                }
                continue;
            }
            _ => {}
        }
        let lod = lod_roots.last().and_then(|&(_, group)| {
            let (_, selected, names) = lod_prims.get(group as usize)?;
            Some((group, names.iter().position(|n| n == selected)? as u8))
        });
        gather.gprim(
            &prim,
            &kind,
            lod,
            &mut Context {
                style,
                body_of,
                world: &world,
                materials: &mut materials,
                bodies: &mut bodies,
                hidden: &mut hidden,
                outer: None,
            },
        )?;
    }
    // Each lod group's other variants: its model read once per variant in a small stage of its own (the scene is never recomposed), placed where the group's prim is.
    let mut models: HashMap<(String, String, String), Option<Model>> = HashMap::new();
    // Each group's material covering the most of its selected variant's triangles: what a coarser variant is drawn with when the stage's looks override materials under the group's prim, which a model read alone does not have.
    let mut dominant: HashMap<u32, HashMap<usize, usize>> = HashMap::new();
    // The groups whose selected variant has a gprim bound to a material outside the group's prim: the stage's looks override its materials. Inheriting or tinting a model (a traffic car's look, painted through a primvar) keeps its own materials, and its coarser variants are drawn with theirs.
    let mut overridden: HashSet<u32> = HashSet::new();
    let under: Vec<String> = lod_prims.iter().map(|(root, _, _)| format!("{}/", root.path())).collect();
    for p in &gather.placements {
        if let Some((group, level)) = p.lod {
            let (_, selected, names) = &lod_prims[group as usize];
            if names.get(level as usize) == Some(selected) {
                *dominant.entry(group).or_default().entry(p.material).or_default() +=
                    gather.meshes[p.mesh].vertices.len();
                if materials.bound.get(&p.material).is_some_and(|m| !m.to_string().starts_with(&under[group as usize])) {
                    overridden.insert(group);
                }
            }
        }
    }
    let mut list = std::mem::take(&mut materials.list);
    let mut known = std::mem::take(&mut materials.known);
    for (group, (root, selected, names)) in lod_prims.iter().enumerate() {
        let Some((layer, spec)) = model_of(root) else {
            continue;
        };
        let placed = world(root)?;
        // The group rides the body its prim (or one above) is.
        let mut carrier = None;
        let mut at = Some(root.clone());
        while let Some(here) = at {
            let key = here.path().to_string();
            if !bodies.contains_key(&key) {
                let found = body_of(&key)
                    .map(|(body, moves)| world(&here).map(|p| (body, moves, rigid(&p))))
                    .transpose()?;
                bodies.insert(key.clone(), found);
            }
            if let Some(found) = bodies.get(&key).copied().flatten() {
                carrier = Some(found);
                break;
            }
            at = here.parent();
        }
        let material = overridden
            .contains(&(group as u32))
            .then(|| dominant.get(&(group as u32)))
            .flatten()
            .and_then(|counts| counts.iter().max_by_key(|&(m, n)| (*n, std::cmp::Reverse(*m))).map(|(&m, _)| m));
        // The stage's own opinions at the group's prim (its root layer stack: the looks layers), where a coarser level's binding is looked up.
        let looks_sites: Vec<usd::SpecSite> = root
            .prim_stack()
            .unwrap_or_default()
            .into_iter()
            .filter(|site| site.path == *root.path())
            .collect();
        for (index, name) in names.iter().enumerate() {
            if name == selected {
                continue;
            }
            let key = (layer.clone(), spec.clone(), name.clone());
            if !models.contains_key(&key) {
                let model = Model::open(&layer, &spec, name);
                if let Err(error) = &model {
                    tracing::warn!(%error, layer, variant = name, "a lod variant's model could not be read; only the authored variant is drawn");
                }
                models.insert(key.clone(), model.ok());
            }
            let Some(Some(model)) = models.get(&key) else {
                continue;
            };
            let model_xforms = RefCell::new(openusd_schemas::geom::XformCache::new(None));
            let model_world = |prim: &usd::Prim| -> Result<DMat4, String> {
                Ok(DMat4::from_cols_array(
                    &model_xforms.borrow_mut().local_to_world_transform(prim).map_err(usd_error)?.0,
                ))
            };
            let into_scene = placed * model_world(&model.root)?.inverse();
            let placed_world = |prim: &usd::Prim| -> Result<DMat4, String> { Ok(into_scene * model_world(prim)?) };
            let mut model_materials = Materials {
                stage: &model.stage,
                outer: Some(root.clone()),
                prefix: format!("{layer}|{name}|"),
                textures,
                known: std::mem::take(&mut known),
                list: std::mem::take(&mut list),
                bound: HashMap::new(),
                surfaces: HashMap::new(),
            };
            let (mut model_hidden, mut model_bodies) = (HashMap::new(), HashMap::new());
            for prim in &model.gprims {
                let kind = prim
                    .type_name()
                    .ok()
                    .flatten()
                    .map(|t| t.as_str().to_string())
                    .unwrap_or_default();
                // The material the stage's looks bind at this gprim's path under the group's prim (they may dress every level), else the dominant one.
                let looked = stage_binding(&looks_sites, &model.root, root, prim)
                    .and_then(|path| openusd_schemas::shade::Material::get(materials.stage, path).ok().flatten())
                    .map(|bound| {
                        let mut on_stage = Materials {
                            stage: materials.stage,
                            outer: None,
                            prefix: String::new(),
                            textures,
                            known: std::mem::take(&mut model_materials.known),
                            list: std::mem::take(&mut model_materials.list),
                            bound: HashMap::new(),
                            surfaces: std::mem::take(&mut materials.surfaces),
                        };
                        let index = on_stage.of_bound(prim, Some(bound));
                        model_materials.known = on_stage.known;
                        model_materials.list = on_stage.list;
                        materials.surfaces = on_stage.surfaces;
                        index
                    });
                gather.gprim_full(
                    prim,
                    &kind,
                    Some((group as u32, index as u8)),
                    Some(carrier),
                    looked.or(material),
                    &mut Context {
                        style,
                        body_of: &|_| None,
                        world: &placed_world,
                        materials: &mut model_materials,
                        bodies: &mut model_bodies,
                        hidden: &mut model_hidden,
                        outer: Some(&root),
                    },
                )?;
            }
            known = std::mem::take(&mut model_materials.known);
            list = std::mem::take(&mut model_materials.list);
        }
    }
    materials.list = list;
    materials.known = known;
    // Materials equal in every value are one material, so the placements using them draw together.
    let mut by_value: HashMap<String, usize> = HashMap::new();
    let mut unique = Vec::new();
    let renumber: Vec<usize> = materials
        .list
        .iter()
        .map(|m| {
            *by_value.entry(format!("{m:?}")).or_insert_with(|| {
                unique.push(m.clone());
                unique.len() - 1
            })
        })
        .collect();
    materials.list = unique;
    for p in &mut gather.placements {
        p.material = renumber[p.material];
    }
    let authored: Vec<u8> = lod_prims
        .iter()
        .map(|(_, selected, names)| names.iter().position(|n| n == selected).unwrap_or(0) as u8)
        .collect();
    let shadowless = std::mem::take(&mut gather.shadowless);
    let semantics = std::mem::take(&mut gather.objects.semantics);
    let (parts, meshes, placements, mut lods) = gather.finish(&authored, &mut low, &mut high);
    // A lod prim's authored extentsHint sizes it in place of its own geometry: the parts of one model on bodies of
    // their own (a walker's limbs) that each hint the whole model's extent change level together.
    for ((root, _, _), group) in lod_prims.iter().zip(lods.iter_mut()) {
        let hint = root.attribute("extentsHint").get::<Vec<gf::Vec3f>>().ok().flatten().filter(|v| v.len() >= 2);
        if let Some(v) = hint {
            let size = (Vec3::new(v[1].x, v[1].y, v[1].z) - Vec3::new(v[0].x, v[0].y, v[0].z)).length() / 2.0;
            let m = world(root)?;
            let scale = m.x_axis.truncate().length().max(m.y_axis.truncate().length()).max(m.z_axis.truncate().length());
            group.radius = size * scale as f32;
        }
    }
    let (tone_map, exposure) = settings
        .as_ref()
        .map_or((None, 1.0), |s| (tone_map(s), exposure_scale(&stage, s)));
    let scene_lamps = settings
        .as_ref()
        .and_then(|s| flag(s, "dimos:look:sceneLamps"));
    let graded = |name: &str, fallback: f32| {
        settings
            .as_ref()
            .and_then(|s| number(s, name))
            .map_or(fallback, |v| v as f32)
    };
    let grade = Grade {
        contrast: graded("dimos:look:agxContrast", 1.0),
        saturation: graded("dimos:look:agxSaturation", 1.0),
        vignette: graded("dimos:look:vignette", 0.0),
        shadow_tint: settings
            .as_ref()
            .and_then(|s| color(s, "dimos:look:shadowTint"))
            .unwrap_or(Vec3::ONE),
        highlight_tint: settings
            .as_ref()
            .and_then(|s| color(s, "dimos:look:highlightTint"))
            .unwrap_or(Vec3::ONE),
        shadow_saturation: graded("dimos:look:shadowSaturation", 1.0),
        black_point: graded("dimos:look:blackPoint", 0.0),
        grain: graded("dimos:look:grain", 0.0),
        occlusion: crate::ao::Occlusion {
            strength: graded("dimos:look:ao", 0.0),
            radius: graded("dimos:look:aoRadius", 1.0),
            contact: graded("dimos:look:contactShadow", 0.0),
            contact_distance: graded("dimos:look:contactDistance", 1.5),
            contact_steps: graded("dimos:look:contactSteps", 16.0).max(1.0) as u32,
        },
        ambient_fill: graded("dimos:look:ambientFill", 0.0).clamp(0.0, 1.0),
        directional_sky: settings.as_ref().and_then(|s| flag(s, "dimos:look:directionalSky")).unwrap_or(false),
        bake: settings.as_ref().and_then(|s| flag(s, "dimos:look:bake")).unwrap_or(false),
        normal_maps: settings.as_ref().and_then(|s| flag(s, "dimos:look:normalMaps")).unwrap_or(true),
        bake_texels_per_meter: graded("dimos:look:bakeTexelsPerMeter", default_bake_texels()).max(0.01),
        bake_lamps_per_texel: graded("dimos:look:bakeLampsPerTexel", default_bake_lamps() as f32).clamp(1.0, crate::bake::MAX_SLOTS as f32) as u32,
        ground_albedo: settings.as_ref().and_then(|s| color(s, "dimos:look:groundAlbedo")),
        night: {
            let d = Night::default();
            Night {
                lamp_shadows: graded("dimos:look:lampShadows", d.lamp_shadows as f32).max(0.0) as u32,
                lamp_shadow_size: graded("dimos:look:lampShadowSize", d.lamp_shadow_size as f32).max(1.0) as u32,
                spot_shadow_size: graded("dimos:look:spotShadowSize", d.spot_shadow_size as f32).max(1.0) as u32,
                spot_shadow_weight: graded("dimos:look:spotShadowWeight", d.spot_shadow_weight).clamp(0.0, 1.0),
                moon_shadows: graded("dimos:look:moonShadows", d.moon_shadows as f32).clamp(0.0, 3.0) as u32,
                moon_strength: graded("dimos:look:moonStrength", d.moon_strength).max(0.0),
                lamp_shadow_range: graded("dimos:look:lampShadowRange", d.lamp_shadow_range).max(0.1),
                moon_cascades: graded("dimos:look:moonCascades", d.moon_cascades as f32).clamp(1.0, 4.0) as u32,
                bloom: graded("dimos:look:bloom", d.bloom),
                bloom_threshold: graded("dimos:look:bloomThreshold", d.bloom_threshold),
                fog_density: graded("dimos:look:fogDensity", d.fog_density),
                fog_falloff: graded("dimos:look:fogFalloff", d.fog_falloff),
                fog_base: graded("dimos:look:fogBase", d.fog_base),
                fog_color: settings.as_ref().and_then(|s| color(s, "dimos:look:fogColor")),
                volumetric: graded("dimos:look:volumetric", d.volumetric),
                exposure: graded("dimos:look:exposure", d.exposure),
                auto_exposure: settings.as_ref().and_then(|s| flag(s, "dimos:look:autoExposure")).unwrap_or(d.auto_exposure),
                temperature: graded("dimos:look:temperature", d.temperature),
                tint: graded("dimos:look:tint", d.tint),
            }
        },
    };
    // The camera's exposure scales every light it sees.
    for sun in &mut suns {
        sun.irradiance *= exposure * grade.night.moon_strength;
    }
    // The brightest DistantLight is the sun (its shadow drawn); the rest light the stage unshadowed, as Blender sums them.
    let brightest = (0..suns.len()).max_by(|&a, &b| suns[a].irradiance.max_element().total_cmp(&suns[b].irradiance.max_element()));
    let sun = brightest.map(|k| suns.remove(k));
    if let Some(dome) = &mut dome {
        dome.radiance *= exposure;
    }
    for lamp in &mut lamps {
        lamp.intensity *= exposure;
    }
    let layers: Vec<String> = stage
        .layer_identifiers()
        .into_iter()
        .filter_map(|id| {
            stage
                .layer(&id)
                .ok()
                .flatten()
                .and_then(|layer| layer.resolved_path().map(str::to_string))
        })
        .chain(splat_files)
        .collect();
    Ok((
        Scene {
            shadowless,
            materials: materials.list,
            parts,
            meshes,
            placements,
            lods,
            sun,
            fill_suns: suns,
            dome,
            lamps,
            tone_map,
            scene_lamps,
            grade,
            bounds: (low, high),
            splats,
            semantics,
        },
        layers,
        exposure,
        stage,
    ))
}

/// Builds one scene of a large map's base and its regions (`Portion`), sharing the materials and meshes that are the
/// same in several (a region's copy of a model the base or another region has).
pub(crate) struct Merged {
    scene: Scene,
    exposure: f32,
    materials: HashMap<String, usize>,
    meshes: HashMap<u64, usize>,
}

impl Merged {
    pub fn new(base: Scene, exposure: f32) -> Merged {
        let materials = base.materials.iter().enumerate().map(|(i, m)| (material_key(m), i)).collect();
        let meshes = base.meshes.iter().enumerate().map(|(i, m)| (vertices_key(m), i)).collect();
        Merged { scene: base, exposure, materials, meshes }
    }

    /// Adds a region, read with `exposure` (its lights scaled to the base's).
    pub fn add(&mut self, mut region: Scene, exposure: f32) {
        let scene = &mut self.scene;
        let material: Vec<usize> = region
            .materials
            .drain(..)
            .map(|m| {
                let key = material_key(&m);
                *self.materials.entry(key).or_insert_with(|| {
                    scene.materials.push(m);
                    scene.materials.len() - 1
                })
            })
            .collect();
        let mesh: Vec<usize> = region
            .meshes
            .drain(..)
            .map(|m| {
                *self.meshes.entry(vertices_key(&m)).or_insert_with(|| {
                    scene.meshes.push(m);
                    scene.meshes.len() - 1
                })
            })
            .collect();
        let groups = scene.lods.len() as u32;
        let lod = |l: Option<(u32, u8)>| l.map(|(g, level)| (g + groups, level));
        scene.lods.append(&mut region.lods);
        scene.parts.extend(region.parts.into_iter().map(|mut p| {
            p.material = material[p.material];
            p.lod = lod(p.lod);
            p
        }));
        scene.placements.extend(region.placements.into_iter().map(|mut p| {
            p.mesh = mesh[p.mesh];
            p.material = material[p.material];
            p.lod = lod(p.lod);
            p
        }));
        let scale = if exposure > 0.0 { self.exposure / exposure } else { 1.0 };
        scene.lamps.extend(region.lamps.into_iter().map(|mut l| {
            l.intensity *= scale;
            l
        }));
        scene.sun = scene.sun.take().or(region.sun);
        scene.fill_suns.extend(region.fill_suns);
        scene.dome = scene.dome.take().or(region.dome);
        scene.bounds = (scene.bounds.0.min(region.bounds.0), scene.bounds.1.max(region.bounds.1));
        scene.shadowless.extend(region.shadowless);
        scene.splats.append(&mut region.splats);
        scene.semantics.merge(std::mem::take(&mut region.semantics));
    }

    pub fn finish(self) -> Scene {
        self.scene
    }
}

/// A cell of `split_grid`: the square of its size on a side whose lower corner is at the key times that size.
pub type GridKey = (i32, i32);

/// `scene` cut into a grid of cells `size` meters on a side, for a stage with no payloads to stream it by: each gprim
/// of a part goes to the cell holding its middle, each placement to the cell holding its middle (a lod group, all its
/// levels, to the cell holding its sphere's). What is larger than a cell, rides a body or belongs to no place (splats,
/// lights, the sun and dome) stays in the base. Each piece keeps only the materials, meshes and lod groups it draws; a
/// cell's gprims keep their object ids, which the base's semantics name (a cell's own has no objects or classes).
pub fn split_grid(scene: Scene, size: f32) -> (Scene, Vec<(GridKey, Scene)>) {
    let size = size.max(f32::MIN_POSITIVE);
    let cell_of = |low: Vec3, high: Vec3| -> Option<GridKey> {
        (high.x - low.x <= size && high.y - low.y <= size).then(|| {
            let middle = (low + high) / 2.0;
            ((middle.x / size).floor() as i32, (middle.y / size).floor() as i32)
        })
    };
    let Scene { materials, parts, meshes, placements, lods, sun, fill_suns, dome, lamps, tone_map, scene_lamps, grade, bounds: _, shadowless, splats, mut semantics } = scene;
    let group_cell: Vec<Option<GridKey>> = lods
        .iter()
        .map(|g| if g.body.is_some() { None } else { cell_of(g.center - g.radius, g.center + g.radius) })
        .collect();
    let mut pieces: std::collections::BTreeMap<Option<GridKey>, (Vec<Part>, Vec<Placement>)> = std::collections::BTreeMap::new();
    pieces.entry(None).or_default();
    for part in parts {
        let counted = part.prims.iter().map(|(_, n)| *n as usize).sum::<usize>() == part.vertices.len();
        if part.body.is_some() || part.lod.is_some() || !counted {
            let at = part.lod.and_then(|(g, _)| group_cell[g as usize]).filter(|_| part.body.is_none() && counted);
            pieces.entry(at).or_default().0.push(part);
            continue;
        }
        let mut split: std::collections::BTreeMap<Option<GridKey>, Part> = std::collections::BTreeMap::new();
        let mut start = 0;
        for (prim, count) in &part.prims {
            let these = &part.vertices[start..start + *count as usize];
            start += *count as usize;
            let (low, high) = these
                .iter()
                .fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(l, h), v| (l.min(v.position.into()), h.max(v.position.into())));
            let at = if these.is_empty() { None } else { cell_of(low, high) };
            let piece = split
                .entry(at)
                .or_insert_with(|| Part { body: None, material: part.material, vertices: Vec::new(), prims: Vec::new(), lod: None });
            piece.vertices.extend_from_slice(these);
            piece.prims.push((prim.clone(), *count));
        }
        for (at, piece) in split {
            pieces.entry(at).or_default().0.push(piece);
        }
    }
    for p in placements {
        let at = match (p.body, p.lod) {
            (Some(_), _) => None,
            (None, Some((group, _))) => group_cell[group as usize],
            (None, None) => {
                let (low, high) = corners(&p.transform, meshes[p.mesh].low, meshes[p.mesh].high);
                cell_of(low, high)
            }
        };
        pieces.entry(at).or_default().1.push(p);
    }
    // A mesh placed in several pieces is copied into each, and moved into the last.
    let mut users = vec![0usize; meshes.len()];
    for (_, placed) in pieces.values() {
        let mut seen = HashSet::new();
        for p in placed.iter().filter(|p| seen.insert(p.mesh)) {
            users[p.mesh] += 1;
        }
    }
    let mut meshes: Vec<Option<Mesh>> = meshes.into_iter().map(Some).collect();
    let base_pieces = pieces.remove(&None).unwrap_or_default();
    let mut piece_of = |parts: Vec<Part>, placements: Vec<Placement>, semantics: &mut Semantics| -> Scene {
        let (mut material_at, mut kept_materials) = (HashMap::new(), Vec::new());
        let mut material = |m: usize| {
            *material_at.entry(m).or_insert_with(|| {
                kept_materials.push(materials[m].clone());
                kept_materials.len() - 1
            })
        };
        let (mut group_at, mut kept_lods) = (HashMap::new(), Vec::new());
        let mut lod = |l: Option<(u32, u8)>| {
            l.map(|(g, level)| {
                let group = *group_at.entry(g).or_insert_with(|| {
                    kept_lods.push(lods[g as usize].clone());
                    kept_lods.len() as u32 - 1
                });
                (group, level)
            })
        };
        let parts: Vec<Part> = parts
            .into_iter()
            .map(|mut p| {
                p.material = material(p.material);
                p.lod = lod(p.lod);
                p
            })
            .collect();
        let (mut mesh_at, mut kept_meshes) = (HashMap::new(), Vec::new());
        let placements: Vec<Placement> = placements
            .into_iter()
            .map(|mut p| {
                let original = p.mesh;
                p.mesh = *mesh_at.entry(original).or_insert_with(|| {
                    users[original] -= 1;
                    let mesh = if users[original] == 0 { meshes[original].take() } else { meshes[original].clone() };
                    kept_meshes.push(mesh.expect("a mesh is moved out by its last user only"));
                    kept_meshes.len() - 1
                });
                p.material = material(p.material);
                p.lod = lod(p.lod);
                p
            })
            .collect();
        let (mut low, mut high) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for v in parts.iter().flat_map(|p| p.vertices.iter()) {
            (low, high) = (low.min(v.position.into()), high.max(v.position.into()));
        }
        for p in &placements {
            let (l, h) = corners(&p.transform, kept_meshes[p.mesh].low, kept_meshes[p.mesh].high);
            (low, high) = (low.min(l), high.max(h));
        }
        let gprims: Vec<&String> = parts.iter().flat_map(|p| p.prims.iter().map(|(g, _)| g)).chain(placements.iter().map(|p| &p.prim)).collect();
        let shadowless_here = gprims.iter().filter(|g| shadowless.contains(g.as_str())).map(|g| g.to_string()).collect();
        let object_of = gprims.iter().filter_map(|g| semantics.object_of.remove(g.as_str()).map(|id| (g.to_string(), id))).collect();
        Scene {
            materials: kept_materials,
            parts,
            meshes: kept_meshes,
            placements,
            lods: kept_lods,
            sun: None,
            fill_suns: Vec::new(),
            dome: None,
            lamps: Vec::new(),
            tone_map: tone_map.clone(),
            scene_lamps,
            grade,
            bounds: (low, high),
            shadowless: shadowless_here,
            splats: Vec::new(),
            semantics: Semantics { object_of, ..Semantics::default() },
        }
    };
    let cells: Vec<(GridKey, Scene)> = pieces
        .into_iter()
        .filter_map(|(at, (parts, placements))| Some((at?, piece_of(parts, placements, &mut semantics))))
        .collect();
    let mut base = piece_of(base_pieces.0, base_pieces.1, &mut semantics);
    base.semantics.objects = std::mem::take(&mut semantics.objects);
    base.semantics.classes = std::mem::take(&mut semantics.classes);
    base.semantics.object_of.extend(semantics.object_of);
    (Scene { sun, fill_suns, dome, lamps, splats, ..base }, cells)
}

pub(crate) fn material_key(m: &Material) -> String {
    serde_json::to_string(m).unwrap_or_default()
}

pub(crate) fn vertices_key(m: &Mesh) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytemuck::cast_slice::<Vertex, u8>(&m.vertices).hash(&mut h);
    h.finish()
}
