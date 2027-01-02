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

//! A loaded `Scene` as Bevy entities: its textures and UsdPreviewSurface materials as `StandardMaterial`s, its baked
//! parts and placed (shared) meshes, each lod level shown over the distances usdcam's screen-size rule gives it, the
//! moving bodies' entities kept to be posed each frame, and its sun, dome and lamps as Bevy lights in usdcam's units.
//!
//! Units: usdcam's light is what a Lambert surface of albedo `a` facing a light of irradiance `E` shows, `a E`.
//! Bevy's diffuse is `a / pi` times its illuminance, and its exposure is 1 at ev100 = -log2(1.2), so a sun is
//! `pi E` lux, a lamp of intensity `I` (`E = I / d^2`) is `4 pi^2 I` lumens, and radiance (the dome, emission)
//! is the same number in both.

use std::collections::{BTreeSet, HashMap};

use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    camera::primitives::CubemapLayout,
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap, FogVolume, GlobalAmbientLight, NotShadowCaster, PointLightShadowMap, PointLightTexture, SpotLight, SpotLightTexture, VolumetricLight},
    math::Affine2,
    mesh::{Indices, MeshVertexAttribute, PrimitiveTopology, VertexAttributeValues},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

use bevy::camera::visibility::{NoCpuCulling, RenderLayers};

use crate::render::Options;
use crate::scene::{Map, Scene, Vertex, Wrap};

/// A moving body's entity and its frame in the body's (posed each frame as world-from-body times this).
pub(crate) struct Carried {
    pub body: usize,
    pub entity: Entity,
    pub local: Mat4,
    /// Whether the lamps' shadow views draw it themselves (`lamp_depth`, an opaque part), not Bevy's shadow pass.
    pub lamp_depth: bool,
}

/// What a scene put in the world: the entities moving bodies carry, the sky image (a cubemap, also the environment light) and the headlight.
pub(crate) struct Built {
    pub carried: Vec<Carried>,
    pub sky: Option<crate::sky::Dome>,
    /// The sky's colour behind everything when the dome has no texture (linear, usdcam's radiance).
    pub clear: Vec3,
    pub headlight: Option<Entity>,
    pub lods: Vec<Lod>,
    /// The uniform ambient radiance every surface's diffuse sees.
    pub ambient: Vec3,
    pub lamps: Vec<Lamp>,
    /// Whether still geometry's light is baked (its occlusion with it).
    pub baked: bool,
    /// The bake's key (`bake::key`: all its light was made from), what the reflections kept on disk are kept under.
    pub bake_key: Option<u64>,
    /// The merged still shadow casters by cell (`merged_casters`), for the lamps' kept pictures (`lamp_depth`).
    pub caster_cells: Option<(crate::lamp_depth::Cells, crate::lamp_depth::AlphaCells)>,
    /// The still geometry casting the kept lamp shadows, and their picture (`still_shadow`).
    pub still: Option<(crate::still_shadow::StillCasters, Handle<Image>)>,
    /// Images too large to hand Bevy whole (the bake's): made empty, their texels written in pieces once on the GPU.
    pub uploads: Vec<Upload>,
    /// The materials' textures, their handles reserved, handed to Bevy a batch at a time (`render::Engine::stage`).
    pub staged: Vec<(Handle<Image>, Image)>,
    /// The textures streamed by how near they are seen (`stream`), None when none are.
    pub stream: Option<crate::stream::Streamer>,
    /// The still meshes streamed by how near a camera is (`geometry_stream`), None unless the look's streamDistance is set.
    pub geometry: Option<crate::geometry_stream::GeometryStreamer>,
    /// The still entities by cell of the ground, hidden past the look's draw distance; None without one.
    pub cells: Option<crate::cells::Cells>,
    /// The bake's pages streamed into the atlas (`page_stream`), None when they all fit.
    pub pages: Option<crate::page_stream::PageStreamer>,
    /// What a large map's cells are added to the world with and taken away by (`add_cell`, `remove_cell`).
    pub live: Live,
    /// The still geometry of cells that joined (Some) or left (None) since it was last taken, for the kept lamp shadows.
    pub cell_casters: Vec<(usize, Option<crate::still_shadow::CellCasters>)>,
}

/// An image made empty whose texels are written in pieces (`render::Engine::upload`): Bevy uploads each image from one
/// staging copy as large as itself, and a baked street's (three of 1 GB at once) overran an 8 GB laptop GPU.
pub(crate) struct Upload {
    pub image: Handle<Image>,
    pub texels: crate::cache::Texels,
    /// Bytes a row takes, and rows: of texels, or of blocks for a block-compressed format.
    pub row_bytes: u32,
    pub rows: u32,
}

/// `image` as Bevy makes it: whole, or empty with its texels kept for `Upload` when at least `piece` bytes.
fn deferred(mut image: Image, uploads: &mut Vec<(usize, crate::cache::Texels, u32, u32)>, at: usize, piece: usize) -> Image {
    if image.data.as_ref().is_some_and(|d| d.len() >= piece) {
        let texels = image.data.take().unwrap_or_default();
        defer(&image, crate::cache::Texels::Bytes(texels), uploads, at);
    }
    image
}

/// `texels` (of `image`, made empty) kept for `Upload`.
fn defer(image: &Image, texels: crate::cache::Texels, uploads: &mut Vec<(usize, crate::cache::Texels, u32, u32)>, at: usize) {
    let size = image.texture_descriptor.size;
    let rows = size.height / image.texture_descriptor.format.block_dimensions().1.max(1);
    let row_bytes = texels.len() as u32 / rows.max(1);
    uploads.push((at, texels, row_bytes, rows));
}

/// The moon's picture's depths as rg16 float texels: a depth's whole meters (exact to 2047) and the rest, on every core.
fn moon_texels(depth: &[f32]) -> Vec<u8> {
    use rayon::prelude::*;
    depth.par_iter().flat_map_iter(|&d| [half::f16::from_f32(d.floor()), half::f16::from_f32(d - d.floor())].into_iter().flat_map(|h| h.to_le_bytes())).collect()
}

/// A lamp's light, where it is and its intensity (usdcam's units), to choose which few cast shadows.
pub(crate) struct Lamp {
    pub entity: Entity,
    /// Its index in `Scene.lamps`.
    pub index: usize,
    pub position: glam::Vec3,
    pub peak: f32,
    /// Whether anything can cast its live shadow (else it never draws a shadow map).
    pub casts: bool,
}

/// A one-sided lamp's light by direction, for a point light's texture (Bevy's `SequenceHorizontal` cubemap: faces
/// +x, -x, +y, -y, -z, +z side by side, each read as `pbr_lighting.wesl`'s `cubemap_uv` reads it): `lamp_shaping` off
/// the light's -z (`cone` its half-angle's cosine, -1 none), as Blender shades the lamp.
/// A lamp's reach: where a white surface facing it shows the darkest 8-bit code above black (1/255 of sRGB's range
/// is 1/(255 * 12.92) linear); past that it changes no pixel.
pub(crate) fn lamp_reach(peak: f32) -> f32 {
    if peak <= 0.0 { 0.0 } else { (peak * 255.0 * 12.92).sqrt() }
}

/// A one-sided lamp's share of its axis' light `off_axis` (the cosine) away from it, as Blender lights it. With a
/// UsdLux cone (Blender imports one as a spot light: its size twice the cone's angle, its blend the softness) it is
/// Cycles' spot mask, a point light's full intensity inside the cone fading to nothing at its edge over the softness:
/// smoothstep((cos - cos cone) / ((1 - cos cone) softness)), a hard edge at softness 0. Without one it is a
/// Lambertian emitter's cos(angle), as Blender's area lights.
pub(crate) fn lamp_shaping(off_axis: f32, cone: f32, softness: f32) -> f32 {
    if cone <= -1.0 {
        return off_axis.max(0.0);
    }
    let blend = (1.0 - cone) * softness.clamp(0.0, 1.0);
    if blend <= 0.0 {
        return if off_axis > cone { 1.0 } else { 0.0 };
    }
    let f = ((off_axis - cone) / blend).clamp(0.0, 1.0);
    f * f * (3.0 - 2.0 * f)
}

/// The light at `p` in usdcam's units (what a white surface facing each light shows), as the meshes' lights give it
/// without shadows: `ambient`, the sun, and when `lamps_on` each lamp's intensity over distance squared, shaped as
/// its point light's mask and faded out at its range as Bevy fades a point light.
/// The light a surface facing `n` at `p` takes (usdcam's units): the ambient, the sun's and each lamp's by their cosine there,
/// no shadows (what a block's stand-in is drawn with, `hlod::Proxy::mesh`).
pub(crate) fn surface_light(scene: &Scene, ambient: glam::Vec3, lamps_on: bool, p: glam::Vec3, n: glam::Vec3) -> glam::Vec3 {
    let mut light = ambient + scene.sun.iter().chain(&scene.fill_suns).map(|s| s.irradiance * n.dot(-s.direction.normalize_or(glam::Vec3::NEG_Z)).max(0.0)).sum::<glam::Vec3>();
    for l in scene.lamps.iter().filter(|_| lamps_on) {
        let peak = l.intensity.max_element();
        let reach2 = lamp_reach(peak).powi(2);
        let to = p - l.position;
        let d2 = to.length_squared().max(1e-4);
        if peak <= 0.0 || d2 >= reach2 {
            continue;
        }
        let toward = -to / d2.sqrt();
        let shaping = if l.omni { 1.0 } else { lamp_shaping(-toward.dot(l.axis.normalize_or(glam::Vec3::NEG_Z)), l.cone, l.softness) };
        let window = (1.0 - (d2 / reach2).powi(2)).clamp(0.0, 1.0).powi(2);
        light += l.intensity * shaping * window * n.dot(toward).max(0.0) / d2;
    }
    light
}

pub(crate) fn light_at(scene: &Scene, ambient: glam::Vec3, lamps_on: bool, p: glam::Vec3) -> glam::Vec3 {
    let mut light = ambient + scene.sun.iter().chain(&scene.fill_suns).map(|s| s.irradiance).sum::<glam::Vec3>();
    for l in scene.lamps.iter().filter(|_| lamps_on) {
        let peak = l.intensity.max_element();
        let to = p - l.position;
        let d2 = to.length_squared().max(1e-4);
        let range2 = peak * 255.0 * 12.92;
        if peak <= 0.0 || d2 >= range2 {
            continue;
        }
        let shaping = if l.omni { 1.0 } else { lamp_shaping(to.normalize().dot(l.axis.normalize_or(glam::Vec3::NEG_Z)), l.cone, l.softness) };
        let window = (1.0 - (d2 / range2).powi(2)).clamp(0.0, 1.0).powi(2);
        light += l.intensity * shaping * window / d2;
    }
    light
}

/// The render layer the cameras see the stage's still geometry on (cameras see layer 0 and this one). Still
/// geometry is on it rather than on 0, so a lamp (its layers 0 and its own) lights every camera but takes as
/// shadow casters only what moves (layer 0) and the still meshes its light reaches (its own layer).
pub(crate) const STILL_LAYER: usize = 2;
/// The render layer of the merged still shadow casters (`merged_casters`): the sun's and lamps' shadows draw it, no
/// camera does.
const CASTER_LAYER: usize = 3;
/// The render layer the cameras and the lamps share and no mesh is on, so the lamps light every camera when their
/// shadows take nothing from layer 0 (the moving bodies, drawn into the lamps' shadow views by `lamp_depth`).
pub(crate) const LIT_LAYER: usize = 4;
/// Lamp `i` of the stage's (its index in `Scene.lamps`) has render layer `LAMP_LAYERS + i`.
const LAMP_LAYERS: usize = 16;

/// Whether a sphere (`center`, `radius`) reaches where lamp `l` sheds light: within its reach and, for a one-sided
/// lamp, inside its cone (its UsdLux cone, or the hemisphere it faces) where its mask is above zero. Nothing outside
/// that can block its light, so nothing outside it casts its shadow.
pub(crate) fn lit_by(l: &crate::scene::Lamp, reach: f32, center: glam::Vec3, radius: f32) -> bool {
    let v = center - l.position;
    let distance = v.length();
    if distance - radius > reach {
        return false;
    }
    if l.omni || distance <= radius {
        return true;
    }
    let cos = if l.cone > -1.0 { l.cone.clamp(-1.0, 1.0) } else { 0.0 };
    let sin = (1.0 - cos * cos).max(0.0).sqrt();
    let along = v.dot(l.axis.normalize_or(glam::Vec3::NEG_Z));
    let across = (distance * distance - along * along).max(0.0).sqrt();
    // The sphere's center's distance to the cone's surface (to its apex when it lies behind it).
    let outside = if along * cos + across * sin < 0.0 { distance } else { across * cos - along * sin };
    outside <= radius
}

/// The bounding sphere of `positions` placed by `transform`.
fn corners_of(vertices: &[Vertex]) -> impl Iterator<Item = [f32; 3]> + '_ {
    vertices.iter().map(|v| v.position)
}

pub(crate) fn bounding_sphere(positions: impl Iterator<Item = [f32; 3]>, transform: glam::Mat4) -> (glam::Vec3, f32) {
    sphere_of_box(bounds_of(positions), transform)
}

/// The box `positions` fill (min, max; inverted when there are none).
pub(crate) fn bounds_of(positions: impl Iterator<Item = [f32; 3]>) -> (glam::Vec3, glam::Vec3) {
    let (mut low, mut high) = (glam::Vec3::splat(f32::MAX), glam::Vec3::splat(f32::MIN));
    for p in positions {
        low = low.min(glam::Vec3::from(p));
        high = high.max(glam::Vec3::from(p));
    }
    (low, high)
}

/// `bounding_sphere` of positions filling the box `(low, high)` (`bounds_of`).
pub(crate) fn sphere_of_box((low, high): (glam::Vec3, glam::Vec3), transform: glam::Mat4) -> (glam::Vec3, f32) {
    if low.x > high.x {
        return (transform.w_axis.truncate(), 0.0);
    }
    let center = transform.transform_point3((low + high) / 2.0);
    let scale = transform.x_axis.truncate().length().max(transform.y_axis.truncate().length()).max(transform.z_axis.truncate().length());
    (center, (high - low).length() / 2.0 * scale)
}

/// The widest cone a lamp is drawn as a spot light (Bevy's spot shadow is a perspective of twice its outer angle).
const SPOT_WIDEST: f32 = 80.0 * std::f32::consts::PI / 180.0;
/// How far past the cone a spot light's outer angle reaches, radians: its own falloff then sits where the mask is 0.
const SPOT_EDGE: f32 = 0.02;

/// A one-sided lamp's light by direction for a spot light's texture, `lamp_shaping` as `lamp_mask` holds it: Bevy
/// samples it at (x, y) / (-z tan(outer)) of the light's frame, mapped from [-1, 1] to [0, 1].
fn spot_mask(cone: f32, softness: f32, outer: f32) -> Image {
    let size = 256u32;
    let reach = outer.tan();
    let mut data = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            let (s, t) = ((x as f32 + 0.5) / size as f32 * 2.0 - 1.0, (y as f32 + 0.5) / size as f32 * 2.0 - 1.0);
            let d = Vec3::new(s * reach, t * reach, -1.0).normalize();
            let v = (lamp_shaping(-d.z, cone, softness) * 255.0).round() as u8;
            let at = ((y * size + x) * 4) as usize;
            data[at..at + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    let mut image = Image::new(
        Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = ImageSampler::linear();
    image
}

fn lamp_mask(cone: f32, softness: f32) -> Image {
    // Fine enough that a texel spans under a degree: the cone's edge and the falloff stay smooth.
    let size = 128u32;
    let mut data = vec![0u8; (size * 6 * size * 4) as usize];
    for face in 0..6u32 {
        for y in 0..size {
            for x in 0..size {
                let (s, t) = ((x as f32 + 0.5) / size as f32 * 2.0 - 1.0, (y as f32 + 0.5) / size as f32 * 2.0 - 1.0);
                let d = match face {
                    0 => Vec3::new(1.0, -t, s),
                    1 => Vec3::new(-1.0, -t, -s),
                    2 => Vec3::new(s, 1.0, -t),
                    3 => Vec3::new(s, -1.0, t),
                    4 => Vec3::new(s, -t, -1.0),
                    _ => Vec3::new(s, t, 1.0),
                }
                .normalize();
                let light = lamp_shaping(-d.z, cone, softness);
                let at = ((y * size * 6 + face * size + x) * 4) as usize;
                let v = (light * 255.0).round() as u8;
                data[at..at + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
    }
    let mut image = Image::new(
        Extent3d { width: size * 6, height: size, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = ImageSampler::linear();
    image
}

/// A prim with a `lod` variant set: its bounding sphere (in its body's frame when a body carries it), its level now, and each level's entities.
pub(crate) struct Lod {
    pub center: glam::Vec3,
    pub radius: f32,
    pub levels: u8,
    pub body: Option<usize>,
    pub level: Option<u8>,
    pub entities: Vec<Vec<Entity>>,
    /// The draw distance's cell it is in (`cells`), None when on a body or no draw distance is kept.
    pub cell: Option<usize>,
}

impl Lod {
    /// usdcam's rule: a level coarser each time the sphere's radius on screen (`radius focal / distance`) halves below
    /// `threshold` pixels, changing only once it is `slack` (a share) past a threshold so it does not flicker; 0: the most detailed.
    pub fn choose(&self, center: glam::Vec3, eye: glam::Vec3, focal: f32, threshold: f32, slack: f32) -> u8 {
        let pixels = self.radius * focal / (center - eye).length().max(1e-3);
        let last = self.levels.saturating_sub(1);
        let wanted = |pixels: f32| -> u8 {
            if threshold <= 0.0 {
                return 0;
            }
            let mut at = 0u8;
            while at < last && pixels < threshold / 2f32.powi(i32::from(at)) {
                at += 1;
            }
            at
        };
        match self.level {
            None => wanted(pixels),
            Some(level) => {
                let (coarser, finer) = (wanted(pixels * (1.0 + slack)), wanted(pixels * (1.0 - slack)));
                if coarser > level {
                    coarser
                } else if finer < level {
                    finer
                } else {
                    level
                }
            }
        }
    }
}

pub(crate) fn mat4(m: glam::Mat4) -> Mat4 {
    Mat4::from_cols_array(&m.to_cols_array())
}

fn vec3(v: glam::Vec3) -> Vec3 {
    Vec3::from_array(v.to_array())
}

/// How one texture file is wanted: linear (`raw`) or sRGB, and which channels are moved where (Bevy reads roughness
/// from a metallic-roughness texture's green and metalness from its blue, occlusion from red).
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
enum Wanted {
    Color { file: String, raw: bool, wrap: [Wrap; 2] },
    Normal { file: String, wrap: [Wrap; 2] },
    /// A metallic-roughness texture: roughness from one map's channel, metalness from another's (either may be absent).
    MetalRough { roughness: Option<(String, u8)>, metallic: Option<(String, u8)>, wrap: [Wrap; 2] },
}

/// A material's emissiveColor texture, decoded as a color.
fn emission_texture(m: &crate::scene::Material) -> Option<Wanted> {
    m.emission_map.as_ref().map(|e| Wanted::Color { file: e.file.clone(), raw: e.raw, wrap: e.wrap })
}

/// A material's occlusion texture: Bevy reads occlusion from red, so a map read from another channel (a packed
/// metallic-roughness picture's) is left out.
fn occlusion_texture(m: &crate::scene::Material) -> Option<Wanted> {
    let o = m.occlusion_map.as_ref()?;
    if o.channel != 0 && o.channel != 4 {
        tracing::warn!(file = o.file, channel = o.channel, "an occlusion texture read from other than red is left out");
        return None;
    }
    Some(Wanted::Color { file: o.file.clone(), raw: true, wrap: o.wrap })
}

fn sampler(wrap: [Wrap; 2]) -> ImageSampler {
    let address = |w: Wrap| match w {
        Wrap::Repeat => ImageAddressMode::Repeat,
        Wrap::Mirror => ImageAddressMode::MirrorRepeat,
        _ => ImageAddressMode::ClampToEdge,
    };
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: address(wrap[0]),
        address_mode_v: address(wrap[1]),
        anisotropy_clamp: 16,
        ..ImageSamplerDescriptor::linear()
    })
}

/// Bytes of an RGBA8 level `w` by `h`.
fn level_size(w: u32, h: u32) -> usize {
    (w * h * 4) as usize
}

/// An RGBA8 image and its whole mip chain (box filtered, as usdcam 0.1 mipmapped) as a Bevy image.
/// Whether the GPU takes BC block-compressed textures (set by the engine before `build`): then textures go to it
/// compressed, a quarter to an eighth of their size (a street's 2.7 GB of textures overran an 8 GB laptop GPU beside
/// its other work), as games keep theirs.
pub(crate) static BC_TEXTURES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What a texture holds, for its compressed format.
#[derive(Clone, Copy, PartialEq)]
enum Texels {
    /// Colour (with alpha when any is below opaque): BC1, or BC3 with alpha.
    Colour,
    /// A tangent-space normal in red and green (blue rebuilt by Bevy): BC5.
    Normal,
    /// Values in channels (roughness green, metalness blue): BC1.
    Data,
}

/// `chain`'s levels (`w` by `h` first, each half the last) compressed as `kind`'s BC format, or None when not taken.
fn compressed(chain: &[image::RgbaImage], kind: Texels, srgb: bool) -> Option<(Vec<u8>, TextureFormat)> {
    let (w, h) = chain.first()?.dimensions();
    if !BC_TEXTURES.load(std::sync::atomic::Ordering::Relaxed) || w % 4 != 0 || h % 4 != 0 {
        return None;
    }
    let opaque = chain[0].pixels().all(|p| p[3] == 255);
    let (format, gpu) = match kind {
        Texels::Colour if opaque => (texpresso::Format::Bc1, if srgb { TextureFormat::Bc1RgbaUnormSrgb } else { TextureFormat::Bc1RgbaUnorm }),
        Texels::Colour => (texpresso::Format::Bc3, if srgb { TextureFormat::Bc3RgbaUnormSrgb } else { TextureFormat::Bc3RgbaUnorm }),
        Texels::Normal => (texpresso::Format::Bc5, TextureFormat::Bc5RgUnorm),
        Texels::Data => (texpresso::Format::Bc1, TextureFormat::Bc1RgbaUnorm),
    };
    let params = texpresso::Params { algorithm: texpresso::Algorithm::RangeFit, ..Default::default() };
    let mut data = Vec::new();
    for level in chain {
        let (lw, lh) = (level.width() as usize, level.height() as usize);
        let mut out = vec![0u8; format.compressed_size(lw, lh)];
        format.compress(level.as_raw(), lw, lh, params, &mut out);
        if matches!(format, texpresso::Format::Bc1 | texpresso::Format::Bc3) {
            repair_collapsed_blocks(level, format, &mut out);
        }
        data.extend_from_slice(&out);
    }
    Some((data, gpu))
}

/// texpresso finds a block's two end colours from the principal axis of its colours, by power iteration started at
/// grey (1, 1, 1): when that axis is square to grey (red against green) the iteration gives zero and the block comes
/// out one colour. Such a block (decoded one colour, its texels not) is written again here, ends its two colours
/// farthest apart, each texel the nearest of the four colours between.
fn repair_collapsed_blocks(level: &image::RgbaImage, format: texpresso::Format, out: &mut [u8]) {
    let (w, h) = level.dimensions();
    let (across, block_bytes) = (w.div_ceil(4) as usize, format.block_size());
    let colour_at = if format == texpresso::Format::Bc3 { 8 } else { 0 };
    for by in 0..h.div_ceil(4) {
        for bx in 0..w.div_ceil(4) {
            let texels: Vec<[u8; 3]> = (0..16)
                .map(|i| (bx * 4 + i % 4, by * 4 + i / 4))
                .filter(|&(x, y)| x < w && y < h)
                .map(|(x, y)| {
                    let p = level.get_pixel(x, y).0;
                    [p[0], p[1], p[2]]
                })
                .collect();
            if texels.iter().all(|t| *t == texels[0]) {
                continue;
            }
            let at = (by as usize * across + bx as usize) * block_bytes;
            let decoded = format.decompress_block(&out[at..at + block_bytes]);
            if decoded.iter().any(|d| d[..3] != decoded[0][..3]) {
                continue;
            }
            out[at + colour_at..at + colour_at + 8].copy_from_slice(&bc1_colour_block(&texels, bx, by, w, h));
        }
    }
}

/// A BC1 colour block for `texels` (a block's, row by row, those inside a `w` by `h` image): ends the two colours
/// farthest apart, four-colour mode.
fn bc1_colour_block(texels: &[[u8; 3]], bx: u32, by: u32, w: u32, h: u32) -> [u8; 8] {
    let distance = |a: &[u8; 3], b: &[u8; 3]| -> i32 { (0..3).map(|c| (i32::from(a[c]) - i32::from(b[c])).pow(2)).sum() };
    let (mut a, mut b) = (texels[0], texels[0]);
    for (i, p) in texels.iter().enumerate() {
        for q in &texels[i + 1..] {
            if distance(p, q) > distance(&a, &b) {
                (a, b) = (*p, *q);
            }
        }
    }
    let pack = |c: [u8; 3]| -> u16 { (u16::from(c[0]) >> 3) << 11 | (u16::from(c[1]) >> 2) << 5 | u16::from(c[2]) >> 3 };
    let (mut c0, mut c1) = (pack(a), pack(b));
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    }
    let unpack = |c: u16| -> [i32; 3] {
        let (r, g, b) = (i32::from(c >> 11), i32::from((c >> 5) & 63), i32::from(c & 31));
        [r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2]
    };
    let (e0, e1) = (unpack(c0), unpack(c1));
    let palette = [e0, e1, [0, 1, 2].map(|c| (2 * e0[c] + e1[c]) / 3), [0, 1, 2].map(|c| (e0[c] + 2 * e1[c]) / 3)];
    let mut indices = 0u32;
    let mut next = texels.iter();
    for i in 0..16 {
        let (x, y) = (bx * 4 + i % 4, by * 4 + i / 4);
        if x >= w || y >= h || c0 == c1 {
            continue;
        }
        let Some(t) = next.next() else { break };
        let nearest = (0..4).min_by_key(|&k| (0..3).map(|c| (i32::from(t[c]) - palette[k][c]).pow(2)).sum::<i32>()).unwrap_or(0);
        indices |= (nearest as u32) << (2 * i);
    }
    let mut block = [0u8; 8];
    block[..2].copy_from_slice(&c0.to_le_bytes());
    block[2..4].copy_from_slice(&c1.to_le_bytes());
    block[4..].copy_from_slice(&indices.to_le_bytes());
    block
}

fn mipmapped(level: image::RgbaImage, srgb: bool, wrap: [Wrap; 2], kind: Texels) -> Image {
    // Block compression takes whole 4x4 blocks: a side not a multiple of 4 (a 4095-square photo) is stretched to the
    // next one, a fraction of a texel's difference, so it compresses too (uncompressed it was four to eight times the size).
    let level = if BC_TEXTURES.load(std::sync::atomic::Ordering::Relaxed) && (level.width() % 4 != 0 || level.height() % 4 != 0) {
        let (w, h) = (level.width().next_multiple_of(4), level.height().next_multiple_of(4));
        image::imageops::resize(&level, w, h, image::imageops::FilterType::Triangle)
    } else {
        level
    };
    let (w, h) = level.dimensions();
    let levels = 32 - w.max(h).leading_zeros();
    let mut chain = vec![level];
    for _ in 1..levels {
        let last = chain.last().expect("a first level");
        let (nw, nh) = ((last.width() / 2).max(1), (last.height() / 2).max(1));
        chain.push(image::imageops::resize(last, nw, nh, image::imageops::FilterType::Triangle));
    }
    if let Some((data, format)) = compressed(&chain, kind, srgb) {
        let mut out = Image::new_uninit(Extent3d { width: w, height: h, depth_or_array_layers: 1 }, TextureDimension::D2, format, RenderAssetUsages::RENDER_WORLD);
        out.data = Some(data);
        out.texture_descriptor.mip_level_count = levels;
        out.sampler = sampler(wrap);
        return out;
    }
    let data: Vec<u8> = chain.iter().flat_map(|l| l.as_raw().iter().copied()).collect();
    // Made from its first level (`Image::new` checks the data is one level), then given the whole chain.
    let first = level_size(w, h);
    let mut out = Image::new(
        Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data[..first].to_vec(),
        if srgb { TextureFormat::Rgba8UnormSrgb } else { TextureFormat::Rgba8Unorm },
        RenderAssetUsages::RENDER_WORLD,
    );
    out.data = Some(data);
    out.texture_descriptor.mip_level_count = levels;
    out.sampler = sampler(wrap);
    out
}

fn channel_of(image: &image::RgbaImage, channel: u8) -> impl Fn(u32, u32) -> u8 + '_ {
    let c = usize::from(channel.min(3));
    move |x, y| image.get_pixel(x, y)[c]
}

/// BC formats a compressed texture's cache file names by index.
const CACHED_FORMATS: [TextureFormat; 5] =
    [TextureFormat::Bc1RgbaUnorm, TextureFormat::Bc1RgbaUnormSrgb, TextureFormat::Bc3RgbaUnorm, TextureFormat::Bc3RgbaUnormSrgb, TextureFormat::Bc5RgUnorm];

/// `decode`, its block-compressed result kept in usdcam's cache (compressing a street's textures took ~30 s a start):
/// keyed by what is wanted and its files' sizes and modification times.
fn decode_cached(wanted: &Wanted) -> Option<(Image, Option<crate::stream::File>)> {
    use std::hash::{Hash, Hasher};
    let file = (BC_TEXTURES.load(std::sync::atomic::Ordering::Relaxed)).then(crate::cache::directory).flatten().map(|dir| {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        3u32.hash(&mut h);
        format!("{wanted:?}").hash(&mut h);
        let files: Vec<&String> = match wanted {
            Wanted::Color { file, .. } | Wanted::Normal { file, .. } => vec![file],
            Wanted::MetalRough { roughness, metallic, .. } => roughness.iter().chain(metallic).map(|(f, _)| f).collect(),
        };
        for f in files {
            if let Ok(m) = std::fs::metadata(f) {
                m.len().hash(&mut h);
                m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos()).hash(&mut h);
            }
        }
        dir.join(format!("texture-{:016x}.bc", h.finish()))
    });
    let wrap = match wanted {
        Wanted::Color { wrap, .. } | Wanted::Normal { wrap, .. } | Wanted::MetalRough { wrap, .. } => *wrap,
    };
    if let Some(bytes) = file.as_ref().and_then(|f| std::fs::read(f).ok()) {
        // Format index, width, height, levels, then the levels' blocks.
        if bytes.len() > 13 {
            let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap_or_default());
            if let Some(&format) = CACHED_FORMATS.get(usize::from(bytes[0])) {
                let mut out = Image::new_uninit(Extent3d { width: word(1), height: word(5), depth_or_array_layers: 1 }, TextureDimension::D2, format, RenderAssetUsages::RENDER_WORLD);
                out.texture_descriptor.mip_level_count = word(9);
                out.data = Some(bytes[13..].to_vec());
                out.sampler = sampler(wrap);
                let streamed = file.clone().map(|path| crate::stream::File { path, format, width: word(1), height: word(5), levels: word(9), sampler: sampler(wrap) });
                return Some((out, streamed));
            }
        }
    }
    let image = decode(wanted)?;
    let mut streamed = None;
    if let (Some(file), Some(index)) = (&file, CACHED_FORMATS.iter().position(|f| *f == image.texture_descriptor.format)) {
        let size = image.texture_descriptor.size;
        let mut bytes = vec![index as u8];
        for v in [size.width, size.height, image.texture_descriptor.mip_level_count] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes.extend_from_slice(image.data.as_deref().unwrap_or_default());
        let partial = file.with_extension(format!("{}.partial", std::process::id()));
        if std::fs::write(&partial, &bytes).and_then(|_| std::fs::rename(&partial, file)).is_ok() {
            if let Some(dir) = file.parent() {
                crate::cache::evict(dir, file);
            }
            let format = image.texture_descriptor.format;
            streamed = Some(crate::stream::File { path: file.clone(), format, width: size.width, height: size.height, levels: image.texture_descriptor.mip_level_count, sampler: sampler(wrap) });
        }
    }
    Some((image, streamed))
}

fn decode(wanted: &Wanted) -> Option<Image> {
    match wanted {
        Wanted::Color { file, raw, wrap } => Some(mipmapped(image::open(file).ok()?.to_rgba8(), !raw, *wrap, Texels::Colour)),
        Wanted::Normal { file, wrap } => Some(mipmapped(image::open(file).ok()?.to_rgba8(), false, *wrap, Texels::Normal)),
        Wanted::MetalRough { roughness, metallic, wrap } => {
            let rough = roughness.as_ref().and_then(|(f, _)| image::open(f).ok()).map(|i| i.to_rgba8());
            let metal = metallic.as_ref().and_then(|(f, _)| image::open(f).ok()).map(|i| i.to_rgba8());
            let (w, h) = rough.as_ref().or(metal.as_ref())?.dimensions();
            let mut out = image::RgbaImage::new(w, h);
            // Nearest texel of each map when their sizes differ.
            let at = |img: &image::RgbaImage, x: u32, y: u32| (x * img.width() / w, y * img.height() / h);
            let rough_channel = roughness.as_ref().map_or(0, |r| r.1);
            let metal_channel = metallic.as_ref().map_or(0, |m| m.1);
            for (x, y, p) in out.enumerate_pixels_mut() {
                let g = rough.as_ref().map_or(255, |img| {
                    let (u, v) = at(img, x, y);
                    channel_of(img, rough_channel)(u, v)
                });
                let b = metal.as_ref().map_or(255, |img| {
                    let (u, v) = at(img, x, y);
                    channel_of(img, metal_channel)(u, v)
                });
                *p = image::Rgba([255, g, b, 255]);
            }
            Some(mipmapped(out, false, *wrap, Texels::Data))
        }
    }
}

fn metal_rough(m: &crate::scene::Material) -> Option<Wanted> {
    if m.roughness_map.is_none() && m.metallic_map.is_none() {
        return None;
    }
    let wrap = m.roughness_map.as_ref().or(m.metallic_map.as_ref()).map_or([Wrap::Repeat; 2], |r| r.wrap);
    Some(Wanted::MetalRough {
        roughness: m.roughness_map.as_ref().map(|r| (r.file.clone(), r.channel)),
        metallic: m.metallic_map.as_ref().map(|r| (r.file.clone(), r.channel)),
        wrap,
    })
}

/// A map's scale and bias as one value read from its channel: Bevy multiplies the texture by a factor and adds nothing.
fn factor(map: &Map) -> f32 {
    let c = usize::from(map.channel.min(3));
    if map.bias[c] != 0.0 {
        tracing::warn!(file = map.file, bias = map.bias[c], "a roughness or metallic map's bias is not drawn");
    }
    map.scale[c]
}

/// A UsdTransform2d's rows (st' = M [s, t, 1]) as Bevy's uv transform (its v runs down: v = 1 - t).
fn uv_transform(rows: [[f32; 3]; 2]) -> Affine2 {
    let [[a, b, c], [d, e, f]] = rows;
    Affine2::from_cols_array(&[a, -d, -b, e, b + c, 1.0 - e - f])
}

/// A Bevy mesh from usdcam's triangle soup (uvs with v flipped to Bevy's top-left origin), indexed by exact vertex;
/// per-vertex colour when `colors` (displayColor), the baked `primvars:ao` in the second uv set's x when any vertex has it.
/// The bake's pages (`size` texels square, `across` by `down` of them) as one BC6H atlas, its 4x4 blocks in rows:
/// each page in strips of `STRIP` texel rows over every core (a strip's half floats are all a thread holds), each
/// page let go once compressed.
fn bc6h_atlas(pages: Vec<Vec<[half::f16; 4]>>, size: u32, across: u32, down: u32) -> Vec<u8> {
    const STRIP: u32 = 256;
    let (blocks_across, block_bytes) = (across * size / 4, 16usize);
    let mut out = vec![0u8; (blocks_across * down * size / 4) as usize * block_bytes];
    let settings = intel_tex_2::bc6h::very_fast_settings();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    for (k, texels) in pages.into_iter().enumerate() {
        let (bx, by) = (k as u32 % across * size / 4, k as u32 / across * size / 4);
        let strips: Vec<u32> = (0..size).step_by(STRIP as usize).collect();
        let done: Vec<(u32, Vec<u8>)> = std::thread::scope(|s| {
            let texels = &texels;
            let workers: Vec<_> = strips
                .chunks(strips.len().div_ceil(threads).max(1))
                .map(|chunk| {
                    s.spawn(move || {
                        chunk
                            .iter()
                            .map(|&y0| {
                                let rows = STRIP.min(size - y0);
                                let mut rgba: Vec<half::f16> = Vec::with_capacity((size * rows * 4) as usize);
                                for t in &texels[(y0 * size) as usize..((y0 + rows) * size) as usize] {
                                    // BC6H's unsigned float holds no sign: a negative zero or a rounding error's
                                    // -1e-7 comes out of the encoder as a huge value in that channel (a one-texel
                                    // spike bloom spreads into a glow), so below zero is zero.
                                    let unsigned = |v: half::f16| if v > half::f16::ZERO { v } else { half::f16::ZERO };
                                    rgba.extend([unsigned(t[0]), unsigned(t[1]), unsigned(t[2]), half::f16::ONE]);
                                }
                                let surface = intel_tex_2::RgbaSurface { data: bytemuck::cast_slice(&rgba), width: size, height: rows, stride: size * 8 };
                                (y0, intel_tex_2::bc6h::compress_blocks(&settings, &surface))
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            workers.into_iter().flat_map(|w| w.join().unwrap_or_default()).collect()
        });
        let page_row = (size / 4) as usize * block_bytes;
        for (y0, blocks) in done {
            for (r, row) in blocks.chunks(page_row).enumerate() {
                let at = (((by + y0 / 4 + r as u32) * blocks_across + bx) as usize) * block_bytes;
                out[at..at + row.len()].copy_from_slice(row);
            }
        }
    }
    out
}

/// The bake's lamp slots go to the GPU in tiles this many texels square, only those a lamp reaches (shaders/baked_ao.wesl
/// `SLOT_TILE`): a page's side is a multiple of it.
pub(crate) const SLOT_TILE: u32 = 64;
/// Tiles a row of the slots' pool holds (shaders/baked_ao.wesl `SLOT_POOL_ACROSS`).
pub(crate) const SLOT_POOL_ACROSS: u32 = 256;
/// Changes whenever `pack_lightmap` would pack a bake otherwise (its packed textures kept, `cache::ReadyLightmap`).
const READY_VERSION: u32 = 2;

/// Linear rgb (non-negative) as wgpu's Rgb9e5Ufloat: three 9-bit mantissas sharing a 5-bit exponent (half the bytes
/// of Rgba16Float, the same range a light needs).
/// A texel's slots (`bake::Baked::slots`) as the renderer reads them: up to four bytes, a lamp each (its index plus
/// one in the low seven bits, the top bit when still geometry leaves it unshadowed), the moon's share in 126 steps.
fn pack_slot(t: &[u8; 2 * crate::bake::MAX_SLOTS], keep: usize) -> [u8; 4] {
    let mut out = [0u8; 4];
    for slot in 0..crate::bake::MAX_SLOTS {
        if 2 * slot < keep {
            out[slot] = if t[2 * slot] as usize == crate::bake::MOON_SLOT {
                let step = (t[2 * slot + 1] as u32 * 125 + 127) / 255;
                if step < 63 { 65 + step as u8 } else { 0x80 | (2 + step as u8) }
            } else {
                (t[2 * slot] & 0x7f) | if t[2 * slot + 1] >= 128 { 0x80 } else { 0 }
            };
        }
    }
    out
}

/// The bake's pages and slots as the GPU takes them: the atlas (BC6H or Rgb9e5, a grid of pages `across` wide) and
/// the lamp slots' pool and grid; each page let go once packed.
#[allow(clippy::too_many_arguments)]
fn pack_lightmap(mut pages: Vec<Vec<[half::f16; 4]>>, mut slot_pages: Vec<Vec<[u8; 2 * crate::bake::MAX_SLOTS]>>, size: u32, count: u32, across: u32, down: u32, bc6h: bool, keep: usize) -> crate::cache::ReadyLightmap {
    let width = across * size;
    let packed = if bc6h { bc6h_atlas(std::mem::take(&mut pages), size, across, down) } else {
        let mut packed = vec![0u8; (width * down * size * 4) as usize];
        // Each page let go once packed, so the bake is never held twice over.
        for (k, texels) in std::mem::take(&mut pages).into_iter().enumerate() {
            let (px, py) = (k as u32 % across * size, k as u32 / across * size);
            for y in 0..size {
                for x in 0..size {
                    let t = texels[(y * size + x) as usize];
                    let at = (((py + y) * width + px + x) * 4) as usize;
                    packed[at..at + 4].copy_from_slice(&rgb9e5([t[0].to_f32(), t[1].to_f32(), t[2].to_f32()]).to_le_bytes());
                }
            }
        }
        packed
    };
    // The lamps each texel is lit by live, laid out alike: two lamps (bytes 0..4 of its slots, then 4..8) in an
    // rgba8 texel each, read texel by texel (lamp indices do not blend); a 1x1 blank when the bake keeps fewer.
    // Both filled in one pass, each page of slots let go once read.
    // The lamps each texel is lit by live, laid out alike: up to four in an rgba8 texel, a byte each (the lamp plus
    // one in its low seven bits, its top bit set when still geometry leaves it unshadowed), read texel by texel
    // (lamp indices do not blend). One texture where two (a byte a lamp and a byte its share) took twice the GPU
    // memory: a street's 16k-square atlas is 1 GB of it. The moon's share is soft, so its byte holds it in 126
    // steps: low seven bits 65 to 127, then the same with the top bit set.
    let pack = |t: &[u8; 2 * crate::bake::MAX_SLOTS]| pack_slot(t, keep);
    // Only the tiles some lamp or the moon reaches go to the GPU, each as narrow as it needs: a tile's lamps (the
    // most a texel there has: 1, 2 or 4 bytes) and its moon share (a byte) are each a "piece" in some channels of
    // a SLOT_TILE-square cell of one rgba8 pool, four one-byte pieces or two two-byte pieces sharing a cell (most
    // of a street's tiles hold only the moon, or a lamp and the moon: a full four bytes everywhere was 1 GB). A
    // grid two texels a tile (its lamps, then its moon) names each piece: its cell plus one (r, g), its first
    // channel (b) and its width (a); 0 none. Shaders: baked_ao.wesl.
    let (tiles_across, tiles_down) = (width / SLOT_TILE, down * size / SLOT_TILE);
    let mut grid = vec![0u8; (2 * tiles_across * tiles_down * 4) as usize];
    let mut pool: Vec<u8> = Vec::new();
    let mut cells = 0u32;
    // The cell still taking pieces of each width (1 and 2), and its next free channel.
    let mut open: [Option<(u32, u8)>; 3] = [None; 3];
    let mut census = [[0u32; 2]; 5];
    let pool_width = (SLOT_POOL_ACROSS * SLOT_TILE) as usize;
    for (k, texels) in std::mem::take(&mut slot_pages).into_iter().enumerate() {
        let (px, py) = (k as u32 % across * size, k as u32 / across * size);
        for ty in 0..size / SLOT_TILE {
            for tx in 0..size / SLOT_TILE {
                let tile: Vec<[u8; 4]> = (0..SLOT_TILE * SLOT_TILE).map(|n| pack(&texels[((ty * SLOT_TILE + n / SLOT_TILE) * size + tx * SLOT_TILE + n % SLOT_TILE) as usize])).collect();
                let is_moon = |b: u8| (b & 0x7f) > 64;
                // Each texel's lamps first in its bytes, the moon's byte apart.
                let split: Vec<([u8; 4], u8)> = tile
                    .iter()
                    .map(|t| {
                        let mut lamps = [0u8; 4];
                        let mut n = 0;
                        let mut moon = 0u8;
                        for &b in t {
                            if b == 0 {
                                continue;
                            }
                            if is_moon(b) {
                                moon = b;
                            } else {
                                lamps[n] = b;
                                n += 1;
                            }
                        }
                        (lamps, moon)
                    })
                    .collect();
                let lamps = split.iter().map(|(l, _)| l.iter().filter(|&&b| b != 0).count()).max().unwrap_or(0);
                let moon = split.iter().any(|(_, m)| *m != 0);
                if lamps == 0 && !moon {
                    continue;
                }
                census[lamps.min(4)][usize::from(moon)] += 1;
                let (gx, gy) = (px / SLOT_TILE + tx, py / SLOT_TILE + ty);
                let pieces = [(if lamps == 0 { 0 } else if lamps == 1 { 1 } else if lamps == 2 { 2 } else { 4 }, 0usize), (u8::from(moon), 1)];
                for (wide, which) in pieces {
                    if wide == 0 {
                        continue;
                    }
                    // A cell for it: a new one for a four-byte piece, else the open one of its width (a new one
                    // once that is full).
                    let (cell, channel) = match (wide, open[wide as usize % 3]) {
                        (1 | 2, Some((c, ch))) if ch + wide <= 4 => (c, ch),
                        _ => {
                            cells += 1;
                            (cells - 1, 0)
                        }
                    };
                    if wide < 4 {
                        open[wide as usize % 3] = if channel + wide < 4 { Some((cell, channel + wide)) } else { None };
                    }
                    let (row, col) = (cell / SLOT_POOL_ACROSS, cell % SLOT_POOL_ACROSS);
                    let need = ((row + 1) * SLOT_TILE) as usize * pool_width * 4;
                    if pool.len() < need {
                        pool.resize(need, 0);
                    }
                    for (n, (l, m)) in split.iter().enumerate() {
                        let (r, c) = (n as u32 / SLOT_TILE, n as u32 % SLOT_TILE);
                        let at = (((row * SLOT_TILE + r) as usize * pool_width) + (col * SLOT_TILE + c) as usize) * 4 + channel as usize;
                        if which == 0 {
                            pool[at..at + wide as usize].copy_from_slice(&l[..wide as usize]);
                        } else {
                            pool[at] = *m;
                        }
                    }
                    let at = ((gy * 2 * tiles_across + 2 * gx + which as u32) * 4) as usize;
                    grid[at..at + 2].copy_from_slice(&((cell + 1) as u16).to_le_bytes());
                    grid[at + 2] = channel;
                    grid[at + 3] = wide;
                }
            }
        }
    }
    if pool.is_empty() {
        pool = vec![0; 4];
    }
    let pool_height = (pool.len() / 4 / pool_width).max(1) as u32;
    crate::cache::ReadyLightmap { bc6h, pages: count, pool_height, cells, census, atlas: crate::cache::Texels::Bytes(packed), pool: crate::cache::Texels::Bytes(pool), grid }
}

/// One page's slots packed alone (as the atlas's are, `world::build`): its tiles' grid entries (two a tile, cell
/// numbers from 0 in this page) and its pool cells, `SLOT_POOL_ACROSS` a row, for `page_stream`.
/// A streamed page ready to upload (`page_stream`): its light as the atlas holds it (BC6H, or Rgb9e5), its grid and
/// its pool (`pack_page_slots`).
fn ready_page(texels: Vec<[half::f16; 4]>, slots: &[[u8; 2 * crate::bake::MAX_SLOTS]], size: u32, bc6h: bool, keep: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let light = if bc6h { bc6h_atlas(vec![texels], size, 1, 1) } else { texels.iter().flat_map(|t| rgb9e5([t[0].to_f32(), t[1].to_f32(), t[2].to_f32()]).to_le_bytes()).collect() };
    let (grid, pool) = pack_page_slots(slots, size, keep);
    (light, grid, pool)
}

fn pack_page_slots(texels: &[[u8; 2 * crate::bake::MAX_SLOTS]], size: u32, keep: usize) -> (Vec<u8>, Vec<u8>) {
    let tiles = size / SLOT_TILE;
    let mut grid = vec![0u8; (2 * tiles * tiles * 4) as usize];
    let mut pool: Vec<u8> = Vec::new();
    let mut cells = 0u32;
    let mut open: [Option<(u32, u8)>; 3] = [None; 3];
    let pool_width = (SLOT_POOL_ACROSS * SLOT_TILE) as usize;
    for ty in 0..tiles {
        for tx in 0..tiles {
            let split: Vec<([u8; 4], u8)> = (0..SLOT_TILE * SLOT_TILE)
                .map(|n| {
                    let t = pack_slot(&texels[((ty * SLOT_TILE + n / SLOT_TILE) * size + tx * SLOT_TILE + n % SLOT_TILE) as usize], keep);
                    let (mut lamps, mut n, mut moon) = ([0u8; 4], 0, 0u8);
                    for b in t.into_iter().filter(|&b| b != 0) {
                        if (b & 0x7f) > 64 {
                            moon = b;
                        } else {
                            lamps[n] = b;
                            n += 1;
                        }
                    }
                    (lamps, moon)
                })
                .collect();
            let lamps = split.iter().map(|(l, _)| l.iter().filter(|&&b| b != 0).count()).max().unwrap_or(0);
            let moon = split.iter().any(|(_, m)| *m != 0);
            let pieces = [(match lamps { 0 => 0, 1 => 1, 2 => 2, _ => 4 }, 0usize), (u8::from(moon), 1)];
            for (wide, which) in pieces {
                if wide == 0 {
                    continue;
                }
                let (cell, channel) = match (wide, open[wide as usize % 3]) {
                    (1 | 2, Some((c, ch))) if ch + wide <= 4 => (c, ch),
                    _ => {
                        cells += 1;
                        (cells - 1, 0)
                    }
                };
                if wide < 4 {
                    open[wide as usize % 3] = if channel + wide < 4 { Some((cell, channel + wide)) } else { None };
                }
                let (row, col) = (cell / SLOT_POOL_ACROSS, cell % SLOT_POOL_ACROSS);
                let need = ((row + 1) * SLOT_TILE) as usize * pool_width * 4;
                if pool.len() < need {
                    pool.resize(need, 0);
                }
                for (n, (l, m)) in split.iter().enumerate() {
                    let (r, c) = (n as u32 / SLOT_TILE, n as u32 % SLOT_TILE);
                    let at = (((row * SLOT_TILE + r) as usize * pool_width) + (col * SLOT_TILE + c) as usize) * 4 + channel as usize;
                    if which == 0 {
                        pool[at..at + wide as usize].copy_from_slice(&l[..wide as usize]);
                    } else {
                        pool[at] = *m;
                    }
                }
                let at = ((ty * 2 * tiles + 2 * tx + which as u32) * 4) as usize;
                grid[at..at + 2].copy_from_slice(&((cell + 1) as u16).to_le_bytes());
                grid[at + 2] = channel;
                grid[at + 3] = wide;
            }
        }
    }
    (grid, pool)
}

fn rgb9e5(rgb: [f32; 3]) -> u32 {
    const MANTISSA: i32 = 9;
    const BIAS: i32 = 15;
    let max_value = ((1 << MANTISSA) - 1) as f32 / (1 << MANTISSA) as f32 * 2f32.powi(31 - BIAS);
    let c = rgb.map(|v| if v.is_finite() { v.clamp(0.0, max_value) } else { 0.0 });
    let largest = c[0].max(c[1]).max(c[2]);
    let mut exponent = (largest.max(f32::MIN_POSITIVE).log2().floor() as i32).max(-BIAS - 1) + 1 + BIAS;
    let mut scale = 2f32.powi(exponent - BIAS - MANTISSA);
    if (largest / scale + 0.5).floor() as i32 == 1 << MANTISSA {
        exponent += 1;
        scale *= 2.0;
    }
    let m = c.map(|v| ((v / scale + 0.5).floor() as u32).min((1 << MANTISSA) - 1));
    m[0] | m[1] << 9 | m[2] << 18 | (exponent as u32) << 27
}

/// A triangle soup as Bevy's indexed mesh; with `lightmap`, its lightmap uv per vertex as its second uv set (in
/// place of `primvars:ao`, which its lightmap holds).
fn mesh_of(vertices: &[Vertex], tangents: bool, colors: bool, lightmap: Option<&[[f32; 2]]>) -> Mesh {
    let mut index: HashMap<[u32; 11], u32> = HashMap::new();
    let (mut p, mut n, mut uv, mut rgba, mut ao) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut ix = Vec::with_capacity(vertices.len());
    for (i, v) in vertices.iter().enumerate() {
        let second = lightmap.map_or([0.0; 2], |l| l[i]);
        let vertex: [u32; 9] = bytemuck::cast(*v);
        let mut key = [0u32; 11];
        key[..9].copy_from_slice(&vertex);
        key[9..].copy_from_slice(&bytemuck::cast::<[f32; 2], [u32; 2]>(second));
        let at = *index.entry(key).or_insert_with(|| {
            p.push(v.position);
            n.push(v.normal);
            uv.push([v.uv[0], 1.0 - v.uv[1]]);
            // displayColor is linear (USD's color3f primvars are).
            rgba.push([f32::from(v.color[0]) / 255.0, f32::from(v.color[1]) / 255.0, f32::from(v.color[2]) / 255.0, 1.0]);
            ao.push(if lightmap.is_some() { second } else { [f32::from(v.color[3]) / 255.0, 0.0] });
            p.len() as u32 - 1
        });
        ix.push(at);
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD);
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, p);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, n);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
    if colors {
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, rgba);
    }
    if lightmap.is_some() || ao.iter().any(|a| a[0] < 1.0) {
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_1, ao);
    }
    mesh.insert_indices(Indices::U32(ix));
    if tangents {
        // Mikktspace needs uvs that are not all equal; a degenerate mesh keeps the screen-space frame Bevy falls back to.
        if let Err(e) = mesh.generate_tangents() {
            tracing::debug!(%e, "no tangents");
        }
    }
    mesh
}

/// Each material as a Bevy asset, made on first use: plain, or reading its mesh's baked occlusion.
struct Materials {
    standards: Vec<StandardMaterial>,
    /// The look's contact occlusion (0: none).
    contact: f32,
    contact_near: f32,
    specular_aa: [f32; 2],
    made: HashMap<(usize, bool, bool), crate::render::MaterialHandle>,
    /// The bake as materials take it (None without a bake).
    lightmap: Option<crate::render::Lightmap>,
}

impl Materials {
    /// `still`: for a mesh that never moves in a baked stage (no depth prepass, see `render::StillOcclusion`).
    fn get(&mut self, world: &mut World, index: usize, baked: bool, still: bool) -> crate::render::MaterialHandle {
        let still = still && self.lightmap.is_some();
        self.made
            .entry((index, baked, still))
            .or_insert_with(|| crate::render::MaterialHandle::new(world, self.standards[index].clone(), baked, self.contact, self.contact_near, self.specular_aa, self.lightmap.as_ref(), still))
            .clone()
    }
}

/// Every texture `materials` use, each once and in order, and each decoded (on every core), None where it does not decode.
fn decode_textures(materials: &[crate::scene::Material]) -> (Vec<Wanted>, Vec<Option<(Image, Option<crate::stream::File>)>>) {
    let mut wanted: Vec<Wanted> = Vec::new();
    for m in materials {
        if let Some((f, raw)) = &m.texture {
            wanted.push(Wanted::Color { file: f.clone(), raw: *raw, wrap: m.texture_wrap });
        }
        if let Some(n) = &m.normal_map {
            wanted.push(Wanted::Normal { file: n.file.clone(), wrap: n.wrap });
        }
        wanted.extend(metal_rough(m));
        wanted.extend(emission_texture(m));
        wanted.extend(occlusion_texture(m));
    }
    wanted.sort();
    wanted.dedup();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let decoded: Vec<Option<(Image, Option<crate::stream::File>)>> = std::thread::scope(|s| {
        let handles: Vec<_> = wanted
            .chunks(wanted.len().div_ceil(threads).max(1))
            .map(|chunk| s.spawn(move || chunk.iter().map(decode_cached).collect::<Vec<_>>()))
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
    });
    (wanted, decoded)
}

/// Every texture `m` reads.
fn wants(m: &crate::scene::Material) -> Vec<Wanted> {
    let mut out: Vec<Wanted> = Vec::new();
    out.extend(m.texture.as_ref().map(|(f, raw)| Wanted::Color { file: f.clone(), raw: *raw, wrap: m.texture_wrap }));
    out.extend(m.normal_map.as_ref().map(|n| Wanted::Normal { file: n.file.clone(), wrap: n.wrap }));
    out.extend(metal_rough(m));
    out.extend(emission_texture(m));
    out.extend(occlusion_texture(m));
    out
}

/// A material as Bevy's, its textures from `images` (one that did not decode left off).
fn standard_of(m: &crate::scene::Material, images: &HashMap<Wanted, Handle<Image>>, options: &Options) -> StandardMaterial {
    let tex = m
        .texture
        .as_ref()
        .and_then(|(f, raw)| images.get(&Wanted::Color { file: f.clone(), raw: *raw, wrap: m.texture_wrap }).cloned());
    let s = if tex.is_some() { m.texture_scale } else { [1.0; 4] };
    if tex.is_some() && m.texture_bias[..3].iter().any(|&b| b != 0.0) {
        tracing::warn!(bias = ?m.texture_bias, "a diffuse texture's bias is not drawn");
    }
    let normal = m.normal_map.as_ref().and_then(|n| images.get(&Wanted::Normal { file: n.file.clone(), wrap: n.wrap }).cloned());
    if let Some(n) = &m.normal_map {
        if n.scale[..3] != [2.0; 3] || n.bias[..3] != [-1.0; 3] {
            tracing::warn!(file = n.file, "a normal map read other than as 2 t - 1 is drawn as one");
        }
    }
    let metal_rough_texture = metal_rough(m).and_then(|w| images.get(&w).cloned());
    let emissive_texture = emission_texture(m).and_then(|w| images.get(&w).cloned());
    let occlusion_texture = occlusion_texture(m).and_then(|w| images.get(&w).cloned());
    StandardMaterial {
        base_color: Color::linear_rgba(m.color[0] * s[0], m.color[1] * s[1], m.color[2] * s[2], m.opacity),
        base_color_texture: tex,
        normal_map_texture: normal.filter(|_| options.grade.normal_maps),
        metallic_roughness_texture: metal_rough_texture,
        clearcoat: m.clearcoat,
        clearcoat_perceptual_roughness: m.clearcoat_roughness,
        perceptual_roughness: m.roughness_map.as_ref().map_or(m.roughness, factor),
        metallic: m.metallic_map.as_ref().map_or(m.metallic.unwrap_or(0.0), factor),
        // usdcam 0.1's diffuse-only materials (no metallic input): Bevy's dielectric 4% reflectance stays.
        // A texture's glow times its scale (UsdUVTexture's), else the constant's.
        emissive: match &m.emission_map {
            Some(e) if emissive_texture.is_some() => LinearRgba::rgb(e.scale[0], e.scale[1], e.scale[2]),
            _ => LinearRgba::rgb(m.emission[0], m.emission[1], m.emission[2]),
        },
        emissive_texture,
        occlusion_texture,
        alpha_mode: match (m.opacity_from_texture, m.alpha_cutoff) {
            (true, Some(cut)) => AlphaMode::Mask(cut),
            (true, None) => AlphaMode::Blend,
            _ if m.opacity < 1.0 => AlphaMode::Blend,
            _ => AlphaMode::Opaque,
        },
        uv_transform: m.st_transform.map_or(Affine2::IDENTITY, uv_transform),
        double_sided: true,
        cull_mode: None,
        ..default()
    }
}

/// The sky as the bake sees it (`bake::Light::sky`): the dome's texture by direction (with the look's fill), or its radiance.
fn bake_sky(texture: Option<std::sync::Arc<crate::sky::SkyTexture>>, scene: &Scene, options: &Options) -> std::sync::Arc<dyn Fn(glam::Vec3) -> glam::Vec3 + Send + Sync> {
    let dome = scene.dome.as_ref().map_or(glam::Vec3::ZERO, |d| d.radiance);
    let fill = texture.as_ref().map_or(glam::Vec3::ZERO, |t| glam::Vec3::from_array(t.mean.to_array()) * options.grade.ambient_fill);
    let directional = options.grade.directional_sky;
    std::sync::Arc::new(move |d: glam::Vec3| -> glam::Vec3 {
        match &texture {
            Some(t) if directional => glam::Vec3::from_array(t.reflected(Vec3::from_array(d.to_array())).to_array()) + fill,
            Some(t) => glam::Vec3::from_array(t.mean.to_array()) + fill,
            None => dome,
        }
    })
}

/// The look's bake settings (`Look::bake`, the stage's density and lamps a texel).
fn bake_settings(options: &Options) -> crate::bake::Settings {
    let b = &options.bake;
    crate::bake::Settings {
        texels_per_meter: b.texels_per_meter.unwrap_or(options.grade.bake_texels_per_meter).max(0.01),
        slot_lamps: b.lamps_per_texel.unwrap_or(options.grade.bake_lamps_per_texel).clamp(1, crate::bake::MAX_SLOTS as u32),
        sky_rays: b.sky_rays.max(1),
        bounces: b.bounces.max(1),
        bounce_rays: b.bounce_rays,
        second_bounce_rays: b.second_bounce_rays,
        page_size: b.page_size.max(64),
        stream_pages: b.stream_pages,
        pages_at_once: b.pages_at_once.max(1),
        texels_at_once: b.texels_at_once.max(1),
        // Where the GPU has ray queries: the bake's key says which lit it.
        gpu: b.gpu && crate::bake::gpu_available(),
        gpu_texels_per_submit: b.gpu_texels_per_submit.max(1),
        bounce_clamp: b.bounce_clamp.max(0.0),
        ..Default::default()
    }
}

/// How a large map's cells bake their light (`bake_cell`): as the base was, with the map's lamps.
#[derive(Clone)]
pub(crate) struct CellBake {
    settings: crate::bake::Settings,
    lamps: Vec<crate::scene::Lamp>,
    sky: std::sync::Arc<dyn Fn(glam::Vec3) -> glam::Vec3 + Send + Sync>,
    moon: Option<(glam::Vec3, glam::Vec3)>,
    /// The base's bake key: a cell's is made from it.
    base: u64,
}

/// A cell's bake: its layout (`bake::Baked` of its own placements, parts and meshes) and its pages, ready to stream.
pub(crate) struct CellBaked {
    layout: crate::bake::Baked,
    file: std::path::PathBuf,
    pages: Vec<crate::page_stream::Page>,
}

/// One cell bakes at a time (each bake takes every core and its neighbors' geometry).
static CELL_BAKING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The keys of the cell bakes made (tests: none is made twice).
#[cfg(test)]
pub(crate) static CELLS_BAKED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// A cell's bake key: the base's (lamps, sky, settings), the layers the map was cooked from, and its and its neighbors' files.
fn cell_bake_key(index: &crate::cache::RegionIndex, cell: usize, bake: &CellBake) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    // Not the files' times: reading a cached file touches it (eviction keeps what is used).
    (CELL_BAKE_VERSION, bake.base, index.layers_key()).hash(&mut h);
    for file in std::iter::once(&index.base).chain(std::iter::once(&index.cells[cell].file)).chain(index.cells[cell].neighbors.iter().map(|&n| &index.cells[n].file)) {
        (file, std::fs::metadata(file).map(|m| m.len()).ok()).hash(&mut h);
    }
    h.finish()
}

/// Changes whenever a cell's bake would differ for the same inputs (with `bake::VERSION`, in the base's key).
const CELL_BAKE_VERSION: u32 = 1;

/// Cell `cell` (`own`) baked against the base and its neighbors so light crosses its borders, from the cache when it can be.
pub(crate) fn bake_cell(index: &crate::cache::RegionIndex, cell: usize, own: &Scene, bake: &CellBake) -> Option<CellBaked> {
    let key = cell_bake_key(index, cell, bake);
    let file = crate::cache::streamed_pages(key).unwrap_or_else(|| std::env::temp_dir().join(format!("usdcam-cell-{key:016x}-{}.pages", std::process::id())));
    let layout = match crate::cache::baked_layout(key) {
        Some(layout) => layout,
        None => {
            let _one = CELL_BAKING.lock().unwrap_or_else(|p| p.into_inner());
            match crate::cache::baked_layout(key) {
                Some(layout) => layout,
                None => {
                    #[cfg(test)]
                    CELLS_BAKED.lock().unwrap_or_else(|p| p.into_inner()).push(key);
                    let started = std::time::Instant::now();
                    let mut merged = crate::scene::Merged::new(own.clone(), 1.0);
                    for other in std::iter::once(index.base.clone()).chain(index.cells[cell].neighbors.iter().map(|&n| index.cells[n].file.clone())) {
                        match crate::cache::cooked(&other) {
                            Some(mut scene) => {
                                // Its lamps are the index's, and its objects (named by the index's ids) are not the bake's.
                                scene.lamps.clear();
                                scene.semantics = Default::default();
                                merged.add(scene, 1.0);
                            }
                            None => tracing::warn!(file = %other.display(), "a cell's neighbor could not be read: its bake goes without it"),
                        }
                    }
                    let around = merged.finish();
                    let light = crate::bake::Light { lamps: &bake.lamps, sky: &*bake.sky, moon: bake.moon };
                    let layout = bake_streamed(&around, &|_| true, &light, &bake.settings, Some((own.placements.len(), own.parts.len())), key, &file);
                    tracing::info!(cell = index.cells[cell].key, seconds = started.elapsed().as_secs_f64(), pages = layout.page_bounds.len(), "baked a cell's light with its neighbors");
                    layout
                }
            }
        }
    };
    let pages = crate::page_stream::read_pages(&file)?;
    Some(CellBaked { layout: crate::bake::Baked { mesh_uvs: truncated(layout.mesh_uvs, own.meshes.len()), mesh_texels: truncated(layout.mesh_texels, own.meshes.len()), ..layout }, file, pages })
}

/// The first `n` of `v`.
fn truncated<T>(mut v: Vec<T>, n: usize) -> Vec<T> {
    v.truncate(n);
    v
}

/// A large map's bake (`bake::Settings::stream_pages`): its layout as cached under `key`, else baked with each page
/// written to `file` ready to upload as soon as it is lit, so the bake holds one page at most.
fn bake_streamed(
    scene: &Scene,
    still: &dyn Fn(Option<usize>) -> bool,
    light: &crate::bake::Light,
    settings: &crate::bake::Settings,
    receivers: Option<(usize, usize)>,
    key: u64,
    file: &std::path::Path,
) -> crate::bake::Baked {
    crate::cache::baked_layout(key).unwrap_or_else(|| {
        let bc6h = BC_TEXTURES.load(std::sync::atomic::Ordering::Relaxed) && settings.page_size % 4 == 0;
        let keep = 2 * settings.slot_lamps as usize;
        let mut writer = crate::page_stream::PagesWriter::create(file);
        let mut sink = |_: u32, texels: Vec<[half::f16; 4]>, slots: Vec<[u8; 2 * crate::bake::MAX_SLOTS]>, bounds: [f32; 4]| {
            let (light, grid, pool) = ready_page(texels, &slots, settings.page_size, bc6h, keep);
            if let Err(error) = writer.as_mut().map_err(|e| std::io::Error::new(e.kind(), e.to_string())).and_then(|w| w.push(&light, &grid, &pool, bounds)) {
                tracing::error!(%error, file = %file.display(), "a baked page could not be written to stream from");
            }
        };
        let mut baked = crate::bake::bake_some(scene, still, light, settings, receivers, Some(&mut sink));
        // A cell's bake keeps the layout of its own placements, parts and meshes (they come first), not its neighbors'.
        if let Some((placements, parts)) = receivers {
            baked.placements.truncate(placements);
            baked.parts.truncate(parts);
        }
        match writer.and_then(|w| w.finish()) {
            Ok(()) => crate::cache::store_bake(key, &baked),
            Err(error) => tracing::error!(%error, file = %file.display(), "the bake's pages could not be written to stream from"),
        }
        baked
    })
}

/// What spawning a scene's geometry goes by: which bodies move or are hidden, the bake lighting still geometry, and
/// which lights still geometry draws shadows for.
struct Spawn<'a> {
    scene: &'a Scene,
    moving: &'a BTreeSet<usize>,
    hidden: &'a BTreeSet<usize>,
    options: &'a Options,
    baked: Option<&'a crate::bake::Baked>,
    /// The lamps lighting it (a large map's cells are lit by the map's, its index's).
    lamps: &'a [crate::scene::Lamp],
    /// Whether the stage's lamps light it.
    lamps_on: bool,
    /// Each material's index among the world's (a cell's materials shared with the base and other cells), None: its own.
    material_at: Option<&'a [usize]>,
    /// Whether a spot lamp drawing a live shadow keeps its still geometry's shadow, drawn once (`still_shadow`).
    keep_still: bool,
    /// Whether any light still geometry could shadow draws a shadow.
    still_casts: bool,
    /// Whether still opaque geometry's shadow is drawn by merged casters (`merged_casters`) instead of by its own entities.
    merge_casters: bool,
    /// How far each lamp reaches (`lamp_reach`).
    reaches: Vec<f32>,
    /// The page streamer's number of each of the bake's pages (`page_stream::PageStreamer::add`); empty when not streamed.
    pages: &'a [usize],
    /// A cell's scene, kept while it is in the world: its casters name its parts' triangles instead of copying them.
    kept: Option<&'a std::sync::Arc<Scene>>,
}

impl Spawn<'_> {
    /// Whether merged casters draw the shadow of still geometry with the scene's material `material` (an opaque one).
    fn merged(&self, material: usize) -> bool {
        self.merge_casters && self.scene.materials.get(material).is_some_and(|m| m.opacity >= 1.0 && !m.opacity_from_texture)
    }

    /// With merged casters the lamps' shadow views draw an opaque moving part themselves (`lamp_depth`): true. Any
    /// other moving part is put on every lamp's layer, so Bevy's shadow pass still draws it (the lamps leave layer 0).
    fn body_lamp_depth(&self, e: &mut EntityWorldMut, material: usize) -> bool {
        if !self.merge_casters || !self.lamps_on {
            return false;
        }
        if self.merged(material) {
            return true;
        }
        e.insert(RenderLayers::layer(0).union(&RenderLayers::from_layers(&(0..self.lamps.len()).map(|i| LAMP_LAYERS + i).collect::<Vec<_>>())));
        false
    }

    fn drawn(&self, body: Option<usize>) -> bool {
        body.is_none_or(|b| !self.hidden.contains(&b))
    }

    fn carried_by(&self, body: Option<usize>) -> Option<usize> {
        body.filter(|b| self.moving.contains(b))
    }

    /// Whether lamp `i`'s shadow of still geometry is the one drawn once (`still_shadow`), not its live shadow's.
    fn kept(&self, i: usize) -> bool {
        self.keep_still && crate::still_shadow::StillCasters::keeps(self.lamps, i)
    }

    /// Material `m` of its scene among the world's.
    fn material(&self, m: usize) -> usize {
        self.material_at.map_or(m, |at| at[m])
    }

    /// The bake's page size, texels (1 without a bake).
    fn page_size(&self) -> f32 {
        self.baked.map_or(1, |b| b.page_size) as f32
    }

    /// A layout's uv (in [0, 1]) as texels from the instance's corner (every instance of a mesh is as many texels).
    fn in_texels(&self, uvs: &[[f32; 2]], slot: &crate::bake::Slot) -> Vec<[f32; 2]> {
        let page_size = self.page_size();
        let (w, h) = ((slot.rect[2] - slot.rect[0]) * page_size, (slot.rect[3] - slot.rect[1]) * page_size);
        uvs.iter().map(|uv| [uv[0] * w, uv[1] * h]).collect()
    }

    /// Which lamps' shadows a still mesh casts (see `STILL_LAYER`): only when lamps cast shadows at all. Baked, it
    /// casts them for the lamps nearest the camera, whose live shadow stands in for the bake's (a shadowmask).
    fn still_layers(&self, (center, radius): (glam::Vec3, f32)) -> Option<RenderLayers> {
        if !self.lamps_on || self.options.grade.night.lamp_shadows == 0 {
            return None;
        }
        let mut layers = RenderLayers::layer(STILL_LAYER);
        // With merged casters every still caster's lamp shadow is in the lamps' kept pictures (`lamp_depth`).
        if self.merge_casters {
            return Some(layers);
        }
        // Baked, a lamp's live shadow reaches lampShadowRange from it (the bake's shadow beyond): only what lies
        // within casts it.
        let range = if self.baked.is_some() { self.options.grade.night.lamp_shadow_range } else { f32::INFINITY };
        for (i, l) in self.lamps.iter().enumerate() {
            if self.reaches[i] > 0.0 && !self.kept(i) && lit_by(l, self.reaches[i], center, radius) && center.distance(l.position) - radius < range {
                layers = layers.with(LAMP_LAYERS + i);
            }
        }
        Some(layers)
    }
}

/// What spawning a scene's geometry made, for what is built over it: the entities moving bodies carry, the still
/// shadows' casters, and where each still mesh is drawn (for geometry streaming and the draw distance's cells).
#[derive(Default)]
struct Spawned {
    carried: Vec<Carried>,
    casters: Vec<crate::still_shadow::Caster>,
    /// Each still mesh, its entities and a bounding sphere each.
    still_meshes: HashMap<AssetId<Mesh>, (Handle<Mesh>, Vec<Entity>, Vec<(glam::Vec3, f32)>)>,
    /// Each still entity and its bounding sphere.
    still_spheres: Vec<(Entity, (glam::Vec3, f32))>,
    /// Every entity spawned.
    entities: Vec<Entity>,
}

/// A vertex's position and uv, as a still shadow's caster keeps them.
fn caster_corners(vertices: &mut dyn Iterator<Item = &Vertex>) -> Vec<[f32; 5]> {
    vertices.map(|v| [v.position[0], v.position[1], v.position[2], v.uv[0], v.uv[1]]).collect()
}

/// A baked instance's tag: its page and its texels' corner there (see `render::BAKED_TAG`); streamed (`page_stream`),
/// its page's slot now (or lit live while out).
fn tag(e: &mut EntityWorldMut, slot: &crate::bake::Slot, page_size: f32, streamer: Option<(&mut crate::page_stream::PageStreamer, &[usize])>) {
    let (x, y) = ((slot.rect[0] * page_size).round() as u32, (slot.rect[1] * page_size).round() as u32);
    let exponent = (i32::from(slot.scale_exponent) + 4).clamp(0, 7) as u32;
    let rest = x << 4 | y << 16 | exponent << 28;
    match streamer {
        Some((streamer, numbers)) => {
            let tag = numbers.get(slot.page as usize).map_or(0, |&n| streamer.instance(n, e.id(), rest));
            e.insert(bevy::mesh::MeshTag::new(tag));
        }
        None => {
            e.insert(bevy::mesh::MeshTag::new(crate::render::BAKED_TAG | slot.page | rest));
        }
    }
}

/// A level of detail per group of `scene` (`Scene::lods`), its levels' entities still to come.
fn lod_groups(scene: &Scene) -> Vec<Lod> {
    scene
        .lods
        .iter()
        .map(|g| Lod { center: g.center, radius: g.radius, levels: g.levels, body: g.body, level: None, entities: Vec::new(), cell: None })
        .collect()
}

/// A part's mesh as `spawn_parts` draws it, made before it is spawned (off the drawing thread for a streamed cell).
pub(crate) struct PartMesh {
    mesh: Mesh,
    /// Its scene's material.
    material: usize,
    body: Option<usize>,
    ao: bool,
    /// Its triangles' bounding sphere.
    sphere: (glam::Vec3, f32),
    slot: Option<crate::bake::Slot>,
    casts: bool,
    lod: Option<(u32, u8)>,
}

/// `spawn.scene`'s parts as meshes (hidden bodies' left out), each once: a lightmapped part as its baked tiles, and
/// the rest of it lit live; the still shadows' casters they make into `casters`.
fn part_meshes(spawn: &Spawn, casters: &mut Vec<crate::still_shadow::Caster>) -> Vec<PartMesh> {
    let scene = spawn.scene;
    // Each part on its own thread, its meshes and casters then joined in order.
    use rayon::prelude::*;
    let made: Vec<(Vec<PartMesh>, Vec<crate::still_shadow::Caster>)> = scene.parts.par_iter().enumerate().map(|(i, part)| {
        let (mut part_meshes, mut casters) = (Vec::new(), Vec::new());
        let m = &scene.materials[part.material];
        if !spawn.drawn(part.body) || part.vertices.is_empty() || m.opacity <= 0.0 {
            return (part_meshes, casters);
        }
        let tiles = spawn.baked.map_or(&[][..], |b| &b.parts[i][..]);
        // Per triangle: whether its gprim casts no shadow (`Scene::shadowless`).
        let shadowless: Vec<bool> = part.prims.iter().flat_map(|(path, n)| std::iter::repeat_n(scene.shadowless.contains(path), *n as usize / 3)).collect();
        let casts = |mut triangles: &mut dyn Iterator<Item = usize>| Iterator::any(&mut triangles, |t| !shadowless.get(t).copied().unwrap_or(false));
        let mut covered = vec![false; part.vertices.len() / 3];
        for tile in tiles {
            let soup: Vec<Vertex> = tile.triangles.iter().flat_map(|&t| part.vertices[3 * t as usize..3 * t as usize + 3].iter().copied()).collect();
            for &t in &tile.triangles {
                covered[t as usize] = true;
            }
            let mesh = mesh_of(&soup, m.normal_map.is_some(), m.vertex_color, Some(&spawn.in_texels(&tile.uvs, &tile.slot)));
            let sphere = bounding_sphere(corners_of(&soup), glam::Mat4::IDENTITY);
            let tile_casts = casts(&mut tile.triangles.iter().map(|&t| t as usize));
            if spawn.keep_still && tile_casts && spawn.carried_by(part.body).is_none() {
                let (center, radius) = sphere;
                let corners = match spawn.kept {
                    Some(kept) => crate::still_shadow::Corners::Part { scene: kept.clone(), part: i, triangles: std::sync::Arc::new(tile.triangles.clone()) },
                    None => crate::still_shadow::Corners::Own(std::sync::Arc::new(caster_corners(&mut soup.iter()))),
                };
                casters.push(crate::still_shadow::Caster { material: part.material, center, radius, corners });
            }
            part_meshes.push(PartMesh { mesh, material: part.material, body: part.body, ao: false, sphere, slot: Some(tile.slot), casts: tile_casts, lod: part.lod });
        }
        let rest: Vec<Vertex> = part.vertices.chunks_exact(3).zip(&covered).filter(|(_, c)| !**c).flat_map(|(t, _)| t.iter().copied()).collect();
        if !rest.is_empty() {
            let mesh = mesh_of(&rest, m.normal_map.is_some(), m.vertex_color, None);
            let ao = mesh.contains_attribute(Mesh::ATTRIBUTE_UV_1);
            let sphere = bounding_sphere(corners_of(&rest), glam::Mat4::IDENTITY);
            let rest_casts = casts(&mut covered.iter().enumerate().filter(|(_, c)| !**c).map(|(t, _)| t));
            if spawn.keep_still && rest_casts && spawn.carried_by(part.body).is_none() {
                let (center, radius) = sphere;
                let corners = match spawn.kept {
                    Some(kept) => crate::still_shadow::Corners::Part { scene: kept.clone(), part: i, triangles: std::sync::Arc::new(covered.iter().enumerate().filter(|(_, c)| !**c).map(|(t, _)| t as u32).collect()) },
                    None => crate::still_shadow::Corners::Own(std::sync::Arc::new(caster_corners(&mut rest.iter()))),
                };
                casters.push(crate::still_shadow::Caster { material: part.material, center, radius, corners });
            }
            part_meshes.push(PartMesh { mesh, material: part.material, body: part.body, ao, sphere, slot: None, casts: rest_casts, lod: part.lod });
        }
        (part_meshes, casters)
    }).collect();
    let mut part_meshes = Vec::new();
    for (meshes, made_casters) in made {
        part_meshes.extend(meshes);
        casters.extend(made_casters);
    }
    part_meshes
}

/// Spawns a scene's part meshes (`part_meshes`). A part with a level of detail joins its group in `lods` (the scene's
/// own groups), hidden until its level is chosen.
/// Still opaque geometry's shadow casters (`Spawn::merged`) merged into one mesh per cell of the ground
/// (`Look::caster_cell`), its finest level of detail, triangles of gprims that cast no shadow left out. Each is on
/// `CASTER_LAYER`: the sun's shadow draws them, no camera does. Lamps take them from their kept pictures
/// (`lamp_depth`), drawn once from the cells returned.
fn merged_casters(world: &mut World, spawn: &Spawn) -> crate::lamp_depth::Cells {
    let lamps = caster_cells(spawn, 0);
    // The sun's casters (drawn into every cascade each frame) may take a coarser level (`Look::sun_caster_level`).
    let sun_level = spawn.options.sun_caster_level;
    let sun = if sun_level == 0 { None } else { Some(caster_cells(spawn, sun_level)) };
    let material = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial { unlit: true, double_sided: true, cull_mode: None, ..default() });
    let (mut meshes, mut triangles) = (0, 0);
    for (_, _, positions) in sun.as_ref().unwrap_or(&lamps) {
        triangles += positions.len() / 3;
        meshes += 1;
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD);
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions.clone());
        let handle = world.resource_mut::<Assets<Mesh>>().add(mesh);
        world.spawn((Mesh3d(handle), MeshMaterial3d(material.clone()), Transform::IDENTITY, Visibility::Visible, RenderLayers::layer(CASTER_LAYER)));
    }
    tracing::debug!(meshes, triangles, lamp_triangles = lamps.iter().map(|c| c.2.len() / 3).sum::<usize>(), "still shadow casters merged");
    crate::lamp_depth::Cells(lamps)
}

/// The merged still casters by cell: each cell's bounds and triangles, each lod group at `level` (its coarsest when
/// it has fewer).
fn caster_cells(spawn: &Spawn, level: u8) -> Vec<(Vec3, Vec3, Vec<[f32; 3]>)> {
    let scene = spawn.scene;
    let size = spawn.options.caster_cell.max(1.0);
    let cell_of = |c: glam::Vec3| ((c.x / size).floor() as i32, (c.y / size).floor() as i32);
    let at_level = |lod: Option<(u32, u8)>| lod.is_none_or(|(g, l)| l == level.min(scene.lods.get(g as usize).map_or(1, |g| g.levels).saturating_sub(1)));
    let mut cells: HashMap<(i32, i32), Vec<[f32; 3]>> = HashMap::new();
    let mut add = |positions: &mut dyn Iterator<Item = glam::Vec3>, sphere: (glam::Vec3, f32)| {
        cells.entry(cell_of(sphere.0)).or_default().extend(positions.map(|p| p.to_array()));
    };
    for part in &scene.parts {
        if !spawn.drawn(part.body) || spawn.carried_by(part.body).is_some() || part.vertices.is_empty() || !spawn.merged(part.material) || !at_level(part.lod) {
            continue;
        }
        // Per triangle, whether its gprim casts a shadow.
        let casts: Vec<bool> = part.prims.iter().flat_map(|(path, n)| std::iter::repeat_n(!scene.shadowless.contains(path), *n as usize / 3)).collect();
        let kept: Vec<glam::Vec3> = part.vertices.chunks_exact(3).enumerate().filter(|(t, _)| casts.get(*t).copied().unwrap_or(true)).flat_map(|(_, tri)| tri.iter().map(|v| glam::Vec3::from_array(v.position))).collect();
        if kept.is_empty() {
            continue;
        }
        let (low, high) = bounds_of(kept.iter().map(|v| v.to_array()));
        add(&mut kept.iter().copied(), ((low + high) / 2.0, (high - low).length() / 2.0));
    }
    for p in &scene.placements {
        if !spawn.drawn(p.body) || spawn.carried_by(p.body).is_some() || !spawn.merged(p.material) || scene.shadowless.contains(&p.prim) || !at_level(p.lod) {
            continue;
        }
        let mesh = &scene.meshes[p.mesh];
        if mesh.vertices.is_empty() {
            continue;
        }
        let sphere = sphere_of_box(bounds_of(corners_of(&mesh.vertices)), p.transform);
        add(&mut mesh.vertices.iter().map(|v| p.transform.transform_point3(glam::Vec3::from_array(v.position))), sphere);
    }
    cells
        .into_values()
        .map(|positions| {
            let (low, high) = bounds_of(positions.iter().copied());
            (Vec3::from_array(low.to_array()), Vec3::from_array(high.to_array()), positions)
        })
        .collect()
}

/// The still casters that are not opaque (the ones merged casters leave out), by material, each cell's triangles
/// at the finest lod level with their texture coordinates, for the lamps' kept pictures (`lamp_depth::AlphaCells`).
fn alpha_caster_cells(spawn: &Spawn, standards: &[StandardMaterial]) -> crate::lamp_depth::AlphaCells {
    let scene = spawn.scene;
    let size = spawn.options.caster_cell.max(1.0);
    let cell_of = |c: glam::Vec3| ((c.x / size).floor() as i32, (c.y / size).floor() as i32);
    let at_level = |lod: Option<(u32, u8)>| lod.is_none_or(|(_, l)| l == 0);
    let casts = |material: usize| !spawn.merged(material) && scene.materials.get(material).is_some_and(|m| m.opacity > 0.0);
    let mut groups: HashMap<usize, HashMap<(i32, i32), Vec<[f32; 5]>>> = HashMap::new();
    let mut add = |material: usize, vertices: &mut dyn Iterator<Item = (glam::Vec3, [f32; 2])>, center: glam::Vec3| {
        groups.entry(spawn.material(material)).or_default().entry(cell_of(center)).or_default().extend(vertices.map(|(p, uv)| [p.x, p.y, p.z, uv[0], 1.0 - uv[1]]));
    };
    for part in &scene.parts {
        if !spawn.drawn(part.body) || spawn.carried_by(part.body).is_some() || part.vertices.is_empty() || !casts(part.material) || !at_level(part.lod) {
            continue;
        }
        let shadowed: Vec<bool> = part.prims.iter().flat_map(|(path, n)| std::iter::repeat_n(!scene.shadowless.contains(path), *n as usize / 3)).collect();
        let kept: Vec<(glam::Vec3, [f32; 2])> = part.vertices.chunks_exact(3).enumerate().filter(|(t, _)| shadowed.get(*t).copied().unwrap_or(true)).flat_map(|(_, tri)| tri.iter().map(|v| (glam::Vec3::from_array(v.position), v.uv))).collect();
        if kept.is_empty() {
            continue;
        }
        let (low, high) = bounds_of(kept.iter().map(|v| v.0.to_array()));
        add(part.material, &mut kept.into_iter(), (low + high) / 2.0);
    }
    for p in &scene.placements {
        if !spawn.drawn(p.body) || spawn.carried_by(p.body).is_some() || !casts(p.material) || scene.shadowless.contains(&p.prim) || !at_level(p.lod) {
            continue;
        }
        let mesh = &scene.meshes[p.mesh];
        if mesh.vertices.is_empty() {
            continue;
        }
        let (center, _) = sphere_of_box(bounds_of(corners_of(&mesh.vertices)), p.transform);
        add(p.material, &mut mesh.vertices.iter().map(|v| (p.transform.transform_point3(glam::Vec3::from_array(v.position)), v.uv)), center);
    }
    let (mut materials, mut triangles) = (0, 0);
    let groups = groups
        .into_iter()
        .filter_map(|(material, cells)| {
            let standard = standards.get(material)?;
            materials += 1;
            let cells = cells
                .into_values()
                .map(|vertices| {
                    triangles += vertices.len() / 3;
                    let (low, high) = bounds_of(vertices.iter().map(|v| [v[0], v[1], v[2]]));
                    (Vec3::from_array(low.to_array()), Vec3::from_array(high.to_array()), vertices)
                })
                .collect();
            Some((caster_look(standard), cells))
        })
        .collect();
    tracing::debug!(materials, triangles, "still shadow casters that are not opaque kept for the lamps");
    crate::lamp_depth::AlphaCells(groups)
}

/// A mesh's vertices and indices hashed (every attribute's bytes), to find meshes that are the same; None for one
/// without triangles.
fn mesh_digest(mesh: &Mesh) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let mut vertices = 0;
    for (attribute, values) in mesh.attributes() {
        attribute.id.hash(&mut h);
        values.get_bytes().hash(&mut h);
        vertices = vertices.max(values.len());
    }
    match mesh.indices() {
        Some(Indices::U16(i)) => i.hash(&mut h),
        Some(Indices::U32(i)) => i.hash(&mut h),
        None => 0u8.hash(&mut h),
    }
    (vertices > 0).then(|| h.finish())
}

fn spawn_parts(world: &mut World, spawn: &Spawn, materials: &mut Materials, mut streamer: Option<&mut crate::page_stream::PageStreamer>, lods: &mut [Lod], spawned: &mut Spawned, mut meshes: Vec<PartMesh>) {
    // Every mesh handed to Bevy first, then an entity each. Parts whose meshes are the same (a crowd's people, each
    // part in its own body's frame) share one, so Bevy draws them as instances of it, one draw for all of them.
    let handles: Vec<Handle<Mesh>> = {
        let mut same: HashMap<u64, Handle<Mesh>> = HashMap::new();
        let mut assets = world.resource_mut::<Assets<Mesh>>();
        meshes
            .iter_mut()
            .map(|m| {
                let mesh = std::mem::replace(&mut m.mesh, Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD));
                match mesh_digest(&mesh) {
                    Some(key) => same.entry(key).or_insert_with(|| assets.add(mesh)).clone(),
                    None => assets.add(mesh),
                }
            })
            .collect()
    };
    let mut part_lods: Vec<((u32, u8), Entity)> = Vec::new();
    for (mesh_handle, PartMesh { material, body, ao, sphere, slot, casts, lod, .. }) in handles.into_iter().zip(meshes) {
        let handle = materials.get(world, spawn.material(material), ao, spawn.carried_by(body).is_none());
        let still_sphere = spawn.carried_by(body).is_none().then_some(sphere);
        let mut e = world.spawn((Mesh3d(mesh_handle.clone()), Transform::IDENTITY));
        spawned.entities.push(e.id());
        if let Some(sphere) = still_sphere {
            let entry = spawned.still_meshes.entry(mesh_handle.id()).or_insert_with(|| (mesh_handle.clone(), Vec::new(), Vec::new()));
            entry.1.push(e.id());
            entry.2.push(sphere);
            spawned.still_spheres.push((e.id(), sphere));
        }
        handle.insert(&mut e);
        if let Some(lod) = lod {
            // Shown once its level is chosen (on the first frame).
            e.insert(Visibility::Hidden);
            part_lods.push((lod, e.id()));
        }
        if let Some(b) = spawn.carried_by(body) {
            let lamp_depth = spawn.body_lamp_depth(&mut e, material);
            spawned.carried.push(Carried { body: b, entity: e.id(), local: Mat4::IDENTITY, lamp_depth });
        } else {
            // Sized by its own triangles (a baked tile's ~32 m), not its whole part's, which can span the street.
            if let Some(layers) = spawn.still_layers(sphere) {
                e.insert(layers);
            }
            if !spawn.still_casts || !casts || spawn.merged(material) {
                // Nothing it would shadow draws a shadow, or it casts none, or merged casters draw its shadow: not a
                // caster, and culled to the cameras on the GPU (Bevy's GPU preprocessing), instead of tested on the CPU
                // against every view each frame.
                e.insert((NotShadowCaster, NoCpuCulling));
            }
            if let (Some(slot), true) = (&slot, spawn.baked.is_some()) {
                tag(&mut e, slot, spawn.page_size(), streamer.as_deref_mut().map(|s| (s, spawn.pages)));
            }
        }
    }
    for ((group, level), entity) in part_lods {
        if let Some(g) = lods.get_mut(group as usize) {
            let at = usize::from(level);
            if g.entities.len() <= at {
                g.entities.resize(at + 1, Vec::new());
            }
            g.entities[at].push(entity);
        }
    }
}

/// A shared mesh as `spawn_placements` draws it, made before it is spawned: lit live, and lightmapped when a still
/// instance of it is baked; with what it is known by among a large map's cells (`scene::vertices_key`, and whether it
/// carries tangents and colors).
pub(crate) struct SharedMesh {
    key: (u64, bool, bool),
    live: Mesh,
    ao: bool,
    lit: Option<Mesh>,
}

/// Each of `spawn.scene`'s shared meshes as Bevy's (`SharedMesh`).
fn shared_meshes(spawn: &Spawn) -> Vec<SharedMesh> {
    let scene = spawn.scene;
    let (mut tangents, mut colors) = (vec![false; scene.meshes.len()], vec![false; scene.meshes.len()]);
    for p in &scene.placements {
        tangents[p.mesh] |= scene.materials[p.material].normal_map.is_some();
        colors[p.mesh] |= scene.materials[p.material].vertex_color;
    }
    // Each mesh on its own thread (a stage's ~1 s on one).
    use rayon::prelude::*;
    (0..scene.meshes.len())
        .into_par_iter()
        .map(|i| {
            let m = &scene.meshes[i];
            let live = mesh_of(&m.vertices, tangents[i], colors[i], None);
            let ao = live.contains_attribute(Mesh::ATTRIBUTE_UV_1);
            let lit = spawn.baked.and_then(|b| Some((b.mesh_uvs[i].as_deref()?, b.mesh_texels[i]?))).map(|(uvs, [w, h])| {
                let texels: Vec<[f32; 2]> = uvs.iter().map(|uv| [uv[0] * w, uv[1] * h]).collect();
                mesh_of(&m.vertices, tangents[i], colors[i], Some(&texels))
            });
            SharedMesh { key: (crate::scene::vertices_key(m), tangents[i], colors[i]), live, ao, lit }
        })
        .collect()
}

/// Spawns an entity per placement of `spawn.scene` (hidden bodies' left out; Bevy batches them), drawing its shared
/// mesh's handle in `shared` (lit live, and whether it reads its ambient occlusion) or `shared_lit` (lightmapped). A
/// placement with a level of detail joins its group in `lods` (the scene's own groups), hidden until its level is chosen.
#[allow(clippy::too_many_arguments)]
fn spawn_placements(
    world: &mut World,
    spawn: &Spawn,
    materials: &mut Materials,
    mut streamer: Option<&mut crate::page_stream::PageStreamer>,
    lods: &mut [Lod],
    spawned: &mut Spawned,
    shared: &[(Handle<Mesh>, bool)],
    shared_lit: &[Option<Handle<Mesh>>],
) {
    let scene = spawn.scene;
    // Each shared mesh's box once (its placements' spheres are made from it, not from its vertices each).
    use rayon::prelude::*;
    let boxes: Vec<(glam::Vec3, glam::Vec3)> = scene.meshes.par_iter().map(|m| bounds_of(corners_of(&m.vertices))).collect();
    for (index, p) in scene.placements.iter().enumerate().filter(|(_, p)| spawn.drawn(p.body) && scene.materials[p.material].opacity > 0.0) {
        let local = mat4(p.transform);
        let slot = spawn.baked.and_then(|b| b.placements[index].as_ref()).filter(|_| spawn.carried_by(p.body).is_none());
        let (mesh, ao) = match (slot, &shared_lit[p.mesh]) {
            (Some(_), Some(lit)) => (lit.clone(), false),
            _ => shared[p.mesh].clone(),
        };
        let handle = materials.get(world, spawn.material(p.material), ao, spawn.carried_by(p.body).is_none());
        let still_sphere = spawn.carried_by(p.body).is_none().then(|| sphere_of_box(boxes[p.mesh], p.transform));
        let mesh_handle = mesh.clone();
        let mut e = world.spawn((Mesh3d(mesh), Transform::from_matrix(local)));
        spawned.entities.push(e.id());
        if let Some(sphere) = still_sphere {
            let entry = spawned.still_meshes.entry(mesh_handle.id()).or_insert_with(|| (mesh_handle.clone(), Vec::new(), Vec::new()));
            entry.1.push(e.id());
            entry.2.push(sphere);
            spawned.still_spheres.push((e.id(), sphere));
        }
        handle.insert(&mut e);
        if let Some(b) = spawn.carried_by(p.body) {
            let lamp_depth = spawn.body_lamp_depth(&mut e, p.material);
            spawned.carried.push(Carried { body: b, entity: e.id(), local, lamp_depth });
        } else {
            if let Some(layers) = still_sphere.and_then(|sphere| spawn.still_layers(sphere)) {
                e.insert(layers);
            }
            // Its finest level only (as the bake): a coarser one is hidden while that one is drawn.
            if spawn.keep_still && !scene.shadowless.contains(&p.prim) && p.lod.is_none_or(|(_, level)| level == 0) {
                let (center, radius) = sphere_of_box(boxes[p.mesh], p.transform);
                spawned.casters.push(crate::still_shadow::Caster { material: p.material, center, radius, corners: crate::still_shadow::Corners::Placed { mesh: p.mesh, transform: p.transform } });
            }
            if !spawn.still_casts || scene.shadowless.contains(&p.prim) || spawn.merged(p.material) {
                // Nothing it would shadow draws a shadow, or it casts none, or merged casters draw its shadow: not a
                // caster, and culled to the cameras on the GPU (Bevy's GPU preprocessing), instead of tested on the CPU
                // against every view each frame.
                e.insert((NotShadowCaster, NoCpuCulling));
            }
            if let (Some(slot), Some(_)) = (slot, &shared_lit[p.mesh]) {
                tag(&mut e, slot, spawn.page_size(), streamer.as_deref_mut().map(|s| (s, spawn.pages)));
            }
        }
        if let Some((group, level)) = p.lod {
            if let Some(g) = lods.get_mut(group as usize) {
                let at = usize::from(level);
                if g.entities.len() <= at {
                    g.entities.resize(at + 1, Vec::new());
                }
                g.entities[at].push(e.id());
                // Shown once its level is chosen (on the first frame).
                e.insert(Visibility::Hidden);
            }
        }
    }
}

/// Images, materials and meshes of `scene`, then an entity per part and placement (hidden bodies left out), and its lights.
pub(crate) fn build(
    world: &mut World,
    scene: &Scene,
    moving: &BTreeSet<usize>,
    hidden: &BTreeSet<usize>,
    options: &Options,
) -> Built {
    // The meshes' and parts' digests (`bake::Digests`, for the cache's bake and mesh keys) made while the textures decode.
    let ((wanted, decoded), early_digests) = rayon::join(|| decode_textures(&scene.materials), || crate::cache::directory().map(|_| crate::bake::Digests::of(scene)));
    // Handed to Bevy a batch at a time before the first frame (`render::Engine::stage`), not all at once: each goes up
    // from a staging copy as large as itself.
    // Streamed (`stream`), a texture goes up at its coarsest level and the first frame reads the levels it sees.
    // Streamed only when every streamable texture at full size would take more than the look allows unstreamed.
    let full_bytes: usize = decoded.iter().flatten().filter_map(|(_, file)| file.as_ref().map(|f| f.bytes_from(0))).sum();
    let streaming = options.memory.texture_streaming
        && std::env::var("USDCAM_TEXTURE_STREAMING").map_or(true, |v| v != "0")
        && full_bytes > crate::look::Memory::bytes(options.memory.stream_textures_above_megabytes);
    if options.memory.texture_streaming && !streaming {
        tracing::info!(megabytes = full_bytes >> 20, "every texture kept at full size (under the look's streaming threshold)");
    }
    let mut images: HashMap<Wanted, Handle<Image>> = HashMap::new();
    let mut staged: Vec<(Handle<Image>, Image)> = Vec::new();
    let mut streamed: Vec<(Wanted, Handle<Image>, crate::stream::File)> = Vec::new();
    {
        let assets = world.resource::<Assets<Image>>();
        for (w, img) in wanted.iter().zip(decoded) {
            match img {
                Some((img, file)) => {
                    let handle = assets.reserve_handle();
                    images.insert(w.clone(), handle.clone());
                    match file.filter(|_| streaming) {
                        Some(file) => {
                            let coarsest = file.coarsest();
                            staged.push((handle.clone(), file.from_chain(coarsest, img.data.as_deref().unwrap_or_default())));
                            streamed.push((w.clone(), handle, file));
                        }
                        None => staged.push((handle, img)),
                    }
                }
                None => tracing::warn!(?w, "a texture that does not decode is left out"),
            }
        }
    }

    // Materials.
    let standards: Vec<StandardMaterial> = scene.materials.iter().map(|m| standard_of(m, &images, options)).collect();
    // Each streamed texture's materials, and where those are drawn.
    // Each texture as a large map's cells find it (`Live`): its image, or its index among the streamed.
    let mut textures: HashMap<Wanted, Texture> = images.iter().map(|(w, h)| (w.clone(), Texture { users: 0, source: Source::Image(h.clone()) })).collect();
    for (i, (w, _, _)) in streamed.iter().enumerate() {
        textures.insert(w.clone(), Texture { users: 0, source: Source::Streamed(i) });
    }
    let material_textures: Vec<Vec<Wanted>> = scene.materials.iter().map(|m| wants(m).into_iter().filter(|w| textures.contains_key(w)).collect()).collect();
    for w in material_textures.iter().flatten() {
        if let Some(t) = textures.get_mut(w) {
            t.users += 1;
        }
    }
    let stream = (!streamed.is_empty()).then(|| {
        let by_material: Vec<Vec<Wanted>> = scene.materials.iter().map(wants).collect();
        let textures = streamed
            .into_iter()
            .map(|(w, handle, file)| {
                let materials = (0..by_material.len()).filter(|&m| by_material[m].contains(&w)).collect();
                crate::stream::Streamed { handle, file, materials }
            })
            .collect();
        crate::stream::Streamer::new(textures, crate::stream::uses(scene, &|b: Option<usize>| b.is_none_or(|b| !hidden.contains(&b)), &options.memory), options.memory.texture_budget_megabytes)
    });
    let mut materials = Materials { standards, contact: options.grade.occlusion.contact, contact_near: options.contact_near, specular_aa: options.specular_aa, made: HashMap::new(), lightmap: None };
    let drawn = |body: Option<usize>| body.is_none_or(|b| !hidden.contains(&b));
    let carried_by = |body: Option<usize>| body.filter(|b| moving.contains(b));

    let lamps_on = options.lamps && !scene.lamps.is_empty();
    let lit_by_stage = scene.sun.is_some() || !scene.fill_suns.is_empty() || scene.dome.is_some() || lamps_on;
    let headlight_on = options.headlight.unwrap_or(!lit_by_stage);
    let still = |body: Option<usize>| drawn(body) && carried_by(body).is_none();
    // The look's bake: still geometry's light from the lamps and the sky, as the live lights below would give it.
    // A streamed bake's pages ready to upload, on disk (`page_stream::PagesWriter`).
    let mut pages_file: Option<std::path::PathBuf> = None;
    let mut bake_key: Option<u64> = None;
    // A large map's cells each bake their own (`bake_cell`), their pages streamed with the base's.
    let mut cell_bake: Option<CellBake> = None;
    // The bake's textures as packed on an earlier start (`cache::ReadyLightmap`), and what they were packed with.
    let mut ready: Option<crate::cache::ReadyLightmap> = None;
    let keep = 2 * options.grade.bake_lamps_per_texel.clamp(1, crate::bake::MAX_SLOTS as u32) as usize;
    let ready_how = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (READY_VERSION, BC_TEXTURES.load(std::sync::atomic::Ordering::Relaxed), keep, SLOT_TILE, SLOT_POOL_ACROSS).hash(&mut h);
        h.finish()
    };
    // The dome's texture, opened once for the bake and the sky (~0.1 s each).
    let sky_texture = crate::sky::SkyTexture::open(scene).map(std::sync::Arc::new);
    // Each mesh's and part's vertices hashed once, on every core, for the bake's key and the meshes' (`bake::Digests`).
    let digests: std::cell::OnceCell<crate::bake::Digests> = std::cell::OnceCell::new();
    if let Some(made) = early_digests {
        let _ = digests.set(made);
    }
    let digests_of = || digests.get_or_init(|| crate::bake::Digests::of(scene));
    let mut baked: Option<crate::bake::Baked> = (options.grade.bake && !headlight_on).then(|| {
        let started = std::time::Instant::now();
        let sky = bake_sky(sky_texture.clone(), scene, options);
        let lamps: &[crate::scene::Lamp] = if lamps_on { &scene.lamps } else { &[] };
        let mut settings = bake_settings(options);
        // A large map's bakes streamed in pages half as wide: four times the slots, so the cells near the cameras fit.
        if options.partition.is_some() {
            settings.stream_pages = true;
            settings.page_size = settings.page_size.min(2048);
        }
        // moonShadows 3: the moon's light and still geometry's shadow of it baked too, in a slot where it is the brightest.
        let moon = scene.sun.as_ref().filter(|s| s.shadows && options.grade.night.moon_shadows == 3).map(|s| (s.direction.normalize_or(glam::Vec3::NEG_Z), s.irradiance));
        let light = crate::bake::Light { lamps, sky: &*sky, moon };
        // Found by its quick key when an earlier start found it (`bake::quick_key`), not by hashing every vertex.
        let key = match crate::cache::directory() {
            Some(_) => {
                let quick = crate::bake::quick_key(scene, &still, &light, &settings, digests_of());
                crate::cache::bake_key(quick).unwrap_or_else(|| {
                    let key = crate::bake::key(scene, &still, &light, &settings);
                    crate::cache::store_bake_key(quick, key);
                    key
                })
            }
            None => crate::bake::key(scene, &still, &light, &settings),
        };
        bake_key = Some(key);
        if options.partition.is_some() {
            cell_bake = Some(CellBake { settings, lamps: lamps.to_vec(), sky: sky.clone(), moon, base: key });
        }
        // Streamed, a bake whose pages are on disk already is read without them (a large map's are gigabytes).
        let baked = if settings.stream_pages {
            let file = crate::cache::streamed_pages(key).unwrap_or_else(|| std::env::temp_dir().join(format!("usdcam-{key:016x}-{}.pages", std::process::id())));
            pages_file = Some(file.clone());
            bake_streamed(scene, &still, &light, &settings, None, key, &file)
        } else if let Some((layout, packed)) = crate::cache::ready_lightmap(key, ready_how) {
            // Its textures packed on an earlier start: its pages and slots are not read at all.
            ready = Some(packed);
            layout
        } else {
            crate::cache::baked(key, || crate::bake::bake(scene, &still, &light, &settings))
        };
        // USDCAM_BAKE_USDA=<file>: the bake's marks as a layer to sublayer over the stage (`bake::marks_usda`).
        if let Some(file) = std::env::var_os("USDCAM_BAKE_USDA") {
            if let Err(error) = std::fs::write(&file, crate::bake::marks_usda(scene, &baked, key, &settings, lamps)) {
                tracing::warn!(%error, "the bake's marks could not be written");
            }
        }
        tracing::info!(seconds = started.elapsed().as_secs_f64(), pages = baked.pages.len().max(baked.page_bounds.len()), "baked the still geometry's light");
        baked
    });
    // The bake's pages as one texture, a grid of them (four across at most), Rgb9e5.
    // The bake's pages and slots go to the textures and are let go as soon as they are packed (a street's are
    // gigabytes): only its layout stays.
    let mut uploads: Vec<Upload> = Vec::new();
    let mut pages = baked.as_mut().map_or_else(Vec::new, |b| std::mem::take(&mut b.pages));
    let mut slot_pages = baked.as_mut().map_or_else(Vec::new, |b| std::mem::take(&mut b.slots));
    let page_size = baked.as_ref().map_or(0, |b| b.page_size);
    // A bake past the atlas (`bake::Settings::stream_pages`): its pages streamed into the atlas's slots (`page_stream`).
    let mut page_streamer: Option<crate::page_stream::PageStreamer> = None;
    let page_bounds = baked.as_ref().map(|b| b.page_bounds.clone()).unwrap_or_default();
    // Read without its pages (`cache::baked_layout`), a streamed bake's count is its bounds'.
    let page_count = ready.as_ref().map_or(if pages.is_empty() { page_bounds.len() } else { pages.len() }, |r| r.pages as usize);
    // A large map's cells bring pages of their own: the atlas is made even when its base bakes none.
    materials.lightmap = (page_count > 0 || cell_bake.is_some()).then(|| {
        let (size, count) = (page_size, page_count as u32);
        let across = count.clamp(1, 4);
        let down = count.div_ceil(across);
        let width = across * size;
        // BC6H where the GPU takes block-compressed textures: a byte a texel against Rgb9e5's four (a street's atlas
        // was ~1 GB of its ~3 GB), as games keep their light maps; its error on light is a few percent at most.
        let bc6h = BC_TEXTURES.load(std::sync::atomic::Ordering::Relaxed) && size % 4 == 0;
        if let Some(file) = pages_file.clone() {
            let list = crate::page_stream::read_pages(&file).unwrap_or_default();
            tracing::info!(pages = list.len(), slots = crate::bake::MAX_PAGES, file = %file.display(), "the bake's pages streamed into the atlas from disk, those nearest the cameras");
            let (mut streamer, atlas, pool, grid) = crate::page_stream::PageStreamer::new(file.clone(), list, size, bc6h);
            streamer.upload_piece = crate::look::Memory::bytes(options.memory.upload_piece_megabytes);
            // Not cached, the file goes once open (the streamer reads it through its handle).
            if crate::cache::directory().is_none() {
                std::fs::remove_file(&file).ok();
            }
            let moon_map = baked.as_ref().and_then(|b| b.moon.as_ref());
            let mut lamps: Vec<bevy::math::Vec4> = scene.lamps.iter().take(crate::bake::SLOT_LAMPS).flat_map(crate::render::lamp_entry).collect();
            lamps.resize(3 * crate::bake::SLOT_LAMPS, bevy::math::Vec4::ZERO);
            lamps.extend(crate::render::moon_entry(scene.sun.as_ref(), options.grade.night.moon_shadows == 3));
            lamps.extend(crate::render::moon_map_entry(moon_map));
            let moon = moon_map.map(|m| {
                let texels = moon_texels(&m.depth);
                let mut image = Image::new(Extent3d { width: m.size, height: m.size, depth_or_array_layers: 1 }, TextureDimension::D2, texels, TextureFormat::Rg16Float, RenderAssetUsages::RENDER_WORLD);
                image.sampler = ImageSampler::nearest();
                image
            });
            let mut pieces = Vec::new();
            let piece = crate::look::Memory::bytes(options.memory.upload_piece_megabytes);
            let (atlas, pool, grid) = (deferred(atlas, &mut pieces, 0, piece), deferred(pool, &mut pieces, 1, piece), deferred(grid, &mut pieces, 2, piece));
            let moon = moon.map(|m| deferred(m, &mut pieces, 3, piece));
            let mut images = world.resource_mut::<Assets<Image>>();
            let handles = [images.add(atlas), images.add(pool), images.add(grid)];
            let moon = moon.map(|m| images.add(m));
            uploads.extend(pieces.into_iter().map(|(at, texels, row_bytes, rows)| Upload { image: if at == 3 { moon.clone().unwrap_or_default() } else { handles[at].clone() }, texels, row_bytes, rows }));
            let [atlas, slots, more_slots] = handles;
            (streamer.atlas, streamer.pool, streamer.grid) = (atlas.clone(), slots.clone(), more_slots.clone());
            page_streamer = Some(streamer);
            return crate::render::Lightmap { atlas, slots, more_slots, across: crate::page_stream::across(size), page: size, lamps, shadow_range: options.grade.night.lamp_shadow_range, still: None, moon };
        }
        let ready = ready.take().unwrap_or_else(|| {
            let packed = pack_lightmap(std::mem::take(&mut pages), std::mem::take(&mut slot_pages), size, count, across, down, bc6h, keep);
            if let Some(key) = bake_key {
                crate::cache::store_ready_lightmap(key, ready_how, &packed);
            }
            packed
        });
        tracing::info!(cells = ready.cells, of_tiles = (width / SLOT_TILE) * (down * size / SLOT_TILE), megabytes = ready.pool.len() >> 20, census = ?ready.census, "the bake's lamp slots, packed (census: tiles by most lamps a texel, without and with the moon)");
        let mut image = Image::new_uninit(
            Extent3d { width, height: down * size, depth_or_array_layers: 1 },
            TextureDimension::D2,
            if ready.bc6h { TextureFormat::Bc6hRgbUfloat } else { TextureFormat::Rgb9e5Ufloat },
            RenderAssetUsages::RENDER_WORLD,
        );
        image.sampler = ImageSampler::linear();
        let piece = crate::look::Memory::bytes(options.memory.upload_piece_megabytes);
        let mut pieces = Vec::new();
        // An atlas still in its file goes up from it (`render::Engine::upload`), never read into memory first.
        match ready.atlas {
            crate::cache::Texels::File(file) if file.len >= piece => defer(&image, crate::cache::Texels::File(file), &mut pieces, 0),
            atlas => match atlas.into_bytes() {
                Ok(bytes) => image.data = Some(bytes),
                Err(error) => tracing::warn!(%error, "the bake's packed atlas could not be read: its light is left out"),
            },
        }
        let (tiles_across, tiles_down) = (width / SLOT_TILE, down * size / SLOT_TILE);
        let (pool, grid, pool_height) = (ready.pool, ready.grid, ready.pool_height);
        let slot_image = |(w, h): (u32, u32), texels: Option<Vec<u8>>| {
            let mut image = Image::new_uninit(Extent3d { width: w, height: h, depth_or_array_layers: 1 }, TextureDimension::D2, TextureFormat::Rgba8Unorm, RenderAssetUsages::RENDER_WORLD);
            image.data = texels;
            image.sampler = ImageSampler::nearest();
            image
        };
        let pool_width_px = if pool.len() == 4 { 1 } else { SLOT_POOL_ACROSS * SLOT_TILE };
        // The pool (~0.3 GB of a street's) goes up from its file, as the atlas does.
        let slots = match pool {
            crate::cache::Texels::File(file) if file.len >= piece => {
                let image = slot_image((pool_width_px, pool_height), None);
                defer(&image, crate::cache::Texels::File(file), &mut pieces, 1);
                image
            }
            pool => slot_image((pool_width_px, pool_height), Some(pool.into_bytes().unwrap_or_else(|error| {
                tracing::warn!(%error, "the bake's lamp slots could not be read: its lamps' light is left out");
                vec![0; 4 * (pool_width_px * pool_height) as usize]
            }))),
        };
        let more_slots = slot_image((2 * tiles_across, tiles_down), Some(grid));
        let moon_map = baked.as_ref().and_then(|b| b.moon.as_ref());
        let mut lamps: Vec<bevy::math::Vec4> = scene.lamps.iter().take(crate::bake::SLOT_LAMPS).flat_map(crate::render::lamp_entry).collect();
        lamps.resize(3 * crate::bake::SLOT_LAMPS, bevy::math::Vec4::ZERO);
        lamps.extend(crate::render::moon_entry(scene.sun.as_ref(), options.grade.night.moon_shadows == 3));
        lamps.extend(crate::render::moon_map_entry(moon_map));
        // The moon's picture as rg16 float: a depth's whole meters (exact to 2047) and the rest.
        let moon = moon_map.map(|m| {
            let texels = moon_texels(&m.depth);
            let mut image = Image::new(Extent3d { width: m.size, height: m.size, depth_or_array_layers: 1 }, TextureDimension::D2, texels, TextureFormat::Rg16Float, RenderAssetUsages::RENDER_WORLD);
            image.sampler = ImageSampler::nearest();
            image
        });
        let (image, slots, more_slots) = (deferred(image, &mut pieces, 0, piece), deferred(slots, &mut pieces, 1, piece), deferred(more_slots, &mut pieces, 2, piece));
        let moon = moon.map(|m| deferred(m, &mut pieces, 3, piece));
        let mut images = world.resource_mut::<Assets<Image>>();
        let handles = [images.add(image), images.add(slots), images.add(more_slots)];
        let moon = moon.map(|m| images.add(m));
        uploads.extend(pieces.into_iter().map(|(at, texels, row_bytes, rows)| Upload { image: if at == 3 { moon.clone().unwrap_or_default() } else { handles[at].clone() }, texels, row_bytes, rows }));
        let [atlas, slots, more_slots] = handles;
        crate::render::Lightmap { atlas, slots, more_slots, across, page: size, lamps, shadow_range: options.grade.night.lamp_shadow_range, still: None, moon }
    });
    // In a baked stage, a spot lamp drawing a live shadow keeps its still geometry's shadow, drawn once
    // (`still_shadow`): its live shadow draws only what moves.
    let keep_still = materials.lightmap.is_some() && lamps_on && options.grade.night.lamp_shadows > 0;
    let still_image = keep_still.then(|| crate::still_shadow::image(world, options.grade.night.spot_shadow_size));
    if let Some(l) = materials.lightmap.as_mut() {
        l.still = still_image.clone();
    }
    let reaches: Vec<f32> = scene.lamps.iter().map(|l| lamp_reach(l.intensity.max_element())).collect();
    // A still mesh casts no shadow at all when no light it could shadow draws one (no shadowed sun, shadowless lamps):
    // Bevy's lamp shadow views then skip it, instead of testing every still mesh against every face each frame.
    let still_casts = (options.shadows && scene.sun.as_ref().is_some_and(|s| s.shadows)) || (lamps_on && options.grade.night.lamp_shadows > 0);
    let base_pages = page_streamer.as_ref().map_or_else(Vec::new, |p| p.numbers(None));
    // Unbaked, still opaque geometry casts its shadows as a few merged meshes, one per cell of the ground, instead of
    // an entity each: each shadow view (the sun's cascades, a lamp's six faces) then draws tens of meshes, not
    // thousands (the draws, not the triangles, are what a frame's CPU spends its time on). Its finest level casts.
    let merge_casters = still_casts && baked.is_none() && options.partition.is_none() && options.draw_distance <= 0.0 && options.memory.stream_distance <= 0.0;
    let spawn = Spawn { scene, moving, hidden, options, baked: baked.as_ref(), lamps: &scene.lamps, lamps_on, material_at: None, keep_still, still_casts, merge_casters, reaches: reaches.clone(), pages: &base_pages, kept: None };
    let mut spawned = Spawned::default();
    let mut lods = lod_groups(scene);
    let MadeMeshes { parts, casters: part_casters, shared: made_shared } = MadeMeshes::cached(&spawn, bake_key, &digests_of).bounded();
    spawned.casters.extend(part_casters);
    spawn_parts(world, &spawn, &mut materials, page_streamer.as_mut(), &mut lods, &mut spawned, parts);
    // The base's shared meshes lit live, kept for a large map's cells to share (`Live`).
    let mut base_shared: Vec<((u64, bool, bool), Handle<Mesh>)> = Vec::new();
    let (shared, shared_lit): (Vec<(Handle<Mesh>, bool)>, Vec<Option<Handle<Mesh>>>) = {
        let made = made_shared;
        let mut assets = world.resource_mut::<Assets<Mesh>>();
        made.into_iter()
            .map(|m| {
                let live = assets.add(m.live);
                base_shared.push((m.key, live.clone()));
                ((live, m.ao), m.lit.map(|lit| assets.add(lit)))
            })
            .unzip()
    };
    spawn_placements(world, &spawn, &mut materials, page_streamer.as_mut(), &mut lods, &mut spawned, &shared, &shared_lit);
    let caster_cells = merge_casters.then(|| (merged_casters(world, &spawn), alpha_caster_cells(&spawn, &materials.standards)));
    let Spawned { carried, casters, still_meshes, still_spheres, .. } = spawned;

    // Lights.
    let pi = std::f32::consts::PI;
    // A live shadow map with nothing to draw is left off: on Metal each camera's empty shadow pass made first frames differ run to run. Layer 0 holds what moves, and still geometry when no lamp keeps it on lamp layers (`Spawn::still_layers`).
    let layer_0_casts = !moving.is_empty() || !lamps_on || options.grade.night.lamp_shadows == 0;
    let sky = crate::sky::cubemap(world, sky_texture.as_deref());
    let sky_mean = sky.as_ref().map(|d| d.mean);
    let dome = scene.dome.as_ref().map_or(Vec3::ZERO, |d| vec3(d.radiance));
    // The dome lights every surface evenly (Bevy's ambient light is radiance, as the dome is): its radiance, times its
    // texture's mean over the sphere when it has one (usdcam 0.1's ambient), diffuse light alone. With a texture it
    // goes in the environment map's diffuse half (Bevy's ambient light would also add a specular sheen to metals),
    // the texture's own filtered map giving the reflections; without one, in Bevy's ambient light.
    let ambient = sky_mean.unwrap_or(dome)
        + if headlight_on { Vec3::splat(options.style.headlight_ambient) } else { Vec3::ZERO };
    let peak = ambient.max_element();
    world.insert_resource(GlobalAmbientLight {
        color: if peak > 0.0 { Color::linear_rgb(ambient.x / peak, ambient.y / peak, ambient.z / peak) } else { Color::BLACK },
        brightness: if sky.is_some() { peak * options.grade.ambient_fill } else { peak },
        affects_lightmapped_meshes: false,
    });
    if let Some(sun) = &scene.sun {
        world.insert_resource(DirectionalLightShadowMap { size: options.shadow_size as usize });
        let d = vec3(sun.direction).normalize_or(Vec3::NEG_Z);
        let peak = sun.irradiance.max_element().max(1e-9);
        let (low, high) = scene.bounds;
        let moon_live = baked.is_some() && matches!(options.grade.night.moon_shadows, 1 | 3);
        world.spawn((
            DirectionalLight {
                illuminance: pi * peak,
                color: Color::linear_rgb(sun.irradiance.x / peak, sun.irradiance.y / peak, sun.irradiance.z / peak),
                shadow_maps_enabled: (!moon_live || layer_0_casts) && sun.shadows && if baked.is_some() { options.grade.night.moon_shadows > 0 } else { options.shadows },
                ..default()
            },
            // The cascades reach across the whole stage and no further: nothing past it casts or catches a shadow. In a
            // baked stage (a moon over a night street) only what moves casts it, within the live-shadow range of the
            // camera: still geometry takes the moon's light live, unshadowed, or (moonShadows 3) its bake's shadow of it.
            if moon_live {
                CascadeShadowConfigBuilder {
                    num_cascades: options.grade.night.moon_cascades.max(1) as usize,
                    first_cascade_far_bound: options.grade.night.lamp_shadow_range.max(1.0) / 4.0,
                    maximum_distance: options.grade.night.lamp_shadow_range.max(1.0),
                    ..default()
                }
                .build()
            } else {
                CascadeShadowConfigBuilder { maximum_distance: (high - low).length().max(1.0), ..default() }.build()
            },
            if moon_live { RenderLayers::layer(0) } else { RenderLayers::from_layers(&[0, STILL_LAYER, CASTER_LAYER]) },
            Transform::IDENTITY.looking_to(d, if d.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z }),
        ));
    }
    for fill in &scene.fill_suns {
        let d = vec3(fill.direction).normalize_or(Vec3::NEG_Z);
        let peak = fill.irradiance.max_element().max(1e-9);
        world.spawn((
            DirectionalLight {
                illuminance: pi * peak,
                color: Color::linear_rgb(fill.irradiance.x / peak, fill.irradiance.y / peak, fill.irradiance.z / peak),
                shadow_maps_enabled: false,
                ..default()
            },
            RenderLayers::from_layers(&[0, STILL_LAYER]),
            Transform::IDENTITY.looking_to(d, if d.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z }),
        ));
    }
    let headlight = headlight_on.then(|| {
        world
            .spawn((
                DirectionalLight { illuminance: pi * options.style.headlight_diffuse, shadow_maps_enabled: false, ..default() },
                Transform::IDENTITY,
                RenderLayers::from_layers(&[0, STILL_LAYER]),
            ))
            .id()
    });
    let night = &options.grade.night;
    if night.volumetric > 0.0 {
        // The haze fills the stage's bounds.
        let (low, high) = (vec3(scene.bounds.0), vec3(scene.bounds.1));
        world.spawn((
            FogVolume { density_factor: night.volumetric, ..default() },
            Transform::from_translation((low + high) / 2.0).with_scale((high - low).max(Vec3::ONE)),
        ));
    }
    let mut lamps = Vec::new();
    if lamps_on {
        world.insert_resource(PointLightShadowMap { size: options.grade.night.lamp_shadow_size as usize });
        // Bevy sizes a spot light's shadow map as the sun's (DirectionalLightShadowMap): the larger of the two.
        let sun_size = world.get_resource::<DirectionalLightShadowMap>().map_or(0, |m| m.size);
        world.insert_resource(DirectionalLightShadowMap { size: sun_size.max(options.grade.night.spot_shadow_size as usize) });
        let mut masks: HashMap<(u32, u32), Handle<Image>> = HashMap::new();
        let mut spot_masks: HashMap<(u32, u32), Handle<Image>> = HashMap::new();
        for (index, l) in scene.lamps.iter().enumerate() {
            let peak = l.intensity.max_element();
            if peak <= 0.0 {
                continue;
            }
            let color = Color::linear_rgb(l.intensity.x / peak, l.intensity.y / peak, l.intensity.z / peak);
            let lumens = 4.0 * pi * pi * peak;
            let range = if options.lamp_range > 0.0 { lamp_reach(peak).min(options.lamp_range) } else { lamp_reach(peak) };
            let axis = vec3(l.axis).normalize_or(Vec3::NEG_Z);
            let at = Transform::from_translation(vec3(l.position)).looking_to(axis, if axis.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z });
            // Every camera's (layer 0), and its own: its shadow casters are what moves and the still meshes it reaches.
            // With merged casters the moving bodies' shadows are drawn by `lamp_depth`: the lamp leaves layer 0 and
            // lights the cameras through `LIT_LAYER`.
            let layers = RenderLayers::from_layers(&[if merge_casters { LIT_LAYER } else { 0 }, LAMP_LAYERS + index]);
            // A kept lamp's still meshes stay off its layer (their shadow is in the still picture); its haze needs a shadow map.
            let casts = layer_0_casts || !spawn.kept(index) || options.grade.night.volumetric > 0.0;
            // A lamp whose cone opens under SPOT_WIDEST is a spot light through the same mask: its shadow is one view,
            // not a point light's six. Its own falloff is 1 inside the cone (inner angle), where the mask holds the shape.
            if !l.omni && l.cone > SPOT_WIDEST.cos() {
                let inner = l.cone.clamp(-1.0, 1.0).acos();
                let outer = (inner + SPOT_EDGE).min(SPOT_WIDEST);
                let key = (l.cone.to_bits(), l.softness.to_bits());
                let mask = match spot_masks.get(&key) {
                    Some(m) => m.clone(),
                    None => {
                        let id = world.resource_mut::<Assets<Image>>().add(spot_mask(l.cone, l.softness, outer));
                        spot_masks.insert(key, id.clone());
                        id
                    }
                };
                let mut e = world.spawn((
                    // Where the bake holds its light (still surfaces), the shader keeps only its highlights.
                    SpotLight { intensity: lumens, color, range, shadow_maps_enabled: false, inner_angle: inner, outer_angle: outer, ..default() },
                    SpotLightTexture { image: mask },
                    at,
                    layers,
                ));
                if options.grade.night.volumetric > 0.0 {
                    e.insert(VolumetricLight);
                }
                lamps.push(Lamp { entity: e.id(), index, position: l.position, peak, casts });
                continue;
            }
            let mut e = world.spawn((
                // Where the bake holds its light (still surfaces), the shader keeps only its highlights.
                PointLight { intensity: lumens, color, range, shadow_maps_enabled: false, ..default() },
                at,
                layers,
            ));
            // Lighting the haze (only while it casts shadows, which Bevy's volumetric light marches through).
            if options.grade.night.volumetric > 0.0 {
                e.insert(VolumetricLight);
            }
            // A one-sided emitter (RectLight, DiskLight) is a point light seen through `lamp_shaping`'s mask (in the
            // light's frame, its axis -z): Blender's spot within a UsdLux cone, cos(angle) without one.
            if !l.omni {
                let key = (l.cone.to_bits(), l.softness.to_bits());
                let mask = match masks.get(&key) {
                    Some(m) => m.clone(),
                    None => {
                        let image = lamp_mask(l.cone, l.softness);
                        let id = e.world_scope(|w| w.resource_mut::<Assets<Image>>().add(image));
                        masks.insert(key, id.clone());
                        id
                    }
                };
                e.insert(PointLightTexture { image: mask, cubemap_layout: CubemapLayout::SequenceHorizontal });
            }
            lamps.push(Lamp { entity: e.id(), index, position: l.position, peak, casts });
        }
    }
    let still = still_image.map(|image| {
        let looks = materials.standards.iter().map(caster_look).collect();
        let meshes = scene.meshes.iter().map(|m| std::sync::Arc::new(caster_corners(&mut m.vertices.iter()))).collect();
        let casters = crate::still_shadow::StillCasters {
            casters,
            meshes,
            cells: Vec::new(),
            looks,
            lamps: scene.lamps.clone(),
            range: options.grade.night.lamp_shadow_range,
            size: options.grade.night.spot_shadow_size,
            weight: options.grade.night.spot_shadow_weight,
        };
        (casters, image)
    });
    let mut stream = stream;
    if let Some(stream) = stream.as_mut() {
        let made: Vec<(usize, crate::render::MaterialHandle)> = materials.made.iter().map(|(&(index, _, _), h)| (index, h.clone())).collect();
        stream.set_materials(&made);
    }
    let geometry = (options.memory.stream_distance > 0.0).then(|| {
        let assets = world.resource::<Assets<Mesh>>();
        let meshes = still_meshes
            .into_values()
            .filter_map(|(handle, entities, spheres)| Some(crate::geometry_stream::Streamed { mesh: assets.get(&handle)?.clone(), handle: Some(handle), entities, spheres }))
            .collect();
        crate::geometry_stream::GeometryStreamer::new(world, meshes, options.memory.stream_distance, &options.memory)
    });
    let cells = (options.draw_distance > 0.0).then(|| {
        let mut cells = crate::cells::Cells::new(options.cell_size, options.draw_distance);
        for (entity, (center, radius)) in still_spheres {
            cells.add(world, entity, center, radius);
        }
        for g in lods.iter_mut().filter(|g| g.body.is_none()) {
            g.cell = Some(cells.cell_of(world, g.center));
        }
        cells
    });
    // Meshes kept to share hold their GPU memory, which geometry streaming lets go: none are shared with it.
    let sharing = geometry.is_none();
    let live = Live {
        context: CellContext { options: options.clone(), lamps: scene.lamps.clone(), reaches, lamps_on, keep_still, still_casts, streaming, bake: cell_bake },
        material_at: scene.materials.iter().enumerate().map(|(i, m)| (crate::scene::material_key(m), i)).collect(),
        material_keys: scene.materials.iter().map(crate::scene::material_key).collect(),
        // The base's are kept: a user each that never goes.
        material_users: vec![1; scene.materials.len()],
        material_textures,
        free_materials: Vec::new(),
        materials,
        textures,
        shared: if sharing { base_shared.into_iter().map(|(key, handle)| (key, (handle, 1))).collect() } else { HashMap::new() },
        sharing,
        free_lods: Vec::new(),
        cells: HashMap::new(),
    };
    Built { carried, lods, ambient, lamps, clear: if sky.is_some() { Vec3::ZERO } else { dome }, sky, headlight, baked: baked.is_some(), bake_key, caster_cells, still, uploads, staged, stream, geometry, cells, pages: page_streamer, live, cell_casters: Vec::new() }
}

/// How a material lets a lamp's light through, as the kept still shadows draw it.
fn caster_look(m: &StandardMaterial) -> crate::still_shadow::CasterLook {
    crate::still_shadow::CasterLook {
        texture: m.base_color_texture.clone(),
        alpha: m.base_color.alpha(),
        // As Bevy's shadow pass discards: below the cutoff when masked, nearly clear when blended.
        cutoff: match m.alpha_mode {
            AlphaMode::Opaque => -1.0,
            AlphaMode::Mask(cut) => cut,
            _ => 0.05,
        },
        uv: [m.uv_transform.matrix2.x_axis.to_array(), m.uv_transform.matrix2.y_axis.to_array(), m.uv_transform.translation.to_array()],
    }
}

/// A texture the world's materials read: how many materials read it, and where its image is.
struct Texture {
    users: usize,
    source: Source,
}

enum Source {
    Image(Handle<Image>),
    /// Its index in the texture streamer (`stream::Streamer`), which holds its image as fine as it is seen.
    Streamed(usize),
}

/// What a large map's cells are made with off the drawing thread (`prepare_cell`) and spawned by: the look, and the
/// map's lamps (a cell's own are the index's, lit by the base).
#[derive(Clone)]
pub(crate) struct CellContext {
    options: Options,
    lamps: Vec<crate::scene::Lamp>,
    reaches: Vec<f32>,
    lamps_on: bool,
    keep_still: bool,
    still_casts: bool,
    /// Whether textures stream (`stream`).
    streaming: bool,
    /// How each cell bakes its own light, None when the map is not baked.
    bake: Option<CellBake>,
}

/// What a world keeps to add a large map's cells while it is drawn and take them away again (`Built::add_cell`,
/// `Built::remove_cell`): the materials, textures and shared meshes the cells share with the base and each other,
/// each with how many use it, and each cell's entities.
pub(crate) struct Live {
    context: CellContext,
    materials: Materials,
    /// Each material's index by its value (`scene::material_key`), and each index's key.
    material_at: HashMap<String, usize>,
    material_keys: Vec<String>,
    /// How many cells draw each material (the base's one more, never let go).
    material_users: Vec<usize>,
    /// The textures each material reads.
    material_textures: Vec<Vec<Wanted>>,
    /// Indices of materials let go, to take again.
    free_materials: Vec<usize>,
    textures: HashMap<Wanted, Texture>,
    /// Each shared mesh lit live by its key (`SharedMesh::key`) and how many cells draw it (the base's one more).
    shared: HashMap<(u64, bool, bool), (Handle<Mesh>, usize)>,
    /// Whether shared meshes are shared among cells (not with geometry streaming, whose meshes come and go).
    sharing: bool,
    /// Lod groups of cells taken away (`Built::lods` never shifts), to take again.
    free_lods: Vec<usize>,
    cells: HashMap<usize, LiveCell>,
}

/// A cell in the world: its root entity (all its entities its children), and what it draws of what is shared.
struct LiveCell {
    root: Entity,
    entities: Vec<Entity>,
    materials: Vec<usize>,
    shared: Vec<(u64, bool, bool)>,
    lods: Vec<usize>,
    /// The draw distance's cells it put its root in or its lod groups read (`cells::Cells::release` when it goes).
    grid: Vec<usize>,
}

impl Live {
    pub fn context(&self) -> &CellContext {
        &self.context
    }

    /// Materials' textures replaced by the texture streamer (`stream::Streamer::take_replaced`): those to make Bevy
    /// materials from for cells point at the images now, and the old ones go.
    pub fn retexture(&mut self, replaced: &[(AssetId<Image>, Handle<Image>)]) {
        if replaced.is_empty() {
            return;
        }
        let new_of: HashMap<AssetId<Image>, &Handle<Image>> = replaced.iter().map(|(old, new)| (*old, new)).collect();
        for m in &mut self.materials.standards {
            for t in [&mut m.base_color_texture, &mut m.normal_map_texture, &mut m.metallic_roughness_texture, &mut m.emissive_texture, &mut m.occlusion_texture] {
                if let Some(new) = t.as_ref().and_then(|h| new_of.get(&h.id())) {
                    *t = Some((*new).clone());
                }
            }
        }
    }

    /// The images `m` reads now, by what it wants.
    fn images_of(&self, m: &crate::scene::Material, stream: Option<&crate::stream::Streamer>) -> HashMap<Wanted, Handle<Image>> {
        wants(m)
            .into_iter()
            .filter_map(|w| {
                let handle = match &self.textures.get(&w)?.source {
                    Source::Image(h) => h.clone(),
                    Source::Streamed(i) => stream?.handle(*i)?,
                };
                Some((w, handle))
            })
            .collect()
    }

    /// One user fewer of material `i`; with none left its Bevy materials and its textures' users go.
    fn release_material(&mut self, i: usize, mut stream: Option<&mut crate::stream::Streamer>) {
        self.material_users[i] = self.material_users[i].saturating_sub(1);
        if self.material_users[i] > 0 {
            return;
        }
        let gone: Vec<(usize, bool, bool)> = self.materials.made.keys().filter(|k| k.0 == i).copied().collect();
        let handles: Vec<crate::render::MaterialHandle> = gone.iter().filter_map(|k| self.materials.made.remove(k)).collect();
        if let Some(stream) = stream.as_deref_mut() {
            stream.forget_users(&handles.iter().map(crate::render::MaterialHandle::id).collect::<Vec<_>>());
        }
        for w in std::mem::take(&mut self.material_textures[i]) {
            let Some(t) = self.textures.get_mut(&w) else { continue };
            t.users = t.users.saturating_sub(1);
            if let (Source::Streamed(s), Some(stream)) = (&t.source, stream.as_deref_mut()) {
                stream.remove_material(*s, i);
            }
            if t.users == 0 {
                if let (Some(Texture { source: Source::Streamed(s), .. }), Some(stream)) = (self.textures.remove(&w), stream.as_deref_mut()) {
                    stream.retire(s);
                }
            }
        }
        self.material_at.remove(&self.material_keys[i]);
        self.material_keys[i].clear();
        self.materials.standards[i] = StandardMaterial::default();
        self.free_materials.push(i);
    }
}

/// A large map's cell made ready off the drawing thread (`prepare_cell`), to add to the world (`Built::add_cell`).
pub(crate) struct Prepared {
    pub scene: std::sync::Arc<Scene>,
    textures: Vec<(Wanted, Option<(Image, Option<crate::stream::File>)>)>,
    parts: Vec<PartMesh>,
    shared: Vec<SharedMesh>,
    /// Where each of its materials is drawn, for the texture streamer (empty when textures do not stream).
    uses: HashMap<usize, Vec<crate::stream::Use>>,
    /// Its own bake (`bake_cell`), None when the map is not baked or its bake could not be had (it is lit live).
    baked: Option<CellBaked>,
    /// Its still geometry casting the kept lamp shadows (its scene's materials and meshes).
    casters: Vec<crate::still_shadow::Caster>,
    /// About the bytes it brings: its meshes' and textures'.
    pub bytes: usize,
}

fn mesh_bytes(mesh: &Mesh) -> usize {
    mesh.get_vertex_size() as usize * mesh.count_vertices() + mesh.indices().map_or(0, |i| i.len() * 4)
}

/// Cell `cell` (`scene`) made ready off the drawing thread: baked in a baked map, its textures decoded, its meshes built, no lamps.
pub(crate) fn prepare_cell(mut scene: Scene, context: &CellContext, index: &crate::cache::RegionIndex, cell: usize) -> Prepared {
    scene.lamps.clear();
    let baked = context.bake.as_ref().and_then(|b| bake_cell(index, cell, &scene, b));
    let (wanted, decoded) = decode_textures(&scene.materials);
    let none = BTreeSet::new();
    let scene = std::sync::Arc::new(scene);
    let spawn = Spawn {
        scene: &scene,
        moving: &none,
        hidden: &none,
        options: &context.options,
        baked: baked.as_ref().map(|b| &b.layout),
        lamps: &context.lamps,
        lamps_on: context.lamps_on,
        material_at: None,
        keep_still: context.keep_still,
        still_casts: context.still_casts,
            merge_casters: false,
        reaches: context.reaches.clone(),
        pages: &[],
        kept: Some(&scene),
    };
    let mut casters = Vec::new();
    let parts = part_meshes(&spawn, &mut casters);
    let shared = shared_meshes(&spawn);
    let streamed = decoded.iter().any(|d| d.as_ref().is_some_and(|(_, file)| file.is_some()));
    let uses = if context.streaming && streamed { crate::stream::uses(&scene, &|_| true, &context.options.memory) } else { HashMap::new() };
    let bytes = parts.iter().map(|p| mesh_bytes(&p.mesh)).sum::<usize>()
        + shared.iter().map(|m| mesh_bytes(&m.live) + m.lit.as_ref().map_or(0, mesh_bytes)).sum::<usize>()
        + decoded.iter().flatten().map(|(image, _)| image.data.as_ref().map_or(0, Vec::len)).sum::<usize>();
    Prepared { scene, textures: wanted.into_iter().zip(decoded).collect(), parts, shared, uses, bytes, baked, casters }
}

impl Lod {
    /// A group of a cell taken away: nothing to show.
    fn retired() -> Lod {
        Lod { center: glam::Vec3::ZERO, radius: 0.0, levels: 1, body: None, level: Some(0), entities: Vec::new(), cell: None }
    }
}

impl Built {
    /// Adds a large map's cell (made ready by `prepare_cell`) to the world as cell `id`, lit by its own bake in a baked
    /// map: its materials and textures shared with the base and other cells by value, its shared meshes by their
    /// vertices, its entities under one root entity, its lod groups after the world's, and its meshes and textures
    /// given to the streams and the draw distance keeping them. The images it brings, their handles reserved, are
    /// handed back for Bevy (`render::Engine::stage`, or straight into its assets).
    pub fn add_cell(&mut self, world: &mut World, id: usize, prepared: Prepared) -> Vec<(Handle<Image>, Image)> {
        if self.live.cells.contains_key(&id) {
            return Vec::new();
        }
        let Prepared { scene, textures, parts, shared, uses, baked, casters, .. } = prepared;
        let mut staged = Vec::new();
        for (w, decoded) in textures {
            if self.live.textures.contains_key(&w) {
                continue;
            }
            let Some((image, file)) = decoded else {
                tracing::warn!(?w, "a texture that does not decode is left out");
                continue;
            };
            let handle = world.resource::<Assets<Image>>().reserve_handle();
            let source = match file.filter(|_| self.live.context.streaming) {
                Some(file) => {
                    staged.push((handle.clone(), file.from_chain(file.coarsest(), image.data.as_deref().unwrap_or_default())));
                    let budget = self.live.context.options.memory.texture_budget_megabytes;
                    let stream = self.stream.get_or_insert_with(|| crate::stream::Streamer::new(Vec::new(), HashMap::new(), budget));
                    Source::Streamed(stream.add(crate::stream::Streamed { handle, file, materials: Vec::new() }))
                }
                None => {
                    staged.push((handle.clone(), image));
                    Source::Image(handle)
                }
            };
            self.live.textures.insert(w, Texture { users: 0, source });
        }
        // Its materials, each the world's of the same value or a new one.
        let live = &mut self.live;
        let mut material_at = Vec::with_capacity(scene.materials.len());
        for m in &scene.materials {
            let key = crate::scene::material_key(m);
            if let Some(&i) = live.material_at.get(&key) {
                material_at.push(i);
                continue;
            }
            let standard = standard_of(m, &live.images_of(m, self.stream.as_ref()), &live.context.options);
            let i = match live.free_materials.pop() {
                Some(i) => {
                    live.materials.standards[i] = standard;
                    i
                }
                None => {
                    live.materials.standards.push(standard);
                    live.material_keys.push(String::new());
                    live.material_users.push(0);
                    live.material_textures.push(Vec::new());
                    live.materials.standards.len() - 1
                }
            };
            let reads: Vec<Wanted> = wants(m).into_iter().filter(|w| live.textures.contains_key(w)).collect();
            for w in &reads {
                if let Some(t) = live.textures.get_mut(w) {
                    t.users += 1;
                    if let (Source::Streamed(s), Some(stream)) = (&t.source, self.stream.as_mut()) {
                        stream.add_material(*s, i);
                    }
                }
            }
            (live.material_keys[i], live.material_users[i], live.material_textures[i]) = (key.clone(), 0, reads);
            live.material_at.insert(key, i);
            material_at.push(i);
        }
        let mut used = material_at.clone();
        used.sort_unstable();
        used.dedup();
        for &i in &used {
            live.material_users[i] += 1;
        }
        // Its shared meshes, each the world's with the same vertices or a new one.
        let mut shared = shared;
        let mut shared_keys: Vec<(u64, bool, bool)> = Vec::new();
        // Its lightmapped meshes are its own (in its own bake's texels).
        let lit: Vec<Option<Handle<Mesh>>> = shared.iter_mut().map(|m| m.lit.take().map(|lit| world.resource_mut::<Assets<Mesh>>().add(lit))).collect();
        let handles: Vec<(Handle<Mesh>, bool)> = shared
            .into_iter()
            .map(|m| {
                let handle = match live.shared.get_mut(&m.key).filter(|_| live.sharing) {
                    Some((handle, users)) => {
                        if !shared_keys.contains(&m.key) {
                            *users += 1;
                            shared_keys.push(m.key);
                        }
                        handle.clone()
                    }
                    None => {
                        let handle = world.resource_mut::<Assets<Mesh>>().add(m.live);
                        if live.sharing {
                            live.shared.insert(m.key, (handle.clone(), 1));
                            shared_keys.push(m.key);
                        }
                        handle
                    }
                };
                (handle, m.ao)
            })
            .collect();
        // Its bake's pages streamed with the rest (`page_stream`), taken away with it.
        let mut baked = baked;
        let numbers = match (baked.as_mut(), self.pages.as_mut()) {
            (Some(b), Some(pages)) => pages.add(Some(id), &b.file, std::mem::take(&mut b.pages)),
            _ => Vec::new(),
        };
        let baked = baked.filter(|_| self.pages.is_some());
        let made_before: std::collections::HashSet<(usize, bool, bool)> = live.materials.made.keys().copied().collect();
        let none = BTreeSet::new();
        let context = &live.context;
        let spawn = Spawn {
            scene: &scene,
            moving: &none,
            hidden: &none,
            options: &context.options,
            baked: baked.as_ref().map(|b| &b.layout),
            lamps: &context.lamps,
            lamps_on: context.lamps_on,
            material_at: Some(&material_at),
            keep_still: context.keep_still,
            still_casts: context.still_casts,
            merge_casters: false,
            reaches: context.reaches.clone(),
            pages: &numbers,
            kept: Some(&scene),
        };
        let mut spawned = Spawned::default();
        let mut lods = lod_groups(&scene);
        spawn_parts(world, &spawn, &mut live.materials, self.pages.as_mut(), &mut lods, &mut spawned, parts);
        spawn_placements(world, &spawn, &mut live.materials, self.pages.as_mut(), &mut lods, &mut spawned, &handles, &lit);
        // Its still geometry into the kept lamp shadows, its materials and meshes the world's.
        if context.keep_still {
            let looks = material_at.iter().map(|&i| (i, caster_look(&live.materials.standards[i]))).collect();
            let mut cast: Vec<crate::still_shadow::Caster> = casters;
            cast.extend(std::mem::take(&mut spawned.casters));
            for c in &mut cast {
                c.material = material_at[c.material];
            }
            let meshes = scene.meshes.iter().map(|m| std::sync::Arc::new(caster_corners(&mut m.vertices.iter()))).collect();
            self.cell_casters.push((id, Some(crate::still_shadow::CellCasters { casters: cast, meshes, looks, bounds: scene.bounds })));
        }
        // The Bevy materials it made first follow their streamed textures.
        if let Some(stream) = self.stream.as_mut() {
            for (&(i, _, _), handle) in live.materials.made.iter().filter(|(k, _)| !made_before.contains(k)) {
                for w in &live.material_textures[i] {
                    if let Some(Texture { source: Source::Streamed(s), .. }) = live.textures.get(w) {
                        stream.add_user(*s, handle.clone());
                    }
                }
            }
            if !uses.is_empty() {
                stream.add_uses(id, uses.into_iter().map(|(m, u)| (material_at[m], u)).collect());
            }
        }
        let root = world.spawn((Transform::IDENTITY, Visibility::Inherited)).id();
        world.entity_mut(root).add_children(&spawned.entities);
        let mut grid = Vec::new();
        if let Some(cells) = self.cells.as_mut() {
            let (low, high) = scene.bounds;
            grid.push(cells.add(world, root, (low + high) / 2.0, (high - low).length() / 2.0));
        }
        let mut slots = Vec::with_capacity(lods.len());
        for mut g in lods {
            if let (Some(cells), None) = (self.cells.as_mut(), g.body) {
                let at = cells.cell_of(world, g.center);
                grid.push(at);
                g.cell = Some(at);
            }
            let at = match live.free_lods.pop() {
                Some(at) => {
                    self.lods[at] = g;
                    at
                }
                None => {
                    self.lods.push(g);
                    self.lods.len() - 1
                }
            };
            slots.push(at);
        }
        if let Some(geometry) = self.geometry.as_mut() {
            let assets = world.resource::<Assets<Mesh>>();
            let meshes: Vec<crate::geometry_stream::Streamed> = std::mem::take(&mut spawned.still_meshes)
                .into_values()
                .filter_map(|(handle, entities, spheres)| Some(crate::geometry_stream::Streamed { mesh: assets.get(&handle)?.clone(), handle: Some(handle), entities, spheres }))
                .collect();
            geometry.add(world, meshes);
        }
        live.cells.insert(id, LiveCell { root, entities: spawned.entities, materials: used, shared: shared_keys, lods: slots, grid });
        staged
    }

    /// Cell `id`'s root entity (all its entities its children), while it is in the world.
    pub fn cell_root(&self, id: usize) -> Option<Entity> {
        self.live.cells.get(&id).map(|c| c.root)
    }

    /// Takes cell `id` out of the world: its entities, its lod groups, and the materials, textures and shared meshes
    /// no other cell (nor the base) draws. Whether it was there.
    pub fn remove_cell(&mut self, world: &mut World, id: usize) -> bool {
        let Some(cell) = self.live.cells.remove(&id) else { return false };
        if let Some(pages) = self.pages.as_mut() {
            pages.remove(Some(id));
        }
        if self.live.context.keep_still {
            self.cell_casters.push((id, None));
        }
        if let Some(geometry) = self.geometry.as_mut() {
            geometry.remove(&cell.entities);
        }
        world.despawn(cell.root);
        if let Some(cells) = self.cells.as_mut() {
            for at in cell.grid {
                cells.release(world, at);
            }
        }
        for at in cell.lods {
            self.lods[at] = Lod::retired();
            self.live.free_lods.push(at);
        }
        for key in cell.shared {
            if let Some((_, users)) = self.live.shared.get_mut(&key) {
                *users -= 1;
                if *users == 0 {
                    self.live.shared.remove(&key);
                }
            }
        }
        if let Some(stream) = self.stream.as_mut() {
            stream.retire_uses(id);
        }
        for m in cell.materials {
            self.live.release_material(m, self.stream.as_mut());
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn downlight(cone: f32) -> crate::scene::Lamp {
        crate::scene::Lamp { position: glam::Vec3::new(0.0, 0.0, 10.0), axis: glam::Vec3::NEG_Z, intensity: glam::Vec3::splat(100.0), omni: false, cone, softness: 0.0 }
    }

    #[test]
    fn a_red_to_green_block_keeps_both_colours() {
        // Red against green is the axis texpresso's power iteration loses (square to grey).
        let mut level = image::RgbaImage::new(4, 4);
        for (x, _, p) in level.enumerate_pixels_mut() {
            *p = image::Rgba(if x < 2 { [255, 0, 0, 255] } else { [0, 255, 0, 255] });
        }
        BC_TEXTURES.store(true, std::sync::atomic::Ordering::Relaxed);
        let (data, _) = compressed(&[level], Texels::Colour, false).expect("BC1");
        let decoded = texpresso::Format::Bc1.decompress_block(&data[..8]);
        assert!(decoded[0][0] > 200 && decoded[0][1] < 50, "left red {:?}", decoded[0]);
        assert!(decoded[3][1] > 200 && decoded[3][0] < 50, "right green {:?}", decoded[3]);
    }

    #[test]
    fn rgb9e5_keeps_a_light_to_a_part_in_500() {
        let decode = |p: u32| {
            let scale = 2f32.powi((p >> 27) as i32 - 15 - 9);
            [p & 511, (p >> 9) & 511, (p >> 18) & 511].map(|m| m as f32 * scale)
        };
        for rgb in [[1.0, 0.5, 0.25], [0.003, 0.0021, 0.0011], [37.0, 12.0, 0.1], [0.0, 0.0, 0.0]] {
            let back = decode(rgb9e5(rgb));
            let largest = rgb.iter().cloned().fold(0.0f32, f32::max);
            for c in 0..3 {
                assert!((back[c] - rgb[c]).abs() <= largest / 400.0 + 1e-9, "{rgb:?} -> {back:?}");
            }
        }
    }

    #[test]
    fn a_lamp_reaches_what_its_cone_lights() {
        // A 60 degree half-angle cone 10 m up meets the ground 17.3 m out.
        let l = downlight(60f32.to_radians().cos());
        let reach = lamp_reach(100.0);
        assert!(lit_by(&l, reach, glam::Vec3::new(0.0, 0.0, 0.0), 0.1));
        assert!(lit_by(&l, reach, glam::Vec3::new(17.0, 0.0, 0.0), 0.1));
        assert!(!lit_by(&l, reach, glam::Vec3::new(18.0, 0.0, 0.0), 0.1));
        // A sphere reaching into the cone counts.
        assert!(lit_by(&l, reach, glam::Vec3::new(18.0, 0.0, 0.0), 1.0));
        // Above the lamp, and past its reach, nothing.
        assert!(!lit_by(&l, reach, glam::Vec3::new(0.0, 0.0, 12.0), 1.0));
        assert!(!lit_by(&l, reach, glam::Vec3::new(0.0, 0.0, 10.0 - reach - 2.0), 1.0));
        // One without a cone lights the half it faces; one shining every way, everything in reach.
        assert!(lit_by(&downlight(-1.0), reach, glam::Vec3::new(50.0, 0.0, 9.0), 0.1));
        assert!(!lit_by(&downlight(-1.0), reach, glam::Vec3::new(50.0, 0.0, 11.0), 0.1));
        assert!(lit_by(&crate::scene::Lamp { omni: true, ..downlight(0.9) }, reach, glam::Vec3::new(0.0, 0.0, 20.0), 0.1));
    }

    #[test]
    fn a_splat_is_lit_by_the_lamp_it_stands_under() {
        let scene = Scene {
            shadowless: Default::default(),
            materials: Vec::new(),
            parts: Vec::new(),
            meshes: Vec::new(),
            placements: Vec::new(),
            lods: Vec::new(),
            sun: None,
            fill_suns: Vec::new(),
            dome: None,
            lamps: vec![downlight(60f32.to_radians().cos())],
            tone_map: None,
            scene_lamps: None,
            grade: Default::default(),
            bounds: (glam::Vec3::ZERO, glam::Vec3::ONE),
            splats: Vec::new(),
            semantics: Default::default(),
        };
        let under = light_at(&scene, glam::Vec3::splat(0.05), true, glam::Vec3::new(0.0, 0.0, 0.0));
        let beside = light_at(&scene, glam::Vec3::splat(0.05), true, glam::Vec3::new(30.0, 0.0, 0.0));
        assert!((under.x - (0.05 + 100.0 / 100.0)).abs() < 0.01, "{under}");
        assert!((beside.x - 0.05).abs() < 1e-6, "{beside}");
        assert_eq!(light_at(&scene, glam::Vec3::splat(0.05), false, glam::Vec3::ZERO), glam::Vec3::splat(0.05));
    }

    #[test]
    fn a_scenes_meshes_read_back_as_made() {
        let v = |x: f32, y: f32, u: f32| Vertex { position: [x, y, 0.5], normal: [0.0, 0.0, 1.0], uv: [u, x], color: [255, 128, 7, 200] };
        let soup = vec![v(0.0, 0.0, 0.0), v(1.0, 0.0, 1.0), v(0.0, 1.0, 0.5), v(1.0, 0.0, 1.0), v(1.0, 1.0, 0.25), v(0.0, 1.0, 0.5)];
        let lightmap: Vec<[f32; 2]> = (0..soup.len()).map(|i| [i as f32 * 3.0, 1.5]).collect();
        let slot = crate::bake::Slot { page: 2, rect: [0.1, 0.2, 0.3, 0.4], scale_exponent: -3 };
        let made = MadeMeshes {
            parts: vec![
                PartMesh { mesh: mesh_of(&soup, true, true, Some(&lightmap)), material: 3, body: None, ao: false, sphere: (glam::Vec3::new(1.0, 2.0, 3.0), 4.0), slot: Some(slot), casts: true, lod: None },
                PartMesh { mesh: mesh_of(&soup, false, false, None), material: 1, body: Some(7), ao: true, sphere: (glam::Vec3::ONE, 0.5), slot: None, casts: false, lod: Some((9, 2)) },
            ],
            casters: vec![crate::still_shadow::Caster { material: 3, center: glam::Vec3::new(0.5, 0.5, 0.5), radius: 0.75, corners: crate::still_shadow::Corners::Own(std::sync::Arc::new(caster_corners(&mut soup.iter()))) }],
            shared: vec![SharedMesh { key: (42, true, false), live: mesh_of(&soup, true, false, None), ao: true, lit: Some(mesh_of(&soup, true, false, Some(&lightmap))) }],
        };
        let back = MadeMeshes::unpack(&made.pack().expect("packs")).expect("reads back");
        let same = |a: &Mesh, b: &Mesh| {
            assert_eq!(a.attributes().count(), b.attributes().count());
            for (attribute, values) in a.attributes() {
                assert_eq!(b.attribute(attribute.id).map(|v| v.get_bytes().to_vec()), Some(values.get_bytes().to_vec()), "{}", attribute.name);
            }
            assert_eq!(format!("{:?}", a.indices()), format!("{:?}", b.indices()));
        };
        assert_eq!(back.parts.len(), 2);
        for (a, b) in made.parts.iter().zip(&back.parts) {
            same(&a.mesh, &b.mesh);
            assert_eq!((a.material, a.body, a.ao, a.sphere, a.slot, a.casts, a.lod), (b.material, b.body, b.ao, b.sphere, b.slot, b.casts, b.lod));
        }
        let (crate::still_shadow::Corners::Own(a), crate::still_shadow::Corners::Own(b)) = (&made.casters[0].corners, &back.casters[0].corners) else { panic!("own corners") };
        assert_eq!((a, made.casters[0].material, made.casters[0].center, made.casters[0].radius), (b, back.casters[0].material, back.casters[0].center, back.casters[0].radius));
        same(&made.shared[0].live, &back.shared[0].live);
        same(made.shared[0].lit.as_ref().unwrap(), back.shared[0].lit.as_ref().unwrap());
        assert_eq!((made.shared[0].key, made.shared[0].ao), (back.shared[0].key, back.shared[0].ao));
        // Cut short, they are not read.
        let bytes = made.pack().unwrap();
        assert!(MadeMeshes::unpack(&bytes[..bytes.len() - 1]).is_none());
    }
}

/// Changes whenever the meshes made from the same scene and bake would differ (`MadeMeshes`).
const MESHES_VERSION: u32 = 1;

/// A scene's geometry as Bevy meshes, made before it is spawned: its parts' (`part_meshes`) and the still shadows'
/// casters they make, and its shared meshes (`shared_meshes`). Kept on disk (`cache::meshes`), so a start reads them
/// instead of making them again (indexing, tangents: ~0.2 s for a street on every core).
struct MadeMeshes {
    parts: Vec<PartMesh>,
    casters: Vec<crate::still_shadow::Caster>,
    shared: Vec<SharedMesh>,
}

impl MadeMeshes {
    fn make(spawn: &Spawn) -> MadeMeshes {
        let mut casters = Vec::new();
        let parts = part_meshes(spawn, &mut casters);
        MadeMeshes { parts, casters, shared: shared_meshes(spawn) }
    }

    /// From the cache under what they are made of (`meshes_key`), else made and kept there.
    fn cached<'d>(spawn: &Spawn, bake_key: Option<u64>, digests: &dyn Fn() -> &'d crate::bake::Digests) -> MadeMeshes {
        let Some(key) = crate::cache::directory().map(|_| meshes_key(spawn, bake_key, digests())) else { return MadeMeshes::make(spawn) };
        if let Some(made) = crate::cache::meshes(key).and_then(|map| MadeMeshes::unpack(&map[16..])) {
            return made;
        }
        let made = MadeMeshes::make(spawn);
        if let Some(bytes) = made.pack() {
            crate::cache::store_meshes(key, &bytes);
        }
        made
    }

    /// Each mesh's box (`Mesh::final_aabb`, Bevy's own min and max) found on every core, so `calculate_bounds` skips its one-core pass (~20 ms).
    fn bounded(mut self) -> MadeMeshes {
        use rayon::prelude::*;
        fn bound(mesh: &mut Mesh) {
            let Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else { return };
            let mut points = positions.iter().map(|p| bevy::math::Vec3A::from_array(*p));
            let Some(first) = points.next() else { return };
            let (min, max) = points.fold((first, first), |(low, high), p| (p.min(low), p.max(high)));
            mesh.final_aabb = Some(bevy::shape::Aabb3d { min, max });
        }
        let shared = self.shared.par_iter_mut().flat_map_iter(|m| std::iter::once(&mut m.live).chain(m.lit.as_mut()));
        self.parts.par_iter_mut().map(|p| &mut p.mesh).chain(shared).for_each(bound);
        self
    }

    /// As bytes (`unpack` reads them), None when a mesh is not one `mesh_of` makes (it is not kept then).
    fn pack(&self) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        let n = |out: &mut Vec<u8>, n: usize| out.extend_from_slice(&(n as u64).to_le_bytes());
        n(&mut out, self.parts.len());
        for p in &self.parts {
            let PartMesh { mesh, material, body, ao, sphere, slot, casts, lod } = p;
            n(&mut out, *material);
            n(&mut out, body.map_or(usize::MAX, |b| b));
            out.extend_from_slice(&[u8::from(*ao), u8::from(*casts), u8::from(slot.is_some()), u8::from(lod.is_some())]);
            out.extend_from_slice(bytemuck::cast_slice(&[sphere.0.x, sphere.0.y, sphere.0.z, sphere.1]));
            let s = slot.unwrap_or(crate::bake::Slot { page: 0, rect: [0.0; 4], scale_exponent: 0 });
            out.extend_from_slice(&s.page.to_le_bytes());
            out.extend_from_slice(bytemuck::cast_slice(&s.rect));
            out.push(s.scale_exponent as u8);
            let (group, level) = lod.unwrap_or_default();
            out.extend_from_slice(&group.to_le_bytes());
            out.push(level);
            pack_mesh(mesh, &mut out)?;
        }
        n(&mut out, self.casters.len());
        for c in &self.casters {
            let crate::still_shadow::Corners::Own(corners) = &c.corners else { return None };
            n(&mut out, c.material);
            out.extend_from_slice(bytemuck::cast_slice(&[c.center.x, c.center.y, c.center.z, c.radius]));
            n(&mut out, corners.len());
            out.extend_from_slice(bytemuck::cast_slice(corners));
        }
        n(&mut out, self.shared.len());
        for m in &self.shared {
            out.extend_from_slice(&m.key.0.to_le_bytes());
            out.extend_from_slice(&[u8::from(m.key.1), u8::from(m.key.2), u8::from(m.ao), u8::from(m.lit.is_some())]);
            pack_mesh(&m.live, &mut out)?;
            if let Some(lit) = &m.lit {
                pack_mesh(lit, &mut out)?;
            }
        }
        Some(out)
    }

    /// `pack`'s bytes back, None when they are not whole; the meshes made on every core.
    fn unpack(bytes: &[u8]) -> Option<MadeMeshes> {
        use rayon::prelude::*;
        let mut r = crate::cache::Unpack::new(bytes);
        let count = r.len()?;
        let mut parts = Vec::new();
        for _ in 0..count {
            let material = r.len()? as usize;
            let body = match r.len()? {
                u64::MAX => None,
                b => Some(b as usize),
            };
            let flags = r.take(4)?.to_vec();
            let s = r.items::<f32>(4)?;
            let slot = r.slot()?;
            let lod = (r.u32()?, r.u8()?);
            let length = r.len()? as usize;
            let mesh = r.take(length)?;
            parts.push((material, body, flags, s, slot, lod, mesh));
        }
        let count = r.len()?;
        let mut casters = Vec::new();
        for _ in 0..count {
            let material = r.len()? as usize;
            let s = r.items::<f32>(4)?;
            let n = r.len()?;
            let corners = r.items::<[f32; 5]>(n)?;
            casters.push(crate::still_shadow::Caster { material, center: glam::Vec3::new(s[0], s[1], s[2]), radius: s[3], corners: crate::still_shadow::Corners::Own(std::sync::Arc::new(corners)) });
        }
        let count = r.len()?;
        let mut shared = Vec::new();
        for _ in 0..count {
            let key = r.len()?;
            let flags = r.take(4)?.to_vec();
            let length = r.len()? as usize;
            let live = r.take(length)?;
            let lit = if flags[3] != 0 {
                let length = r.len()? as usize;
                Some(r.take(length)?)
            } else {
                None
            };
            shared.push((key, flags, live, lit));
        }
        if !r.done() {
            return None;
        }
        let parts = parts
            .into_par_iter()
            .map(|(material, body, flags, s, slot, (group, level), mesh)| {
                Some(PartMesh {
                    mesh: unpack_mesh(mesh)?,
                    material,
                    body,
                    ao: flags[0] != 0,
                    casts: flags[1] != 0,
                    sphere: (glam::Vec3::new(s[0], s[1], s[2]), s[3]),
                    slot: (flags[2] != 0).then_some(slot),
                    lod: (flags[3] != 0).then_some((group, level)),
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let shared = shared
            .into_par_iter()
            .map(|(key, flags, live, lit)| {
                Some(SharedMesh {
                    key: (key, flags[0] != 0, flags[1] != 0),
                    ao: flags[2] != 0,
                    live: unpack_mesh(live)?,
                    lit: match lit {
                        Some(bytes) => Some(unpack_mesh(bytes)?),
                        None => None,
                    },
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(MadeMeshes { parts, casters, shared })
    }
}

/// The attributes `mesh_of` gives a mesh, in the order they are kept.
const KEPT_ATTRIBUTES: [MeshVertexAttribute; 6] = [Mesh::ATTRIBUTE_POSITION, Mesh::ATTRIBUTE_NORMAL, Mesh::ATTRIBUTE_UV_0, Mesh::ATTRIBUTE_COLOR, Mesh::ATTRIBUTE_UV_1, Mesh::ATTRIBUTE_TANGENT];

/// `mesh` (one `mesh_of` made) as its length and bytes: which attributes it has, its vertex count, each attribute's
/// values as they lie in memory, then its indices. None for any other mesh.
fn pack_mesh(mesh: &Mesh, out: &mut Vec<u8>) -> Option<()> {
    let at = out.len();
    out.extend_from_slice(&0u64.to_le_bytes());
    let present: Vec<&VertexAttributeValues> = KEPT_ATTRIBUTES.iter().filter_map(|a| mesh.attribute(a.id)).collect();
    let mask = KEPT_ATTRIBUTES.iter().enumerate().filter(|(_, a)| mesh.contains_attribute(a.id)).fold(0u8, |m, (i, _)| m | 1 << i);
    let Some(Indices::U32(indices)) = mesh.indices() else { return None };
    if present.len() != mesh.attributes().count() || mesh.primitive_topology() != PrimitiveTopology::TriangleList {
        return None;
    }
    out.push(mask);
    out.extend_from_slice(&(mesh.count_vertices() as u64).to_le_bytes());
    for values in present {
        match values {
            VertexAttributeValues::Float32x2(v) => out.extend_from_slice(bytemuck::cast_slice(v)),
            VertexAttributeValues::Float32x3(v) => out.extend_from_slice(bytemuck::cast_slice(v)),
            VertexAttributeValues::Float32x4(v) => out.extend_from_slice(bytemuck::cast_slice(v)),
            _ => return None,
        }
    }
    out.extend_from_slice(&(indices.len() as u64).to_le_bytes());
    out.extend_from_slice(bytemuck::cast_slice(indices));
    let length = (out.len() - at - 8) as u64;
    out[at..at + 8].copy_from_slice(&length.to_le_bytes());
    Some(())
}

/// A mesh `pack_mesh` kept (its bytes after their length), None when they are not one.
fn unpack_mesh(bytes: &[u8]) -> Option<Mesh> {
    let mut r = crate::cache::Unpack::new(bytes);
    let mask = r.u8()?;
    let vertices = r.len()?;
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD);
    for (i, attribute) in KEPT_ATTRIBUTES.into_iter().enumerate().filter(|(i, _)| mask & 1 << i != 0) {
        let values = match i {
            0 | 1 => VertexAttributeValues::Float32x3(r.items(vertices)?),
            2 | 4 => VertexAttributeValues::Float32x2(r.items(vertices)?),
            _ => VertexAttributeValues::Float32x4(r.items(vertices)?),
        };
        mesh.insert_attribute(attribute, values);
    }
    let n = r.len()?;
    mesh.insert_indices(Indices::U32(r.items(n)?));
    r.done().then_some(mesh)
}

/// What `MadeMeshes` are made of, hashed: the scene's parts and shared meshes (each's vertices on its own thread),
/// which materials they draw and how, what casts no shadow, which bodies move or are hidden, and the bake's layout (by
/// its key).
fn meshes_key(spawn: &Spawn, bake_key: Option<u64>, digests: &crate::bake::Digests) -> u64 {
    use std::hash::Hasher;
    let scene = spawn.scene;
    // Each part's and mesh's vertices hashed on its own (`bake::Digests`).
    let (parts, meshes) = (digests.parts.iter().copied(), digests.meshes.iter().copied());
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let n = |h: &mut std::collections::hash_map::DefaultHasher, v: u64| h.write(&v.to_le_bytes());
    let text = |h: &mut std::collections::hash_map::DefaultHasher, t: &str| {
        h.write(t.as_bytes());
        h.write(&[0]);
    };
    n(&mut h, u64::from(MESHES_VERSION));
    n(&mut h, bake_key.unwrap_or_default());
    n(&mut h, u64::from(bake_key.is_some()));
    n(&mut h, u64::from(spawn.baked.map_or(0, |b| b.page_size)));
    n(&mut h, u64::from(spawn.keep_still));
    n(&mut h, u64::from(spawn.kept.is_some()));
    for set in [spawn.hidden, spawn.moving] {
        n(&mut h, set.len() as u64);
        for &b in set {
            n(&mut h, b as u64);
        }
    }
    for m in &scene.materials {
        n(&mut h, u64::from(m.opacity.to_bits()));
        n(&mut h, u64::from(m.normal_map.is_some()));
        n(&mut h, u64::from(m.vertex_color));
    }
    for (p, vertices) in scene.parts.iter().zip(parts) {
        n(&mut h, vertices);
        n(&mut h, p.material as u64);
        n(&mut h, p.body.map_or(u64::MAX, |b| b as u64));
        n(&mut h, p.lod.map_or(u64::MAX, |(g, l)| u64::from(g) << 8 | u64::from(l)));
        n(&mut h, p.prims.len() as u64);
        for (path, count) in &p.prims {
            text(&mut h, path);
            n(&mut h, u64::from(*count));
        }
    }
    for m in meshes {
        n(&mut h, m);
    }
    for p in &scene.placements {
        n(&mut h, p.mesh as u64);
        n(&mut h, p.material as u64);
    }
    let mut shadowless: Vec<&String> = scene.shadowless.iter().collect();
    shadowless.sort();
    for path in shadowless {
        text(&mut h, path);
    }
    h.finish()
}
