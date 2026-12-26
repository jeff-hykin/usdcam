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
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap, FogVolume, GlobalAmbientLight, PointLightShadowMap, PointLightTexture, VolumetricLight},
    math::Affine2,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

use bevy::camera::visibility::RenderLayers;

use crate::render::Options;
use crate::scene::{Map, Scene, Vertex, Wrap};

/// A moving body's entity and its frame in the body's (posed each frame as world-from-body times this).
pub(crate) struct Carried {
    pub body: usize,
    pub entity: Entity,
    pub local: Mat4,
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
}

/// A lamp's light, where it is and its intensity (usdcam's units), to choose which few cast shadows.
pub(crate) struct Lamp {
    pub entity: Entity,
    pub position: glam::Vec3,
    pub peak: f32,
}

/// A one-sided lamp's light by direction, for a point light's texture (Bevy's `SequenceHorizontal` cubemap: faces
/// +x, -x, +y, -y, -z, +z side by side, each read as `pbr_lighting.wesl`'s `cubemap_uv` reads it): cos(angle) off the
/// light's -z, times UsdLux shaping's cone (`cone` its half-angle's cosine, -1 none) with its outer `softness` fading,
/// as usdcam 0.1 shaded a lamp.
/// A lamp's reach: where a white surface facing it shows the darkest 8-bit code above black (1/255 of sRGB's range
/// is 1/(255 * 12.92) linear); past that it changes no pixel.
fn lamp_reach(peak: f32) -> f32 {
    if peak <= 0.0 { 0.0 } else { (peak * 255.0 * 12.92).sqrt() }
}

/// A one-sided lamp's share of its axis' light `off_axis` (the cosine) away from it: cos(angle), narrowed to its UsdLux cone.
fn lamp_shaping(off_axis: f32, cone: f32, softness: f32) -> f32 {
    let mut light = off_axis.max(0.0);
    if cone > -1.0 {
        let (edge, full) = (cone, cone + (1.0 - cone) * softness.clamp(0.0, 1.0) + 1e-4);
        let f = ((off_axis - edge) / (full - edge)).clamp(0.0, 1.0);
        light *= f * f * (3.0 - 2.0 * f);
    }
    light
}

/// The light at `p` in usdcam's units (what a white surface facing each light shows), as the meshes' lights give it
/// without shadows: `ambient`, the sun, and when `lamps_on` each lamp's intensity over distance squared, shaped as
/// its point light's mask and faded out at its range as Bevy fades a point light.
pub(crate) fn light_at(scene: &Scene, ambient: glam::Vec3, lamps_on: bool, p: glam::Vec3) -> glam::Vec3 {
    let mut light = ambient + scene.sun.as_ref().map_or(glam::Vec3::ZERO, |s| s.irradiance);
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
/// Lamp `i` of the stage's (its index in `Scene.lamps`) has render layer `LAMP_LAYERS + i`.
const LAMP_LAYERS: usize = 16;

/// Whether a sphere (`center`, `radius`) reaches where lamp `l` sheds light: within its reach and, for a one-sided
/// lamp, inside its cone (its UsdLux cone, or the hemisphere it faces) where its mask is above zero. Nothing outside
/// that can block its light, so nothing outside it casts its shadow.
fn lit_by(l: &crate::scene::Lamp, reach: f32, center: glam::Vec3, radius: f32) -> bool {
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
fn bounding_sphere(positions: impl Iterator<Item = [f32; 3]>, transform: glam::Mat4) -> (glam::Vec3, f32) {
    let (mut low, mut high) = (glam::Vec3::splat(f32::MAX), glam::Vec3::splat(f32::MIN));
    for p in positions {
        low = low.min(glam::Vec3::from(p));
        high = high.max(glam::Vec3::from(p));
    }
    if low.x > high.x {
        return (transform.w_axis.truncate(), 0.0);
    }
    let center = transform.transform_point3((low + high) / 2.0);
    let scale = transform.x_axis.truncate().length().max(transform.y_axis.truncate().length()).max(transform.z_axis.truncate().length());
    (center, (high - low).length() / 2.0 * scale)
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

/// An RGBA8 image and its whole mip chain (box filtered, as usdcam 0.1 mipmapped) as a Bevy image.
fn mipmapped(mut level: image::RgbaImage, srgb: bool, wrap: [Wrap; 2]) -> Image {
    let (w, h) = level.dimensions();
    let levels = 32 - w.max(h).leading_zeros();
    let mut data = Vec::new();
    for _ in 0..levels {
        data.extend_from_slice(level.as_raw());
        let (nw, nh) = ((level.width() / 2).max(1), (level.height() / 2).max(1));
        level = image::imageops::resize(&level, nw, nh, image::imageops::FilterType::Triangle);
    }
    let mut out = Image::new(
        Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        if srgb { TextureFormat::Rgba8UnormSrgb } else { TextureFormat::Rgba8Unorm },
        RenderAssetUsages::RENDER_WORLD,
    );
    out.texture_descriptor.mip_level_count = levels;
    out.sampler = sampler(wrap);
    out
}

fn channel_of(image: &image::RgbaImage, channel: u8) -> impl Fn(u32, u32) -> u8 + '_ {
    let c = usize::from(channel.min(3));
    move |x, y| image.get_pixel(x, y)[c]
}

fn decode(wanted: &Wanted) -> Option<Image> {
    match wanted {
        Wanted::Color { file, raw, wrap } => Some(mipmapped(image::open(file).ok()?.to_rgba8(), !raw, *wrap)),
        Wanted::Normal { file, wrap } => Some(mipmapped(image::open(file).ok()?.to_rgba8(), false, *wrap)),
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
            Some(mipmapped(out, false, *wrap))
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
fn mesh_of(vertices: &[Vertex], tangents: bool, colors: bool) -> Mesh {
    let mut index: HashMap<[u32; 9], u32> = HashMap::new();
    let (mut p, mut n, mut uv, mut rgba, mut ao) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut ix = Vec::with_capacity(vertices.len());
    for v in vertices {
        let key: [u32; 9] = bytemuck::cast(*v);
        let at = *index.entry(key).or_insert_with(|| {
            p.push(v.position);
            n.push(v.normal);
            uv.push([v.uv[0], 1.0 - v.uv[1]]);
            // displayColor is linear (USD's color3f primvars are).
            rgba.push([f32::from(v.color[0]) / 255.0, f32::from(v.color[1]) / 255.0, f32::from(v.color[2]) / 255.0, 1.0]);
            ao.push([f32::from(v.color[3]) / 255.0, 0.0]);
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
    if ao.iter().any(|a| a[0] < 1.0) {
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
    made: HashMap<(usize, bool), crate::render::MaterialHandle>,
}

impl Materials {
    fn get(&mut self, world: &mut World, index: usize, baked: bool) -> crate::render::MaterialHandle {
        self.made
            .entry((index, baked))
            .or_insert_with(|| crate::render::MaterialHandle::new(world, self.standards[index].clone(), baked, self.contact))
            .clone()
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
    // Textures, decoded on every core.
    let mut wanted: Vec<Wanted> = Vec::new();
    for m in &scene.materials {
        if let Some((f, raw)) = &m.texture {
            wanted.push(Wanted::Color { file: f.clone(), raw: *raw, wrap: m.texture_wrap });
        }
        if let Some(n) = &m.normal_map {
            wanted.push(Wanted::Normal { file: n.file.clone(), wrap: n.wrap });
        }
        wanted.extend(metal_rough(m));
    }
    wanted.sort();
    wanted.dedup();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let decoded: Vec<Option<Image>> = std::thread::scope(|s| {
        let handles: Vec<_> = wanted
            .chunks(wanted.len().div_ceil(threads).max(1))
            .map(|chunk| s.spawn(move || chunk.iter().map(decode).collect::<Vec<_>>()))
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
    });
    let mut images: HashMap<Wanted, Handle<Image>> = HashMap::new();
    {
        let mut assets = world.resource_mut::<Assets<Image>>();
        for (w, img) in wanted.iter().zip(decoded) {
            match img {
                Some(img) => {
                    images.insert(w.clone(), assets.add(img));
                }
                None => tracing::warn!(?w, "a texture that does not decode is left out"),
            }
        }
    }

    // Materials.
    let standards: Vec<StandardMaterial> = scene
        .materials
        .iter()
        .map(|m| {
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
            let standard = StandardMaterial {
                base_color: Color::linear_rgba(m.color[0] * s[0], m.color[1] * s[1], m.color[2] * s[2], m.opacity),
                base_color_texture: tex,
                normal_map_texture: normal,
                metallic_roughness_texture: metal_rough_texture,
                clearcoat: m.clearcoat,
                clearcoat_perceptual_roughness: m.clearcoat_roughness,
                perceptual_roughness: m.roughness_map.as_ref().map_or(m.roughness, factor),
                metallic: m.metallic_map.as_ref().map_or(m.metallic.unwrap_or(0.0), factor),
                // usdcam 0.1's diffuse-only materials (no metallic input): Bevy's dielectric 4% reflectance stays.
                emissive: LinearRgba::rgb(m.emission[0], m.emission[1], m.emission[2]),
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
            };
            standard
        })
        .collect();
    let mut materials = Materials { standards, contact: options.grade.occlusion.contact, made: HashMap::new() };
    let drawn = |body: Option<usize>| body.is_none_or(|b| !hidden.contains(&b));
    let carried_by = |body: Option<usize>| body.filter(|b| moving.contains(b));
    let mut carried = Vec::new();

    // Geometry: baked parts once each; shared meshes once, an entity per placement (Bevy batches them).
    let mut part_meshes = Vec::new();
    {
        let mut assets = world.resource_mut::<Assets<Mesh>>();
        for part in scene.parts.iter().filter(|p| drawn(p.body) && !p.vertices.is_empty()) {
            let m = &scene.materials[part.material];
            if m.opacity <= 0.0 {
                continue;
            }
            let mesh = mesh_of(&part.vertices, m.normal_map.is_some(), m.vertex_color);
            let baked = mesh.contains_attribute(Mesh::ATTRIBUTE_UV_1);
            part_meshes.push((assets.add(mesh), part.material, part.body, baked));
        }
    }
    let shared: Vec<(Handle<Mesh>, bool)> = {
        let (mut tangents, mut colors) = (vec![false; scene.meshes.len()], vec![false; scene.meshes.len()]);
        for p in &scene.placements {
            tangents[p.mesh] |= scene.materials[p.material].normal_map.is_some();
            colors[p.mesh] |= scene.materials[p.material].vertex_color;
        }
        let mut assets = world.resource_mut::<Assets<Mesh>>();
        scene
            .meshes
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let mesh = mesh_of(&m.vertices, tangents[i], colors[i]);
                let baked = mesh.contains_attribute(Mesh::ATTRIBUTE_UV_1);
                (assets.add(mesh), baked)
            })
            .collect()
    };
    // Which lamps' shadows a still mesh casts (see `STILL_LAYER`): only when lamps cast shadows at all.
    let lamps_on = options.lamps && !scene.lamps.is_empty();
    let reaches: Vec<f32> = scene.lamps.iter().map(|l| lamp_reach(l.intensity.max_element())).collect();
    let still_layers = |positions: &mut dyn Iterator<Item = [f32; 3]>, transform: glam::Mat4| -> Option<RenderLayers> {
        if !lamps_on || options.grade.night.lamp_shadows == 0 {
            return None;
        }
        let (center, radius) = bounding_sphere(positions, transform);
        let mut layers = RenderLayers::layer(STILL_LAYER);
        for (i, l) in scene.lamps.iter().enumerate() {
            if reaches[i] > 0.0 && lit_by(l, reaches[i], center, radius) {
                layers = layers.with(LAMP_LAYERS + i);
            }
        }
        Some(layers)
    };
    for ((mesh, material, body, baked), part) in part_meshes.into_iter().zip(scene.parts.iter().filter(|p| drawn(p.body) && !p.vertices.is_empty() && scene.materials[p.material].opacity > 0.0)) {
        let handle = materials.get(world, material, baked);
        let mut e = world.spawn((Mesh3d(mesh), Transform::IDENTITY));
        handle.insert(&mut e);
        if let Some(b) = carried_by(body) {
            carried.push(Carried { body: b, entity: e.id(), local: Mat4::IDENTITY });
        } else if let Some(layers) = still_layers(&mut part.vertices.iter().map(|v| v.position), glam::Mat4::IDENTITY) {
            e.insert(layers);
        }
    }
    let mut lods: Vec<Lod> = scene
        .lods
        .iter()
        .map(|g| Lod { center: g.center, radius: g.radius, levels: g.levels, body: g.body, level: None, entities: Vec::new() })
        .collect();
    for p in scene.placements.iter().filter(|p| drawn(p.body) && scene.materials[p.material].opacity > 0.0) {
        let local = mat4(p.transform);
        let (mesh, baked) = shared[p.mesh].clone();
        let handle = materials.get(world, p.material, baked);
        let mut e = world.spawn((Mesh3d(mesh), Transform::from_matrix(local)));
        handle.insert(&mut e);
        if let Some(b) = carried_by(p.body) {
            carried.push(Carried { body: b, entity: e.id(), local });
        } else if let Some(layers) = still_layers(&mut scene.meshes[p.mesh].vertices.iter().map(|v| v.position), p.transform) {
            e.insert(layers);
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

    // Lights.
    let pi = std::f32::consts::PI;
    let sky = crate::sky::cubemap(world, scene);
    let sky_mean = sky.as_ref().map(|d| d.mean);
    let dome = scene.dome.as_ref().map_or(Vec3::ZERO, |d| vec3(d.radiance));
    let lit_by_stage = scene.sun.is_some() || scene.dome.is_some() || lamps_on;
    let headlight_on = options.headlight.unwrap_or(!lit_by_stage);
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
        world.spawn((
            DirectionalLight {
                illuminance: pi * peak,
                color: Color::linear_rgb(sun.irradiance.x / peak, sun.irradiance.y / peak, sun.irradiance.z / peak),
                shadow_maps_enabled: options.shadows && sun.shadows,
                ..default()
            },
            // The cascades reach across the whole stage and no further: nothing past it casts or catches a shadow.
            CascadeShadowConfigBuilder { maximum_distance: (high - low).length().max(1.0), ..default() }.build(),
            // Everything casts the sun's shadow, still geometry too.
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
        let mut masks: HashMap<(u32, u32), Handle<Image>> = HashMap::new();
        for (index, l) in scene.lamps.iter().enumerate() {
            let peak = l.intensity.max_element();
            if peak <= 0.0 {
                continue;
            }
            let color = Color::linear_rgb(l.intensity.x / peak, l.intensity.y / peak, l.intensity.z / peak);
            let lumens = 4.0 * pi * pi * peak;
            let range = lamp_reach(peak);
            let axis = vec3(l.axis).normalize_or(Vec3::NEG_Z);
            let at = Transform::from_translation(vec3(l.position)).looking_to(axis, if axis.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z });
            let mut e = world.spawn((
                PointLight { intensity: lumens, color, range, shadow_maps_enabled: false, ..default() },
                at,
                // Every camera's (layer 0), and its own: its shadow casters are what moves and the still meshes it reaches.
                RenderLayers::from_layers(&[0, LAMP_LAYERS + index]),
            ));
            // Lighting the haze (only while it casts shadows, which Bevy's volumetric light marches through).
            if options.grade.night.volumetric > 0.0 {
                e.insert(VolumetricLight);
            }
            // A one-sided emitter (RectLight, DiskLight) falls off as cos(angle) off its axis, UsdLux shaping narrowing
            // it to a cone: a point light seen through that mask (in the light's frame, its axis -z).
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
            lamps.push(Lamp { entity: e.id(), position: l.position, peak });
        }
    }
    Built { carried, lods, ambient, lamps, clear: if sky.is_some() { Vec3::ZERO } else { dome }, sky, headlight }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn downlight(cone: f32) -> crate::scene::Lamp {
        crate::scene::Lamp { position: glam::Vec3::new(0.0, 0.0, 10.0), axis: glam::Vec3::NEG_Z, intensity: glam::Vec3::splat(100.0), omni: false, cone, softness: 0.0 }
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
            materials: Vec::new(),
            parts: Vec::new(),
            meshes: Vec::new(),
            placements: Vec::new(),
            lods: Vec::new(),
            sun: None,
            dome: None,
            lamps: vec![downlight(60f32.to_radians().cos())],
            tone_map: None,
            scene_lamps: None,
            grade: Default::default(),
            bounds: (glam::Vec3::ZERO, glam::Vec3::ONE),
            splats: Vec::new(),
        };
        let under = light_at(&scene, glam::Vec3::splat(0.05), true, glam::Vec3::new(0.0, 0.0, 0.0));
        let beside = light_at(&scene, glam::Vec3::splat(0.05), true, glam::Vec3::new(30.0, 0.0, 0.0));
        assert!((under.x - (0.05 + 100.0 / 100.0)).abs() < 0.01, "{under}");
        assert!((beside.x - 0.05).abs() < 1e-6, "{beside}");
        assert_eq!(light_at(&scene, glam::Vec3::splat(0.05), false, glam::Vec3::ZERO), glam::Vec3::splat(0.05));
    }
}
