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

//! Light baked onto the stage's still geometry, as games bake theirs: the sky's light with what of it still geometry
//! hides, the light still surfaces bounce once, and the lamps' light with the shadows still geometry casts, per texel
//! of a lightmap. The two lamps that light a texel most are kept apart as a shadowmask (which lamps, and how much of
//! each still geometry leaves unshadowed): the renderer lights those per pixel, so normal maps shade them, and a lamp
//! near the camera takes its live shadow instead. The camera renderer shows the bake on still surfaces in place of
//! the lamps' diffuse light and the ambient light (so neither is counted twice); what moves is lit live.
//!
//! Every shared mesh gets one lightmap layout (planar charts packed into a unit square, its second uv set), and every
//! still instance of it a rectangle of its own in an atlas page, sized by its area. The bake reads the stage only: it
//! is kept in usdcam's cache, never written back into a layer, so a bake never sees an earlier bake.

use std::collections::HashMap;

use bevy::math::Vec3A;
use glam::{Mat4, Vec2, Vec3};
use rayon::prelude::*;

use crate::scene::{Lamp, Scene, Vertex};

/// How a bake is made.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Settings {
    /// Lightmap texels per meter of surface (a texel is 1 / this meters on a side): 10 keeps a lamp post's shadow (about 15 cm wide), which 5 blurs away.
    pub texels_per_meter: f32,
    /// Texels on a side of an atlas page.
    pub page_size: u32,
    /// Rays per texel toward the sky.
    pub sky_rays: u32,
    /// How close to a lamp an occluder may be and still not shadow it, meters (a lamp's own fixture around its
    /// light, as Bevy's shadow maps' near plane leaves it out).
    pub lamp_near: f32,
    /// Rays per texel gathering the light still surfaces bounce onto it (one bounce: the lamps' light where each
    /// lands, times that surface's color); 0 for direct light alone.
    #[serde(default)]
    pub bounce_rays: u32,
    /// Rays from each bounce's surface gathering a second bounce onto it; 0 for one bounce.
    #[serde(default)]
    pub second_bounce_rays: u32,
    /// Bounces of light baked (1 to any): past the second, each second-bounce ray follows on, one ray a bounce, its
    /// light carried by the colors it met. Left out of a bake's key at 2 (the bakes made before it count 2).
    #[serde(default = "two_bounces", skip_serializing_if = "is_two_bounces")]
    pub bounces: u32,
    /// A map needing more than `MAX_PAGES` pages keeps its texel density (the pages streamed by the renderer, those
    /// near the cameras on the GPU), its instances packed an area at a time so a page holds one place; off: the
    /// density lowered until all fit. Left out of a bake's key when off.
    #[serde(default, skip_serializing_if = "is_false")]
    pub stream_pages: bool,
    /// How many of the lamps lighting a texel its shadowmask keeps apart (1 to `MAX_SLOTS`, Unity's 4): the renderer
    /// lights those per pixel (normal maps, live shadows near the camera), the rest are in its baked light.
    #[serde(default = "default_slot_lamps")]
    pub slot_lamps: u32,
    /// Streamed (`stream_pages`), how many pages are lit at once (each held until written: 16 bytes a texel, 256 MB
    /// at 4096 on a side), while those before are written. Left out of a bake's key (it changes no texel).
    #[serde(default = "default_pages_at_once", skip_serializing)]
    pub pages_at_once: u32,
    /// How many texels are lit as one batch (each held with its point and normal until lit, ~80 bytes: 4 M is ~320
    /// MB). Left out of a bake's key (it changes no texel).
    #[serde(default = "default_texels_at_once", skip_serializing)]
    pub texels_at_once: u32,
    /// Light the texels on the GPU (`gpu_bake`: hardware ray queries, as Unity's and Unreal's GPU lightmappers),
    /// where it has them; else, and off, on the CPU. Its noise differs from the CPU's, so it is in a bake's key when on.
    #[serde(default, skip_serializing_if = "is_false")]
    pub gpu: bool,
    /// Texels the GPU lights a submission: a long one would trip a driver's watchdog. Left out of a bake's key.
    #[serde(default = "default_gpu_texels_per_submit", skip_serializing)]
    pub gpu_texels_per_submit: u32,
    /// A texel's brightest bounce sample is capped at this many times the mean of its others (0: not capped): a
    /// bounce ray landing right beside a lamp would show as a speck ("firefly").
    #[serde(default = "default_bounce_clamp")]
    pub bounce_clamp: f32,
}

fn default_bounce_clamp() -> f32 {
    4.0
}

fn default_gpu_texels_per_submit() -> u32 {
    1 << 16
}

fn default_texels_at_once() -> u32 {
    1 << 22
}

fn default_pages_at_once() -> u32 {
    4
}

fn default_slot_lamps() -> u32 {
    MAX_SLOTS as u32
}

/// The most lamps a texel's shadowmask keeps (two bytes each: the lamp plus one, how much of it is unshadowed).
pub const MAX_SLOTS: usize = 4;

impl Default for Settings {
    fn default() -> Self {
        Settings { texels_per_meter: 10.0, page_size: 4096, sky_rays: 32, lamp_near: 0.1, bounce_rays: 8, second_bounce_rays: 4, bounces: 2, stream_pages: false, slot_lamps: MAX_SLOTS as u32, pages_at_once: default_pages_at_once(), texels_at_once: default_texels_at_once(), gpu: false, gpu_texels_per_submit: default_gpu_texels_per_submit(), bounce_clamp: default_bounce_clamp() }
    }
}

/// What lights still geometry, in usdcam's units (a white surface facing a light of irradiance `E` shows `E`).
pub struct Light<'a> {
    /// The lamps that light the stage (none when its lamps are off).
    pub lamps: &'a [Lamp],
    /// The sky's radiance from a direction (z up), what a surface open to all of it shows.
    pub sky: &'a (dyn Fn(Vec3) -> Vec3 + Sync),
    /// The moon baked with the lamps (the way its light travels, a surface facing it lit this), its shadow in a slot
    /// (`MOON_SLOT`) where it lights a texel more than the lamps; None leaves it to the live lights.
    pub moon: Option<(Vec3, Vec3)>,
}

/// A still instance's place in the atlas: its page and the rectangle (in that page's uv, min then max) its mesh's
/// layout fills.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Slot {
    pub page: u32,
    pub rect: [f32; 4],
    /// The instance's texels are its mesh's (`Baked::mesh_texels`) times 2 to this power (-4 to 3).
    #[serde(default)]
    pub scale_exponent: i8,
}

/// A baked stage.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Baked {
    pub page_size: u32,
    /// Per page, its texels' light (linear rgb, usdcam's units) row by row from the top, a = 1 where a surface covers it.
    pub pages: Vec<Vec<[half::f16; 4]>>,
    /// Per page, the lamps the renderer lights its texels with live (a shadowmask, as games bake one): the
    /// `Settings::slot_lamps` that light it most (up to `MAX_SLOTS`), each as its index plus one (0: none) and how much of it still geometry leaves unshadowed (0 to
    /// 255), so their light (its cone, fade and distance, computed per pixel) follows a normal map exactly, and a lamp
    /// near the camera can take its live shadow instead. Their light is not in `pages`; other lamps' is.
    #[serde(default)]
    pub slots: Vec<Vec<[u8; 2 * MAX_SLOTS]>>,
    /// Per shared mesh: its triangle soup's lightmap uv per vertex (None: no still instance of it is baked).
    pub mesh_uvs: Vec<Option<Vec<[f32; 2]>>>,
    /// Per shared mesh: its lightmap uv in [0, 1] spans this many texels (times 2^`Slot::scale_exponent`).
    #[serde(default)]
    pub mesh_texels: Vec<Option<[f32; 2]>>,
    /// Per placement: where it is in the atlas (None: not baked, it moves, is hidden or is too fine).
    pub placements: Vec<Option<Slot>>,
    /// Per part (geometry merged across the stage): its baked tiles, each its own instance.
    pub parts: Vec<Vec<Tile>>,
    /// With a baked moon (`Light::moon`), still geometry's shadow of it for what is lit live (`MoonMap`).
    #[serde(default)]
    pub moon: Option<MoonMap>,
    /// Per page, the ground its instances cover (x and y, min then max), for streaming the pages near the cameras.
    #[serde(default)]
    pub page_bounds: Vec<[f32; 4]>,
}

/// Still geometry's shadow of the moon, as a picture looking along its light (an orthographic shadow map, drawn once
/// as games cache a static one): per texel the distance along the light from a plane above the stage to the first
/// still surface, so what is lit live (props too fine to bake, cars, people) takes the shadow of a roof above it.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MoonMap {
    /// Texels on a side, and meters a texel spans.
    pub size: u32,
    pub cell: f32,
    /// Texel (0, 0)'s corner on the plane, and the plane's axes (across, down); the light travels along their cross.
    pub origin: [f32; 3],
    pub u: [f32; 3],
    pub v: [f32; 3],
    /// Rows from the first, meters (`MOON_MAP_FAR` where nothing still lies below).
    pub depth: Vec<f32>,
}

/// Texels on a side of `MoonMap` (a street 400 m across: 10 cm a texel).
pub const MOON_MAP_SIZE: u32 = 4096;
/// `MoonMap::depth` where the light meets nothing (the largest whole number a half float holds exactly).
pub const MOON_MAP_FAR: f32 = 2047.0;

/// A square of a part's triangles (`TILE` meters on a side, by their centers), baked as an instance of its own.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Tile {
    /// The part's triangles in it (by index).
    pub triangles: Vec<u32>,
    /// Their corners' lightmap uv, three a triangle in that order.
    pub uvs: Vec<[f32; 2]>,
    pub slot: Slot,
}

/// A part's tiles are this many meters on a side: small enough that a whole street merged into one part keeps the
/// bake's texel size (a page holds `page_size / texels_per_meter` meters of a tile's layout across).
pub const TILE: f32 = 32.0;

impl Baked {
    /// Everything but the pages' texels.
    pub fn clone_without_pages(&self) -> Baked {
        Baked {
            page_size: self.page_size,
            pages: Vec::new(),
            slots: Vec::new(),
            mesh_uvs: self.mesh_uvs.clone(),
            mesh_texels: self.mesh_texels.clone(),
            placements: self.placements.clone(),
            parts: self.parts.clone(),
            moon: self.moon.clone(),
            page_bounds: self.page_bounds.clone(),
        }
    }
}

/// What a bake is made from, hashed: every still triangle and where it is, the lamps, the sky's radiance over a
/// fixed set of directions, the settings, and this module's version. Equal keys, equal bakes.
pub fn key(scene: &Scene, still: &dyn Fn(Option<usize>) -> bool, light: &Light, settings: &Settings) -> u64 {
    hash_inputs(scene, still, light, settings, &mut |h, geometry| {
        let vertices = match geometry {
            Geometry::Mesh(i) => &scene.meshes[i].vertices,
            Geometry::Part(i) => &scene.parts[i].vertices,
        };
        std::hash::Hasher::write(h, bytemuck::cast_slice(vertices));
    })
}

/// Each mesh's and part's vertices hashed on its own, on every core: what `quick_key` and `world::meshes_key` hash in their place.
pub(crate) struct Digests {
    pub meshes: Vec<u64>,
    pub parts: Vec<u64>,
}

impl Digests {
    pub(crate) fn of(scene: &Scene) -> Digests {
        use rayon::prelude::*;
        use std::hash::Hasher;
        let hash = |vertices: &[Vertex]| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            h.write(bytemuck::cast_slice(vertices));
            h.finish()
        };
        Digests { meshes: scene.meshes.par_iter().map(|m| hash(&m.vertices)).collect(), parts: scene.parts.par_iter().map(|p| hash(&p.vertices)).collect() }
    }
}

/// Changes whenever `quick_key` would hash its inputs otherwise.
const QUICK_VERSION: u64 = 1;

/// `key`'s inputs with each mesh's and part's vertices as its digest (`Digests`), ~1 ms against `key`'s ~40 ms; the cache keeps the key each found (`cache::bake_key`).
pub(crate) fn quick_key(scene: &Scene, still: &dyn Fn(Option<usize>) -> bool, light: &Light, settings: &Settings, digests: &Digests) -> u64 {
    use std::hash::Hasher;
    let inputs = hash_inputs(scene, still, light, settings, &mut |h, geometry| {
        let digest = match geometry {
            Geometry::Mesh(i) => digests.meshes[i],
            Geometry::Part(i) => digests.parts[i],
        };
        h.write(&digest.to_le_bytes());
    });
    let mut h = std::collections::hash_map::DefaultHasher::new();
    h.write(&QUICK_VERSION.to_le_bytes());
    h.write(&inputs.to_le_bytes());
    h.finish()
}

/// A scene's mesh or part, by index.
enum Geometry {
    Mesh(usize),
    Part(usize),
}

/// `key`'s hash, each mesh's and part's vertices written by `vertices`.
fn hash_inputs(scene: &Scene, still: &dyn Fn(Option<usize>) -> bool, light: &Light, settings: &Settings, vertices: &mut dyn FnMut(&mut std::collections::hash_map::DefaultHasher, Geometry)) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    VERSION.hash(&mut h);
    for i in 0..scene.meshes.len() {
        vertices(&mut h, Geometry::Mesh(i));
    }
    // Moving bodies are left out of the bake, so where they stand (a robot's start pose) must not change its key.
    for p in &scene.placements {
        let still = still(p.body);
        h.write(&[u8::from(still)]);
        if still {
            h.write(bytemuck::cast_slice(&p.transform.to_cols_array()));
            h.write(&(p.mesh as u64).to_le_bytes());
            h.write(&p.lod.map_or([u8::MAX; 5], |(g, l)| { let g = g.to_le_bytes(); [g[0], g[1], g[2], g[3], l] }));
        }
    }
    for (i, part) in scene.parts.iter().enumerate() {
        let still = still(part.body);
        h.write(&[u8::from(still)]);
        if still {
            h.write(&part.lod.map_or([u8::MAX; 5], |(g, l)| { let g = g.to_le_bytes(); [g[0], g[1], g[2], g[3], l] }));
            vertices(&mut h, Geometry::Part(i));
        }
    }
    if let Some((way, irradiance)) = light.moon {
        // The moon's bake has its own version (3: a texel's share of it, its bounce, its picture), so a change to it leaves lamp-only bakes be.
        h.write(&3u32.to_le_bytes());
        h.write(bytemuck::cast_slice(&[way.to_array(), irradiance.to_array()]));
    }
    for l in light.lamps {
        h.write(bytemuck::cast_slice(&[l.position.to_array(), l.axis.to_array(), l.intensity.to_array()]));
        h.write(bytemuck::cast_slice(&[l.cone, l.softness, f32::from(u8::from(l.omni))]));
    }
    // The sky as the bake sees it: its radiance over a fixed spiral of directions.
    for k in 0..512 {
        let z = 1.0 - (k as f32 + 0.5) / 256.0;
        let phi = k as f32 * 2.399_963;
        let r = (1.0 - z * z).max(0.0).sqrt();
        h.write(bytemuck::cast_slice(&(light.sky)(Vec3::new(r * phi.cos(), r * phi.sin(), z)).to_array()));
    }
    h.write(&serde_json::to_vec(settings).unwrap_or_default());
    // Streamed pages' own layout version: a change to how they are packed leaves the other bakes be.
    if settings.stream_pages {
        h.write(&STREAMED_VERSION.to_le_bytes());
    }
    h.finish()
}

fn two_bounces() -> u32 {
    2
}

fn is_two_bounces(bounces: &u32) -> bool {
    *bounces == 2
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// Changes whenever streamed pages (`Settings::stream_pages`) would be packed or kept otherwise.
const STREAMED_VERSION: u32 = 3;

/// Changes whenever this module's bake would differ for the same inputs.
const VERSION: u32 = 18;

/// A mesh's lightmap layout: its triangle soup's uv per vertex in its own meters, and the layout's size in meters.
struct Layout {
    uv: Vec<Vec2>,
    size: Vec2,
    /// The charts' own area (without the gutters between them), square meters.
    used: f32,
}

/// The triangle soup laid out flat: triangles sharing an edge and facing within `CHART_ANGLE` of their chart's
/// first make a chart, each projected onto its plane, the charts packed in rows `gutter` apart.
fn layout(vertices: &[Vertex], gutter: f32) -> Layout {
    let triangles = vertices.len() / 3;
    let position = |i: usize| Vec3::from(vertices[i].position);
    let normal = |t: usize| {
        let (a, b, c) = (position(3 * t), position(3 * t + 1), position(3 * t + 2));
        (b - a).cross(c - a).normalize_or(Vec3::Z)
    };
    // Triangles by edge, an edge by its ends' positions (quantized to a tenth of a millimeter).
    let key = |p: Vec3| (p * 1e4).round().as_ivec3().to_array();
    let mut by_edge: HashMap<([i32; 3], [i32; 3]), Vec<usize>> = HashMap::new();
    for t in 0..triangles {
        for e in 0..3 {
            let (a, b) = (key(position(3 * t + e)), key(position(3 * t + (e + 1) % 3)));
            by_edge.entry(if a < b { (a, b) } else { (b, a) }).or_default().push(t);
        }
    }
    let cos_chart = CHART_ANGLE.to_radians().cos();
    let mut chart_of = vec![usize::MAX; triangles];
    let mut charts: Vec<(Vec3, Vec<usize>)> = Vec::new();
    for seed in 0..triangles {
        if chart_of[seed] != usize::MAX {
            continue;
        }
        let n = normal(seed);
        let id = charts.len();
        let mut members = vec![seed];
        chart_of[seed] = id;
        let mut at = 0;
        while at < members.len() {
            let t = members[at];
            at += 1;
            for e in 0..3 {
                let (a, b) = (key(position(3 * t + e)), key(position(3 * t + (e + 1) % 3)));
                for &u in &by_edge[&if a < b { (a, b) } else { (b, a) }] {
                    if chart_of[u] == usize::MAX && normal(u).dot(n) >= cos_chart {
                        chart_of[u] = id;
                        members.push(u);
                    }
                }
            }
        }
        charts.push((n, members));
    }
    // Each chart flat on its plane, from its corner.
    let mut uv = vec![Vec2::ZERO; vertices.len()];
    let mut sizes = Vec::with_capacity(charts.len());
    for (n, members) in &charts {
        let u_axis = n.any_orthonormal_vector();
        let v_axis = n.cross(u_axis);
        let (mut low, mut high) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
        for &t in members {
            for k in 0..3 {
                let p = position(3 * t + k);
                let q = Vec2::new(p.dot(u_axis), p.dot(v_axis));
                uv[3 * t + k] = q;
                low = low.min(q);
                high = high.max(q);
            }
        }
        for &t in members {
            for k in 0..3 {
                uv[3 * t + k] -= low;
            }
        }
        sizes.push((high - low).max(Vec2::ZERO));
    }
    // Rows of charts, tallest first, in a square about as wide as their area.
    let area: f32 = sizes.iter().map(|s| (s.x + gutter) * (s.y + gutter)).sum();
    let widest = sizes.iter().map(|s| s.x).fold(0.0f32, f32::max);
    let width = area.sqrt().max(widest) + gutter;
    let mut order: Vec<usize> = (0..charts.len()).collect();
    order.sort_by(|&a, &b| sizes[b].y.total_cmp(&sizes[a].y));
    let (mut x, mut y, mut row) = (gutter, gutter, 0.0f32);
    let mut offset = vec![Vec2::ZERO; charts.len()];
    for c in order {
        if x + sizes[c].x + gutter > width && x > gutter {
            (x, y) = (gutter, y + row + gutter);
            row = 0.0;
        }
        offset[c] = Vec2::new(x, y);
        x += sizes[c].x + gutter;
        row = row.max(sizes[c].y);
    }
    let size = Vec2::new(width, y + row + gutter);
    for t in 0..triangles {
        for k in 0..3 {
            uv[3 * t + k] += offset[chart_of[t]];
        }
    }
    let used = sizes.iter().map(|s| s.x * s.y).sum();
    Layout { uv, size, used }
}

/// Triangles facing within this many degrees of a chart's first triangle join it.
const CHART_ANGLE: f32 = 20.0;
/// Texels between charts and between instances, so a bilinear lookup in one never reaches the next.
const GUTTER_TEXELS: f32 = 2.0;

/// One still instance to bake: its triangle soup in its own frame, where it is, and its mesh's layout.
struct Instance<'a> {
    vertices: &'a [Vertex],
    transform: Mat4,
    layout: usize,
    /// Its texels on a side, and its texels per layout meter.
    texels: (u32, u32),
    density: f32,
}

impl Instance<'_> {
    fn area(&self) -> u64 {
        u64::from(self.texels.0) * u64::from(self.texels.1)
    }
}

/// Whether a mesh is coarse enough for its lightmap: at least two texels for each of its triangles. A finer one (a
/// car, a sign, a railing) would be lit by a few texels shared across many faces, so it is lit live, as games light
/// their props; it still casts its shadows into the bake.
fn coarse_enough(vertices: &[Vertex], layout: &Layout, texels_per_meter: f32) -> bool {
    let texels = layout.size.x * layout.size.y * texels_per_meter * texels_per_meter;
    // Most of its layout its own surface, not the gutters between many small charts (a small, detailed prop).
    texels >= 2.0 * (vertices.len() / 3) as f32 && layout.used >= MOSTLY_SURFACE * layout.size.x * layout.size.y
}

/// The least share of a layout its charts must fill for the mesh to be baked.
const MOSTLY_SURFACE: f32 = 0.3;

impl<'a> Instance<'a> {
    /// As many texels as its layout at `texels_per_meter` of the layout's own meters (every instance of a mesh the
    /// same, so they share its lightmap uvs), fewer when that would not fit `max`.
    fn new(vertices: &'a [Vertex], transform: Mat4, layout: usize, layouts: &[Layout], texels_per_meter: f32, _max: f32) -> Instance<'a> {
        let size = layouts[layout].size;
        let density = texels_per_meter;
        let texels = (size * density).ceil().max(Vec2::ONE);
        Instance { vertices, transform, layout, texels: (texels.x as u32, texels.y as u32), density }
    }
}

/// Instances smaller than this many texels across are left to the live lights (a bollard, a sign): a lightmap that
/// small says nothing a live light would not.
const SMALLEST: u32 = 4;
/// The most pages a bake fills (a 4 x 4 grid of them is one texture of 16384 texels a side, Metal's largest).
pub const MAX_PAGES: u32 = 16;

/// Bake the stage's still geometry: parts and placements not on a `moving` or `hidden` body. Each lod group's
/// levels are all baked (any may be shown); every still triangle at its group's finest level occludes.
/// Whether this machine's GPU can light a bake (`Settings::gpu`: hardware ray queries).
pub fn gpu_available() -> bool {
    crate::gpu_bake::available()
}

static CPU_FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many times this process's GPU bakes failed (out of memory) and their texels were lit on the CPU instead.
pub fn cpu_fallbacks() -> u64 {
    CPU_FALLBACKS.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn bake(scene: &Scene, still: &dyn Fn(Option<usize>) -> bool, light: &Light, settings: &Settings) -> Baked {
    bake_into(scene, still, light, settings, None)
}

/// A page handed over as soon as it is lit: its number, its light, its slots and the ground its instances cover.
pub type PageSink<'a> = &'a mut (dyn FnMut(u32, Vec<[half::f16; 4]>, Vec<[u8; 2 * MAX_SLOTS]>, [f32; 4]) + Send);

/// `bake`, with `sink` each page lit on its own and handed over (the returned bake then holds no pages or slots), so
/// a map of hundreds of pages never holds more than one.
pub fn bake_into(scene: &Scene, still: &dyn Fn(Option<usize>) -> bool, light: &Light, settings: &Settings, sink: Option<PageSink>) -> Baked {
    bake_some(scene, still, light, settings, None, sink)
}

/// `bake_into` lighting only the first `receivers` placements and parts (a cell; its neighbors after it shadow and bounce), no moon picture.
pub(crate) fn bake_some(scene: &Scene, still: &dyn Fn(Option<usize>) -> bool, light: &Light, settings: &Settings, receivers: Option<(usize, usize)>, mut sink: Option<PageSink>) -> Baked {
    let (placements_lit, parts_lit) = receivers.unwrap_or((usize::MAX, usize::MAX));
    let started = std::time::Instant::now();
    let log = |phase: &str| {
        if std::env::var_os("USDCAM_BAKE_LOG").is_some() {
            eprintln!("bake: {phase} at {:.1} s", started.elapsed().as_secs_f64());
        }
    };
    // Parts in tiles: (part, its triangles in the tile, the tile's triangle soup).
    let mut tiles: Vec<(usize, Vec<u32>, Vec<Vertex>)> = Vec::new();
    for (i, part) in scene.parts.iter().enumerate().take(parts_lit).filter(|(_, p)| still(p.body) && p.lod.is_none_or(|(_, level)| level == 0) && !p.vertices.is_empty()) {
        let mut by_tile: std::collections::BTreeMap<(i32, i32), Vec<u32>> = std::collections::BTreeMap::new();
        for (t, tri) in part.vertices.chunks_exact(3).enumerate() {
            let p = [0, 1, 2].map(|k| Vec3::from(tri[k].position));
            // A triangle longer than a tile (a roof, a far plane) is left to the live lights: it would make its
            // tile as large as itself.
            if (0..3).any(|k| p[k].distance(p[(k + 1) % 3]) > TILE) {
                continue;
            }
            let c = (p[0] + p[1] + p[2]) / 3.0;
            by_tile.entry(((c.x / TILE).floor() as i32, (c.y / TILE).floor() as i32)).or_default().push(t as u32);
        }
        for (_, triangles) in by_tile {
            let soup: Vec<Vertex> = triangles.iter().flat_map(|&t| part.vertices[3 * t as usize..3 * t as usize + 3].iter().copied()).collect();
            tiles.push((i, triangles, soup));
        }
    }
    let reaches: Vec<f32> = light.lamps.iter().map(|l| crate::world::lamp_reach(l.intensity.max_element())).collect();
    // Each mesh at its finest lod level among its placements, and its largest scale among them (a mesh in
    // centimeters is placed at a hundredth): its texels per layout unit, the same for every instance.
    let scale_of = |m: Mat4| m.x_axis.truncate().length().max(m.y_axis.truncate().length()).max(m.z_axis.truncate().length());
    let mut mesh_level = vec![i32::MAX; scene.meshes.len()];
    let mut scales: Vec<Vec<f32>> = vec![Vec::new(); scene.meshes.len()];
    for p in scene.placements.iter().filter(|p| still(p.body)) {
        mesh_level[p.mesh] = mesh_level[p.mesh].min(p.lod.map_or(0, |(_, level)| i32::from(level)));
        scales[p.mesh].push(scale_of(p.transform));
    }
    // The median of its placements' scales; a placement far from it gets its own power of two of texels.
    let mesh_scale: Vec<f32> = scales
        .iter_mut()
        .map(|v| {
            v.sort_by(f32::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(1.0)
        })
        .collect();
    let exponent = |p: &crate::scene::Placement| -> i8 { (scale_of(p.transform) / mesh_scale[p.mesh].max(1e-9)).log2().round().clamp(-4.0, 3.0) as i8 };
    // Instances, each as many texels as its layout at the density (fewer when it would not fit a page); the whole
    // density lowered until they fit `MAX_PAGES`, the layouts made again each time so their gutters stay
    // `GUTTER_TEXELS` wide.
    let max = (settings.page_size as f32 - 2.0 * GUTTER_TEXELS).max(1.0);
    let mut density_scale = 1.0f32;
    loop {
    let mesh_density = |m: usize| density_scale * settings.texels_per_meter * 0.5f32.powi(mesh_level[m]) * mesh_scale[m];
    let mut layouts: Vec<Layout> = Vec::new();
    let mut mesh_layout: Vec<Option<usize>> = vec![None; scene.meshes.len()];
    for p in scene.placements.iter().take(placements_lit).filter(|p| still(p.body)) {
        if mesh_layout[p.mesh].is_none() && !scene.meshes[p.mesh].vertices.is_empty() {
            mesh_layout[p.mesh] = Some(layouts.len());
            layouts.push(layout(&scene.meshes[p.mesh].vertices, GUTTER_TEXELS / mesh_density(p.mesh).max(1e-6)));
        }
    }
    let tile_density = density_scale * settings.texels_per_meter;
    let tile_layout: Vec<usize> = tiles
        .iter()
        .map(|(_, _, soup)| {
            layouts.push(layout(soup, GUTTER_TEXELS / tile_density));
            layouts.len() - 1
        })
        .collect();
    let mut instances: Vec<(Kind, usize, Instance)> = Vec::new();
    for (i, p) in scene.placements.iter().enumerate().take(placements_lit) {
        if let (true, Some(l)) = (still(p.body), mesh_layout[p.mesh]) {
            if !coarse_enough(&scene.meshes[p.mesh].vertices, &layouts[l], settings.texels_per_meter * mesh_scale[p.mesh]) {
                continue;
            }
            // A coarser lod level is shown only farther off: half the texels per meter for each level down.
            let density = mesh_density(p.mesh) * 2f32.powi(i32::from(exponent(p)));
            instances.push((Kind::Placement, i, Instance::new(&scene.meshes[p.mesh].vertices, p.transform, l, &layouts, density, max)));
        }
    }
    for (k, (_, _, soup)) in tiles.iter().enumerate() {
        let l = tile_layout[k];
        if coarse_enough(soup, &layouts[l], settings.texels_per_meter) {
            instances.push((Kind::Tile, k, Instance::new(soup, Mat4::IDENTITY, l, &layouts, tile_density, max)));
        }
    }
    // Too small to say anything a live light would not, or too large for a page: lit live.
    instances.retain(|(_, _, inst)| inst.texels.0.min(inst.texels.1) >= SMALLEST && (inst.texels.0.max(inst.texels.1) as f32) <= max);
    // Only what a lamp lights is baked (its shadows are what live lights cannot afford); the rest keeps the live
    // ambient. A stage without lamps, or with a baked moon, bakes everything.
    if !light.lamps.is_empty() && light.moon.is_none() {
        instances.retain(|(_, _, inst)| {
            let (center, radius) = crate::world::bounding_sphere(inst.vertices.iter().map(|v| v.position), inst.transform);
            light.lamps.iter().zip(&reaches).any(|(l, &reach)| reach > 0.0 && crate::world::lit_by(l, reach, center, radius))
        });
    }
    if std::env::var_os("USDCAM_BAKE_LOG").is_some() {
        let mut by_size: Vec<usize> = (0..instances.len()).collect();
        by_size.sort_by_key(|&i| std::cmp::Reverse(instances[i].2.texels.0 as u64 * instances[i].2.texels.1 as u64));
        for &i in by_size.iter().take(12) {
            let (kind, index, inst) = &instances[i];
            let l = &layouts[inst.layout];
            let (center, radius) = crate::world::bounding_sphere(inst.vertices.iter().map(|v| v.position), inst.transform);
            eprintln!(
                "bake: big {} {index}: {}x{} texels, layout {:.0}x{:.0} m ({:.0}% charts), {} triangles, at {center} r {radius:.0}",
                if matches!(kind, Kind::Placement) { "placement" } else { "tile" },
                inst.texels.0, inst.texels.1, l.size.x, l.size.y, 100.0 * l.used / (l.size.x * l.size.y), inst.vertices.len() / 3
            );
        }
    }
    // Pages, filled in rows, tallest first; streamed (`Settings::stream_pages`), an area at a time first, so a page
    // holds one place: areas a quarter of a page's flat ground across at this density (a street's walls, kerbs and
    // props hold several times its ground's surface, so a page's worth of ground fills many pages).
    let page = settings.page_size;
    let mut order: Vec<usize> = (0..instances.len()).collect();
    let area = page as f32 / (density_scale * settings.texels_per_meter).max(1e-6) / 4.0;
    let centers: Vec<Vec3> = instances.iter().map(|(_, _, inst)| crate::world::bounding_sphere(inst.vertices.iter().map(|v| v.position), inst.transform).0).collect();
    let area_of = |i: usize| if settings.stream_pages { ((centers[i].x / area).floor() as i32, (centers[i].y / area).floor() as i32) } else { (0, 0) };
    order.sort_by_key(|&i| (area_of(i), std::cmp::Reverse(instances[i].2.texels.1)));
    let g = GUTTER_TEXELS as u32;
    let (mut pages, mut x, mut y, mut row) = (0u32, g, g, 0u32);
    let mut placed = vec![(0u32, 0u32, 0u32); instances.len()];
    let mut last_area = None;
    for i in order {
        let (w, h) = instances[i].2.texels;
        if x + w + g > page {
            (x, y, row) = (g, y + row + g, 0);
        }
        // A new area starts a new page only when the last one's is well filled (else small areas waste pages).
        let new_area = settings.stream_pages && last_area.is_some_and(|a| a != area_of(i)) && y > page / 2;
        last_area = Some(area_of(i));
        if pages == 0 || y + h + g > page || new_area {
            (pages, x, y, row) = (pages + 1, g, g, 0);
        }
        placed[i] = (pages - 1, x, y);
        x += w + g;
        row = row.max(h);
    }
    if pages > MAX_PAGES && !settings.stream_pages {
        density_scale *= (MAX_PAGES as f32 / pages as f32).sqrt() * 0.95;
        log(&format!("{pages} pages: texels per meter down to {:.2}", density_scale * settings.texels_per_meter));
        continue;
    }
    log("laid out and packed");
    let masks = Masks::new(scene);
    log("read the cut-out textures");
    // The occluders: every still triangle (finest lod level only), each mesh once (`occluders`).
    let occluders = crate::occluders::Occluders::new(scene, still);
    let (placed_triangles, held_triangles) = occluders.counts();
    log(&format!("built the occluders' bvhs ({placed_triangles} triangles placed, {held_triangles} held)"));
    // Whether a surface stops light where a ray meets it (else it is cut out or see-through there).
    let any_masks = masks.any();
    let solid = |material: usize, uv: &[[f32; 2]; 3], triangle: &obvhs::triangle::Triangle, at: Vec3A| !any_masks || masks.blocks(material, uv, triangle, at);
    let ray = |from: Vec3, dir: Vec3, end: f32| obvhs::ray::Ray::new(Vec3A::from_array(from.to_array()), Vec3A::from_array(dir.to_array()), 0.0, end);
    let open = |from: Vec3, to: Vec3, stop_short: f32| -> bool {
        let d = to - from;
        let length = d.length();
        if length <= stop_short {
            return true;
        }
        occluders.open(ray(from, d / length, length - stop_short), &solid)
    };
    let sky_open = |from: Vec3, dir: Vec3| -> bool { occluders.open(ray(from, dir, f32::INFINITY), &solid) };
    // Each material's color as light bounces off it: its color times its texture's mean (linear), once.
    let albedos = albedos(scene);
    // The light a still surface first met along `dir` from `from` gives back: the lamps' light on it (through their
    // cone masks, range fade and shadows, as `texel_light` lights a texel) times its color; black where none is met.
    let first_bounce = |from: Vec3, dir: Vec3| -> Option<(Vec3, Vec3, Vec3, Vec3)> {
        let found = occluders.closest(ray(from, dir, f32::INFINITY), &solid)?;
        let [v0, v1, v2] = found.triangle;
        let mut normal = (v1 - v0).cross(v2 - v0).normalize_or(Vec3::Z);
        if normal.dot(dir) > 0.0 {
            normal = -normal;
        }
        let at = from + dir * found.t;
        let off = at + normal * (1e-3 + at.abs().max_element() * 2e-6);
        let mut e = Vec3::ZERO;
        for (i, l) in light.lamps.iter().enumerate() {
            let to = at - l.position;
            let d2 = to.length_squared().max(1e-4);
            let reach2 = reaches[i] * reaches[i];
            if d2 >= reach2 {
                continue;
            }
            let toward = -to.normalize();
            let cosine = normal.dot(toward);
            if cosine <= 0.0 {
                continue;
            }
            let shaping = if l.omni { 1.0 } else { crate::world::lamp_shaping(-toward.dot(l.axis.normalize_or(Vec3::NEG_Z)), l.cone, l.softness) };
            let window = (1.0 - (d2 / reach2).powi(2)).clamp(0.0, 1.0).powi(2);
            let incoming = l.intensity * shaping * window * cosine / d2;
            if incoming.max_element() > 0.0 && open(off, l.position, settings.lamp_near) {
                e += incoming;
            }
        }
        // The baked moon's light there too, so a covered spot it does not reach takes what it lights around it.
        if let Some((way, irradiance)) = light.moon {
            let cosine = normal.dot(-way);
            if cosine > 0.0 && sky_open(off, -way) {
                e += irradiance * cosine;
            }
        }
        // And the sky's, one ray halfway between its face and straight up (a ground outside a garage throws the sky's
        // light in too; a ceiling, facing down, sees none).
        if settings.second_bounce_rays > 0 {
            let up = (normal + Vec3::Z).normalize_or(Vec3::Z);
            if normal.z > -0.99 && sky_open(off, up) {
                e += (light.sky)(up) * (0.5 + 0.5 * normal.z);
            }
        }
        let albedo = albedos[found.material];
        Some((e * albedo, off, normal, albedo))
    };
    // What a still surface met along `dir` gives back: its own light (`first_bounce`) and, with
    // `Settings::second_bounce_rays`, what the surfaces it sees give it in turn, times its color (two bounces, so a
    // covered spot takes the light the ground outside throws onto the walls and ceiling around it).
    let bounced = |from: Vec3, dir: Vec3| -> Vec3 {
        let Some((given, off, normal, albedo)) = first_bounce(from, dir) else { return Vec3::ZERO };
        let k = if settings.bounces >= 2 { settings.second_bounce_rays } else { 0 };
        if k == 0 {
            return given;
        }
        let (tangent, bitangent) = (normal.any_orthonormal_vector(), normal.cross(normal.any_orthonormal_vector()));
        // A fixed rotation per hit, from where it lies, so neighbouring texels' gathers do not line up.
        let spin = (off.x * 12.9898 + off.y * 78.233 + off.z * 37.719).sin().fract().abs() * std::f32::consts::TAU;
        let mut second = Vec3::ZERO;
        for j in 0..k {
            let (r, phi) = (((j as f32 + 0.5) / k as f32).sqrt(), spin + j as f32 * 2.399_963);
            let (x, y) = (r * phi.cos(), r * phi.sin());
            let d = (tangent * x + bitangent * y + normal * (1.0 - x * x - y * y).max(0.0).sqrt()).normalize();
            let Some((mut leaving, mut at, mut facing, mut carried)) = first_bounce(off, d) else { continue };
            // Bounces past the second: the path goes on one cosine-weighted ray at a time, each surface's light
            // carried back by the colors before it.
            for extra in 2..settings.bounces {
                let (t, b) = (facing.any_orthonormal_vector(), facing.cross(facing.any_orthonormal_vector()));
                let u = (at.x * 39.346 + at.y * 11.135 + at.z * 83.155 + extra as f32 * 7.31).sin().fract().abs();
                let v = (at.x * 73.156 + at.y * 52.235 + at.z * 9.151 + extra as f32 * 3.17).sin().fract().abs();
                let (r, phi) = (u.sqrt(), v * std::f32::consts::TAU);
                let (x, y) = (r * phi.cos(), r * phi.sin());
                let onward = (t * x + b * y + facing * (1.0 - x * x - y * y).max(0.0).sqrt()).normalize();
                let Some((g, next_at, next_facing, color)) = first_bounce(at, onward) else { break };
                leaving += carried * g;
                carried *= color;
                (at, facing) = (next_at, next_facing);
            }
            second += leaving;
        }
        given + albedo * second / k as f32
    };
    // A texel's point moved off what it lies inside (as Godot's lightmapper unoccludes): a ray along the surface
    // that meets a back face within a texel has started inside a wall, so the point goes to that wall's outside.
    let unocclude = |point: Vec3, face: Vec3, texel: f32| -> Vec3 {
        if occluders.is_empty() {
            return point;
        }
        let base = point + face * texel * 0.01;
        let tangent = face.any_orthonormal_vector();
        let mut best = (texel, base);
        for dir in [tangent, face.cross(tangent), -tangent, -face.cross(tangent)] {
            if let Some(found) = occluders.closest(ray(base, dir, texel), &solid) {
                let [v0, v1, v2] = found.triangle;
                let n = (v1 - v0).cross(v2 - v0).normalize_or_zero();
                if n.dot(dir) > 0.0 && found.t < best.0 {
                    best = (found.t, base + dir * found.t + n * texel * 0.1);
                }
            }
        }
        best.1
    };
    let mut page_bounds = vec![[f32::MAX, f32::MAX, f32::MIN, f32::MIN]; pages as usize];
    for (i, (_, _, inst)) in instances.iter().enumerate() {
        let (center, radius) = crate::world::bounding_sphere(inst.vertices.iter().map(|v| v.position), inst.transform);
        let b = &mut page_bounds[placed[i].0 as usize];
        *b = [b[0].min(center.x - radius), b[1].min(center.y - radius), b[2].max(center.x + radius), b[3].max(center.y + radius)];
    }
    type PageTexels = std::sync::Mutex<Vec<[half::f16; 4]>>;
    type PageSlots = std::sync::Mutex<Vec<[u8; 2 * MAX_SLOTS]>>;
    let new_page = || (std::sync::Mutex::new(vec![[half::f16::ZERO; 4]; (page * page) as usize]), std::sync::Mutex::new(vec![[0u8; 2 * MAX_SLOTS]; (page * page) as usize]));
    // An instance's texels to light: where each is in it, its point (moved off what it lies inside), normal and face;
    // and the lamps whose light reaches the instance at all.
    let gather = |i: usize| -> (Vec<(usize, Vec3, Vec3, Vec3)>, Vec<usize>) {
        let inst = &instances[i].2;
        let (w, h) = inst.texels;
        let mut lit = vec![[0.0f32; 4]; (w * h) as usize];
        let mut texels: Vec<(usize, Vec3, Vec3, Vec3)> = Vec::new();
        let uv = &layouts[inst.layout].uv;
        let normal_matrix = inst.transform.inverse().transpose();
        // The lamps whose light reaches this instance at all.
        let (center, radius) = crate::world::bounding_sphere(inst.vertices.iter().map(|v| v.position), inst.transform);
        let lamps: Vec<usize> = (0..light.lamps.len()).filter(|&l| reaches[l] > 0.0 && crate::world::lit_by(&light.lamps[l], reaches[l], center, radius)).collect();
        for (t, tri) in inst.vertices.chunks_exact(3).enumerate() {
            let q: [Vec2; 3] = [0, 1, 2].map(|k| uv[3 * t + k] * inst.density);
            let p: [Vec3; 3] = [0, 1, 2].map(|k| inst.transform.transform_point3(Vec3::from(tri[k].position)));
            let n: [Vec3; 3] = [0, 1, 2].map(|k| normal_matrix.transform_vector3(Vec3::from(tri[k].normal)).normalize_or(Vec3::Z));
            let face = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or(Vec3::Z);
            let area = (q[1] - q[0]).perp_dot(q[2] - q[0]);
            if area.abs() < 1e-12 {
                continue;
            }
            let (low, high) = (q[0].min(q[1]).min(q[2]), q[0].max(q[1]).max(q[2]));
            let before = texels.len();
            for ty in (low.y.floor().max(0.0) as u32)..=(high.y.ceil().min(h as f32 - 1.0) as u32) {
                for tx in (low.x.floor().max(0.0) as u32)..=(high.x.ceil().min(w as f32 - 1.0) as u32) {
                    let c = Vec2::new(tx as f32 + 0.5, ty as f32 + 0.5);
                    let b = [(q[1] - c).perp_dot(q[2] - c) / area, (q[2] - c).perp_dot(q[0] - c) / area, (q[0] - c).perp_dot(q[1] - c) / area];
                    if b.iter().any(|&x| x < -0.0) {
                        continue;
                    }
                    let at = (ty * w + tx) as usize;
                    if lit[at][3] > 0.0 {
                        continue;
                    }
                    let point = p[0] * b[0] + p[1] * b[1] + p[2] * b[2];
                    let mut nrm = (n[0] * b[0] + n[1] * b[1] + n[2] * b[2]).normalize_or(face);
                    if nrm.dot(face) < 0.0 {
                        nrm = -nrm;
                    }
                    lit[at][3] = 1.0;
                    texels.push((at, point, nrm, face));
                }
            }
            // A triangle smaller than a texel still lights the texel it lies in.
            if texels.len() == before {
                let c = ((q[0] + q[1] + q[2]) / 3.0).floor().clamp(Vec2::ZERO, Vec2::new(w as f32 - 1.0, h as f32 - 1.0));
                let at = (c.y as u32 * w + c.x as u32) as usize;
                if lit[at][3] == 0.0 {
                    let nrm = ((n[0] + n[1] + n[2]) / 3.0).normalize_or(face);
                    lit[at][3] = 1.0;
                    texels.push((at, (p[0] + p[1] + p[2]) / 3.0, if nrm.dot(face) < 0.0 { -nrm } else { nrm }, face));
                }
            }
        }
        let texel = 1.0 / inst.density.max(1e-6);
        texels.par_iter_mut().for_each(|t| t.1 = unocclude(t.1, t.3, texel));
        (texels, lamps)
    };
    // On the GPU (`Settings::gpu`), where it can.
    let gpu = settings.gpu.then(|| {
        let (shapes, placements) = occluders.parts();
        let mut materials = masks.gpu_materials(&albedos);
        // A placement naming a material the stage lacks is solid and white, as the CPU's rays take it.
        let named = placements.iter().map(|p| p.1 + 1).max().unwrap_or(0);
        materials.0.resize(materials.0.len().max(named), crate::gpu_bake::GpuMaterial { albedo: [1.0; 3], mask: -1, ..bytemuck::Zeroable::zeroed() });
        let far = 2.0 * (scene.bounds.1 - scene.bounds.0).length() + 1000.0;
        let inputs = crate::gpu_bake::Inputs { shapes, placements, materials: materials.0, masks: materials.1, far };
        crate::gpu_bake::GpuBaker::new(&inputs, light, &reaches, settings)
    });
    let gpu = match gpu {
        Some(Ok(gpu)) => {
            log("made the GPU bake's acceleration structures");
            Some(gpu)
        }
        Some(Err(error)) => {
            CPU_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tracing::warn!(%error, "the bake's texels are lit on the CPU");
            None
        }
        None => None,
    };
    // Texels lit (`texel_light`): on the GPU, or in parallel on the CPU (so a large instance, a street's ground, is not
    // one thread's work).
    let light_texels = |jobs: &[Job]| -> Vec<(Vec3, [u8; 2 * MAX_SLOTS])> {
        if let Some(gpu) = &gpu {
            let mut lamp_ids: Vec<u32> = Vec::new();
            let mut last: Option<(*const usize, u32)> = None;
            let gpu_jobs: Vec<crate::gpu_bake::GpuJob> = jobs
                .iter()
                .map(|j| {
                    let offset = match last {
                        Some((at, offset)) if at == j.lamps.as_ptr() => offset,
                        _ => {
                            let offset = lamp_ids.len() as u32;
                            lamp_ids.extend(j.lamps.iter().map(|&l| l as u32));
                            last = Some((j.lamps.as_ptr(), offset));
                            offset
                        }
                    };
                    crate::gpu_bake::GpuJob {
                        point: j.point.to_array(),
                        texel: j.texel,
                        normal: j.normal.to_array(),
                        lamp_offset: offset,
                        face: j.face.to_array(),
                        lamp_count: j.lamps.len() as u32,
                        seed: [j.seed as u32, (j.seed >> 32) as u32],
                        pad: [0; 2],
                    }
                })
                .collect();
            match gpu.light(&gpu_jobs, &lamp_ids) {
                Ok(lit) => return lit,
                Err(error) => {
                    CPU_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    tracing::warn!(%error, "a batch of the bake's texels is lit on the CPU");
                }
            }
        }
        jobs.par_iter().map(|j| texel_light(j.point, j.normal, j.face, j.texel, j.lamps, light, &reaches, settings, j.seed, &open, &sky_open, &bounced)).collect()
    };
    // An instance's lit texels into its page, dilated past its edges.
    let finish = |i: usize, texels: &[(usize, Vec3, Vec3, Vec3)], light_of: &[(Vec3, [u8; 2 * MAX_SLOTS])], page_data: &PageTexels, slot_data: &PageSlots| {
        let (_, ox, oy) = placed[i];
        let (w, h) = instances[i].2.texels;
        let mut lit = vec![[0.0f32; 4]; (w * h) as usize];
        let mut slots = vec![[0u8; 2 * MAX_SLOTS]; (w * h) as usize];
        for (&(at, ..), &(e, s)) in texels.iter().zip(light_of) {
            // Light is never below zero; rounding leaves -1e-7 and negative zeros, which the atlas's unsigned formats
            // cannot hold.
            let unsigned = |v: f32| if v > 0.0 { v } else { 0.0 };
            lit[at] = [unsigned(e.x), unsigned(e.y), unsigned(e.z), 1.0];
            slots[at] = s;
        }
        let covered: Vec<bool> = lit.iter().map(|t| t[3] > 0.0).collect();
        dilate(&mut lit, w, h);
        dilate_nearest(&mut slots, covered, w, h);
        let mut page_texels = page_data.lock().unwrap_or_else(|p| p.into_inner());
        for y in 0..h {
            for x in 0..w {
                let v = lit[(y * w + x) as usize];
                page_texels[((oy + y) * page + ox + x) as usize] = v.map(half::f16::from_f32);
            }
        }
        drop(page_texels);
        let mut page_slots = slot_data.lock().unwrap_or_else(|p| p.into_inner());
        for y in 0..h {
            for x in 0..w {
                page_slots[((oy + y) * page + ox + x) as usize] = slots[(y * w + x) as usize];
            }
        }
    };
    // Instances `members` (each with its page's data), gathered, lit and finished a batch of `texels_at_once` texels
    // at a time.
    let fill = |members: &[(usize, &PageTexels, &PageSlots)]| {
        let at_once = settings.texels_at_once.max(1) as u64;
        let mut start = 0;
        while start < members.len() {
            let mut end = start;
            let mut count = 0u64;
            while end < members.len() && (end == start || count + instances[members[end].0].2.area() <= at_once) {
                count += instances[members[end].0].2.area();
                end += 1;
            }
            let batch = &members[start..end];
            let gathered: Vec<(Vec<(usize, Vec3, Vec3, Vec3)>, Vec<usize>)> = batch.par_iter().map(|&(i, _, _)| gather(i)).collect();
            let jobs: Vec<Job> = batch
                .iter()
                .zip(&gathered)
                .flat_map(|(&(i, _, _), (texels, lamps))| {
                    let texel = 1.0 / instances[i].2.density.max(1e-6);
                    texels.iter().map(move |&(at, point, normal, face)| Job { point, normal, face, texel, lamps, seed: (i as u64) << 32 | at as u64 })
                })
                .collect();
            let lit = light_texels(&jobs);
            drop(jobs);
            let mut offsets = Vec::with_capacity(batch.len());
            let mut at = 0;
            for (texels, _) in &gathered {
                offsets.push(at);
                at += texels.len();
            }
            batch.par_iter().zip(&gathered).zip(offsets).for_each(|((&(i, page_data, slot_data), (texels, _)), at)| finish(i, texels, &lit[at..at + texels.len()], page_data, slot_data));
            start = end;
        }
    };
    fn unlock<T>(m: std::sync::Mutex<T>) -> T {
        m.into_inner().unwrap_or_else(|p| p.into_inner())
    }
    let (pages_out, slots_out): (Vec<Vec<[half::f16; 4]>>, Vec<Vec<[u8; 2 * MAX_SLOTS]>>) = match sink.as_mut() {
        // `pages_at_once` pages lit together, their instances in parallel, while the ones before are handed over.
        Some(sink) => {
            let mut members: Vec<Vec<usize>> = vec![Vec::new(); pages as usize];
            for (i, &(pg, _, _)) in placed.iter().enumerate() {
                members[pg as usize].push(i);
            }
            let at_once = settings.pages_at_once.max(1) as usize;
            let light_pages = |first: usize| -> Vec<(PageTexels, PageSlots)> {
                let data: Vec<(PageTexels, PageSlots)> = (first..(first + at_once).min(pages as usize)).map(|_| new_page()).collect();
                let all: Vec<(usize, &PageTexels, &PageSlots)> = (0..data.len()).flat_map(|k| members[first + k].iter().map(|&i| (i, &data[k].0, &data[k].1)).collect::<Vec<_>>()).collect();
                fill(&all);
                data
            };
            let mut hand_over = |first: usize, lit: Vec<(PageTexels, PageSlots)>| {
                for (k, (texels, slots)) in lit.into_iter().enumerate() {
                    sink((first + k) as u32, unlock(texels), unlock(slots), page_bounds[first + k]);
                }
            };
            let mut done: Option<(usize, Vec<(PageTexels, PageSlots)>)> = None;
            for first in (0..pages as usize).step_by(at_once) {
                let before = done.take();
                let (lit, ()) = rayon::join(|| light_pages(first), || if let Some((at, lit)) = before { hand_over(at, lit) });
                done = Some((first, lit));
                log(&format!("lit pages to {} of {pages}", (first + at_once).min(pages as usize)));
            }
            if let Some((at, lit)) = done {
                hand_over(at, lit);
            }
            (Vec::new(), Vec::new())
        }
        None => {
            let data: Vec<(PageTexels, PageSlots)> = (0..pages).map(|_| new_page()).collect();
            let all: Vec<(usize, &PageTexels, &PageSlots)> = (0..instances.len()).map(|i| (i, &data[placed[i].0 as usize].0, &data[placed[i].0 as usize].1)).collect();
            fill(&all);
            data.into_iter().map(|(t, s)| (unlock(t), unlock(s))).unzip()
        }
    };
    log("lit every texel");
    // The moon's picture: a plane past the stage's far side from it, square to its light, one ray a texel.
    let moon = light.moon.filter(|_| !occluders.is_empty() && receivers.is_none()).map(|(way, _)| {
        let way = way.normalize_or(Vec3::NEG_Z);
        let (low, high) = scene.bounds;
        let center = (low + high) / 2.0;
        let radius = ((high - low) / 2.0).length().clamp(1.0, MOON_MAP_FAR / 2.0 - 1.0);
        let (u, v) = (way.any_orthonormal_vector(), way.cross(way.any_orthonormal_vector()));
        let size = MOON_MAP_SIZE;
        let cell = 2.0 * radius / size as f32;
        let origin = center - way * radius - (u + v) * radius;
        let depth: Vec<f32> = (0..size * size)
            .into_par_iter()
            .map(|k| {
                let from = origin + u * ((k % size) as f32 + 0.5) * cell + v * ((k / size) as f32 + 0.5) * cell;
                occluders.closest(ray(from, way, f32::INFINITY), &solid).map_or(MOON_MAP_FAR, |found| found.t.min(MOON_MAP_FAR))
            })
            .collect();
        MoonMap { size, cell, origin: origin.to_array(), u: u.to_array(), v: v.to_array(), depth }
    });
    log("drew the moon's still shadow");
    // Where each instance is, in its page's uv; each mesh's layout as uv in [0, 1].
    let mut baked = Baked {
        page_size: page,
        pages: pages_out,
        slots: slots_out,
        mesh_uvs: vec![None; scene.meshes.len()],
        mesh_texels: vec![None; scene.meshes.len()],
        placements: vec![None; scene.placements.len()],
        parts: vec![Vec::new(); scene.parts.len()],
        moon,
        page_bounds,
    };
    let unit = |l: &Layout| l.uv.iter().map(|q| (*q / l.size).to_array()).collect::<Vec<_>>();
    let mut used = vec![false; layouts.len()];
    for (_, _, inst) in &instances {
        used[inst.layout] = true;
    }
    for (m, l) in mesh_layout.iter().enumerate() {
        if let Some(l) = l.filter(|l| used[*l]) {
            baked.mesh_uvs[m] = Some(unit(&layouts[l]));
            baked.mesh_texels[m] = Some((layouts[l].size * mesh_density(m)).to_array());
        }
    }

    for (i, (kind, index, inst)) in instances.iter().enumerate() {
        let (pg, x, y) = placed[i];
        // The layout's whole size, which the instance's texels cover at its density.
        let size = layouts[inst.layout].size * inst.density;
        let scale_exponent = match kind {
            Kind::Placement => exponent(&scene.placements[*index]),
            Kind::Tile => 0,
        };
        let slot = Slot { page: pg, rect: [x as f32 / page as f32, y as f32 / page as f32, (x as f32 + size.x) / page as f32, (y as f32 + size.y) / page as f32], scale_exponent };
        match kind {
            Kind::Placement => baked.placements[*index] = Some(slot),
            Kind::Tile => {
                let (part, triangles, _) = &tiles[*index];
                baked.parts[*part].push(Tile { triangles: triangles.clone(), uvs: unit(&layouts[tile_layout[*index]]), slot });
            }
        }
    }
    return baked;
    }
}

/// The cut-out and see-through materials, for rays to pass where light would: a material below half opacity lets
/// light through, and one whose texture's alpha is its opacity does where that alpha is below its threshold (half
/// when it blends).
struct Masks {
    /// Per material: None when it is solid everywhere, else its texture's alpha (rows from the top) and how it is read.
    by_material: Vec<Option<Mask>>,
    clear: Vec<bool>,
}

struct Mask {
    alpha: std::sync::Arc<image::GrayImage>,
    material: crate::scene::Material,
    threshold: f32,
}

impl Masks {
    fn new(scene: &Scene) -> Masks {
        // Each texture's alpha, decoded once however many materials share it.
        let mut opened: HashMap<String, Option<std::sync::Arc<image::GrayImage>>> = HashMap::new();
        let by_material = scene
            .materials
            .iter()
            .map(|m| {
                let (file, _) = m.texture.as_ref().filter(|_| m.opacity_from_texture)?;
                let alpha = opened
                    .entry(file.clone())
                    .or_insert_with(|| match image::open(file) {
                        Ok(img) => {
                            let rgba = img.to_rgba8();
                            let (w, h) = rgba.dimensions();
                            Some(std::sync::Arc::new(image::GrayImage::from_fn(w, h, |x, y| image::Luma([rgba.get_pixel(x, y)[3]]))))
                        }
                        Err(error) => {
                            tracing::warn!(file, %error, "a cut-out texture does not open; the bake takes it as solid");
                            None
                        }
                    })
                    .clone()?;
                Some(Mask { alpha, material: m.clone(), threshold: m.alpha_cutoff.unwrap_or(0.5) })
            })
            .collect();
        Masks { by_material, clear: scene.materials.iter().map(|m| m.opacity < 0.5).collect() }
    }

    /// Each material as the GPU bake's rays meet it (its color as light bounces off it, `albedos`), and the cut-out
    /// masks' alpha pictures its layers name.
    fn gpu_materials(&self, albedos: &[Vec3]) -> (Vec<crate::gpu_bake::GpuMaterial>, Vec<&image::GrayImage>) {
        let mut pictures: Vec<&image::GrayImage> = Vec::new();
        let mut layer_of: HashMap<*const image::GrayImage, i32> = HashMap::new();
        let wrap = |w: crate::scene::Wrap| match w {
            crate::scene::Wrap::Repeat => 0,
            crate::scene::Wrap::Clamp => 1,
            crate::scene::Wrap::Mirror => 2,
            crate::scene::Wrap::Black => 3,
        };
        let materials = (0..self.clear.len())
            .map(|k| {
                let mut out = crate::gpu_bake::GpuMaterial { albedo: albedos.get(k).copied().unwrap_or(Vec3::ONE).to_array(), clear: u32::from(self.clear[k]), mask: -1, ..bytemuck::Zeroable::zeroed() };
                if let Some(Some(mask)) = self.by_material.get(k) {
                    let picture: &image::GrayImage = &mask.alpha;
                    out.mask = *layer_of.entry(picture as *const _).or_insert_with(|| {
                        pictures.push(picture);
                        pictures.len() as i32 - 1
                    });
                    let m = &mask.material;
                    out.wrap = [wrap(m.texture_wrap[0]), wrap(m.texture_wrap[1])];
                    if let Some(st) = m.st_transform {
                        out.has_st = 1;
                        out.st0 = [st[0][0], st[0][1], st[0][2], 0.0];
                        out.st1 = [st[1][0], st[1][1], st[1][2], 0.0];
                    }
                    out.alpha = [m.texture_scale[3], m.texture_bias[3], m.opacity, mask.threshold];
                }
                out
            })
            .collect();
        (materials, pictures)
    }

    fn any(&self) -> bool {
        self.clear.iter().any(|&c| c) || self.by_material.iter().any(Option::is_some)
    }

    /// Whether the surface of `material` blocks light at `at` on `triangle` (texture coordinates `uv` at its corners).
    fn blocks(&self, material: usize, uv: &[[f32; 2]; 3], triangle: &obvhs::triangle::Triangle, at: Vec3A) -> bool {
        if self.clear.get(material).copied().unwrap_or(false) {
            return false;
        }
        let Some(Some(mask)) = self.by_material.get(material) else { return true };
        let (a, b, c) = (triangle.v0, triangle.v1, triangle.v2);
        let n = (b - a).cross(c - a);
        let area = n.length_squared();
        if area <= 0.0 {
            return true;
        }
        let w0 = (b - at).cross(c - at).dot(n) / area;
        let w1 = (c - at).cross(a - at).dot(n) / area;
        let w2 = 1.0 - w0 - w1;
        let mut st = [0, 1].map(|k| uv[0][k] * w0 + uv[1][k] * w1 + uv[2][k] * w2);
        if let Some(m) = mask.material.st_transform {
            st = [m[0][0] * st[0] + m[0][1] * st[1] + m[0][2], m[1][0] * st[0] + m[1][1] * st[1] + m[1][2]];
        }
        let (w, h) = mask.alpha.dimensions();
        let wrap = |v: f32, mode: crate::scene::Wrap| -> Option<f32> {
            match mode {
                crate::scene::Wrap::Repeat => Some(v.rem_euclid(1.0)),
                crate::scene::Wrap::Clamp => Some(v.clamp(0.0, 1.0)),
                crate::scene::Wrap::Mirror => Some({
                    let f = v.rem_euclid(2.0);
                    if f > 1.0 { 2.0 - f } else { f }
                }),
                crate::scene::Wrap::Black => (0.0..=1.0).contains(&v).then_some(v),
            }
        };
        let (Some(s), Some(t)) = (wrap(st[0], mask.material.texture_wrap[0]), wrap(st[1], mask.material.texture_wrap[1])) else {
            return false;
        };
        // USD's st has v up; the image's rows run down.
        let (x, y) = (((s * w as f32) as u32).min(w - 1), (((1.0 - t) * h as f32) as u32).min(h - 1));
        let alpha = mask.alpha.get_pixel(x, y)[0] as f32 / 255.0 * mask.material.texture_scale[3] + mask.material.texture_bias[3];
        alpha * mask.material.opacity >= mask.threshold
    }
}

/// A texel to light (`texel_light`): its point, normal, face and size, the lamps reaching its instance, its seed.
struct Job<'a> {
    point: Vec3,
    normal: Vec3,
    face: Vec3,
    texel: f32,
    lamps: &'a [usize],
    seed: u64,
}

#[derive(Clone, Copy)]
enum Kind {
    Placement,
    Tile,
}

/// The light at a texel: each lamp's (its intensity through its cone mask and range fade, over distance squared,
/// times the cosine at the surface) where nothing still lies between, and the sky's through the rays that leave
/// the stage (cosine weighted, so their mean is what the surface shows). The two lamps that light it most (of the
/// first `SLOT_LAMPS`, `Settings::slot_lamps` of them) are left out of it, as its slots (`Baked::slots`), for the renderer to light it with.
#[allow(clippy::too_many_arguments)]
fn texel_light(
    point: Vec3,
    normal: Vec3,
    face: Vec3,
    texel: f32,
    lamps: &[usize],
    light: &Light,
    reaches: &[f32],
    settings: &Settings,
    seed: u64,
    open: &dyn Fn(Vec3, Vec3, f32) -> bool,
    sky_open: &dyn Fn(Vec3, Vec3) -> bool,
    bounced: &dyn Fn(Vec3, Vec3) -> Vec3,
) -> (Vec3, [u8; 2 * MAX_SLOTS]) {
    // Off the surface by a little more than the float error of its distance from the origin.
    let from = point + face * (1e-3 + point.abs().max_element() * 2e-6);
    let luminance = |c: Vec3| c.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    // Each lamp that reaches it: (lamp, its light before its cone and fade, those, whether nothing shadows it).
    let mut reaching: Vec<(usize, Vec3, f32, f32)> = Vec::new();
    for &i in lamps {
        let l = &light.lamps[i];
        let to = point - l.position;
        let d2 = to.length_squared().max(1e-4);
        let reach2 = reaches[i] * reaches[i];
        if d2 >= reach2 {
            continue;
        }
        let toward = -to.normalize();
        let cosine = normal.dot(toward);
        if cosine <= 0.0 {
            continue;
        }
        let shaping = if l.omni { 1.0 } else { crate::world::lamp_shaping(-toward.dot(l.axis.normalize_or(Vec3::NEG_Z)), l.cone, l.softness) };
        let window = (1.0 - (d2 / reach2).powi(2)).clamp(0.0, 1.0).powi(2);
        let incoming = l.intensity * cosine / d2;
        if (incoming * shaping * window).max_element() > 0.0 {
            reaching.push((i, incoming, shaping * window, f32::from(u8::from(open(from, l.position, settings.lamp_near)))));
        }
    }
    if let Some((way, irradiance)) = light.moon {
        let cosine = normal.dot(-way);
        if cosine > 0.0 {
            // How much of the texel sees it: a 4x4 grid of rays across it, so a shadow's edge is a gradient, not a step.
            let (u, v) = (face.any_orthonormal_vector(), face.cross(face.any_orthonormal_vector()));
            let seen = (0..16).filter(|k| sky_open(from + (u * ((k % 4) as f32 - 1.5) + v * ((k / 4) as f32 - 1.5)) * (texel / 4.0), -way)).count();
            reaching.push((MOON_SLOT - 1, irradiance * cosine, 1.0, seen as f32 / 16.0));
        }
    }
    // The brightest (unshadowed, so a shadow is in its slot) go in the slots, the rest in the light.
    reaching.sort_by(|a, b| luminance(b.1 * b.2).total_cmp(&luminance(a.1 * a.2)));
    let mut slots = [0u8; 2 * MAX_SLOTS];
    let keep = (settings.slot_lamps as usize).clamp(1, MAX_SLOTS);
    let mut e = Vec3::ZERO;
    let mut taken = 0;
    for &(i, incoming, shaped, unshadowed) in &reaching {
        let shown = shaped * unshadowed;
        if taken < keep && (i < SLOT_LAMPS || i == MOON_SLOT - 1) {
            slots[2 * taken] = (i + 1) as u8;
            slots[2 * taken + 1] = (unshadowed * 255.0).round() as u8;
            taken += 1;
        } else {
            e += incoming * shown;
        }
    }
    let n = settings.sky_rays.max(1);
    let (tangent, bitangent) = (normal.any_orthonormal_vector(), normal.cross(normal.any_orthonormal_vector()));
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 40) as f32 / (1u64 << 24) as f32
    };
    let side = (n as f32).sqrt().ceil() as u32;
    let mut sky = Vec3::ZERO;
    for k in 0..n {
        // Stratified over the disk, lifted to the hemisphere (cosine weighted).
        let (sx, sy) = ((k % side) as f32 + next(), (k / side) as f32 + next());
        let (r, phi) = ((sx / side as f32).min(1.0).sqrt(), sy / side as f32 * std::f32::consts::TAU);
        let (x, y) = (r * phi.cos(), r * phi.sin());
        let dir = (tangent * x + bitangent * y + normal * (1.0 - x * x - y * y).max(0.0).sqrt()).normalize();
        if dir.dot(face) > 0.0 && sky_open(from, dir) {
            let radiance = (light.sky)(dir);
            sky += radiance;
        }
    }
    // One bounce: what still surfaces in each (cosine-weighted) direction give back of the lamps' light on them.
    let k = settings.bounce_rays;
    let mut bounce = Vec3::ZERO;
    // The brightest bounce sample, capped at `Settings::bounce_clamp` times the others' mean (a firefly: one ray
    // landing beside a lamp).
    let mut brightest = Vec3::ZERO;
    for j in 0..k {
        // Stratified in radius, cosine weighted.
        let (r, phi) = (((j as f32 + next()) / k as f32).sqrt(), next() * std::f32::consts::TAU);
        let (x, y) = (r * phi.cos(), r * phi.sin());
        let dir = (tangent * x + bitangent * y + normal * (1.0 - x * x - y * y).max(0.0).sqrt()).normalize();
        if dir.dot(face) > 0.0 {
            let given = bounced(from, dir);
            bounce += given;
            if luminance(given) > luminance(brightest) {
                brightest = given;
            }
        }
    }
    if settings.bounce_clamp > 0.0 && k > 1 {
        let cap = settings.bounce_clamp * luminance(bounce - brightest) / (k - 1) as f32;
        let peak = luminance(brightest);
        if peak > cap {
            bounce -= brightest * (1.0 - cap / peak);
        }
    }
    (e + sky / n as f32 + if k > 0 { bounce / k as f32 } else { Vec3::ZERO }, slots)
}

/// The lamps a texel's slots can name (an index in a byte, and the renderer's table of them): the rest are baked whole.
pub const SLOT_LAMPS: usize = 64;

/// A slot naming the moon (`Light::moon`), past the lamps': the renderer's table holds it after theirs.
pub const MOON_SLOT: usize = SLOT_LAMPS + 1;

/// `dilate` for the slots: an uncovered texel takes a covered neighbor's (lamp indices are not averaged).
fn dilate_nearest(slots: &mut [[u8; 2 * MAX_SLOTS]], mut covered: Vec<bool>, w: u32, h: u32) {
    for _ in 0..GUTTER_TEXELS as u32 + 1 {
        let before = covered.clone();
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                let at = (y * w as i64 + x) as usize;
                if before[at] {
                    continue;
                }
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx >= 0 && ny >= 0 && nx < w as i64 && ny < h as i64 && before[(ny * w as i64 + nx) as usize] {
                        slots[at] = slots[(ny * w as i64 + nx) as usize];
                        covered[at] = true;
                        break;
                    }
                }
            }
        }
    }
}

/// Fill a rectangle's uncovered texels from their covered neighbors, a few rings out, so bilinear lookups at the
/// edges of charts never mix in black.
fn dilate(lit: &mut [[f32; 4]], w: u32, h: u32) {
    for _ in 0..GUTTER_TEXELS as u32 + 1 {
        let before = lit.to_vec();
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                let at = (y * w as i64 + x) as usize;
                if before[at][3] > 0.0 {
                    continue;
                }
                let (mut sum, mut count) = ([0.0f32; 3], 0.0);
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx >= 0 && ny >= 0 && nx < w as i64 && ny < h as i64 {
                        let v = before[(ny * w as i64 + nx) as usize];
                        if v[3] > 0.0 {
                            for c in 0..3 {
                                sum[c] += v[c];
                            }
                            count += 1.0;
                        }
                    }
                }
                if count > 0.0 {
                    // Marked filled (not covered: a = 0.5), so the next ring grows from it.
                    lit[at] = [sum[0] / count, sum[1] / count, sum[2] / count, 0.5];
                }
            }
        }
    }
}

/// Per gprim (by path): how many of its triangles the bake holds and how many it has. A placement's triangles are
/// all baked or none; a part's are baked tile by tile (a triangle longer than a tile stays live).
pub fn baked_prims(scene: &Scene, baked: &Baked) -> std::collections::BTreeMap<String, (u32, u32)> {
    let mut prims: std::collections::BTreeMap<String, (u32, u32)> = std::collections::BTreeMap::new();
    for (p, slot) in scene.placements.iter().zip(&baked.placements) {
        // A coarser lod level is read from its model alone (its path is the model's, not the stage's) and never baked.
        if p.prim.is_empty() || p.lod.is_some_and(|(_, level)| level > 0) {
            continue;
        }
        let triangles = (scene.meshes[p.mesh].vertices.len() / 3) as u32;
        let entry = prims.entry(p.prim.clone()).or_default();
        entry.0 += if slot.is_some() { triangles } else { 0 };
        entry.1 += triangles;
    }
    for (part, tiles) in scene.parts.iter().zip(&baked.parts) {
        // Each gprim's triangles in the part: a run of them, in the order the part took them.
        let mut owner: Vec<usize> = Vec::with_capacity(part.vertices.len() / 3);
        for (index, (_, vertices)) in part.prims.iter().enumerate() {
            owner.extend(std::iter::repeat_n(index, (vertices / 3) as usize));
        }
        let mut done = vec![0u32; part.prims.len()];
        for tile in tiles {
            for &t in &tile.triangles {
                if let Some(&o) = owner.get(t as usize) {
                    done[o] += 1;
                }
            }
        }
        for ((prim, vertices), done) in part.prims.iter().zip(done) {
            let entry = prims.entry(prim.clone()).or_default();
            entry.0 += done;
            entry.1 += vertices / 3;
        }
    }
    prims
}

/// A USD layer to sublayer over the stage, marking what the bake holds: on each gprim `dimos:bake:baked` (all its
/// triangles baked), `dimos:bake:bakedTriangles` and `dimos:bake:triangles`; on the root prim what it was made from
/// (`dimos:bake:sourceHash` from `key`, `dimos:bake:version`, `dimos:bake:texelsPerMeter`, `dimos:bake:skyRays`,
/// `dimos:bake:lamps` as positions). A prim reached through a variant selection is left out (an `over` cannot name it).
pub fn marks_usda(scene: &Scene, baked: &Baked, key: u64, settings: &Settings, lamps: &[Lamp]) -> String {
    #[derive(Default)]
    struct Node {
        children: std::collections::BTreeMap<String, Node>,
        marks: Option<(u32, u32)>,
    }
    let mut root = Node::default();
    for (path, counts) in baked_prims(scene, baked) {
        if path.contains('{') {
            continue;
        }
        let mut node = &mut root;
        for name in path.trim_start_matches('/').split('/').filter(|s| !s.is_empty()) {
            node = node.children.entry(name.to_string()).or_default();
        }
        node.marks = Some(counts);
    }
    fn write(out: &mut String, name: &str, node: &Node, depth: usize, root_attrs: &str) {
        let pad = "    ".repeat(depth);
        out.push_str(&format!("{pad}over \"{name}\"\n{pad}{{\n"));
        if depth == 0 {
            out.push_str(root_attrs);
        }
        if let Some((done, total)) = node.marks {
            out.push_str(&format!("{pad}    custom bool dimos:bake:baked = {}\n", u8::from(done == total && total > 0)));
            out.push_str(&format!("{pad}    custom int dimos:bake:bakedTriangles = {done}\n"));
            out.push_str(&format!("{pad}    custom int dimos:bake:triangles = {total}\n"));
        }
        for (child, n) in &node.children {
            write(out, child, n, depth + 1, root_attrs);
        }
        out.push_str(&format!("{pad}}}\n"));
    }
    let lamps_list: Vec<String> = lamps.iter().map(|l| format!("({}, {}, {})", l.position.x, l.position.y, l.position.z)).collect();
    let root_attrs = format!(
        "    custom string dimos:bake:sourceHash = \"{key:016x}\"\n    custom int dimos:bake:version = {VERSION}\n    custom float dimos:bake:texelsPerMeter = {}\n    custom int dimos:bake:skyRays = {}\n    custom point3f[] dimos:bake:lamps = [{}]\n",
        settings.texels_per_meter,
        settings.sky_rays,
        lamps_list.join(", ")
    );
    let mut out = String::from("#usda 1.0\n(\n    doc = \"usdcam's bake of this stage: which gprims' light it holds (dimos:bake:*), and what it was made from.\"\n)\n\n");
    for (name, node) in &root.children {
        write(&mut out, name, node, 0, &root_attrs);
    }
    out
}

/// Each material's color as light bounces off it, linear: its color times its texture's mean (sRGB decoded unless
/// raw), each texture read once.
fn albedos(scene: &Scene) -> Vec<Vec3> {
    let files: Vec<(String, bool)> = {
        let mut seen = std::collections::BTreeSet::new();
        scene.materials.iter().filter_map(|m| m.texture.clone()).filter(|t| seen.insert(t.clone())).collect()
    };
    let means: std::collections::HashMap<(String, bool), Vec3> = files
        .par_iter()
        .filter_map(|(file, raw)| {
            let small = image::open(file).ok()?.thumbnail(64, 64).to_rgb8();
            let linear = |c: u8| {
                let c = c as f32 / 255.0;
                if *raw { c } else if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
            };
            let count = (small.width() * small.height()).max(1) as f32;
            let sum = small.pixels().fold(Vec3::ZERO, |s, p| s + Vec3::new(linear(p[0]), linear(p[1]), linear(p[2])));
            Some(((file.clone(), *raw), sum / count))
        })
        .collect();
    scene
        .materials
        .iter()
        .map(|m| {
            let texture = m.texture.as_ref().and_then(|t| means.get(t)).copied().unwrap_or(Vec3::ONE);
            (Vec3::from(m.color) * texture).min(Vec3::ONE)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Mesh, Part, Placement};

    #[test]
    fn a_quick_key_changes_as_the_key_does() {
        let tri = |z: f32| vec![Vertex::new(Vec3::ZERO, Vec3::Z, glam::Vec2::ZERO), Vertex::new(Vec3::X, Vec3::Z, glam::Vec2::ZERO), Vertex::new(Vec3::new(0.0, 1.0, z), Vec3::Z, glam::Vec2::ZERO)];
        let mut scene = Scene {
            shadowless: Default::default(),
            materials: Vec::new(),
            parts: vec![Part { body: None, material: 0, vertices: tri(0.0), prims: Vec::new(), lod: None }],
            meshes: vec![Mesh { vertices: tri(0.0), low: Vec3::ZERO, high: Vec3::ONE }],
            placements: vec![Placement { mesh: 0, material: 0, body: Some(3), transform: glam::Mat4::IDENTITY, lod: None, prim: String::new() }],
            lods: Vec::new(),
            sun: None,
            fill_suns: Vec::new(),
            dome: None,
            lamps: Vec::new(),
            tone_map: None,
            scene_lamps: None,
            grade: Default::default(),
            bounds: (Vec3::splat(-1.0), Vec3::splat(1.0)),
            splats: Vec::new(),
            semantics: Default::default(),
        };
        let sky = |_: Vec3| Vec3::ONE;
        let light = Light { lamps: &[], sky: &sky, moon: None };
        let settings = Settings::default();
        let still = |body: Option<usize>| body.is_none();
        let quick = |scene: &Scene| quick_key(scene, &still, &light, &settings, &Digests::of(scene));
        let before = quick(&scene);
        assert_eq!(before, quick(&scene));
        assert_ne!(before, key(&scene, &still, &light, &settings), "a quick key is not a key");
        // A moving body's placement leaves both be.
        scene.placements[0].transform = glam::Mat4::from_translation(Vec3::X);
        assert_eq!(before, quick(&scene));
        // A still part's and a mesh's vertices change both.
        scene.parts[0].vertices = tri(0.5);
        let moved = quick(&scene);
        assert_ne!(before, moved);
        scene.meshes[0].vertices = tri(0.5);
        assert_ne!(moved, quick(&scene));
    }
}
