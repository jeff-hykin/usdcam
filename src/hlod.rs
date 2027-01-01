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

//! Hierarchical levels of detail (HLOD), as Unreal's World Partition draws what is past its loading range: each cell
//! of a cooked map (`cache::cook`) gets a proxy, its still geometry merged into one mesh and simplified (vertex
//! clustering), colored by one small texture seen from above. The proxies are kept with the index (in the base, never
//! streamed) and drawn for every cell not in the world; a cell joining hides its proxy on the same frame, and one
//! leaving shows it again (`partition::Partition`). Its ground is kept whole: clustering drops a street of quads smaller
//! than a cluster, so each column of the clusters its upward faces cover gets a floor at their lowest height.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::scene::Scene;

/// A cell's proxy: its triangles (three corners each), and its texture, `size` texels on a side, sRGB, covering its
/// ground from `low` to `high` (x and y) seen from above.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Proxy {
    pub positions: Vec<[f32; 3]>,
    /// Each corner's color (linear): a wall's its surface's, what faces up the color seen from above there, a floor its ground's.
    #[serde(default)]
    pub colors: Vec<[f32; 3]>,
    pub size: u32,
    pub rgb: Vec<u8>,
    pub low: [f32; 2],
    pub high: [f32; 2],
}

/// Changes whenever a proxy would be made otherwise (in a cooked map's index key, `cache::index_file`).
pub(crate) const VERSION: u32 = 3;

/// A face turned at least this far up (its normal's z) is ground a proxy keeps a floor under.
const GROUND_FACING: f32 = 0.7;

/// A triangle of what a cell draws: its corners and its color (linear).
struct Triangle {
    corners: [glam::Vec3; 3],
    color: glam::Vec3,
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// A texture file's mean color (linear), white when it does not decode.
fn mean_color(file: &str, raw: bool, means: &mut HashMap<String, glam::Vec3>) -> glam::Vec3 {
    *means.entry(file.to_string()).or_insert_with(|| {
        let Ok(image) = image::open(file) else { return glam::Vec3::ONE };
        let small = image.thumbnail(16, 16).to_rgb8();
        let decode = |c: u8| if raw { f32::from(c) / 255.0 } else { srgb_to_linear(f32::from(c) / 255.0) };
        let sum = small.pixels().fold(glam::Vec3::ZERO, |s, p| s + glam::Vec3::new(decode(p[0]), decode(p[1]), decode(p[2])));
        sum / (small.width() * small.height()).max(1) as f32
    })
}

/// Every still, opaque triangle `scene` draws at its finest level, with its color: its material's, times its
/// texture's mean and its vertices' colors.
fn triangles(scene: &Scene) -> Vec<Triangle> {
    let mut means = HashMap::new();
    let mut colors: Vec<Option<glam::Vec3>> = vec![None; scene.materials.len()];
    let mut color_of = |m: usize, means: &mut HashMap<String, glam::Vec3>| -> Option<glam::Vec3> {
        let material = scene.materials.get(m)?;
        if material.opacity <= 0.0 {
            return None;
        }
        Some(*colors[m].get_or_insert_with(|| {
            let texture = material.texture.as_ref().map_or(glam::Vec3::ONE, |(file, raw)| {
                let s = glam::Vec3::from_slice(&material.texture_scale[..3]);
                let b = glam::Vec3::from_slice(&material.texture_bias[..3]);
                mean_color(file, *raw, means) * s + b
            });
            glam::Vec3::from_array(material.color) * texture
        }))
    };
    let vertex_color = |v: &crate::scene::Vertex| glam::Vec3::new(srgb_to_linear(f32::from(v.color[0]) / 255.0), srgb_to_linear(f32::from(v.color[1]) / 255.0), srgb_to_linear(f32::from(v.color[2]) / 255.0));
    let mut out = Vec::new();
    for part in scene.parts.iter().filter(|p| p.body.is_none() && p.lod.is_none_or(|(_, l)| l == 0)) {
        let Some(color) = color_of(part.material, &mut means) else { continue };
        for t in part.vertices.chunks_exact(3) {
            let tint = t.iter().map(vertex_color).sum::<glam::Vec3>() / 3.0;
            out.push(Triangle { corners: [0, 1, 2].map(|k| glam::Vec3::from_array(t[k].position)), color: color * tint });
        }
    }
    for p in scene.placements.iter().filter(|p| p.body.is_none() && p.lod.is_none_or(|(_, l)| l == 0)) {
        let Some(color) = color_of(p.material, &mut means) else { continue };
        for t in scene.meshes[p.mesh].vertices.chunks_exact(3) {
            let tint = t.iter().map(vertex_color).sum::<glam::Vec3>() / 3.0;
            out.push(Triangle { corners: [0, 1, 2].map(|k| p.transform.transform_point3(glam::Vec3::from_array(t[k].position))), color: color * tint });
        }
    }
    out
}

/// `scene`'s proxy: its triangles clustered into cells `across` to a side of its largest extent (vertices in a cluster
/// merged at their mean, triangles that collapse dropped), and a texture `texels` on a side of the color of the
/// highest surface over each texel. None when it draws nothing.
pub fn make(scene: &Scene, across: u32, texels: u32) -> Option<Proxy> {
    let triangles = triangles(scene);
    let (mut low, mut high) = (glam::Vec3::splat(f32::INFINITY), glam::Vec3::splat(f32::NEG_INFINITY));
    for t in &triangles {
        for c in t.corners {
            low = low.min(c);
            high = high.max(c);
        }
    }
    if triangles.is_empty() || !low.is_finite() {
        return None;
    }
    let step = ((high - low).max_element() / across.max(1) as f32).max(1e-3);
    let key = |p: glam::Vec3| {
        let q = ((p - low) / step).floor();
        (q.x as i32, q.y as i32, q.z as i32)
    };
    let mut clusters: HashMap<(i32, i32, i32), (glam::Vec3, u32)> = HashMap::new();
    for t in &triangles {
        for c in t.corners {
            let e = clusters.entry(key(c)).or_insert((glam::Vec3::ZERO, 0));
            e.0 += c;
            e.1 += 1;
        }
    }
    let mut kept = std::collections::HashSet::new();
    let (mut positions, mut colors) = (Vec::new(), Vec::new());
    // The clustered triangles facing up (roofs, the ground, a wall collapsed flat), colored from above once that is drawn.
    let mut from_above = Vec::new();
    for t in &triangles {
        let keys = t.corners.map(key);
        if keys[0] == keys[1] || keys[1] == keys[2] || keys[0] == keys[2] {
            continue;
        }
        let mut sorted = keys;
        sorted.sort_unstable();
        if !kept.insert(sorted) {
            continue;
        }
        positions.extend(keys.map(|k| {
            let (sum, n) = clusters[&k];
            (sum / n as f32).to_array()
        }));
        let at = positions.len() - 3;
        let [a, b, c] = [0, 1, 2].map(|k| glam::Vec3::from_array(positions[at + k]));
        if (b - a).cross(c - a).normalize_or_zero().z.abs() >= GROUND_FACING {
            from_above.push((at, (a + b + c) / 3.0));
        }
        colors.extend([t.color.to_array(); 3]);
    }
    // Its ground: a floor over each column of clusters an upward face covers, at the lowest such face there.
    // In order (a cook of the same map gives the same proxy, byte for byte).
    let mut floor: std::collections::BTreeMap<(i32, i32), (f32, glam::Vec3)> = std::collections::BTreeMap::new();
    for t in &triangles {
        let [a, b, c] = t.corners;
        if (b - a).cross(c - a).normalize_or_zero().z.abs() < GROUND_FACING {
            continue;
        }
        let (tl, th) = (key(a.min(b).min(c)), key(a.max(b).max(c)));
        for x in tl.0..=th.0 {
            for y in tl.1..=th.1 {
                let lowest = a.z.min(b.z).min(c.z);
                let f = floor.entry((x, y)).or_insert((f32::INFINITY, t.color));
                if lowest < f.0 {
                    *f = (lowest, t.color);
                }
            }
        }
    }
    for ((x, y), (z, color)) in floor {
        let corner = |dx: i32, dy: i32| [low.x + (x + dx) as f32 * step, low.y + (y + dy) as f32 * step, z];
        positions.extend([corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 0), corner(1, 1), corner(0, 1)]);
        colors.extend([color.to_array(); 6]);
    }
    // The texture: each texel the color of the highest surface over its middle (from above).
    let size = texels.max(1);
    let (lo, hi) = (low.truncate(), high.truncate().max(low.truncate() + 1e-3));
    let texel = (hi - lo) / size as f32;
    let mut top = vec![f32::NEG_INFINITY; (size * size) as usize];
    let mut color = vec![glam::Vec3::ZERO; (size * size) as usize];
    for t in &triangles {
        let [a, b, c] = t.corners;
        let area = (b - a).truncate().perp_dot((c - a).truncate());
        if area.abs() < 1e-9 {
            continue;
        }
        let (tl, th) = (a.truncate().min(b.truncate()).min(c.truncate()), a.truncate().max(b.truncate()).max(c.truncate()));
        let first = ((tl - lo) / texel - 0.5).ceil().max(glam::Vec2::ZERO).as_ivec2();
        let last = ((th - lo) / texel - 0.5).floor().min(glam::Vec2::splat(size as f32 - 1.0)).as_ivec2();
        for y in first.y..=last.y {
            for x in first.x..=last.x {
                let p = lo + (glam::Vec2::new(x as f32, y as f32) + 0.5) * texel;
                let w1 = (p - a.truncate()).perp_dot(c.truncate() - a.truncate()) / -area;
                let w2 = (b.truncate() - a.truncate()).perp_dot(p - a.truncate()) / area;
                let w0 = 1.0 - w1 - w2;
                if w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5 {
                    continue;
                }
                let z = w0 * a.z + w1 * b.z + w2 * c.z;
                let at = (y as u32 * size + x as u32) as usize;
                if z > top[at] {
                    top[at] = z;
                    color[at] = t.color;
                }
            }
        }
    }
    // A texel nothing covers (seen only at a wall's foot) takes the mean of those covered.
    let covered: Vec<glam::Vec3> = color.iter().zip(&top).filter(|(_, z)| z.is_finite()).map(|(c, _)| *c).collect();
    let mean = if covered.is_empty() { triangles.iter().map(|t| t.color).sum::<glam::Vec3>() / triangles.len() as f32 } else { covered.iter().sum::<glam::Vec3>() / covered.len() as f32 };
    for (at, middle) in from_above {
        let texel = ((middle.truncate() - lo) / texel).floor().clamp(glam::Vec2::ZERO, glam::Vec2::splat(size as f32 - 1.0));
        let k = (texel.y as u32 * size + texel.x as u32) as usize;
        let seen = if top[k].is_finite() { color[k] } else { mean };
        for c in &mut colors[at..at + 3] {
            *c = seen.to_array();
        }
    }
    let rgb = color.iter().zip(&top).flat_map(|(c, z)| {
        let c = if z.is_finite() { *c } else { mean };
        c.to_array().map(|v| (linear_to_srgb(v) * 255.0).round() as u8)
    });
    Some(Proxy { positions, colors, size, rgb: rgb.collect(), low: lo.to_array(), high: hi.to_array() })
}

#[cfg(test)]
mod tests {
    use crate::scene::{Part, Scene, Vertex};

    /// A street of `tile`-meter quads over 0..`side` on both axes at z 0.
    fn street(side: f32, tile: f32) -> Scene {
        let up = glam::Vec3::Z;
        let mut ground = Vec::new();
        let n = (side / tile) as i32;
        for i in 0..n {
            for j in 0..n {
                let (x, y) = (i as f32 * tile, j as f32 * tile);
                let p = |dx: f32, dy: f32| Vertex::new(glam::Vec3::new(x + dx, y + dy, 0.0), up, glam::Vec2::ZERO);
                ground.extend([p(0.0, 0.0), p(tile, 0.0), p(tile, tile), p(0.0, 0.0), p(tile, tile), p(0.0, tile)]);
            }
        }
        let material = crate::scene::Material {
            color: [0.5; 3],
            texture: None,
            roughness: 0.5,
            clearcoat: 0.0,
            clearcoat_roughness: 0.01,
            opacity: 1.0,
            emission: [0.0; 3],
            texture_scale: [1.0; 4],
            texture_bias: [0.0; 4],
            texture_wrap: [crate::scene::Wrap::Repeat; 2],
            normal_map: None,
            emission_map: None,
            occlusion_map: None,
            roughness_map: None,
            metallic: None,
            metallic_map: None,
            st_transform: None,
            vertex_color: false,
            opacity_from_texture: false,
            alpha_cutoff: None,
        };
        Scene {
            shadowless: Default::default(),
            materials: vec![material],
            parts: vec![Part { body: None, material: 0, vertices: ground, prims: Vec::new(), lod: None }],
            meshes: Vec::new(),
            placements: Vec::new(),
            lods: Vec::new(),
            sun: None,
            fill_suns: Vec::new(),
            dome: None,
            lamps: Vec::new(),
            tone_map: None,
            scene_lamps: None,
            grade: Default::default(),
            bounds: (glam::Vec3::ZERO, glam::Vec3::new(side, side, 0.0)),
            splats: Vec::new(),
            semantics: Default::default(),
        }
    }

    #[test]
    fn a_street_of_quads_smaller_than_a_cluster_keeps_its_ground() {
        let side = 100.0;
        // The city's street: quads of 2 / 17 m (examples/city.rs at detail 17), clusters of 100 / 16 m.
        let proxy = super::make(&street(side, 0.25), 16, 8).expect("a proxy");
        // The ground's area covered (each upward triangle's area on the ground), at its height.
        let area: f32 = proxy
            .positions
            .chunks_exact(3)
            .map(|t| [0, 1, 2].map(|k| glam::Vec3::from_array(t[k])))
            .filter(|[a, b, c]| (*b - *a).cross(*c - *a).normalize_or_zero().z > 0.7 && a.z.abs() < 1e-3)
            .map(|[a, b, c]| (b - a).cross(c - a).length() / 2.0)
            .sum();
        assert!(area >= side * side * 0.99, "the proxy covers {area} of {} square meters of street", side * side);
    }

    #[test]
    fn a_proxys_walls_keep_their_color_not_their_roofs() {
        // A 20 m red block with a white roof on the street.
        let mut scene = street(100.0, 2.0);
        let mut material = scene.materials[0].clone();
        material.color = [0.8, 0.1, 0.1];
        let mut roof = material.clone();
        roof.color = [1.0; 3];
        scene.materials.extend([material, roof]);
        let v = |x: f32, y: f32, z: f32, n: glam::Vec3| Vertex::new(glam::Vec3::new(x, y, z), n, glam::Vec2::ZERO);
        let (lo, hi, h) = (40.0, 60.0, 30.0);
        let mut walls = Vec::new();
        for (a, b, n) in [((lo, lo), (hi, lo), -glam::Vec3::Y), ((hi, lo), (hi, hi), glam::Vec3::X), ((hi, hi), (lo, hi), glam::Vec3::Y), ((lo, hi), (lo, lo), -glam::Vec3::X)] {
            walls.extend([v(a.0, a.1, 0.0, n), v(b.0, b.1, 0.0, n), v(b.0, b.1, h, n), v(a.0, a.1, 0.0, n), v(b.0, b.1, h, n), v(a.0, a.1, h, n)]);
        }
        let up = glam::Vec3::Z;
        let top = vec![v(lo, lo, h, up), v(hi, lo, h, up), v(hi, hi, h, up), v(lo, lo, h, up), v(hi, hi, h, up), v(lo, hi, h, up)];
        scene.parts.push(Part { body: None, material: 1, vertices: walls, prims: Vec::new(), lod: None });
        scene.parts.push(Part { body: None, material: 2, vertices: top, prims: Vec::new(), lod: None });
        let proxy = super::make(&scene, 16, 8).expect("a proxy");
        let mut wall_colors = Vec::new();
        for (k, t) in proxy.positions.chunks_exact(3).enumerate() {
            let [a, b, c] = [0, 1, 2].map(|i| glam::Vec3::from_array(t[i]));
            if (b - a).cross(c - a).normalize_or_zero().z.abs() < 0.3 {
                wall_colors.push(proxy.colors[3 * k]);
            }
        }
        assert!(!wall_colors.is_empty());
        assert!(wall_colors.iter().all(|c| c[0] > 0.7 && c[1] < 0.2 && c[2] < 0.2), "{wall_colors:?}");
        // Lit unlit: a corner's color is its surface's times the light it takes facing its own way.
        let mesh = proxy.mesh(&|_, n| glam::Vec3::splat(n.z.max(0.0) + 0.1));
        let Some(bevy::mesh::VertexAttributeValues::Float32x4(lit)) = mesh.attribute(bevy::prelude::Mesh::ATTRIBUTE_COLOR) else { panic!("colors") };
        assert_eq!(lit.len(), proxy.positions.len());
        assert!(lit.iter().all(|c| c[0] <= 1.1 + 1e-4));
    }
}

impl Proxy {
    /// Its triangles as a Bevy mesh, flat-shaded, each corner colored its surface's color times `light` there (the light a
    /// surface facing `normal` at a point takes): drawn unlit, so no live lamp lights it twice or past its block's bake.
    pub(crate) fn mesh(&self, light: &dyn Fn(glam::Vec3, glam::Vec3) -> glam::Vec3) -> bevy::prelude::Mesh {
        use bevy::mesh::{Indices, PrimitiveTopology};
        let mut normals = Vec::with_capacity(self.positions.len());
        let mut lit = Vec::with_capacity(self.positions.len());
        for (k, t) in self.positions.chunks_exact(3).enumerate() {
            let [a, b, c] = [0, 1, 2].map(|i| glam::Vec3::from_array(t[i]));
            let n = (b - a).cross(c - a).normalize_or(glam::Vec3::Z);
            normals.extend([n.to_array(); 3]);
            for (i, p) in [a, b, c].into_iter().enumerate() {
                let albedo = self.colors.get(3 * k + i).map_or(glam::Vec3::splat(0.5), |c| glam::Vec3::from_array(*c));
                let color = albedo * light(p, n);
                lit.push([color.x, color.y, color.z, 1.0]);
            }
        }
        let mut mesh = bevy::prelude::Mesh::new(PrimitiveTopology::TriangleList, bevy::asset::RenderAssetUsages::RENDER_WORLD);
        mesh.insert_attribute(bevy::prelude::Mesh::ATTRIBUTE_POSITION, self.positions.clone());
        mesh.insert_attribute(bevy::prelude::Mesh::ATTRIBUTE_NORMAL, normals);
        mesh.insert_attribute(bevy::prelude::Mesh::ATTRIBUTE_COLOR, lit);
        mesh.insert_indices(Indices::U32((0..self.positions.len() as u32).collect()));
        mesh
    }
}
