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

//! What blocks the bake's rays (`bake`): still geometry as games trace it, two levels deep. Each mesh's triangles
//! once, in its own space, in a BVH of its own; above them one BVH of the placements' bounds, a ray going into a
//! placement's space to meet its mesh. A street places the same props and buildings tens of thousands of times (four
//! streets: 45 M placed triangles of 2.5 M), so this holds a map's occluders in a fraction of the memory a BVH of
//! every placed triangle took.

use bevy::math::{Affine3A, Vec3A};
use obvhs::{aabb::Aabb, cwbvh::CwBvh, ray::Ray, ray::RayHit, triangle::Triangle};
use rayon::prelude::*;

use crate::scene::Scene;

/// A mesh's (or a merged part's) triangles in its own space, their texture coordinates, and their BVH.
struct Shape {
    triangles: Vec<Triangle>,
    uvs: Vec<[[f32; 2]; 3]>,
    bvh: CwBvh,
}

/// A shape where it is placed, with its material.
struct Placed {
    shape: usize,
    material: usize,
    to_local: Affine3A,
    to_world: Affine3A,
}

/// The surface a ray met: how far along it, its triangle in the world, and its material.
pub(crate) struct Hit {
    pub t: f32,
    pub triangle: [glam::Vec3; 3],
    pub material: usize,
}

pub(crate) struct Occluders {
    shapes: Vec<Shape>,
    placed: Vec<Placed>,
    top: Option<CwBvh>,
}

/// Whether a surface of `material` stops light at `at` on `triangle` (texture coordinates `uv` at its corners), in
/// the triangle's own space.
pub(crate) type Solid<'a> = dyn Fn(usize, &[[f32; 2]; 3], &Triangle, Vec3A) -> bool + Sync + 'a;

impl Occluders {
    /// The still geometry `still` keeps, at its finest lod level: each placed mesh, and each merged part (in the
    /// world, placed once).
    pub fn new(scene: &Scene, still: &dyn Fn(Option<usize>) -> bool) -> Occluders {
        let mut shape_of_mesh: Vec<Option<usize>> = vec![None; scene.meshes.len()];
        // Each shape's triangles and uvs: placed meshes first, then parts.
        let mut sources: Vec<&[crate::scene::Vertex]> = Vec::new();
        let mut placed = Vec::new();
        for p in scene.placements.iter().filter(|p| still(p.body) && p.lod.is_none_or(|(_, level)| level == 0)) {
            if scene.meshes[p.mesh].vertices.len() < 3 {
                continue;
            }
            let shape = *shape_of_mesh[p.mesh].get_or_insert_with(|| {
                sources.push(&scene.meshes[p.mesh].vertices);
                sources.len() - 1
            });
            let to_world = Affine3A::from_mat4(bevy::math::Mat4::from_cols_array(&p.transform.to_cols_array()));
            placed.push(Placed { shape, material: p.material, to_local: to_world.inverse(), to_world });
        }
        for part in scene.parts.iter().filter(|p| still(p.body) && p.lod.is_none_or(|(_, level)| level == 0) && p.vertices.len() >= 3) {
            sources.push(&part.vertices);
            placed.push(Placed { shape: sources.len() - 1, material: part.material, to_local: Affine3A::IDENTITY, to_world: Affine3A::IDENTITY });
        }
        let shapes: Vec<Shape> = sources
            .par_iter()
            .map(|vertices| {
                let triangles: Vec<Triangle> = vertices
                    .chunks_exact(3)
                    .map(|t| Triangle { v0: Vec3A::from_array(t[0].position), v1: Vec3A::from_array(t[1].position), v2: Vec3A::from_array(t[2].position) })
                    .collect();
                let uvs = vertices.chunks_exact(3).map(|t| [t[0].uv, t[1].uv, t[2].uv]).collect();
                let bvh = obvhs::cwbvh::builder::build_cwbvh_from_tris(&triangles, obvhs::BvhBuildParams::medium_build(), &mut std::time::Duration::default());
                Shape { triangles, uvs, bvh }
            })
            .collect();
        // Each placement's bounds in the world: its shape's corners, placed.
        let bounds: Vec<Aabb> = placed
            .par_iter()
            .map(|p| {
                let mut local = Aabb::empty();
                for t in &shapes[p.shape].triangles {
                    local.extend(t.v0).extend(t.v1).extend(t.v2);
                }
                let mut world = Aabb::empty();
                for k in 0..8 {
                    let corner = Vec3A::new(
                        if k & 1 == 0 { local.min.x } else { local.max.x },
                        if k & 2 == 0 { local.min.y } else { local.max.y },
                        if k & 4 == 0 { local.min.z } else { local.max.z },
                    );
                    world.extend(p.to_world.transform_point3a(corner));
                }
                world
            })
            .collect();
        let top = (!bounds.is_empty()).then(|| obvhs::cwbvh::builder::build_cwbvh(&bounds, obvhs::BvhBuildParams::medium_build(), &mut std::time::Duration::default()));
        Occluders { shapes, placed, top }
    }

    /// Triangles as placed, and as held (each shape's once).
    pub fn counts(&self) -> (usize, usize) {
        (self.placed.iter().map(|p| self.shapes[p.shape].triangles.len()).sum(), self.shapes.iter().map(|s| s.triangles.len()).sum())
    }

    /// The shapes (triangles in their own space, their texture coordinates) and placements (shape, material,
    /// transform), as the GPU bake builds its acceleration structures from them (`gpu_bake`).
    pub fn parts(&self) -> (Vec<(&[Triangle], &[[[f32; 2]; 3]])>, Vec<(usize, usize, Affine3A)>) {
        (self.shapes.iter().map(|s| (&s.triangles[..], &s.uvs[..])).collect(), self.placed.iter().map(|p| (p.shape, p.material, p.to_world)).collect())
    }

    pub fn is_empty(&self) -> bool {
        self.top.is_none()
    }

    /// The ray `ray` in placement `p`'s space (its direction not normalized, so a distance along it is the same).
    fn local(p: &Placed, ray: &Ray) -> Ray {
        Ray::new(p.to_local.transform_point3a(ray.origin), p.to_local.transform_vector3a(ray.direction), ray.tmin, ray.tmax)
    }

    /// Where `ray` first meets a surface that stops light there.
    pub fn closest(&self, ray: Ray, solid: &Solid) -> Option<Hit> {
        let top = self.top.as_ref()?;
        let mut best: Option<(usize, usize)> = None;
        let mut found = RayHit::none();
        let met = top.ray_traverse(ray, &mut found, |ray, id| {
            let k = top.primitive_indices[id] as usize;
            let p = &self.placed[k];
            let shape = &self.shapes[p.shape];
            let mut inner = RayHit::none();
            if shape.bvh.ray_traverse(Self::local(p, ray), &mut inner, |ray, j| Self::meet(shape, p.material, ray, shape.bvh.primitive_indices[j] as usize, solid)) {
                best = Some((k, shape.bvh.primitive_indices[inner.primitive_id as usize] as usize));
                inner.t
            } else {
                f32::INFINITY
            }
        });
        let (k, j) = best.filter(|_| met)?;
        let p = &self.placed[k];
        let t = &self.shapes[p.shape].triangles[j];
        let world = |v: Vec3A| glam::Vec3::from_array(p.to_world.transform_point3a(v).to_array());
        Some(Hit { t: found.t, triangle: [world(t.v0), world(t.v1), world(t.v2)], material: p.material })
    }

    /// Whether `ray` meets nothing that stops light before its end.
    pub fn open(&self, ray: Ray, solid: &Solid) -> bool {
        let Some(top) = &self.top else { return true };
        top.ray_traverse_miss(ray, |ray, id| {
            let p = &self.placed[top.primitive_indices[id] as usize];
            let shape = &self.shapes[p.shape];
            let missed = shape.bvh.ray_traverse_miss(Self::local(p, ray), |ray, j| Self::meet(shape, p.material, ray, shape.bvh.primitive_indices[j] as usize, solid));
            if missed { f32::INFINITY } else { ray.tmin }
        })
    }

    /// Where `ray` (in the shape's space) meets triangle `j`, or past its end where the surface lets light through.
    fn meet(shape: &Shape, material: usize, ray: &Ray, j: usize, solid: &Solid) -> f32 {
        let triangle = &shape.triangles[j];
        let t = triangle.intersect(ray);
        if t >= ray.tmax || solid(material, &shape.uvs[j], triangle, ray.origin + ray.direction * t) { t } else { f32::INFINITY }
    }
}
