//! Geometry streaming, as games stream a large map: a still mesh is on the GPU only while some camera is within
//! `Look::memory.stream_distance` of something drawn with it (0: everything always), its copy kept
//! in memory and added again when a camera comes near. Bevy frees a mesh's GPU memory only once its last handle is
//! gone, so while away its entities have no `Mesh3d` and nothing holds a handle to it. Cameras far apart (robots in different
//! places) each keep what is near them.

use bevy::prelude::*;

/// A still mesh, the entities drawing it, and where: each one's bounding sphere.
pub(crate) struct Streamed {
    /// The mesh's handle while it is on the GPU.
    pub handle: Option<Handle<Mesh>>,
    pub mesh: Mesh,
    pub entities: Vec<Entity>,
    pub spheres: Vec<(glam::Vec3, f32)>,
}

pub(crate) struct GeometryStreamer {
    meshes: Vec<Streamed>,
    distance: f32,
    memory: crate::look::Memory,
    /// The eyes it last judged from: it judges again once one has moved `look::Memory::stream_rejudge` of the distance (or one comes or goes).
    judged: Vec<glam::Vec3>,
    /// Meshes within reach still to load (`look::Memory::stream_load_megabytes` a frame).
    pending: bool,
}

impl GeometryStreamer {
    /// Every mesh starts away: the first update loads those near the cameras, an area at a time.
    pub fn new(world: &mut World, mut meshes: Vec<Streamed>, distance: f32, memory: &crate::look::Memory) -> GeometryStreamer {
        for m in &mut meshes {
            for &e in &m.entities {
                if let Ok(mut entity) = world.get_entity_mut(e) {
                    entity.remove::<Mesh3d>();
                }
            }
            m.handle = None;
        }
        GeometryStreamer { meshes, distance, memory: *memory, judged: Vec::new(), pending: false }
    }

    /// Meshes out of every camera's reach let go, those come within it put back: out past `look::Memory::stream_keep` times
    /// the distance (so a mesh at its edge does not come and go), back within it, an area (`look::Memory::stream_area`) at
    /// a time so the meshes sharing a GPU buffer are from one place and free it together once cameras leave.
    /// Whether any mesh came or went.
    pub fn update(&mut self, world: &mut World, eyes: &[glam::Vec3]) -> bool {
        let moved = eyes.len() != self.judged.len() || eyes.iter().zip(&self.judged).any(|(a, b)| a.distance(*b) > self.distance * self.memory.stream_rejudge);
        if !moved && !self.pending {
            return false;
        }
        let first = self.judged.is_empty();
        self.judged = eyes.to_vec();
        let (mut dropped, mut loaded) = (0, 0);
        let mut wanted: Vec<((i32, i32, i32), f32, usize)> = Vec::new();
        for (index, m) in self.meshes.iter_mut().enumerate() {
            let near = m.spheres.iter().map(|(c, r)| eyes.iter().map(|e| (c.distance(*e) - r).max(0.0)).fold(f32::INFINITY, f32::min)).fold(f32::INFINITY, f32::min);
            if m.handle.is_some() && near > self.memory.stream_keep * self.distance {
                for &e in &m.entities {
                    if let Ok(mut entity) = world.get_entity_mut(e) {
                        entity.remove::<Mesh3d>();
                    }
                }
                m.handle = None;
                dropped += 1;
            } else if m.handle.is_none() && near <= self.distance {
                let area = (m.spheres[0].0 / (self.distance * self.memory.stream_area)).floor().as_ivec3();
                wanted.push(((area.x, area.y, area.z), near, index));
            }
        }
        // An area at a time, nearest first within it; all at once on the first frame, which must show everything near.
        wanted.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        let (mut bytes, budget) = (0, crate::look::Memory::bytes(self.memory.stream_load_megabytes) as u64);
        self.pending = false;
        for (_, _, index) in wanted {
            if !first && bytes >= budget {
                self.pending = true;
                break;
            }
            let m = &mut self.meshes[index];
            bytes += m.mesh.get_vertex_size() * m.mesh.count_vertices() as u64 + m.mesh.indices().map_or(0, |i| i.len() as u64 * 4);
            let handle = world.resource_mut::<Assets<Mesh>>().add(m.mesh.clone());
            for &e in &m.entities {
                if let Ok(mut entity) = world.get_entity_mut(e) {
                    entity.insert(Mesh3d(handle.clone()));
                }
            }
            m.handle = Some(handle);
            loaded += 1;
        }
        if dropped + loaded > 0 {
            tracing::debug!(dropped, loaded, resident = self.resident(), of = self.meshes.len(), "geometry streamed");
        }
        dropped + loaded > 0
    }

    /// Takes in a large map's cell's meshes, each away until an update finds it near.
    pub fn add(&mut self, world: &mut World, mut meshes: Vec<Streamed>) {
        for m in &mut meshes {
            for &e in &m.entities {
                if let Ok(mut entity) = world.get_entity_mut(e) {
                    entity.remove::<Mesh3d>();
                }
            }
            m.handle = None;
        }
        self.pending |= !meshes.is_empty();
        self.meshes.extend(meshes);
    }

    /// Lets go of the meshes drawn by `entities` (a cell taken away).
    pub fn remove(&mut self, entities: &[Entity]) {
        let gone: std::collections::HashSet<Entity> = entities.iter().copied().collect();
        self.meshes.retain(|m| !m.entities.iter().any(|e| gone.contains(e)));
    }

    pub fn resident(&self) -> usize {
        self.meshes.iter().filter(|m| m.handle.is_some()).count()
    }
}
