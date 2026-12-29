//! Geometry streaming, as games stream a large map: a still mesh is on the GPU only while some camera is within
//! `streamDistance` of something drawn with it (look `dimos:look:streamDistance`, 0: everything always), its copy kept
//! in memory and added again when a camera comes near. Bevy frees a mesh's GPU memory only once its last handle is
//! gone, so while away its entities have no `Mesh3d` and nothing holds a handle to it. Cameras far apart (robots in different
//! places) each keep what is near them.

use bevy::prelude::*;

/// Bytes of the GPU buffers meshes share while geometry streams (Bevy's own grow to 512 MB).
pub(crate) const SLAB_BYTES: u64 = 8 << 20;
/// A mesh's vertices or indices at least this many bytes get a buffer of their own while geometry streams, freed the
/// moment it goes (meshes sharing a buffer free it only once all of them have gone, and a buffer holds meshes from all
/// over a map).
pub(crate) const OWN_BUFFER_BYTES: u64 = 16 << 10;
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
    /// The eyes it last judged from: it judges again once one has moved a twentieth of the distance (or one comes or goes).
    judged: Vec<glam::Vec3>,
}

impl GeometryStreamer {
    pub fn new(meshes: Vec<Streamed>, distance: f32) -> GeometryStreamer {
        GeometryStreamer { meshes, distance, judged: Vec::new() }
    }

    /// Meshes out of every camera's reach let go, those come within it put back: out past 1.25 times the distance (so
    /// a mesh at its edge does not come and go), back within it.
    /// Whether any mesh came or went.
    pub fn update(&mut self, world: &mut World, eyes: &[glam::Vec3]) -> bool {
        let moved = eyes.len() != self.judged.len() || eyes.iter().zip(&self.judged).any(|(a, b)| a.distance(*b) > self.distance / 20.0);
        if !moved {
            return false;
        }
        self.judged = eyes.to_vec();
        let (mut dropped, mut loaded) = (0, 0);
        for m in &mut self.meshes {
            let near = m.spheres.iter().map(|(c, r)| eyes.iter().map(|e| (c.distance(*e) - r).max(0.0)).fold(f32::INFINITY, f32::min)).fold(f32::INFINITY, f32::min);
            if m.handle.is_some() && near > 1.25 * self.distance {
                for &e in &m.entities {
                    if let Ok(mut entity) = world.get_entity_mut(e) {
                        entity.remove::<Mesh3d>();
                    }
                }
                m.handle = None;
                dropped += 1;
            } else if m.handle.is_none() && near <= self.distance {
                let handle = world.resource_mut::<Assets<Mesh>>().add(m.mesh.clone());
                for &e in &m.entities {
                    if let Ok(mut entity) = world.get_entity_mut(e) {
                        entity.insert(Mesh3d(handle.clone()));
                    }
                }
                m.handle = Some(handle);
                loaded += 1;
            }
        }
        if dropped + loaded > 0 {
            tracing::debug!(dropped, loaded, resident = self.resident(), of = self.meshes.len(), "geometry streamed");
        }
        dropped + loaded > 0
    }

    pub fn resident(&self) -> usize {
        self.meshes.iter().filter(|m| m.handle.is_some()).count()
    }
}
