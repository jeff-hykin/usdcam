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

//! World partition: a large map cooked into cells on disk (`cache::cook`) drawn by the cells near its cameras, as
//! Unreal's World Partition streams a world larger than memory. The cameras are its sources: a cell whose bounds come
//! within the loading range of one (`look::Partition`) is read and made ready on a worker thread
//! (`world::prepare_cell`: its textures decoded, its meshes built) and joins the world on the drawing thread
//! (`world::Built::add_cell`), the nearest first and about a budget a frame; one farther than the range times the
//! unload factor from every camera leaves it (`world::Built::remove_cell`). The first frame, and a depth image, wait for
//! every cell in range. The worker takes the nearest cell asked first, the queue judged again each frame from where
//! the cameras are now (a cell no camera is in range of any more is dropped from it). Each camera is a source with
//! its own range and unload factor (`Look::partition` of the camera).

use std::sync::{mpsc, Arc, Condvar, Mutex};

use bevy::prelude::*;

use crate::cache::RegionIndex;
use crate::scene::Scene;
use crate::world::{Built, CellContext, Prepared};

/// Where a cell is.
enum State {
    /// On disk only.
    Away,
    /// Being made ready on the worker.
    Loading,
    /// Made ready, waiting its turn to join the world (`Partition::ready`).
    Ready,
    /// In the world; its scene kept for depth and segmentation (`Partition::loaded`).
    Loaded(Arc<Scene>),
    /// Its file could not be read (not tried again).
    Missing,
}

/// A streaming source: a camera's eye and its own settings (`Look::partition`).
#[derive(Clone, Copy)]
pub(crate) struct Source {
    pub eye: glam::Vec3,
    pub settings: crate::look::Partition,
}

/// The cells asked of the worker with how near a camera each is, the farthest first (the nearest is taken from the end).
#[derive(Default)]
struct Asked {
    cells: Vec<(usize, f32)>,
    /// The worker takes none while held (tests), and stops once closed.
    held: bool,
    closed: bool,
    /// The cells it took, in order (tests).
    #[cfg(test)]
    taken: Vec<usize>,
}

#[derive(Default)]
struct Queue {
    asked: Mutex<Asked>,
    wake: Condvar,
}

impl Queue {
    fn lock(&self) -> std::sync::MutexGuard<'_, Asked> {
        self.asked.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The nearest cell asked, waiting for one; None once closed.
    fn take(&self) -> Option<usize> {
        let mut asked = self.lock();
        loop {
            if asked.closed {
                return None;
            }
            if !asked.held {
                if let Some((i, _)) = asked.cells.pop() {
                    #[cfg(test)]
                    asked.taken.push(i);
                    return Some(i);
                }
            }
            asked = self.wake.wait(asked).unwrap_or_else(|p| p.into_inner());
        }
    }
}

pub(crate) struct Partition {
    index: Arc<RegionIndex>,
    context: CellContext,
    states: Vec<State>,
    ready: Vec<(usize, Prepared)>,
    queue: Arc<Queue>,
    /// Whether a worker thread takes the queue (else cells are made ready on the drawing thread).
    worker: bool,
    got: mpsc::Receiver<(usize, Option<Prepared>)>,
    /// Whether a view has been judged (the first waits for every cell in range).
    settled: bool,
    /// Counts each change of the cells in the world.
    generation: u64,
    /// The bounds of the cells that joined or left the world since `take_changed`.
    changed: Vec<(glam::Vec3, glam::Vec3)>,
    /// Each cell's proxy (`crate::hlod`), drawn while the cell is not in the world.
    proxies: Vec<Option<Entity>>,
}

/// Cell `i`'s scene made ready to join the world (its light baked first in a baked map), None when its file cannot be read.
fn prepare(index: &RegionIndex, i: usize, context: &CellContext) -> Option<Prepared> {
    let info = &index.cells[i];
    match crate::cache::cooked(&info.file) {
        Some(scene) => Some(crate::world::prepare_cell(scene, context, index, i)),
        None => {
            tracing::warn!(cell = info.key, file = %info.file.display(), "a cell of a large map could not be read: left out");
            None
        }
    }
}

impl Partition {
    /// No cell in the world yet, and a worker to make them ready.
    pub fn new(index: Arc<RegionIndex>, context: CellContext) -> Partition {
        let queue = Arc::new(Queue::default());
        let (give, got) = mpsc::channel();
        let (worker_index, worker_context, worker_queue) = (Arc::clone(&index), context.clone(), Arc::clone(&queue));
        let started = std::thread::Builder::new().name("usdcam cells".into()).spawn(move || {
            while let Some(i) = worker_queue.take() {
                if give.send((i, prepare(&worker_index, i, &worker_context))).is_err() {
                    return;
                }
            }
        });
        if let Err(error) = &started {
            tracing::error!(%error, "no thread to read a large map's cells: they are read on the drawing thread");
        }
        let states = index.cells.iter().map(|_| State::Away).collect();
        Partition { index, context, states, ready: Vec::new(), queue, worker: started.is_ok(), got, settled: false, generation: 0, changed: Vec::new(), proxies: Vec::new() }
    }

    /// Each cell's proxy spawned (`cache::CellInfo::proxy`), shown while the cell is not in the world: lit by `light` (the
    /// light a surface facing a way at a point takes) into its colors and drawn unlit, one material for all.
    pub fn spawn_proxies(&mut self, world: &mut World, light: &(dyn Fn(glam::Vec3, glam::Vec3) -> glam::Vec3 + Sync)) {
        use rayon::prelude::*;
        let meshes: Vec<Option<Mesh>> = self.index.cells.par_iter().map(|cell| cell.proxy.as_ref().map(|proxy| proxy.mesh(light))).collect();
        let material = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial { unlit: true, ..default() });
        let mut proxies = Vec::with_capacity(meshes.len());
        for mesh in meshes {
            proxies.push(mesh.map(|mesh| {
                let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
                world.spawn((Mesh3d(mesh), MeshMaterial3d(material.clone()), Transform::IDENTITY, Visibility::Inherited, bevy::light::NotShadowCaster)).id()
            }));
        }
        self.proxies = proxies;
    }

    /// Cell `i`'s proxy shown (the cell left the world) or hidden (it joined), on the frame it does.
    fn show_proxy(&self, world: &mut World, i: usize, shown: bool) {
        if let Some(mut e) = self.proxies.get(i).copied().flatten().and_then(|e| world.get_entity_mut(e).ok()) {
            e.insert(if shown { Visibility::Inherited } else { Visibility::Hidden });
        }
    }

    /// The keys of the cells whose proxy is shown.
    #[cfg(test)]
    pub fn proxies_shown(&self, world: &World) -> std::collections::BTreeSet<String> {
        let shown = |e: &Option<Entity>| e.and_then(|e| world.get::<Visibility>(e)).is_some_and(|v| *v != Visibility::Hidden);
        self.proxies.iter().zip(&self.index.cells).filter(|(e, _)| shown(e)).map(|(_, c)| c.key.clone()).collect()
    }

    /// A cell in the world whose bake's pages are not all in the atlas drawn as its proxy (lit by `spawn_proxies`'s light),
    /// itself hidden: lit live without its bake it would be brighter than it is; it shows once they are in.
    pub fn hold_unpaged(&self, world: &mut World, built: &Built) {
        let Some(pages) = built.pages.as_ref() else { return };
        for (i, state) in self.states.iter().enumerate() {
            let (State::Loaded(_), Some(root)) = (state, built.cell_root(i)) else { continue };
            let Some(ready) = pages.ready(Some(i)) else { continue };
            let wanted = if ready { Visibility::Inherited } else { Visibility::Hidden };
            if world.get::<Visibility>(root).is_some_and(|v| *v != wanted) {
                world.entity_mut(root).insert(wanted);
                self.show_proxy(world, i, !ready);
            }
        }
    }

    /// Cell `i` made ready (waiting to join the world), or missing.
    fn made(&mut self, i: usize, prepared: Option<Prepared>) {
        match prepared {
            Some(p) => {
                self.states[i] = State::Ready;
                self.ready.push((i, p));
            }
            None => self.states[i] = State::Missing,
        }
    }

    /// How cell `i` stands to `sources`: meters on the ground from the nearest eye to its bounds, whether a source
    /// has it in its loading range, and whether one keeps it (within its range times its unload factor).
    fn judge(&self, i: usize, sources: &[Source]) -> (f32, bool, bool) {
        let (low, high) = self.index.cells[i].bounds;
        let (mut nearest, mut wanted, mut kept) = (f32::INFINITY, false, false);
        for s in sources {
            let d = s.eye.truncate().clamp(low.truncate(), high.truncate()).distance(s.eye.truncate());
            nearest = nearest.min(d);
            wanted |= d <= s.settings.loading_range;
            kept |= d <= s.settings.loading_range * s.settings.unload_factor.max(1.0);
        }
        (nearest, wanted, kept)
    }

    /// Cells into and out of the world for `sources` (the cameras): those past every source's unload distance leave,
    /// those within a source's loading range are asked of the worker (the nearest taken first; those no longer in
    /// range dropped from what it is asked), and those it has made ready join, the nearest first, about the largest
    /// source's budget (at least one a frame). With `wait` (and on the first call) every cell in range joins now. The
    /// images they bring, their handles reserved, for Bevy.
    pub fn update(&mut self, world: &mut World, built: &mut Built, sources: &[Source], wait: bool) -> Vec<(Handle<Image>, Image)> {
        if sources.is_empty() {
            return Vec::new();
        }
        let wait = wait || !self.settled;
        self.settled = true;
        let judged: Vec<(f32, bool, bool)> = (0..self.states.len()).map(|i| self.judge(i, sources)).collect();
        let distances: Vec<f32> = judged.iter().map(|j| j.0).collect();
        while let Ok((i, prepared)) = self.got.try_recv() {
            if matches!(self.states[i], State::Loading) {
                self.made(i, prepared);
            }
        }
        for (i, &(_, wanted, kept)) in judged.iter().enumerate() {
            match self.states[i] {
                State::Loaded(_) if !kept => {
                    built.remove_cell(world, i);
                    self.show_proxy(world, i, true);
                    self.generation += 1;
                    self.changed.push(self.index.cells[i].bounds);
                    self.states[i] = State::Away;
                }
                State::Loading | State::Ready if !wanted => self.states[i] = State::Away,
                _ => {}
            }
        }
        self.ready.retain(|(i, _)| matches!(self.states[*i], State::Ready));
        let wanted = |i: usize| judged[i].1;
        if wait {
            // Every cell in range not yet ready, made ready now on every core (one the worker is making as well is
            // dropped when it comes back).
            let now: Vec<usize> = (0..self.states.len()).filter(|&i| wanted(i) && matches!(self.states[i], State::Away | State::Loading)).collect();
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(now.len().max(1));
            let (index, context) = (&self.index, &self.context);
            let made: Vec<(usize, Option<Prepared>)> = std::thread::scope(|s| {
                let handles: Vec<_> = now
                    .chunks(now.len().div_ceil(threads).max(1))
                    .map(|chunk| s.spawn(move || chunk.iter().map(|&i| (i, prepare(index, i, context))).collect::<Vec<_>>()))
                    .collect();
                handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
            });
            for (i, prepared) in made {
                self.made(i, prepared);
            }
            let states = &self.states;
            self.queue.lock().cells.retain(|(i, _)| matches!(states[*i], State::Loading));
        } else if !self.worker {
            let away: Vec<usize> = (0..self.states.len()).filter(|&i| wanted(i) && matches!(self.states[i], State::Away)).collect();
            for i in away {
                let prepared = prepare(&self.index, i, &self.context);
                self.made(i, prepared);
            }
        } else {
            // What the worker is asked, judged again: those no longer loading dropped, the rest by how near a camera
            // is now, the cells newly in range added, the nearest taken first.
            let mut asked = self.queue.lock();
            asked.cells.retain(|(i, _)| matches!(self.states[*i], State::Loading));
            for (i, d) in &mut asked.cells {
                *d = distances[*i];
            }
            let away: Vec<usize> = (0..self.states.len()).filter(|&i| wanted(i) && matches!(self.states[i], State::Away)).collect();
            for i in away {
                self.states[i] = State::Loading;
                asked.cells.push((i, distances[i]));
            }
            asked.cells.sort_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
            drop(asked);
            self.queue.wake.notify_all();
        }
        // The nearest first, within the budget.
        self.ready.sort_by(|a, b| distances[a.0].total_cmp(&distances[b.0]).then(a.0.cmp(&b.0)));
        let budget = sources.iter().map(|s| crate::look::Memory::bytes(s.settings.budget_megabytes_per_frame)).max().unwrap_or(0);
        let mut spent = 0;
        let mut staged = Vec::new();
        let mut joining = std::mem::take(&mut self.ready).into_iter();
        for (i, prepared) in joining.by_ref() {
            let (scene, bytes) = (Arc::clone(&prepared.scene), prepared.bytes);
            staged.extend(built.add_cell(world, i, prepared));
            self.show_proxy(world, i, false);
            self.states[i] = State::Loaded(scene);
            self.generation += 1;
            self.changed.push(self.index.cells[i].bounds);
            spent += bytes;
            if !wait && spent >= budget {
                break;
            }
        }
        self.ready = joining.collect();
        staged
    }

    /// Waits for every cell asked of the worker to be made ready.
    #[cfg(test)]
    pub fn finish_asked(&mut self) {
        while self.states.iter().any(|s| matches!(s, State::Loading)) {
            let Ok((i, prepared)) = self.got.recv() else { return };
            if matches!(self.states[i], State::Loading) {
                self.made(i, prepared);
            }
        }
    }

    /// Holds the worker (it takes no cell) or lets it go on.
    #[cfg(test)]
    pub fn hold(&self, held: bool) {
        self.queue.lock().held = held;
        self.queue.wake.notify_all();
    }

    /// The keys of the cells asked of the worker and not yet taken, the next taken first, and of those it took, in order.
    #[cfg(test)]
    pub fn asked(&self) -> (Vec<String>, Vec<String>) {
        let asked = self.queue.lock();
        let key = |&i: &usize| self.index.cells[i].key.clone();
        (asked.cells.iter().rev().map(|(i, _)| key(i)).collect(), asked.taken.iter().map(key).collect())
    }

    /// The bounds of the cells that joined or left the world since the last call.
    pub fn take_changed(&mut self) -> Vec<(glam::Vec3, glam::Vec3)> {
        std::mem::take(&mut self.changed)
    }

    /// Whether a view has been judged.
    pub fn settled(&self) -> bool {
        self.settled
    }

    /// The count of changes to the cells in the world, and the scenes of those in it by cell.
    pub fn loaded(&self) -> (u64, Vec<(usize, Arc<Scene>)>) {
        let scenes = self
            .states
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s {
                State::Loaded(scene) => Some((i, Arc::clone(scene))),
                _ => None,
            })
            .collect();
        (self.generation, scenes)
    }

    /// The number of the cell `key` names.
    #[cfg(test)]
    pub fn cell_number(&self, key: &str) -> Option<usize> {
        self.index.cells.iter().position(|c| c.key == key)
    }

    /// The keys (`cache::CellInfo::key`) of the cells in the world.
    pub fn loaded_keys(&self) -> Vec<String> {
        self.states.iter().zip(&self.index.cells).filter(|(s, _)| matches!(s, State::Loaded(_))).map(|(_, c)| c.key.clone()).collect()
    }
}

impl Drop for Partition {
    fn drop(&mut self) {
        self.queue.lock().closed = true;
        self.queue.wake.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use crate::{Camera, Lens, Look, Pose, Stage};

    const WORLD: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/partition/world.usda");

    /// These tests' own cache directory, so their cooks never read another run's files.
    fn private_cache() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            // Earlier runs' caches (their bakes' pages are hundreds of megabytes) go, those of processes still running kept.
            for entry in std::fs::read_dir(std::env::temp_dir()).into_iter().flatten().flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                let pid = name.strip_prefix("usdcam-partition-unit-").and_then(|p| p.parse::<u32>().ok());
                if pid.is_some_and(|p| p != std::process::id() && std::path::Path::new("/proc").exists() && !std::path::Path::new(&format!("/proc/{p}")).exists()) {
                    let _ = std::fs::remove_dir_all(entry.path());
                }
            }
            let dir = std::env::temp_dir().join(format!("usdcam-partition-unit-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::env::set_var("USDCAM_CACHE", &dir);
        });
    }

    fn streamed(range: f32, unload_factor: f32, budget_megabytes_per_frame: f32) -> Look {
        let partition = crate::look::Partition { loading_range: range, unload_factor, budget_megabytes_per_frame, ..Default::default() };
        // No reflections: their cubes are images that come with where the camera goes.
        Look { partition: Some(partition), reflections: None, ..Look::default() }
    }

    /// Looking down from 3 m over (x, y).
    fn over(x: f32, y: f32) -> Pose {
        Pose::look_at([x, y, 3.0], [x + 1.0, y, 0.0], [0.0, 0.0, 1.0])
    }

    /// Meters on the ground from (x, y) to a cell's bounds.
    fn ground_distance(cell: &crate::cache::CellInfo, x: f32, y: f32) -> f32 {
        let (low, high) = cell.bounds;
        let at = glam::Vec2::new(x, y);
        at.clamp(low.truncate(), high.truncate()).distance(at)
    }

    fn loaded(camera: &Camera) -> BTreeSet<String> {
        camera.loaded_cells().into_iter().collect()
    }

    #[test]
    fn a_camera_driving_along_the_grid_holds_the_cells_near_it_and_none_at_the_edge_come_and_go() {
        private_cache();
        let look = streamed(4.0, 1.5, 16.0);
        let stage = Stage::open(WORLD, &look, &Default::default()).unwrap();
        let index = stage.partition.clone().unwrap();
        let mut camera = Camera::new(&stage, Lens::from_fovy(64, 48, 60.0), look).unwrap();
        // The first frame waits for the cells in range.
        camera.render(&over(-5.0, 5.0)).unwrap();
        let mut expected: BTreeSet<String> = index.cells.iter().filter(|c| ground_distance(c, -5.0, 5.0) <= 4.0).map(|c| c.key.clone()).collect();
        assert_eq!(loaded(&camera), expected);
        // Each step after: one frame asks the worker for the cells come in range (none joins on the frame that asks),
        // and once they are made ready the next frame joins them.
        let drive = |camera: &mut Camera, x: f32, y: f32, expected: &mut BTreeSet<String>| {
            let before = loaded(camera);
            camera.render(&over(x, y)).unwrap();
            let kept: BTreeSet<String> = index.cells.iter().filter(|c| before.contains(&c.key) && ground_distance(c, x, y) <= 6.0).map(|c| c.key.clone()).collect();
            assert_eq!(loaded(camera), kept, "the frame that asks at ({x}, {y}) joins none");
            camera.renderer.finish_asked_cells();
            camera.render(&over(x, y)).unwrap();
            *expected = index.cells.iter().filter(|c| ground_distance(c, x, y) <= 4.0 || (kept.contains(&c.key) && ground_distance(c, x, y) <= 6.0)).map(|c| c.key.clone()).collect();
            assert_eq!(loaded(camera), *expected, "at ({x}, {y})");
        };
        for step in 0..=50 {
            drive(&mut camera, -5.0 + step as f32, 5.0, &mut expected);
        }
        // Over the first cell's box, it and its neighbor along the row are held; the far end of the row is not.
        drive(&mut camera, 5.0, 5.0, &mut expected);
        assert!(expected.contains("/World/c_0_0"), "{expected:?}");
        assert!(!expected.contains("/World/c_3_0"), "{expected:?}");
        // Back and forth across a cell's loading range, inside its unload distance: it stays.
        let edge = index.cells.iter().position(|c| c.key == "/World/c_1_0").unwrap();
        let (low, _) = index.cells[edge].bounds;
        drive(&mut camera, low.x - 3.5, 5.0, &mut expected);
        assert!(expected.contains("/World/c_1_0"));
        for k in 0..6 {
            let x = low.x - if k % 2 == 0 { 5.0 } else { 3.5 };
            drive(&mut camera, x, 5.0, &mut expected);
            assert!(expected.contains("/World/c_1_0"), "at {x}");
        }
        // Past its unload distance, it goes.
        drive(&mut camera, low.x - 6.5, 5.0, &mut expected);
        assert!(!expected.contains("/World/c_1_0"));
    }

    #[test]
    fn cells_join_the_nearest_first_one_a_frame_within_a_small_budget() {
        private_cache();
        let look = streamed(25.0, 1.25, 1e-6);
        let stage = Stage::open(WORLD, &look, &Default::default()).unwrap();
        let index = stage.partition.clone().unwrap();
        let mut camera = Camera::new(&stage, Lens::from_fovy(64, 48, 60.0), look).unwrap();
        // Far away first (the first frame waits for every cell in range), then over the grid's corner.
        camera.render(&over(-1000.0, -1000.0)).unwrap();
        assert!(loaded(&camera).is_empty());
        camera.render(&over(0.0, 0.0)).unwrap();
        camera.renderer.finish_asked_cells();
        let mut near: Vec<&crate::cache::CellInfo> = index.cells.iter().filter(|c| ground_distance(c, 0.0, 0.0) <= 25.0).collect();
        near.sort_by(|a, b| ground_distance(a, 0.0, 0.0).total_cmp(&ground_distance(b, 0.0, 0.0)));
        assert!(near.len() >= 4 && near.len() < 16, "{} cells in range", near.len());
        for (frame, cell) in near.iter().enumerate() {
            camera.render(&over(0.0, 0.0)).unwrap();
            let now = loaded(&camera);
            assert_eq!(now.len(), frame + 1);
            assert!(now.contains(&cell.key), "frame {frame} joins {}", cell.key);
        }
    }

    /// The keys of the cells within `range` of (x, y), the nearest first.
    fn within(index: &crate::cache::RegionIndex, x: f32, y: f32, range: f32) -> Vec<String> {
        let mut near: Vec<&crate::cache::CellInfo> = index.cells.iter().filter(|c| ground_distance(c, x, y) <= range).collect();
        near.sort_by(|a, b| ground_distance(a, x, y).total_cmp(&ground_distance(b, x, y)));
        near.into_iter().map(|c| c.key.clone()).collect()
    }

    /// Whether `keys` go from the nearest to (x, y) to the farthest.
    fn nearest_first(index: &crate::cache::RegionIndex, keys: &[String], x: f32, y: f32) -> bool {
        let d: Vec<f32> = keys.iter().map(|k| ground_distance(index.cells.iter().find(|c| &c.key == k).unwrap(), x, y)).collect();
        d.windows(2).all(|w| w[0] <= w[1])
    }

    #[test]
    fn the_worker_takes_the_nearest_cell_first_and_drops_those_the_camera_left() {
        private_cache();
        let look = streamed(20.0, 1.25, 16.0);
        let stage = Stage::open(WORLD, &look, &Default::default()).unwrap();
        let index = stage.partition.clone().unwrap();
        let mut camera = Camera::new(&stage, Lens::from_fovy(64, 48, 60.0), look).unwrap();
        camera.render(&over(-1000.0, -1000.0)).unwrap();
        // The worker held: what one corner asks waits in its queue, the nearest first.
        camera.renderer.hold_cells(true);
        camera.render(&over(0.0, 0.0)).unwrap();
        let first = within(&index, 0.0, 0.0, 20.0);
        let (asked, taken) = camera.renderer.asked_cells();
        assert!(first.len() >= 3 && taken.is_empty(), "{first:?} {taken:?}");
        assert_eq!(asked.iter().collect::<BTreeSet<_>>(), first.iter().collect::<BTreeSet<_>>());
        assert!(nearest_first(&index, &asked, 0.0, 0.0), "{asked:?}");
        // At the far corner: none of the first corner's cells are asked any more, the far corner's are, nearest first.
        camera.render(&over(40.0, 40.0)).unwrap();
        let far = within(&index, 40.0, 40.0, 20.0);
        assert!(far.len() >= 3 && far.iter().all(|k| !first.contains(k)), "{far:?} {first:?}");
        let (asked, _) = camera.renderer.asked_cells();
        assert_eq!(asked.iter().collect::<BTreeSet<_>>(), far.iter().collect::<BTreeSet<_>>());
        assert!(nearest_first(&index, &asked, 40.0, 40.0), "{asked:?}");
        // Let go, it takes them nearest first and only them; they join, and none of the first corner's.
        camera.renderer.hold_cells(false);
        camera.renderer.finish_asked_cells();
        let (asked, taken) = camera.renderer.asked_cells();
        assert!(asked.is_empty());
        assert_eq!(taken.iter().collect::<BTreeSet<_>>(), far.iter().collect::<BTreeSet<_>>());
        assert!(nearest_first(&index, &taken, 40.0, 40.0), "{taken:?}");
        camera.render(&over(40.0, 40.0)).unwrap();
        assert_eq!(loaded(&camera), far.into_iter().collect());
    }

    #[test]
    fn two_cameras_each_stream_the_cells_in_their_own_range() {
        private_cache();
        let (near_range, far_range) = (4.0, 15.0);
        let near_look = streamed(near_range, 1.25, 16.0);
        let stage = Stage::open(WORLD, &near_look, &Default::default()).unwrap();
        let index = stage.partition.clone().unwrap();
        let lens = Lens::from_fovy(64, 48, 60.0);
        let mut a = Camera::new(&stage, lens.clone(), near_look).unwrap();
        let mut b = a.another(lens, streamed(far_range, 1.25, 16.0), &crate::Agx::builtin()).unwrap();
        a.render(&over(3.0, 5.0)).unwrap();
        let a_cells: BTreeSet<String> = within(&index, 3.0, 5.0, near_range).into_iter().collect();
        assert!(!a_cells.is_empty());
        assert_eq!(loaded(&a), a_cells);
        // The second camera, across the grid, brings the cells in its own (larger) range; the first keeps its own.
        b.render(&over(45.0, 35.0)).unwrap();
        b.renderer.finish_asked_cells();
        b.render(&over(45.0, 35.0)).unwrap();
        let b_cells: BTreeSet<String> = within(&index, 45.0, 35.0, far_range).into_iter().collect();
        let beyond_near: Vec<&String> = b_cells.iter().filter(|k| !within(&index, 45.0, 35.0, near_range * 1.25).contains(k)).collect();
        assert!(!beyond_near.is_empty(), "the second camera's range reaches cells the first's would not");
        assert_eq!(loaded(&a), a_cells.union(&b_cells).cloned().collect());
        // The first camera leaves: its cells go, the second's stay.
        a.render(&over(-1000.0, 5.0)).unwrap();
        assert_eq!(loaded(&b), b_cells);
    }

    #[test]
    fn the_draw_distances_cells_made_for_a_cell_go_with_it() {
        private_cache();
        let look = Look { draw_distance: 1000.0, cell_size: 3.0, ..streamed(30.0, 1.25, 16.0) };
        let stage = Stage::open(WORLD, &look, &Default::default()).unwrap();
        let mut camera = Camera::new(&stage, Lens::from_fovy(64, 48, 60.0), look).unwrap();
        let far = over(-1000.0, -1000.0);
        camera.render(&far).unwrap();
        let base = (camera.renderer.counts(), camera.renderer.grid_cells());
        camera.render(&over(20.0, 20.0)).unwrap();
        camera.renderer.finish_asked_cells();
        for _ in 0..3 {
            camera.render(&over(20.0, 20.0)).unwrap();
        }
        assert_eq!(loaded(&camera).len(), 16);
        assert!(camera.renderer.grid_cells() > base.1, "{} grid cells, {} with the base alone", camera.renderer.grid_cells(), base.1);
        for _ in 0..3 {
            camera.render(&far).unwrap();
        }
        assert!(loaded(&camera).is_empty());
        assert_eq!((camera.renderer.counts(), camera.renderer.grid_cells()), base);
    }

    #[test]
    fn a_cells_proxy_is_drawn_exactly_while_it_is_not_in_the_world() {
        private_cache();
        let look = streamed(6.0, 1.25, 1e-6);
        let stage = Stage::open(WORLD, &look, &Default::default()).unwrap();
        let index = stage.partition.clone().unwrap();
        assert!(index.cells.iter().all(|c| c.proxy.is_some()));
        let every: BTreeSet<String> = index.cells.iter().map(|c| c.key.clone()).collect();
        let mut camera = Camera::new(&stage, Lens::from_fovy(64, 48, 60.0), look).unwrap();
        // Driving along a row, a cell a frame joining (the smallest budget): on every frame each cell is drawn once,
        // as itself or as its proxy.
        for step in 0..=40 {
            camera.render(&over(step as f32, 5.0)).unwrap();
            camera.renderer.finish_asked_cells();
            for _ in 0..2 {
                camera.render(&over(step as f32, 5.0)).unwrap();
                let (cells, shown) = (loaded(&camera), camera.renderer.proxies_shown());
                assert!(cells.is_disjoint(&shown), "at {step}: {cells:?} {shown:?}");
                assert_eq!(cells.union(&shown).cloned().collect::<BTreeSet<_>>(), every, "at {step}");
            }
        }
    }

    #[test]
    fn a_cell_joining_near_a_reflection_cube_has_it_drawn_again_and_no_other() {
        private_cache();
        let reflections = crate::look::Reflections { spacing: 40.0, size: 16, ahead: 1, recapture_distance: 30.0, ..Default::default() };
        let look = Look { reflections: Some(reflections), ..streamed(4.0, 1.25, 16.0) };
        let stage = Stage::open(WORLD, &look, &Default::default()).unwrap();
        let index = stage.partition.clone().unwrap();
        let mut camera = Camera::new(&stage, Lens::from_fovy(64, 48, 60.0), look).unwrap();
        // The first frame draws the cubes around the camera at once, with the cells in range.
        camera.render(&over(3.0, 5.0)).unwrap();
        let (cubes, stale, drawn, _) = camera.renderer.cubes();
        assert_eq!((cubes.len(), stale.len(), drawn), (9, 0, 9));
        // In the same cube's cell, a cell joins: the cubes near it are out of date, the rest not.
        let before = loaded(&camera);
        camera.render(&over(12.0, 5.0)).unwrap();
        camera.renderer.finish_asked_cells();
        camera.render(&over(12.0, 5.0)).unwrap();
        let joined: Vec<&crate::cache::CellInfo> = index.cells.iter().filter(|c| loaded(&camera).contains(&c.key) && !before.contains(&c.key)).collect();
        assert!(!joined.is_empty());
        let center = |k: &(i32, i32, i32)| glam::Vec2::new((k.0 as f32 + 0.5) * 40.0, (k.1 as f32 + 0.5) * 40.0);
        let near: BTreeSet<(i32, i32, i32)> = cubes.iter().filter(|k| joined.iter().any(|c| center(k).clamp(c.bounds.0.truncate(), c.bounds.1.truncate()).distance(center(k)) <= 30.0)).copied().collect();
        assert!(!near.is_empty() && near.len() < cubes.len(), "{near:?}");
        let (_, stale, _, _) = camera.renderer.cubes();
        // The cube being drawn again is still among them (no frame is without one).
        assert_eq!(stale, near);
        // Frames go on until each is drawn again (a face a frame, read back off the frame): those and no other.
        for _ in 0..2000 {
            let (_, stale, _, busy) = camera.renderer.cubes();
            if stale.is_empty() && !busy {
                break;
            }
            camera.render(&over(12.0, 5.0)).unwrap();
        }
        let (after, stale, drawn, busy) = camera.renderer.cubes();
        assert!(stale.is_empty() && !busy);
        assert_eq!(after, cubes);
        assert_eq!(drawn, 9 + near.len() as u64);
    }

    #[test]
    fn segmentation_adds_and_removes_cells_on_its_own_device() {
        private_cache();
        let look = streamed(6.0, 1.25, 16.0);
        let stage = Stage::open(WORLD, &look, &Default::default()).unwrap();
        let index = stage.partition.clone().unwrap();
        let lens = Lens::from_fovy(64, 48, 60.0);
        let mut camera = Camera::new(&stage, lens.clone(), look.clone()).unwrap();
        let first = Pose::look_at([3.0, 5.0, 3.0], [6.0, 5.0, 0.0], [0.0, 0.0, 1.0]);
        let second = Pose::look_at([30.0, 25.0, 3.0], [36.0, 35.0, 0.0], [0.0, 0.0, 1.0]);
        camera.render_depth(&first).unwrap();
        let id = camera.depth_probe().unwrap().id();
        let depth = camera.render_depth(&second).unwrap();
        let probe = camera.depth_probe().unwrap();
        assert_eq!(probe.id(), id, "the same probe, on the same device");
        let keys: BTreeSet<u64> = probe.keys().into_iter().collect();
        let expected: BTreeSet<u64> = std::iter::once(0).chain(index.cells.iter().enumerate().filter(|(_, c)| loaded(&camera).contains(&c.key)).map(|(i, _)| i as u64 + 1)).collect();
        assert_eq!(keys, expected);
        assert!(keys.len() > 1);
        // As a camera that saw only the second pose draws it.
        let stage_again = Stage::open(WORLD, &look, &Default::default()).unwrap();
        let mut fresh = Camera::new(&stage_again, lens, look).unwrap();
        let again = fresh.render_depth(&second).unwrap();
        assert_eq!(depth.meters, again.meters);
        assert_eq!(depth.objects, again.objects);
        assert!(depth.objects.iter().any(|&o| o != 0));
    }

    /// A copy of the fixture whose first two cells each hold a sign painted with one texture.
    fn fixture_with_signs() -> (std::path::PathBuf, String) {
        let dir = std::env::temp_dir().join(format!("usdcam-partition-signs-{}", std::process::id()));
        let fixture = std::path::Path::new(WORLD).parent().unwrap();
        std::fs::create_dir_all(dir.join("cells")).unwrap();
        std::fs::copy(WORLD, dir.join("world.usda")).unwrap();
        std::fs::copy(fixture.join("../red_green.png"), dir.join("red_green.png")).unwrap();
        for entry in std::fs::read_dir(fixture.join("cells")).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), dir.join("cells").join(entry.file_name())).unwrap();
        }
        for (cell, x) in [("c_0_0", 1.0), ("c_1_0", 11.0)] {
            let file = dir.join(format!("cells/{cell}.usda"));
            let text = std::fs::read_to_string(&file).unwrap();
            let sign = format!(
                "\n    def Mesh \"Sign\"\n    {{\n        int[] faceVertexCounts = [4]\n        int[] faceVertexIndices = [0, 1, 2, 3]\n        point3f[] points = [({x}, 1, 0.05), ({}, 1, 0.05), ({}, 3, 0.05), ({x}, 3, 0.05)]\n        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (interpolation = \"faceVarying\")\n        rel material:binding = </cell/Looks/Painted>\n    }}\n\n    def Scope \"Looks\"\n    {{\n        def Material \"Painted\"\n        {{\n            token outputs:surface.connect = </cell/Looks/Painted/Surface.outputs:surface>\n\n            def Shader \"Surface\"\n            {{\n                uniform token info:id = \"UsdPreviewSurface\"\n                color3f inputs:diffuseColor.connect = </cell/Looks/Painted/Image.outputs:rgb>\n                token outputs:surface\n            }}\n\n            def Shader \"Uv\"\n            {{\n                uniform token info:id = \"UsdPrimvarReader_float2\"\n                string inputs:varname = \"st\"\n                float2 outputs:result\n            }}\n\n            def Shader \"Image\"\n            {{\n                uniform token info:id = \"UsdUVTexture\"\n                asset inputs:file = @../red_green.png@\n                float2 inputs:st.connect = </cell/Looks/Painted/Uv.outputs:result>\n                float3 outputs:rgb\n            }}\n        }}\n    }}\n",
                x + 2.0,
                x + 2.0
            );
            let at = text.rfind('}').unwrap();
            std::fs::write(&file, format!("{}{sign}}}\n", &text[..at])).unwrap();
        }
        let world = dir.join("world.usda").to_string_lossy().into_owned();
        (dir, world)
    }

    #[test]
    fn once_every_cell_leaves_the_world_holds_what_its_base_did() {
        private_cache();
        let (dir, world) = fixture_with_signs();
        let look = streamed(30.0, 1.25, 16.0);
        let stage = Stage::open(&world, &look, &Default::default()).unwrap();
        let mut camera = Camera::new(&stage, Lens::from_fovy(64, 48, 60.0), look).unwrap();
        let far = over(-1000.0, -1000.0);
        camera.render(&far).unwrap();
        camera.render(&far).unwrap();
        assert!(loaded(&camera).is_empty());
        let base = camera.renderer.counts();
        // Every cell in, its signs' texture with them.
        camera.render(&over(20.0, 20.0)).unwrap();
        camera.renderer.finish_asked_cells();
        for _ in 0..3 {
            camera.render(&over(20.0, 20.0)).unwrap();
        }
        assert_eq!(loaded(&camera).len(), 16);
        let full = camera.renderer.counts();
        assert!(full[0] > base[0] && full[1] > base[1] && full[3] > base[3], "base {base:?}, every cell {full:?}");
        // The two signs' texture is one image.
        assert_eq!(full[2], base[2] + 1, "base {base:?}, every cell {full:?}");
        // Every cell out: entities, meshes, images and materials as the base had them (assets go a frame or two after).
        for _ in 0..3 {
            camera.render(&far).unwrap();
        }
        assert!(loaded(&camera).is_empty());
        assert_eq!(camera.renderer.counts(), base);
        // And in again, as many as the first time.
        camera.render(&over(20.0, 20.0)).unwrap();
        camera.renderer.finish_asked_cells();
        for _ in 0..3 {
            camera.render(&over(20.0, 20.0)).unwrap();
        }
        assert_eq!(camera.renderer.counts(), full);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The fixture (its road or not) with a ground in every cell, a round lamp west of cell 1,1's box (shadowing into 2,1) and a spot over 2,2.
    fn baked_fixture(name: &str, road: bool) -> (std::path::PathBuf, String) {
        let dir = std::env::temp_dir().join(format!("usdcam-partition-baked-{name}-{}", std::process::id()));
        let fixture = std::path::Path::new(WORLD).parent().unwrap();
        std::fs::create_dir_all(dir.join("cells")).unwrap();
        let mut world = std::fs::read_to_string(WORLD).unwrap();
        // Without its road the base bakes nothing: the cells' pages are the atlas's only ones.
        if !road {
            let at = world.find("    def Mesh \"Road\"").unwrap();
            let end = at + world[at..].find("\n    }\n").unwrap() + 7;
            world.replace_range(at..end, "");
        }
        std::fs::write(dir.join("world.usda"), world).unwrap();
        for entry in std::fs::read_dir(fixture.join("cells")).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name().to_string_lossy().into_owned();
            let (x, y): (f32, f32) = {
                let mut it = name.trim_end_matches(".usda").split('_').skip(1).map(|n| n.parse::<f32>().unwrap());
                (it.next().unwrap() * 10.0, it.next().unwrap() * 10.0)
            };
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
            if name == "c_2_2.usda" {
                extra += "\n    def DiskLight \"Spot\"\n    {\n        float inputs:intensity = 300\n        bool inputs:normalize = 1\n        float inputs:shaping:cone:angle = 60\n        double3 xformOp:translate = (22, 25, 4)\n        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }\n";
            }
            let text = std::fs::read_to_string(entry.path()).unwrap();
            let at = text.rfind('}').unwrap();
            std::fs::write(dir.join("cells").join(&name), format!("{}{extra}}}\n", &text[..at])).unwrap();
        }
        let world = dir.join("world.usda").to_string_lossy().into_owned();
        (dir, world)
    }

    /// The fixture's look baked at night: its lamps on, no sun, a faint sky, linear light.
    fn baked_look(partition: Option<crate::look::Partition>) -> Look {
        // Rays enough that the bakes' noise stays under the comparison's tolerance; pages of 512 (16 slots across, the widest tag).
        let bake = crate::look::Bake { sky_rays: 1024, bounce_rays: 256, second_bounce_rays: 8, page_size: 512, ..Default::default() };
        Look { partition, reflections: None, scene_lamps: Some(true), tone_map: crate::look::ToneMap::Linear, samples: 1, bake, ..Look::default() }
    }

    /// `stage` as `baked_look` draws it: its light baked, no sun, the dome dimmed.
    fn at_night(mut stage: Stage, lamp_shadows: u32) -> Stage {
        stage.scene.grade.bake = true;
        stage.scene.grade.night.lamp_shadows = lamp_shadows;
        stage.scene.sun = None;
        stage.scene.fill_suns.clear();
        if let Some(dome) = stage.scene.dome.as_mut() {
            dome.radiance *= 0.05;
        }
        stage
    }

    /// Looking straight down from 4 m over (x, y).
    fn down_at(x: f32, y: f32) -> Pose {
        Pose::look_at([x, y, 4.0], [x, y, 0.0], [0.0, 1.0, 0.0])
    }

    /// The mean of an image's channels; how far its pixels are from another's on the mean; and the most its 8 x 8 blocks' means differ.
    fn compare(a: &crate::Rgb, b: &crate::Rgb) -> (f32, f32, f32) {
        let mean = a.data.iter().map(|&x| f32::from(x)).sum::<f32>() / a.data.len() as f32;
        let mean_diff = a.data.iter().zip(&b.data).map(|(&x, &y)| (f32::from(x) - f32::from(y)).abs()).sum::<f32>() / a.data.len() as f32;
        let block = |image: &crate::Rgb, bx: u32, by: u32| {
            let at = |x: u32, y: u32| ((y * image.width + x) * 3) as usize;
            (0..64).map(|k| image.data[at(bx * 8 + k % 8, by * 8 + k / 8)..at(bx * 8 + k % 8, by * 8 + k / 8) + 3].iter().map(|&c| f32::from(c)).sum::<f32>()).sum::<f32>() / 192.0
        };
        let blocks = (0..a.height / 8).flat_map(|by| (0..a.width / 8).map(move |bx| (bx, by)));
        let worst = blocks.map(|(bx, by)| (block(a, bx, by) - block(b, bx, by)).abs()).fold(0.0, f32::max);
        (mean, mean_diff, worst)
    }

    #[test]
    fn a_baked_map_streamed_by_its_cells_draws_as_it_does_read_whole() {
        private_cache();
        let (dir, world) = baked_fixture("same", true);
        let range = crate::look::Partition { loading_range: 60.0, ..streamed(60.0, 1.25, 16.0).partition.unwrap() };
        let streamed_stage = at_night(Stage::open(&world, &baked_look(Some(range)), &Default::default()).unwrap(), 2);
        assert!(streamed_stage.partition.is_some());
        let whole_stage = at_night(Stage::open(&world, &baked_look(None), &Default::default()).unwrap(), 2);
        assert!(whole_stage.partition.is_none());
        let lens = Lens::from_fovy(320, 240, 70.0);
        let mut streamed_camera = Camera::new(&streamed_stage, lens.clone(), baked_look(Some(range))).unwrap();
        let mut whole_camera = Camera::new(&whole_stage, lens, baked_look(None)).unwrap();
        let poses = [
            Pose::look_at([5.0, 2.0, 6.0], [20.0, 15.0, 0.0], [0.0, 0.0, 1.0]),
            Pose::look_at([30.0, 30.0, 5.0], [22.0, 22.0, 0.0], [0.0, 0.0, 1.0]),
            down_at(20.0, 15.0),
        ];
        for (k, pose) in poses.iter().enumerate() {
            let streamed = streamed_camera.render(pose).unwrap();
            let whole = whole_camera.render(pose).unwrap();
            assert_eq!(loaded(&streamed_camera).len(), 16, "every cell in range joins the first frame");
            let (mean, mean_diff, worst) = compare(&streamed, &whole);
            eprintln!("view {k}: mean {mean:.1}, streamed vs whole: mean {mean_diff:.2}, worst 8x8 block {worst:.1}");
            assert!(mean > 10.0, "view {k} is lit: mean {mean}");
            // The bakes' noise differs (rays seeded by an instance's place in its bake), averaged out in 8 x 8 blocks; a lost shadow is tens.
            assert!(mean_diff < 1.0 && worst < 12.0, "view {k}: streamed vs whole, mean {mean_diff}, worst block {worst}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_lamp_in_one_cell_shadows_and_lights_the_ground_of_the_next_from_its_bake() {
        private_cache();
        let (dir, world) = baked_fixture("neighbor", true);
        // No live lamp shadows: a shadow on cell 2,1's ground is its own bake's, with cell 1,1's box in it.
        let look = baked_look(Some(streamed(60.0, 1.25, 16.0).partition.unwrap()));
        let stage = at_night(Stage::open(&world, &look, &Default::default()).unwrap(), 0);
        let whole_stage = at_night(Stage::open(&world, &baked_look(None), &Default::default()).unwrap(), 0);
        let lens = Lens::from_fovy(33, 33, 20.0);
        let mut camera = Camera::new(&stage, lens.clone(), look).unwrap();
        let mut whole = Camera::new(&whole_stage, lens, baked_look(None)).unwrap();
        let middle = |image: &crate::Rgb| {
            let i = ((image.height / 2 * image.width + image.width / 2) * 3) as usize;
            image.data[i..i + 3].iter().map(|&c| f32::from(c)).sum::<f32>() / 3.0
        };
        // In cell 2,1: behind cell 1,1's box from the lamp, and beside that shadow.
        let (shadowed, lit) = (down_at(22.0, 15.0), down_at(22.0, 10.5));
        let (in_shadow, beside) = (middle(&camera.render(&shadowed).unwrap()), middle(&camera.render(&lit).unwrap()));
        let (whole_shadow, whole_beside) = (middle(&whole.render(&shadowed).unwrap()), middle(&whole.render(&lit).unwrap()));
        eprintln!("cell 2,1's ground behind cell 1,1's box {in_shadow} (whole {whole_shadow}), beside it {beside} (whole {whole_beside})");
        assert!(in_shadow < 0.5 * beside, "the box's shadow is in the next cell's bake: {in_shadow} vs {beside}");
        assert!((in_shadow - whole_shadow).abs() <= 4.0 && (beside - whole_beside).abs() <= 0.05 * whole_beside + 2.0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_cells_bake_pages_go_up_as_it_joins_and_are_let_go_as_it_leaves() {
        private_cache();
        let (dir, world) = baked_fixture("pages", false);
        let look = baked_look(Some(streamed(4.0, 1.25, 16.0).partition.unwrap()));
        let stage = at_night(Stage::open(&world, &look, &Default::default()).unwrap(), 2);
        let mut camera = Camera::new(&stage, Lens::from_fovy(64, 48, 60.0), look.clone()).unwrap();
        let far = over(-1000.0, -1000.0);
        for _ in 0..3 {
            camera.render(&far).unwrap();
        }
        assert!(loaded(&camera).is_empty());
        let (base_pages, _) = camera.renderer.pages_of("/World/c_1_1");
        let (base_counts, base_bytes) = (camera.renderer.counts(), camera.renderer.image_bytes());
        // Over cell 1,1: it joins with its pages, each in a slot once they are read in, its instances drawn baked.
        let near = over(15.0, 15.0);
        camera.render(&near).unwrap();
        camera.renderer.finish_asked_cells();
        camera.render(&near).unwrap();
        assert!(loaded(&camera).contains("/World/c_1_1"));
        camera.renderer.finish_pages();
        camera.render(&near).unwrap();
        let (pages, slots) = camera.renderer.pages_of("/World/c_1_1");
        assert!(!slots.is_empty() && slots.iter().all(Option::is_some), "{slots:?}");
        assert!(pages.0 > base_pages.0 && pages.1 > base_pages.1, "{pages:?} vs {base_pages:?}");
        // Far again: every cell leaves, and its pages, slots, entities, meshes, images and GPU memory with it.
        for _ in 0..3 {
            camera.render(&far).unwrap();
        }
        assert!(loaded(&camera).is_empty());
        let (pages, slots) = camera.renderer.pages_of("/World/c_1_1");
        assert!(slots.is_empty());
        assert_eq!(pages, base_pages);
        assert_eq!(camera.renderer.counts(), base_counts);
        assert_eq!(camera.renderer.image_bytes(), base_bytes);
        // Back again, and in a camera of a stage opened again: its bake is read back, not made again.
        camera.render(&near).unwrap();
        camera.renderer.finish_asked_cells();
        camera.render(&near).unwrap();
        let again = at_night(Stage::open(&world, &look, &Default::default()).unwrap(), 2);
        Camera::new(&again, Lens::from_fovy(64, 48, 60.0), look).unwrap().render(&near).unwrap();
        assert!(loaded(&camera).contains("/World/c_1_1"));
        let baked = crate::world::CELLS_BAKED.lock().unwrap().clone();
        assert!(baked.iter().all(|k| baked.iter().filter(|o| *o == k).count() == 1), "a cell baked twice: {baked:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_cell_not_in_the_world_draws_its_ground_as_its_proxy() {
        private_cache();
        // Cell 3,3 on a green ground of 10 cm quads; clustered, its edge's band (half a cluster) would be lost.
        let dir = std::env::temp_dir().join(format!("usdcam-partition-ground-{}", std::process::id()));
        let fixture = std::path::Path::new(WORLD).parent().unwrap();
        std::fs::create_dir_all(dir.join("cells")).unwrap();
        std::fs::copy(WORLD, dir.join("world.usda")).unwrap();
        for entry in std::fs::read_dir(fixture.join("cells")).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name().to_string_lossy().into_owned();
            let mut at = name.trim_end_matches(".usda").split('_').skip(1).map(|n| n.parse::<f32>().unwrap() * 10.0);
            let (x0, y0) = (at.next().unwrap(), at.next().unwrap());
            if name != "c_3_3.usda" {
                std::fs::copy(entry.path(), dir.join("cells").join(&name)).unwrap();
                continue;
            }
            let (n, tile) = (100, 0.1f32);
            let mut points = Vec::new();
            for i in 0..n {
                for j in 0..n {
                    let (x, y) = (x0 + i as f32 * tile, y0 + j as f32 * tile);
                    points.extend([(x, y), (x + tile, y), (x + tile, y + tile), (x, y + tile)].map(|(px, py)| format!("({px}, {py}, 0)")));
                }
            }
            let counts = vec!["4"; n * n].join(", ");
            let indices = (0..4 * n * n).map(|k| k.to_string()).collect::<Vec<_>>().join(", ");
            let ground = format!("\n    def Mesh \"Ground\"\n    {{\n        int[] faceVertexCounts = [{counts}]\n        int[] faceVertexIndices = [{indices}]\n        point3f[] points = [{}]\n        normal3f[] normals = [(0, 0, 1)] (interpolation = \"constant\")\n        color3f[] primvars:displayColor = [(0.1, 0.6, 0.1)]\n    }}\n", points.join(", "));
            let text = std::fs::read_to_string(entry.path()).unwrap();
            let end = text.rfind('}').unwrap();
            std::fs::write(dir.join("cells").join(&name), format!("{}{ground}}}\n", &text[..end])).unwrap();
        }
        let world = dir.join("world.usda").to_string_lossy().into_owned();
        // Off the grid, a range too short for any cell to join, looking at cell 3,3's ground 40 cm in from its edge.
        let mut look = streamed(1.0, 1.25, 16.0);
        // Proxies of 4 clusters a side (2.5 m, 25 times the ground's quads; the city's are 50 times its street's).
        look.partition.as_mut().unwrap().proxy_across = 4;
        let stage = Stage::open(&world, &look, &Default::default()).unwrap();
        let mut camera = Camera::new(&stage, Lens::from_fovy(33, 33, 10.0), look).unwrap();
        let image = camera.render(&Pose::look_at([-20.0, 33.0, 30.0], [30.4, 33.0, 0.0], [0.0, 0.0, 1.0])).unwrap();
        assert!(loaded(&camera).is_empty());
        let middle = |image: &crate::Rgb| {
            let i = ((image.height / 2 * image.width + image.width / 2) * 3) as usize;
            [0, 1, 2].map(|k| i32::from(image.data[i + k]))
        };
        let [r, g, b] = middle(&image);
        assert!(g > r + 20 && g > b + 20, "cell 3,3's ground drawn by its proxy is green: {r} {g} {b}");
        // And about as its cell draws it once in the world (a range that takes in every cell), no brighter.
        let mut near = streamed(200.0, 1.25, 16.0);
        near.partition.as_mut().unwrap().proxy_across = 4;
        let mut joined = Camera::new(&stage, Lens::from_fovy(33, 33, 10.0), near).unwrap();
        let real = middle(&joined.render(&Pose::look_at([-20.0, 33.0, 30.0], [30.4, 33.0, 0.0], [0.0, 0.0, 1.0])).unwrap());
        assert_eq!(loaded(&joined).len(), 16);
        eprintln!("cell 3,3's ground as its proxy {:?}, as itself {real:?}", [r, g, b]);
        assert!([r, g, b].iter().zip(&real).all(|(p, q)| (p - q).abs() <= 24), "proxy {:?} vs its cell {real:?}", [r, g, b]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
