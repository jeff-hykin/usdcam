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
//! every cell in range.

use std::sync::{mpsc, Arc};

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

pub(crate) struct Partition {
    index: Arc<RegionIndex>,
    settings: crate::look::Partition,
    context: CellContext,
    states: Vec<State>,
    ready: Vec<(usize, Prepared)>,
    ask: mpsc::Sender<usize>,
    got: mpsc::Receiver<(usize, Option<Prepared>)>,
    /// Whether a view has been judged (the first waits for every cell in range).
    settled: bool,
    /// Counts each change of the cells in the world.
    generation: u64,
}

/// Cell `info`'s scene made ready to join the world, None when its file cannot be read.
fn prepare(info: &crate::cache::CellInfo, context: &CellContext) -> Option<Prepared> {
    match crate::cache::cooked(&info.file) {
        Some(scene) => Some(crate::world::prepare_cell(scene, context)),
        None => {
            tracing::warn!(cell = info.key, file = %info.file.display(), "a cell of a large map could not be read: left out");
            None
        }
    }
}

impl Partition {
    /// No cell in the world yet, and a worker to make them ready.
    pub fn new(index: Arc<RegionIndex>, settings: crate::look::Partition, context: CellContext) -> Partition {
        let (ask, asked) = mpsc::channel::<usize>();
        let (give, got) = mpsc::channel();
        let (worker_index, worker_context) = (Arc::clone(&index), context.clone());
        let started = std::thread::Builder::new().name("usdcam cells".into()).spawn(move || {
            for i in asked {
                if give.send((i, prepare(&worker_index.cells[i], &worker_context))).is_err() {
                    return;
                }
            }
        });
        if let Err(error) = started {
            tracing::error!(%error, "no thread to read a large map's cells: they are read on the drawing thread");
        }
        let states = index.cells.iter().map(|_| State::Away).collect();
        Partition { index, settings, context, states, ready: Vec::new(), ask, got, settled: false, generation: 0 }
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

    /// Meters on the ground from the nearest eye to cell `i`'s bounds.
    fn distance(&self, i: usize, eyes: &[glam::Vec3]) -> f32 {
        let (low, high) = self.index.cells[i].bounds;
        eyes.iter().map(|e| e.truncate().clamp(low.truncate(), high.truncate()).distance(e.truncate())).fold(f32::INFINITY, f32::min)
    }

    /// Cells into and out of the world for cameras at `eyes`: those out past the unload distance leave, those within
    /// the loading range are asked of the worker, and those it has made ready join, the nearest first, about the budget
    /// (at least one a frame). With `wait` (and on the first call) every cell in range joins now. The images they bring,
    /// their handles reserved, for Bevy.
    pub fn update(&mut self, world: &mut World, built: &mut Built, eyes: &[glam::Vec3], wait: bool) -> Vec<(Handle<Image>, Image)> {
        if eyes.is_empty() {
            return Vec::new();
        }
        let wait = wait || !self.settled;
        self.settled = true;
        let distances: Vec<f32> = (0..self.states.len()).map(|i| self.distance(i, eyes)).collect();
        let range = self.settings.loading_range;
        let keep = range * self.settings.unload_factor.max(1.0);
        while let Ok((i, prepared)) = self.got.try_recv() {
            if matches!(self.states[i], State::Loading) {
                self.made(i, prepared);
            }
        }
        for i in (0..self.states.len()).filter(|&i| distances[i] > keep) {
            match self.states[i] {
                State::Loaded(_) => {
                    built.remove_cell(world, i);
                    self.generation += 1;
                    self.states[i] = State::Away;
                }
                State::Loading | State::Ready => self.states[i] = State::Away,
                State::Away | State::Missing => {}
            }
        }
        self.ready.retain(|(i, _)| matches!(self.states[*i], State::Ready));
        if wait {
            // Every cell in range not yet ready, made ready now on every core (one asked of the worker as well is
            // dropped when it comes back).
            let now: Vec<usize> = (0..self.states.len()).filter(|&i| distances[i] <= range && matches!(self.states[i], State::Away | State::Loading)).collect();
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(now.len().max(1));
            let (index, context) = (&self.index, &self.context);
            let made: Vec<(usize, Option<Prepared>)> = std::thread::scope(|s| {
                let handles: Vec<_> = now
                    .chunks(now.len().div_ceil(threads).max(1))
                    .map(|chunk| s.spawn(move || chunk.iter().map(|&i| (i, prepare(&index.cells[i], context))).collect::<Vec<_>>()))
                    .collect();
                handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
            });
            for (i, prepared) in made {
                self.made(i, prepared);
            }
        } else {
            let mut wanted: Vec<usize> = (0..self.states.len()).filter(|&i| distances[i] <= range && matches!(self.states[i], State::Away)).collect();
            wanted.sort_by(|&a, &b| distances[a].total_cmp(&distances[b]));
            for i in wanted {
                if self.ask.send(i).is_ok() {
                    self.states[i] = State::Loading;
                } else {
                    let prepared = prepare(&self.index.cells[i], &self.context);
                    self.made(i, prepared);
                }
            }
        }
        // The nearest first, within the budget.
        self.ready.sort_by(|a, b| distances[a.0].total_cmp(&distances[b.0]));
        let budget = crate::look::Memory::bytes(self.settings.budget_megabytes_per_frame);
        let mut spent = 0;
        let mut staged = Vec::new();
        let mut joining = std::mem::take(&mut self.ready).into_iter();
        for (i, prepared) in joining.by_ref() {
            let (scene, bytes) = (Arc::clone(&prepared.scene), prepared.bytes);
            staged.extend(built.add_cell(world, i, prepared));
            self.states[i] = State::Loaded(scene);
            self.generation += 1;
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

    /// Whether a view has been judged.
    pub fn settled(&self) -> bool {
        self.settled
    }

    /// The count of changes to the cells in the world, and the scenes of those in it.
    pub fn loaded(&self) -> (u64, Vec<Arc<Scene>>) {
        let scenes = self
            .states
            .iter()
            .filter_map(|s| match s {
                State::Loaded(scene) => Some(Arc::clone(scene)),
                _ => None,
            })
            .collect();
        (self.generation, scenes)
    }

    /// The keys (`cache::CellInfo::key`) of the cells in the world.
    pub fn loaded_keys(&self) -> Vec<String> {
        self.states.iter().zip(&self.index.cells).filter(|(s, _)| matches!(s, State::Loaded(_))).map(|(_, c)| c.key.clone()).collect()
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
}
