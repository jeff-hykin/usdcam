//! Texture streaming, as games keep a street's textures: each texture is on the GPU only as fine as the nearest
//! surface using it is seen (`focal / distance` pixels a meter), its finer levels read back from its file in
//! usdcam's cache as a camera nears and let go as it leaves. A street's textures took ~2.7 GB at full size.

use bevy::asset::RenderAssetUsages;
use bevy::image::ImageSampler;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};

/// Where a material is drawn: a bounding sphere (in its body's frame when a body carries it) and its texture
/// coordinates' units a meter.
pub(crate) struct Use {
    pub center: glam::Vec3,
    pub radius: f32,
    pub body: Option<usize>,
    pub uv_per_meter: f32,
}

/// A block-compressed texture's file in the cache (`world::decode_cached`): its size, levels and format.
#[derive(Clone)]
pub(crate) struct File {
    pub path: PathBuf,
    pub format: TextureFormat,
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    pub sampler: ImageSampler,
}

/// Bytes of a file's header before its levels (format index, width, height, levels).
const HEADER: usize = 13;

impl File {
    fn block_bytes(&self) -> usize {
        match self.format {
            TextureFormat::Bc1RgbaUnorm | TextureFormat::Bc1RgbaUnormSrgb => 8,
            _ => 16,
        }
    }

    fn level_dims(&self, level: u32) -> (u32, u32) {
        ((self.width >> level).max(1), (self.height >> level).max(1))
    }

    fn level_bytes(&self, level: u32) -> usize {
        let (w, h) = self.level_dims(level);
        w.div_ceil(4) as usize * h.div_ceil(4) as usize * self.block_bytes()
    }

    /// Bytes on the GPU with `level` its finest.
    pub fn bytes_from(&self, level: u32) -> usize {
        (level..self.levels).map(|l| self.level_bytes(l)).sum()
    }

    /// The coarsest level a texture can start at (a block-compressed texture's size is whole blocks).
    pub fn coarsest(&self) -> u32 {
        (0..self.levels)
            .rev()
            .find(|&l| {
                let (w, h) = self.level_dims(l);
                w % 4 == 0 && h % 4 == 0
            })
            .unwrap_or(0)
    }

    /// The texture with `level` its finest, read from the file.
    pub fn read(&self, level: u32) -> Option<Image> {
        use std::io::{Read, Seek, SeekFrom};
        let start = HEADER + (0..level).map(|l| self.level_bytes(l)).sum::<usize>();
        let mut data = vec![0u8; self.bytes_from(level)];
        let mut f = std::fs::File::open(&self.path).ok()?;
        f.seek(SeekFrom::Start(start as u64)).ok()?;
        f.read_exact(&mut data).ok()?;
        Some(self.image(level, data))
    }

    /// `data` (levels `level` on) as the texture.
    pub fn image(&self, level: u32, data: Vec<u8>) -> Image {
        let (w, h) = self.level_dims(level);
        let mut out = Image::new_uninit(Extent3d { width: w, height: h, depth_or_array_layers: 1 }, TextureDimension::D2, self.format, RenderAssetUsages::RENDER_WORLD);
        out.texture_descriptor.mip_level_count = self.levels - level;
        out.data = Some(data);
        out.sampler = self.sampler.clone();
        out
    }

    /// The levels from `level` on of a whole chain's `data` (as the file holds it after its header).
    pub fn from_chain(&self, level: u32, data: &[u8]) -> Image {
        let start: usize = (0..level).map(|l| self.level_bytes(l)).sum();
        self.image(level, data[start..].to_vec())
    }
}

/// One streamed texture: its handle, file and the materials it is on.
pub(crate) struct Streamed {
    pub handle: Handle<Image>,
    pub file: File,
    pub materials: Vec<usize>,
}

/// What a texture's level is judged by: each one's file and materials, each material's uses, and the budget.
struct Plan {
    files: Vec<File>,
    materials: Vec<Vec<usize>>,
    uses: HashMap<usize, Vec<Use>>,
    /// GPU bytes the textures may take (USDCAM_TEXTURE_BUDGET_MB), the nearest kept first; None: whatever is seen.
    budget: Option<usize>,
}

/// Where the (first) camera is: its eye, focal length in pixels, nearest distance drawn, and the moving bodies' poses.
struct View {
    /// Every camera's eye (cameras far apart, as robots in different places, each keep what they see sharp).
    eyes: Vec<glam::Vec3>,
    focal: f32,
    near: f32,
    poses: HashMap<usize, glam::Mat4>,
}

impl Plan {
    /// Each texture's finest level wanted from `view`: where a texel covers a pixel (texels a meter over pixels a
    /// meter, `focal / distance`, halved a level). Within the budget the textures seen largest keep theirs, the rest a
    /// level coarser each until it fits.
    fn wanted(&self, view: &View) -> Vec<u32> {
        let mut wanted: Vec<u32> = self
            .files
            .iter()
            .zip(&self.materials)
            .map(|(file, materials)| {
                let side = file.width.max(file.height) as f32;
                let mut finest = file.coarsest();
                for u in materials.iter().filter_map(|m| self.uses.get(m)).flatten() {
                    let center = match u.body.and_then(|b| view.poses.get(&b)) {
                        Some(pose) => pose.transform_point3(u.center),
                        None => u.center,
                    };
                    let nearest = view.eyes.iter().map(|e| center.distance(*e)).fold(f32::INFINITY, f32::min);
                    let distance = (nearest - u.radius).max(view.near);
                    let ratio = u.uv_per_meter * side * distance / view.focal;
                    finest = finest.min(if ratio <= 1.0 { 0 } else { ratio.log2().floor() as u32 });
                }
                finest
            })
            .collect();
        if let Some(budget) = self.budget {
            let mut total: usize = self.files.iter().zip(&wanted).map(|(f, &l)| f.bytes_from(l)).sum();
            while total > budget {
                // The largest at its level gives a level up.
                let Some(i) = (0..self.files.len()).filter(|&i| wanted[i] < self.files[i].coarsest()).max_by_key(|&i| self.files[i].level_bytes(wanted[i])) else { break };
                total -= self.files[i].level_bytes(wanted[i]);
                wanted[i] += 1;
            }
        }
        wanted
    }
}

/// What the reading thread hands back: levels read (each texture's, at most a batch's bytes together), or that it has
/// read all a view wanted.
enum Read {
    Levels(Vec<(usize, Image)>),
    Done,
}

/// The streamed textures and a thread that judges their levels from a view and reads them from their files, off the
/// drawing thread (judging a street's thousands of placements each frame halved its frame rate). It is handed the
/// next view once it has read all the last one wanted.
pub(crate) struct Streamer {
    handles: Vec<Handle<Image>>,
    /// Each texture's Bevy materials, pointed at its image when it is replaced (`set_materials`).
    users: Vec<Vec<crate::render::MaterialHandle>>,
    plan: Arc<Plan>,
    /// Each texture's finest level read (on the GPU once handed to Bevy).
    resident: Arc<Mutex<Vec<u32>>>,
    ask: mpsc::Sender<(View, usize)>,
    got: mpsc::Receiver<Read>,
    busy: bool,
}

impl Streamer {
    pub fn new(textures: Vec<Streamed>, uses: HashMap<usize, Vec<Use>>) -> Streamer {
        let budget = std::env::var("USDCAM_TEXTURE_BUDGET_MB").ok().and_then(|v| v.parse::<usize>().ok()).map(|mb| mb << 20);
        let (mut handles, mut files, mut materials) = (Vec::new(), Vec::new(), Vec::new());
        for t in textures {
            handles.push(t.handle);
            files.push(t.file);
            materials.push(t.materials);
        }
        let resident = Arc::new(Mutex::new(files.iter().map(File::coarsest).collect::<Vec<u32>>()));
        let plan = Arc::new(Plan { files, materials, uses, budget });
        let (ask, asked) = mpsc::channel::<(View, usize)>();
        let (give, got) = mpsc::channel();
        let (thread_plan, thread_resident) = (Arc::clone(&plan), Arc::clone(&resident));
        std::thread::Builder::new()
            .name("usdcam textures".into())
            .spawn(move || {
                for (view, batch) in asked {
                    let wanted = thread_plan.wanted(&view);
                    // Finer at once; coarser (freeing memory) only once two levels coarser are
                    // wanted, so a texture at the edge of a level does not swap back and forth. The most blurred first
                    // (most levels short), so the camera nearing one surface does not wait on the rest.
                    let now = thread_resident.lock().map(|r| r.clone()).unwrap_or_default();
                    let mut jobs: Vec<(usize, u32)> = wanted
                        .into_iter()
                        .enumerate()
                        .filter_map(|(i, level)| {
                            let n = *now.get(i)?;
                            (level < n || level >= n + 2).then_some((i, level))
                        })
                        .collect();
                    jobs.sort_by_key(|&(i, level)| std::cmp::Reverse(i64::from(now[i]) - i64::from(level)));
                    // Handed over a batch at a time: each replaced texture makes Bevy bind its materials again, so
                    // the fewer updates they are spread over the less drawing pays for it.
                    let (mut levels, mut bytes) = (Vec::new(), 0);
                    for (i, level) in jobs {
                        tracing::debug!(file = %thread_plan.files[i].path.display(), from = now[i], to = level, "texture level");
                        let Some(image) = thread_plan.files[i].read(level) else { continue };
                        if let Ok(mut r) = thread_resident.lock() {
                            r[i] = level;
                        }
                        bytes += image.data.as_ref().map_or(0, Vec::len);
                        levels.push((i, image));
                        if bytes >= batch {
                            if give.send(Read::Levels(std::mem::take(&mut levels))).is_err() {
                                return;
                            }
                            bytes = 0;
                        }
                    }
                    if !levels.is_empty() && give.send(Read::Levels(levels)).is_err() {
                        return;
                    }
                    if give.send(Read::Done).is_err() {
                        return;
                    }
                }
            })
            .expect("a thread to read textures");
        Streamer { users: vec![Vec::new(); handles.len()], handles, plan, resident, ask, got, busy: false }
    }

    /// The Bevy materials made of each scene material (index), once all are made.
    pub fn set_materials(&mut self, made: &[(usize, crate::render::MaterialHandle)]) {
        for (users, materials) in self.users.iter_mut().zip(&self.plan.materials) {
            *users = made.iter().filter(|(m, _)| materials.contains(m)).map(|(_, h)| h.clone()).collect();
        }
    }

    /// Hand Bevy the levels read since (at most `batch` bytes of them), and the thread the view from `eye` once it has
    /// read all the last one wanted.
    pub fn update(&mut self, world: &mut World, eyes: &[glam::Vec3], focal: f32, near: f32, poses: &HashMap<usize, glam::Mat4>, batch: usize) {
        // One batch an update (at most `batch` bytes).
        loop {
            match self.got.try_recv() {
                Ok(Read::Levels(levels)) => {
                    for (i, image) in levels {
                        // Under a new handle, its materials pointed at it (`MaterialHandle::retexture`); the old one let go.
                        let new = world.resource_mut::<Assets<Image>>().add(image);
                        let old = std::mem::replace(&mut self.handles[i], new.clone());
                        for m in &self.users[i] {
                            m.retexture(world, old.id(), &new);
                        }
                    }
                    break;
                }
                Ok(Read::Done) => self.busy = false,
                Err(_) => break,
            }
        }
        if !self.busy {
            self.busy = self.ask.send((View { eyes: eyes.to_vec(), focal, near, poses: poses.clone() }, batch)).is_ok();
        }
    }

    /// Every texture at its level wanted from `eye`, read now (on every core): the first frame's, each under a new
    /// handle `world` reserves (`adopt` points its materials at it once it is staged: a material already bound to the
    /// coarsest level, as non-bindless ones are by then, never sees an image replaced under the same handle).
    pub fn settle(&mut self, world: &World, eyes: &[glam::Vec3], focal: f32, near: f32, poses: &HashMap<usize, glam::Mat4>) -> Vec<(usize, Handle<Image>, Image)> {
        let wanted = self.plan.wanted(&View { eyes: eyes.to_vec(), focal, near, poses: poses.clone() });
        let Ok(mut resident) = self.resident.lock() else { return Vec::new() };
        let jobs: Vec<(usize, u32)> = wanted.into_iter().enumerate().filter(|&(i, l)| l != resident[i]).collect();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let files = &self.plan.files;
        let read: Vec<(usize, u32, Option<Image>)> = std::thread::scope(|s| {
            let handles: Vec<_> = jobs
                .chunks(jobs.len().div_ceil(threads).max(1))
                .map(|chunk| s.spawn(move || chunk.iter().map(|&(i, l)| (i, l, files[i].read(l))).collect::<Vec<_>>()))
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
        });
        let assets = world.resource::<Assets<Image>>();
        let mut out = Vec::new();
        for (i, level, image) in read {
            if let Some(image) = image {
                resident[i] = level;
                out.push((i, assets.reserve_handle(), image));
            }
        }
        out
    }

    /// Texture `i` is now `new` (staged): its materials pointed at it, the old one let go.
    pub fn adopt(&mut self, world: &mut World, i: usize, new: Handle<Image>) {
        let old = std::mem::replace(&mut self.handles[i], new.clone());
        for m in &self.users[i] {
            m.retexture(world, old.id(), &new);
        }
    }

    /// GPU bytes of the textures at full size.
    pub fn full_bytes(&self) -> usize {
        self.plan.files.iter().map(|f| f.bytes_from(0)).sum()
    }

    /// GPU bytes of the textures read.
    pub fn resident_bytes(&self) -> usize {
        self.resident.lock().map_or(0, |r| self.plan.files.iter().zip(r.iter()).map(|(f, &l)| f.bytes_from(l)).sum())
    }
}

/// Texture coordinate units a meter over `triangles` (its texture's units by area, as the GPU's level of detail
/// takes them), its positions placed by `transform`: the densest share of its area's (`DENSEST`), so a mesh mapped
/// finely in one place (a tree's bark under a coarse canopy) is judged there; None without area.
pub(crate) fn uv_per_meter(triangles: &mut dyn Iterator<Item = [([f32; 3], [f32; 2]); 3]>, transform: glam::Mat4, st_scale: f32) -> Option<f32> {
    let mut each: Vec<(f32, f32)> = Vec::new();
    for [(p0, t0), (p1, t1), (p2, t2)] in triangles {
        let (a, b, c) = (transform.transform_point3(p0.into()), transform.transform_point3(p1.into()), transform.transform_point3(p2.into()));
        let area = (b - a).cross(c - a).length() / 2.0;
        let (u, v) = (glam::Vec2::from(t1) - glam::Vec2::from(t0), glam::Vec2::from(t2) - glam::Vec2::from(t0));
        let uv_area = (u.x * v.y - u.y * v.x).abs() / 2.0;
        if area > 1e-9 && uv_area > 0.0 {
            each.push(((uv_area / area).sqrt(), area));
        }
    }
    let total: f32 = each.iter().map(|e| e.1).sum();
    each.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut seen = 0.0;
    for (density, area) in each {
        seen += area;
        if seen >= total * DENSEST {
            return Some(density * st_scale);
        }
    }
    None
}

/// The share of a mesh's area whose texture density judges it (the densest so much of it).
const DENSEST: f32 = 0.05;

/// Sides of the cells a part's triangles are gathered in, meters: one use a cell, so a street-long part is judged by
/// its nearest stretch.
const CELL: f32 = 8.0;

/// Each material's uses in `scene` (`drawn` bodies): a use a placement, and a use a cell of a part.
pub(crate) fn uses(scene: &crate::scene::Scene, drawn: &dyn Fn(Option<usize>) -> bool) -> HashMap<usize, Vec<Use>> {
    let st_scale = |m: usize| scene.materials[m].st_transform.map_or(1.0, |[[a, b, _], [d, e, _]]| (a * e - b * d).abs().sqrt());
    let mut out: HashMap<usize, Vec<Use>> = HashMap::new();
    for part in scene.parts.iter().filter(|p| drawn(p.body)) {
        let mut cells: HashMap<[i32; 3], Vec<[([f32; 3], [f32; 2]); 3]>> = HashMap::new();
        for t in part.vertices.chunks_exact(3) {
            let centroid = (glam::Vec3::from(t[0].position) + glam::Vec3::from(t[1].position) + glam::Vec3::from(t[2].position)) / 3.0;
            let cell = (centroid / CELL).floor().as_ivec3().to_array();
            cells.entry(cell).or_default().push([(t[0].position, t[0].uv), (t[1].position, t[1].uv), (t[2].position, t[2].uv)]);
        }
        for triangles in cells.into_values() {
            let Some(density) = uv_per_meter(&mut triangles.iter().copied(), glam::Mat4::IDENTITY, st_scale(part.material)) else { continue };
            let (center, radius) = crate::world::bounding_sphere(triangles.iter().flat_map(|t| t.iter().map(|v| v.0)), glam::Mat4::IDENTITY);
            out.entry(part.material).or_default().push(Use { center, radius, body: part.body, uv_per_meter: density });
        }
    }
    let mesh_density: Vec<Option<f32>> = scene
        .meshes
        .iter()
        .map(|m| uv_per_meter(&mut m.vertices.chunks_exact(3).map(|t| [(t[0].position, t[0].uv), (t[1].position, t[1].uv), (t[2].position, t[2].uv)]), glam::Mat4::IDENTITY, 1.0))
        .collect();
    for p in scene.placements.iter().filter(|p| drawn(p.body)) {
        let Some(density) = mesh_density[p.mesh] else { continue };
        let scale = p.transform.determinant().abs().cbrt().max(1e-6);
        let (center, radius) = crate::world::bounding_sphere(scene.meshes[p.mesh].vertices.iter().map(|v| v.position), p.transform);
        out.entry(p.material).or_default().push(Use { center, radius, body: p.body, uv_per_meter: density / scale * st_scale(p.material) });
    }
    out
}
