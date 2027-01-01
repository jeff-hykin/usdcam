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

    /// Whether a texture can start at `level` (a block-compressed texture's size is whole blocks).
    fn startable(&self, level: u32) -> bool {
        let (w, h) = self.level_dims(level);
        w % 4 == 0 && h % 4 == 0
    }

    /// The coarsest level a texture can start at.
    pub fn coarsest(&self) -> u32 {
        (0..self.levels).rev().find(|&l| self.startable(l)).unwrap_or(0)
    }

    /// The nearest level at or finer than `level` a texture can start at (256x392's 64x98 cannot: its 128x196).
    fn startable_finer(&self, level: u32) -> u32 {
        (0..=level).rev().find(|&l| self.startable(l)).unwrap_or(0)
    }

    /// The nearest level coarser than `level` a texture can start at, if any.
    fn startable_coarser(&self, level: u32) -> Option<u32> {
        (level + 1..self.levels).find(|&l| self.startable(l))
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

/// What a texture's level is judged by: each one's file (None once let go) and materials, each material's uses (the
/// stage's, or a large map's cell's), and the budget.
struct Plan {
    files: Vec<Option<File>>,
    materials: Vec<Vec<usize>>,
    uses: HashMap<usize, Vec<(Option<usize>, Use)>>,
    /// GPU bytes the textures may take (`look::Memory::texture_budget_megabytes`), the nearest kept first; None: whatever is seen.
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
                let Some(file) = file else { return 0 };
                let side = file.width.max(file.height) as f32;
                let mut finest = file.coarsest();
                for (_, u) in materials.iter().filter_map(|m| self.uses.get(m)).flatten() {
                    let center = match u.body.and_then(|b| view.poses.get(&b)) {
                        Some(pose) => pose.transform_point3(u.center),
                        None => u.center,
                    };
                    let nearest = view.eyes.iter().map(|e| center.distance(*e)).fold(f32::INFINITY, f32::min);
                    let distance = (nearest - u.radius).max(view.near);
                    let ratio = u.uv_per_meter * side * distance / view.focal;
                    finest = finest.min(if ratio <= 1.0 { 0 } else { ratio.log2().floor() as u32 });
                }
                file.startable_finer(finest)
            })
            .collect();
        if let Some(budget) = self.budget {
            let files: Vec<(usize, &File)> = self.files.iter().enumerate().filter_map(|(i, f)| Some((i, f.as_ref()?))).collect();
            let mut total: usize = files.iter().map(|&(i, f)| f.bytes_from(wanted[i])).sum();
            while total > budget {
                // The largest at its level gives a level up.
                let Some(&(i, file)) = files.iter().filter(|&&(i, f)| wanted[i] < f.coarsest()).max_by_key(|&&(i, f)| f.level_bytes(wanted[i])) else { break };
                let Some(next) = file.startable_coarser(wanted[i]) else { break };
                total -= (wanted[i]..next).map(|l| file.level_bytes(l)).sum::<usize>();
                wanted[i] = next;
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
    plan: Arc<Mutex<Plan>>,
    /// Each texture's finest level read (on the GPU once handed to Bevy).
    resident: Arc<Mutex<Vec<u32>>>,
    ask: mpsc::Sender<(View, usize)>,
    got: mpsc::Receiver<Read>,
    busy: bool,
    replaced: Vec<(AssetId<Image>, Handle<Image>)>,
}

impl Streamer {
    pub fn new(textures: Vec<Streamed>, uses: HashMap<usize, Vec<Use>>, budget_megabytes: f32) -> Streamer {
        let budget = std::env::var("USDCAM_TEXTURE_BUDGET_MB").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(budget_megabytes);
        let budget = (budget > 0.0).then(|| crate::look::Memory::bytes(budget));
        let (mut handles, mut files, mut materials) = (Vec::new(), Vec::new(), Vec::new());
        for t in textures {
            handles.push(t.handle);
            files.push(t.file);
            materials.push(t.materials);
        }
        let resident = Arc::new(Mutex::new(files.iter().map(File::coarsest).collect::<Vec<u32>>()));
        let files = files.into_iter().map(Some).collect();
        let uses = uses.into_iter().map(|(m, u)| (m, u.into_iter().map(|u| (None, u)).collect())).collect();
        let plan = Arc::new(Mutex::new(Plan { files, materials, uses, budget }));
        let (ask, asked) = mpsc::channel::<(View, usize)>();
        let (give, got) = mpsc::channel();
        let (thread_plan, thread_resident) = (Arc::clone(&plan), Arc::clone(&resident));
        std::thread::Builder::new()
            .name("usdcam textures".into())
            .spawn(move || {
                for (view, batch) in asked {
                    // Judged under the lock, read after it: a large map's cells add and let go of textures meanwhile.
                    let Ok((wanted, files)) = thread_plan.lock().map(|plan| (plan.wanted(&view), plan.files.clone())) else { return };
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
                        let Some(file) = &files[i] else { continue };
                        tracing::debug!(file = %file.path.display(), from = now[i], to = level, "texture level");
                        let Some(image) = file.read(level) else { continue };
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
        Streamer { users: vec![Vec::new(); handles.len()], handles, plan, resident, ask, got, busy: false, replaced: Vec::new() }
    }

    /// The Bevy materials made of each scene material (index), once all are made.
    pub fn set_materials(&mut self, made: &[(usize, crate::render::MaterialHandle)]) {
        let Ok(plan) = self.plan.lock() else { return };
        for (users, materials) in self.users.iter_mut().zip(&plan.materials) {
            *users = made.iter().filter(|(m, _)| materials.contains(m)).map(|(_, h)| h.clone()).collect();
        }
    }

    /// Takes in a texture (a large map's cell's) at its coarsest level; its index.
    pub fn add(&mut self, texture: Streamed) -> usize {
        // Resident first: the reading thread indexes it by what the plan holds.
        if let Ok(mut resident) = self.resident.lock() {
            resident.push(texture.file.coarsest());
        }
        self.handles.push(texture.handle);
        self.users.push(Vec::new());
        if let Ok(mut plan) = self.plan.lock() {
            plan.files.push(Some(texture.file));
            plan.materials.push(texture.materials);
        }
        self.handles.len() - 1
    }

    /// Lets texture `i` go: its image, its file and its materials (its index is never taken again).
    pub fn retire(&mut self, i: usize) {
        self.handles[i] = Handle::default();
        self.users[i].clear();
        if let Ok(mut plan) = self.plan.lock() {
            plan.files[i] = None;
            plan.materials[i].clear();
        }
    }

    /// Texture `i`'s image now, None once it is let go.
    pub fn handle(&self, i: usize) -> Option<Handle<Image>> {
        self.handles.get(i).filter(|h| h.is_strong()).cloned()
    }

    /// Material `m` reads texture `i` (or no longer does).
    pub fn add_material(&mut self, i: usize, m: usize) {
        if let Ok(mut plan) = self.plan.lock() {
            plan.materials[i].push(m);
        }
    }

    pub fn remove_material(&mut self, i: usize, m: usize) {
        if let Ok(mut plan) = self.plan.lock() {
            plan.materials[i].retain(|&k| k != m);
        }
    }

    /// A Bevy material reading texture `i`, pointed at each image it is replaced by.
    pub fn add_user(&mut self, i: usize, material: crate::render::MaterialHandle) {
        self.users[i].push(material);
    }

    /// Bevy materials let go, no longer pointed at new images.
    pub fn forget_users(&mut self, gone: &[bevy::asset::UntypedAssetId]) {
        for users in &mut self.users {
            users.retain(|m| !gone.contains(&m.id()));
        }
    }

    /// Where a large map's cell `cell` draws each material (by the world's index), judged with the stage's own.
    pub fn add_uses(&mut self, cell: usize, uses: HashMap<usize, Vec<Use>>) {
        if let Ok(mut plan) = self.plan.lock() {
            for (m, u) in uses {
                plan.uses.entry(m).or_default().extend(u.into_iter().map(|u| (Some(cell), u)));
            }
        }
    }

    /// Cell `cell`'s uses let go (`add_uses`).
    pub fn retire_uses(&mut self, cell: usize) {
        if let Ok(mut plan) = self.plan.lock() {
            plan.uses.retain(|_, u| {
                u.retain(|(c, _)| *c != Some(cell));
                !u.is_empty()
            });
        }
    }

    /// Hand Bevy the levels read since (at most `batch` bytes of them), and the thread the view from `eye` once it has
    /// read all the last one wanted.
    pub fn update(&mut self, world: &mut World, eyes: &[glam::Vec3], focal: f32, near: f32, poses: &HashMap<usize, glam::Mat4>, batch: usize) {
        // One batch an update (at most `batch` bytes).
        loop {
            match self.got.try_recv() {
                Ok(Read::Levels(levels)) => {
                    crate::render::count_images(0, levels.len());
                    // A texture let go since it was read is dropped.
                    for (i, image) in levels {
                        if !self.handles[i].is_strong() {
                            continue;
                        }
                        // Under a new handle, its materials pointed at it (`MaterialHandle::retexture`); the old one let go.
                        let new = world.resource_mut::<Assets<Image>>().add(image);
                        let old = std::mem::replace(&mut self.handles[i], new.clone());
                        for m in &self.users[i] {
                            m.retexture(world, old.id(), &new);
                        }
                        self.replaced.push((old.id(), new));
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
        let Ok((wanted, files)) = self.plan.lock().map(|plan| (plan.wanted(&View { eyes: eyes.to_vec(), focal, near, poses: poses.clone() }), plan.files.clone())) else { return Vec::new() };
        let Ok(mut resident) = self.resident.lock() else { return Vec::new() };
        let jobs: Vec<(usize, u32)> = wanted.into_iter().enumerate().filter(|&(i, l)| files[i].is_some() && l != resident[i]).collect();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let files = &files;
        let read: Vec<(usize, u32, Option<Image>)> = std::thread::scope(|s| {
            let handles: Vec<_> = jobs
                .chunks(jobs.len().div_ceil(threads).max(1))
                .map(|chunk| s.spawn(move || chunk.iter().map(|&(i, l)| (i, l, files[i].as_ref().and_then(|f| f.read(l)))).collect::<Vec<_>>()))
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
        self.replaced.push((old.id(), new));
    }

    /// The images replaced since the last call, and what replaced each (for materials made later from the same
    /// textures: `world::Live`).
    pub fn take_replaced(&mut self) -> Vec<(AssetId<Image>, Handle<Image>)> {
        std::mem::take(&mut self.replaced)
    }

    /// GPU bytes of the textures at full size.
    pub fn full_bytes(&self) -> usize {
        self.plan.lock().map_or(0, |plan| plan.files.iter().flatten().map(|f| f.bytes_from(0)).sum())
    }

    /// GPU bytes of the textures read.
    pub fn resident_bytes(&self) -> usize {
        let Ok(plan) = self.plan.lock() else { return 0 };
        self.resident.lock().map_or(0, |r| plan.files.iter().zip(r.iter()).filter_map(|(f, &l)| Some(f.as_ref()?.bytes_from(l))).sum())
    }
}

/// Texture coordinate units a meter over `triangles` (its texture's units by area, as the GPU's level of detail
/// takes them), its positions placed by `transform`: the densest `densest` share of its area's, so a mesh mapped
/// finely in one place (a tree's bark under a coarse canopy) is judged there; None without area.
pub(crate) fn uv_per_meter(triangles: &mut dyn Iterator<Item = [([f32; 3], [f32; 2]); 3]>, transform: glam::Mat4, st_scale: f32, densest: f32) -> Option<f32> {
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
        if seen >= total * densest {
            return Some(density * st_scale);
        }
    }
    None
}

/// Each material's uses in `scene` (`drawn` bodies): a use a placement, and a use a cell of a part
/// (`look::Memory::texture_cell` on a side).
pub(crate) fn uses(scene: &crate::scene::Scene, drawn: &dyn Fn(Option<usize>) -> bool, memory: &crate::look::Memory) -> HashMap<usize, Vec<Use>> {
    let st_scale = |m: usize| scene.materials[m].st_transform.map_or(1.0, |[[a, b, _], [d, e, _]]| (a * e - b * d).abs().sqrt());
    let mut out: HashMap<usize, Vec<Use>> = HashMap::new();
    // Each part, and each mesh's density and box, on its own thread (~0.1 s a street on one), joined in order.
    use rayon::prelude::*;
    let drawn_parts: Vec<&crate::scene::Part> = scene.parts.iter().filter(|p| drawn(p.body)).collect();
    let part_uses: Vec<Vec<Use>> = drawn_parts
        .par_iter()
        .map(|part| {
            let mut cells: HashMap<[i32; 3], Vec<[([f32; 3], [f32; 2]); 3]>> = HashMap::new();
            for t in part.vertices.chunks_exact(3) {
                let centroid = (glam::Vec3::from(t[0].position) + glam::Vec3::from(t[1].position) + glam::Vec3::from(t[2].position)) / 3.0;
                let cell = (centroid / memory.texture_cell).floor().as_ivec3().to_array();
                cells.entry(cell).or_default().push([(t[0].position, t[0].uv), (t[1].position, t[1].uv), (t[2].position, t[2].uv)]);
            }
            cells
                .into_values()
                .filter_map(|triangles| {
                    let density = uv_per_meter(&mut triangles.iter().copied(), glam::Mat4::IDENTITY, st_scale(part.material), memory.texture_densest)?;
                    let (center, radius) = crate::world::bounding_sphere(triangles.iter().flat_map(|t| t.iter().map(|v| v.0)), glam::Mat4::IDENTITY);
                    Some(Use { center, radius, body: part.body, uv_per_meter: density })
                })
                .collect()
        })
        .collect();
    for (part, uses) in drawn_parts.iter().zip(part_uses) {
        out.entry(part.material).or_default().extend(uses);
    }
    let (mesh_density, boxes): (Vec<Option<f32>>, Vec<(glam::Vec3, glam::Vec3)>) = scene
        .meshes
        .par_iter()
        .map(|m| (uv_per_meter(&mut m.vertices.chunks_exact(3).map(|t| [(t[0].position, t[0].uv), (t[1].position, t[1].uv), (t[2].position, t[2].uv)]), glam::Mat4::IDENTITY, 1.0, memory.texture_densest), crate::world::bounds_of(m.vertices.iter().map(|v| v.position))))
        .unzip();
    for p in scene.placements.iter().filter(|p| drawn(p.body)) {
        let Some(density) = mesh_density[p.mesh] else { continue };
        let scale = p.transform.determinant().abs().cbrt().max(1e-6);
        let (center, radius) = crate::world::sphere_of_box(boxes[p.mesh], p.transform);
        out.entry(p.material).or_default().push(Use { center, radius, body: p.body, uv_per_meter: density / scale * st_scale(p.material) });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_texture_starts_only_at_levels_of_whole_blocks() {
        // 256x392's levels: 256x392, 128x196, 64x98, 32x49, 16x24, 8x12, 4x6, 2x3, 1x1; 64x98 and 32x49 are not whole 4x4 blocks.
        let file = File { path: Default::default(), format: TextureFormat::Bc1RgbaUnormSrgb, width: 256, height: 392, levels: 9, sampler: ImageSampler::Default };
        assert_eq!(file.coarsest(), 5);
        assert_eq!(file.startable_finer(2), 1);
        assert_eq!(file.startable_finer(3), 1);
        assert_eq!(file.startable_finer(4), 4);
        assert_eq!(file.startable_coarser(1), Some(4));
        assert_eq!(file.startable_coarser(5), None);
    }
}
