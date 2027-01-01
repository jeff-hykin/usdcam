//! A loaded scene kept on disk, so the next load of an unchanged stage reads its triangles back instead of composing the USD again.
//!
//! One file per stage and load settings, in `$USDCAM_CACHE` (`off` turns it off), else `$XDG_CACHE_HOME/usdcam` or `~/.cache/usdcam`. It is used only while every layer the stage composed has the content it had when the file was written: the same size and modification time, or, when only its time changed (a layer written again with the same bytes), the same hash of its bytes.
//!
//! A part's triangles are stored indexed (each distinct vertex once), and the directory is kept under `$USDCAM_CACHE_MAX_GB` (16 GB by default) by deleting the least recently used files.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use crate::scene::{self, BodyOf, Grade, LodGroup, Material, Mesh, Part, Placement, Scene, Style, Vertex};

const MAGIC: &[u8; 8] = b"USDCAM19";

/// The cache's default cap on its total size, bytes; `$USDCAM_CACHE_MAX_GB` sets another. It holds a few stages' scenes
/// and bakes (a street's bake is about 3.5 GB): under one bake, each stage written evicts the last one's, and every
/// start bakes again.
const DEFAULT_MAX_BYTES: u64 = 16_000_000_000;

/// Where cached scenes go, None when caching is off.
pub fn directory() -> Option<PathBuf> {
    match std::env::var_os("USDCAM_CACHE") {
        Some(v) if v == "off" || v == "0" || v.is_empty() => None,
        Some(v) => Some(PathBuf::from(v)),
        None => std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
            .map(|base| base.join("usdcam")),
    }
}

/// A file's size and modification time (ns), what says at a glance it changed.
fn stamp(path: &str) -> Option<(u64, u128)> {
    let meta = std::fs::metadata(path).ok()?;
    let modified = meta
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_nanos();
    Some((meta.len(), modified))
}

/// A hash of a file's bytes.
fn content_hash(path: &str) -> Option<u64> {
    let mut h = DefaultHasher::new();
    std::fs::read(path).ok()?.hash(&mut h);
    Some(h.finish())
}

/// A layer as a cached file was made from it: its size and modification time, and a hash of its bytes.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Layer {
    file: String,
    size: u64,
    modified: u128,
    hash: u64,
}

impl Layer {
    fn of(file: &str) -> Option<Layer> {
        let (size, modified) = stamp(file)?;
        Some(Layer { file: file.to_string(), size, modified, hash: content_hash(file)? })
    }

    /// Whether the file still holds what it did: its size and time unchanged, or its time alone changed (written
    /// again, as a scene's tools rewrite a layer with the same content) and its bytes hash the same.
    fn unchanged(&self) -> bool {
        match stamp(&self.file) {
            Some((size, modified)) if size == self.size => modified == self.modified || content_hash(&self.file) == Some(self.hash),
            _ => false,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Header {
    layers: Vec<Layer>,
    materials: Vec<Material>,
    /// Per part: its body, material, distinct vertices and triangle corners.
    parts: Vec<(Option<usize>, usize, usize, usize)>,
    /// Per part: the gprims its vertices came from (`Part::prims`).
    part_prims: Vec<Vec<(String, u32)>>,
    /// Per part: its level of detail (`Part::lod`).
    part_lods: Vec<Option<(u32, u8)>>,
    /// Per shared mesh: its distinct vertices and triangle corners, and its box.
    meshes: Vec<(usize, usize, [f32; 3], [f32; 3])>,
    placements: Vec<Placement>,
    lods: Vec<LodGroup>,
    sun: Option<scene::Sun>,
    fill_suns: Vec<scene::Sun>,
    dome: Option<scene::Dome>,
    lamps: Vec<scene::Lamp>,
    tone_map: Option<String>,
    scene_lamps: Option<bool>,
    grade: Grade,
    bounds: ([f32; 3], [f32; 3]),
    /// Per splat cloud: its splats, harmonics degree, world transform (columns) and the .ply it is read back from (None: its data follows the vertices).
    #[serde(default)]
    splats: Vec<(usize, u32, [f32; 16], Option<String>)>,
    /// `Scene::shadowless`.
    shadowless: Vec<String>,
    /// `Scene::semantics`.
    #[serde(default)]
    semantics: scene::Semantics,
    /// The exposure a large map's region was read with (`scene::load_portion`); None for a whole stage.
    #[serde(default)]
    exposure: Option<f32>,
    /// How many regions the stage had (`scene::regions`), so a start need not compose it again to count them; None: not counted.
    #[serde(default)]
    regions: Option<usize>,
}

fn file_for(
    path: &str,
    textures: bool,
    sun_strength: f32,
    style: &Style,
    bodies_key: &str,
    region: &str,
) -> Option<PathBuf> {
    let mut hasher = DefaultHasher::new();
    let absolute = std::fs::canonicalize(path).ok()?;
    (
        env!("CARGO_PKG_VERSION"),
        MAGIC,
        &absolute,
        textures,
        sun_strength.to_bits(),
        format!("{style:?}"),
        bodies_key,
        region,
    )
        .hash(&mut hasher);
    let name = absolute
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    Some(directory()?.join(format!("{name}-{:016x}.scene", hasher.finish())))
}

fn read(file: &Path) -> Option<Scene> {
    read_full(file).map(|(scene, _, _)| scene)
}

/// A cached region, the files of its layers and the exposure it was read with.
fn read_with_exposure(file: &Path) -> Option<(Scene, Vec<String>, f32)> {
    let (scene, layers, exposure) = read_full(file)?;
    Some((scene, layers, exposure?))
}

fn write_with_exposure(file: &Path, scene: &Scene, layers: &[String], exposure: f32) -> Result<(), String> {
    write_full(file, scene, layers, Some(exposure), None)
}

fn read_full(file: &Path) -> Option<(Scene, Vec<String>, Option<f32>)> {
    let bytes = std::fs::read(file).ok()?;
    let rest = bytes.strip_prefix(MAGIC.as_slice())?;
    let (length, rest) = rest.split_first_chunk::<8>()?;
    let length = usize::try_from(u64::from_le_bytes(*length)).ok()?;
    let (header, mut vertices) = (rest.get(..length)?, rest.get(length..)?);
    let header: Header = serde_json::from_slice(header).ok()?;
    if !unchanged(&header.layers) {
        return None;
    }
    let width = std::mem::size_of::<Vertex>();
    let mut next = |unique: usize, count: usize| -> Option<Vec<Vertex>> {
        let (these, after) = vertices.split_at_checked(unique * width)?;
        let (indices, after) = after.split_at_checked(count * 4)?;
        vertices = after;
        let distinct: Vec<Vertex> = bytemuck::pod_collect_to_vec(these);
        let indices: Vec<u32> = bytemuck::pod_collect_to_vec(indices);
        indices.iter().map(|&i| distinct.get(i as usize).copied()).collect()
    };
    let mut parts = Vec::with_capacity(header.parts.len());
    for ((&(body, material, unique, count), prims), &lod) in header.parts.iter().zip(&header.part_prims).zip(&header.part_lods) {
        parts.push(Part { body, material, vertices: next(unique, count)?, prims: prims.clone(), lod });
    }
    let mut meshes = Vec::with_capacity(header.meshes.len());
    for &(unique, count, low, high) in &header.meshes {
        meshes.push(Mesh { vertices: next(unique, count)?, low: low.into(), high: high.into() });
    }
    let mut splats = Vec::with_capacity(header.splats.len());
    for (count, degree, transform, file) in &header.splats {
        let data = match file {
            Some(file) => crate::splat::Splats::read(file).ok()?,
            None => {
                let per = ((degree + 1) * (degree + 1)) as usize;
                let mut take = |bytes: usize| -> Option<&[u8]> {
                    let (these, after) = vertices.split_at_checked(bytes)?;
                    vertices = after;
                    Some(these)
                };
                crate::splat::Splats {
                    positions: bytemuck::pod_collect_to_vec(take(count * 12)?),
                    rotations: bytemuck::pod_collect_to_vec(take(count * 16)?),
                    scales: bytemuck::pod_collect_to_vec(take(count * 12)?),
                    opacities: bytemuck::pod_collect_to_vec(take(count * 4)?),
                    degree: *degree,
                    sh: bytemuck::pod_collect_to_vec(take(count * per * 12)?),
                }
            }
        };
        splats.push(crate::splat::SplatCloud {
            splats: std::sync::Arc::new(data),
            transform: glam::Mat4::from_cols_array(transform),
            file: file.clone(),
        });
    }
    // Used: it is the last its eviction removes.
    if let Ok(handle) = std::fs::File::options().append(true).open(file) {
        let _ = handle.set_modified(std::time::SystemTime::now());
    }
    let layers = header.layers.iter().map(|l| l.file.clone()).collect();
    let scene = Scene {
        shadowless: header.shadowless.into_iter().collect(),
        materials: header.materials,
        parts,
        meshes,
        placements: header.placements,
        lods: header.lods,
        sun: header.sun,
        fill_suns: header.fill_suns,
        dome: header.dome,
        lamps: header.lamps,
        tone_map: header.tone_map,
        scene_lamps: header.scene_lamps,
        grade: header.grade,
        bounds: (header.bounds.0.into(), header.bounds.1.into()),
        splats,
        semantics: header.semantics,
    };
    Some((scene, layers, header.exposure))
}

/// A part's corners as its distinct vertices (bit for bit) and an index per corner.
fn indexed(vertices: &[Vertex]) -> (Vec<Vertex>, Vec<u32>) {
    let mut at: std::collections::HashMap<[u32; 9], u32> = std::collections::HashMap::new();
    let mut distinct = Vec::new();
    let indices = vertices
        .iter()
        .map(|v| {
            let key: [u32; 9] = bytemuck::cast(*v);
            *at.entry(key).or_insert_with(|| {
                distinct.push(*v);
                distinct.len() as u32 - 1
            })
        })
        .collect();
    (distinct, indices)
}

fn write(file: &Path, scene: &Scene, layers: &[String]) -> Result<(), String> {
    write_full(file, scene, layers, None, None)
}

fn write_full(file: &Path, scene: &Scene, layers: &[String], exposure: Option<f32>, regions: Option<usize>) -> Result<(), String> {
    let indexed: Vec<(Vec<Vertex>, Vec<u32>)> =
        scene.parts.iter().map(|p| indexed(&p.vertices)).collect();
    let shared: Vec<(Vec<Vertex>, Vec<u32>)> =
        scene.meshes.iter().map(|m| self::indexed(&m.vertices)).collect();
    let header = Header {
        layers: stamped(layers)?,
        shadowless: scene.shadowless.iter().cloned().collect(),
        semantics: scene.semantics.clone(),
        exposure,
        regions,
        materials: scene.materials.clone(),
        parts: indexed
            .iter()
            .zip(&scene.parts)
            .map(|((distinct, indices), p)| (p.body, p.material, distinct.len(), indices.len()))
            .collect(),
        part_prims: scene.parts.iter().map(|p| p.prims.clone()).collect(),
        part_lods: scene.parts.iter().map(|p| p.lod).collect(),
        meshes: shared
            .iter()
            .zip(&scene.meshes)
            .map(|((distinct, indices), m)| (distinct.len(), indices.len(), m.low.into(), m.high.into()))
            .collect(),
        placements: scene.placements.clone(),
        lods: scene.lods.clone(),
        sun: scene.sun.clone(),
        fill_suns: scene.fill_suns.clone(),
        dome: scene.dome.clone(),
        lamps: scene.lamps.clone(),
        tone_map: scene.tone_map.clone(),
        scene_lamps: scene.scene_lamps,
        grade: scene.grade,
        bounds: (scene.bounds.0.into(), scene.bounds.1.into()),
        splats: scene
            .splats
            .iter()
            .map(|c| (c.splats.len(), c.splats.degree, c.transform.to_cols_array(), c.file.clone()))
            .collect(),
    };
    let header = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    let dir = file.parent().ok_or("no cache directory")?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    // Written aside and moved in, so a reader never sees half a file.
    let partial = partial_of(file);
    let mut out =
        std::io::BufWriter::new(std::fs::File::create(&partial).map_err(|e| e.to_string())?);
    let mut put = |bytes: &[u8]| out.write_all(bytes).map_err(|e| e.to_string());
    put(MAGIC)?;
    put(&(header.len() as u64).to_le_bytes())?;
    put(&header)?;
    for (distinct, indices) in indexed.iter().chain(&shared) {
        put(bytemuck::cast_slice(distinct))?;
        put(bytemuck::cast_slice(indices))?;
    }
    for cloud in scene.splats.iter().filter(|c| c.file.is_none()) {
        let s = &cloud.splats;
        put(bytemuck::cast_slice(&s.positions))?;
        put(bytemuck::cast_slice(&s.rotations))?;
        put(bytemuck::cast_slice(&s.scales))?;
        put(bytemuck::cast_slice(&s.opacities))?;
        put(bytemuck::cast_slice(&s.sh))?;
    }
    out.flush().map_err(|e| e.to_string())?;
    drop(out);
    std::fs::rename(&partial, file).map_err(|e| e.to_string())?;
    evict(dir, file);
    Ok(())
}

/// Where a file is written before it is moved in: each writer's own, threads of one process too.
fn partial_of(file: &Path) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let next = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut name = file.as_os_str().to_owned();
    name.push(format!(".{}.{next}.partial", std::process::id()));
    PathBuf::from(name)
}

/// The cap on the cache's total size, bytes.
fn max_bytes() -> u64 {
    std::env::var("USDCAM_CACHE_MAX_GB")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .map_or(DEFAULT_MAX_BYTES, |gb| (gb * 1e9) as u64)
}

/// Delete the least recently used scenes until the directory is under the cap, never `keep` (the one just written).
pub(crate) fn evict(dir: &Path, keep: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = entries
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().is_some_and(|x| x == "scene" || x == "bake" || x == "pages" || x == "cube" || x == "index" || x == "ready" || x == "meshes" || x == "remap" || x == "bakekey"))
        .filter_map(|e| {
            let meta = e.metadata().ok()?;
            Some((meta.modified().ok()?, meta.len(), e.path()))
        })
        .collect();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    files.sort();
    for (_, size, path) in files {
        if total <= max_bytes() {
            break;
        }
        if path != keep && std::fs::remove_file(&path).is_ok() {
            total -= size;
        }
    }
}

/// How many regions the stage at `path` had when `load` cached it with these settings, None when it is not cached or a
/// layer changed since.
pub fn cached_region_count(path: &str, bodies_key: &str, textures: bool, sun_strength: f32, style: &Style) -> Option<usize> {
    read_header(&file_for(path, textures, sun_strength, style, bodies_key, "")?)?.regions
}

/// `scene::load`, from the cache when the stage is unchanged since it was cached. `bodies_key` names what `body_of` answers (two callers whose `body_of` differ must give different keys); "" when it answers None for every path.
pub fn load(
    path: &str,
    body_of: &BodyOf,
    bodies_key: &str,
    textures: bool,
    sun_strength: f32,
    style: &Style,
) -> Result<Scene, String> {
    let file = file_for(path, textures, sun_strength, style, bodies_key, "");
    if let Some(scene) = file.as_deref().and_then(read) {
        return Ok(scene);
    }
    let regions = scene::regions(path)?;
    let (scene, layers) = if regions.is_empty() {
        scene::load_with_layers(path, body_of, textures, sun_strength, style)?
    } else {
        // A large map: its base (all but its payloads), then each region alone, each region cached on its own, so a
        // changed region is all that is read again, and no more than one region is composed at a time.
        let started = std::time::Instant::now();
        let shared = scene::shared_layers();
        let (base, mut layers, exposure, mut held) = scene::load_portion(path, scene::Portion::Base, Some(&shared), body_of, textures, sun_strength, style)?;
        let mut merged = scene::Merged::new(base, exposure);
        for region in &regions {
            let region_file = file_for(path, textures, sun_strength, style, bodies_key, region);
            let (scene, region_layers, exposure) = match region_file.as_deref().and_then(read_with_exposure) {
                Some(cached) => cached,
                None => {
                    let (scene, region_layers, exposure, stage) = scene::load_portion(path, scene::Portion::Region(region), Some(&shared), body_of, textures, sun_strength, style)?;
                    // Held until the next region's is: the layers they share stay read.
                    held = stage;
                    if let Some(file) = &region_file {
                        if let Err(error) = write_with_exposure(file, &scene, &region_layers, exposure) {
                            tracing::warn!(%error, %region, "a loaded region was not cached");
                        }
                    }
                    (scene, region_layers, exposure)
                }
            };
            layers.extend(region_layers);
            merged.add(scene, exposure);
        }
        drop(held);
        layers.sort();
        layers.dedup();
        tracing::info!(regions = regions.len(), seconds = started.elapsed().as_secs_f64(), "loaded a large map by its regions");
        (merged.finish(), layers)
    };
    if let Some(file) = &file {
        if let Err(error) = write_full(file, &scene, &layers, None, Some(regions.len())) {
            tracing::warn!(%error, file = %file.display(), "the loaded scene was not cached");
        }
    }
    Ok(scene)
}

const INDEX_MAGIC: &[u8; 8] = b"USDIDX03";

/// A large map cooked into cells on disk (`cook`), so a renderer can hold only the cells near its cameras: where its
/// base and each cell are, and what the whole map shares (its lamps, objects and classes).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RegionIndex {
    /// The map less its cells (`cooked` reads it): what every view draws, with the sun, the dome and the splats. Its
    /// lamps are the index's.
    pub base: PathBuf,
    pub cells: Vec<CellInfo>,
    /// Every lamp of the map, the base's and each cell's, in the base's exposure (a cell's own file keeps its lamps as
    /// its region was read).
    pub lamps: Vec<scene::Lamp>,
    /// The map's objects and classes, which the gprims of the base and of every cell name by id (`Semantics::object_of`).
    pub semantics: scene::Semantics,
    /// Meters: a grid's cell size, or in a map of payloads the median distance from a cell's middle to its nearest.
    pub cell_size: f32,
    /// Every layer the map composed, as it was when the map was cooked.
    layers: Vec<Layer>,
}

/// One cell of a cooked map.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellInfo {
    /// Its payload prim's path, or `x_y` for a grid's cell (`scene::GridKey`).
    pub key: String,
    /// Its scene (`cooked` reads it).
    pub file: PathBuf,
    /// The bounds of what it draws, at rest.
    pub bounds: (glam::Vec3, glam::Vec3),
    /// The cells next to it, by index in `RegionIndex::cells`.
    pub neighbors: Vec<usize>,
    /// What is drawn for it while it is not in the world (`crate::hlod`), None without proxies or when it draws nothing.
    #[serde(default)]
    pub proxy: Option<crate::hlod::Proxy>,
}

impl RegionIndex {
    /// A hash of every layer's content when the map was cooked: what its cooked pieces were made from.
    pub(crate) fn layers_key(&self) -> u64 {
        let mut h = DefaultHasher::new();
        for l in &self.layers {
            (&l.file, l.size, l.hash).hash(&mut h);
        }
        h.finish()
    }

    /// Whether every layer is as it was cooked and every piece is still on disk.
    fn fresh(&self) -> bool {
        unchanged(&self.layers) && self.base.exists() && self.cells.iter().all(|c| c.file.exists())
    }
}

/// Whether every layer still holds what it did (`Layer::unchanged`).
fn unchanged(layers: &[Layer]) -> bool {
    layers.iter().all(Layer::unchanged)
}

fn stamped(layers: &[String]) -> Result<Vec<Layer>, String> {
    layers.iter().map(|l| Layer::of(l)).collect::<Option<_>>().ok_or_else(|| "a layer has no file to stamp".to_string())
}

/// Where `cook` keeps the index of the stage at `path` cooked with these settings, None when caching is off.
pub fn index_file(path: &str, bodies_key: &str, textures: bool, sun_strength: f32, style: &Style, settings: &crate::look::Partition) -> Option<PathBuf> {
    let proxies = if settings.proxies { format!(":proxies{}:{}:{}", crate::hlod::VERSION, settings.proxy_across, settings.proxy_texels) } else { String::new() };
    Some(file_for(path, textures, sun_strength, style, bodies_key, &format!("index:{}{proxies}", settings.grid_cell))?.with_extension("index"))
}

/// A cooked map's index as written, None when there is none (whether or not its layers changed since).
pub fn read_index(file: &Path) -> Option<RegionIndex> {
    let bytes = std::fs::read(file).ok()?;
    serde_json::from_slice(bytes.strip_prefix(INDEX_MAGIC.as_slice())?).ok()
}

fn write_index(file: &Path, index: &RegionIndex) -> Result<(), String> {
    let dir = file.parent().ok_or("no cache directory")?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let partial = partial_of(file);
    let mut bytes = INDEX_MAGIC.to_vec();
    serde_json::to_writer(&mut bytes, index).map_err(|e| e.to_string())?;
    std::fs::write(&partial, bytes).map_err(|e| e.to_string())?;
    std::fs::rename(&partial, file).map_err(|e| e.to_string())?;
    evict(dir, file);
    Ok(())
}

/// A cooked map's base or cell (`RegionIndex::base`, `CellInfo::file`), None when it is gone or a layer it was read
/// from changed since.
pub fn cooked(file: &Path) -> Option<Scene> {
    read(file)
}

/// A cached scene's header alone, None when the file is not one or a layer it was read from changed since.
fn read_header(file: &Path) -> Option<Header> {
    use std::io::Read;
    let mut input = std::fs::File::open(file).ok()?;
    let mut head = [0u8; 16];
    input.read_exact(&mut head).ok()?;
    if &head[..8] != MAGIC {
        return None;
    }
    let length = usize::try_from(u64::from_le_bytes(head[8..].try_into().ok()?)).ok()?;
    let mut header = vec![0u8; length];
    input.read_exact(&mut header).ok()?;
    let header: Header = serde_json::from_slice(&header).ok()?;
    if !unchanged(&header.layers) {
        return None;
    }
    // Used: it is the last its eviction removes.
    if let Ok(handle) = std::fs::File::options().append(true).open(file) {
        let _ = handle.set_modified(std::time::SystemTime::now());
    }
    Some(header)
}

/// Cooks the stage at `path` into cells on disk for streaming, and gives their index (read back when nothing the map
/// was cooked from changed). A stage with payloads is cut by them: its base (all but its payloads) and each region
/// composed one at a time and written as it is read, so no more than one region is held. Each region's objects join
/// the map's table before its cell is written, its gprims renamed to the table's ids, and a later cook starts from the
/// last one's table, so a region cooked again leaves every id as it was. A region spanning more than 3 times the
/// median region (or drawing nothing) is folded into the base. A stage without payloads is read whole and cut into a
/// grid of `grid`-meter cells (`scene::split_grid`). The arguments are `load`'s; caching must be on.
pub fn cook(
    path: &str,
    body_of: &BodyOf,
    bodies_key: &str,
    textures: bool,
    sun_strength: f32,
    style: &Style,
    settings: &crate::look::Partition,
) -> Result<RegionIndex, String> {
    let grid = settings.grid_cell;
    let index_at = index_file(path, bodies_key, textures, sun_strength, style, settings).ok_or("cooking a map needs the cache (USDCAM_CACHE is off)")?;
    let previous = read_index(&index_at);
    if let Some(index) = previous.as_ref().filter(|i| i.fresh()) {
        return Ok(index.clone());
    }
    let started = std::time::Instant::now();
    let piece = |name: &str| -> Result<PathBuf, String> {
        file_for(path, textures, sun_strength, style, bodies_key, &format!("cook:{name}")).ok_or_else(|| "no cache file for a cooked piece".to_string())
    };
    let regions = scene::regions(path)?;
    let mut index = if regions.is_empty() {
        cook_grid(path, body_of, textures, sun_strength, style, grid, &piece)?
    } else {
        cook_regions(path, &regions, previous, body_of, textures, sun_strength, style, &piece)?
    };
    if settings.proxies {
        use rayon::prelude::*;
        let (across, texels) = (settings.proxy_across, settings.proxy_texels);
        index.cells.par_iter_mut().for_each(|cell| cell.proxy = read(&cell.file).and_then(|scene| crate::hlod::make(&scene, across, texels)));
    }
    if let Err(error) = write_index(&index_at, &index) {
        tracing::warn!(%error, file = %index_at.display(), "a cooked map's index was not written");
    }
    tracing::info!(cells = index.cells.len(), seconds = started.elapsed().as_secs_f64(), "cooked a map into cells");
    Ok(index)
}

/// `cook` of a stage without payloads: read whole, then cut into a grid.
fn cook_grid(
    path: &str,
    body_of: &BodyOf,
    textures: bool,
    sun_strength: f32,
    style: &Style,
    grid: f32,
    piece: &dyn Fn(&str) -> Result<PathBuf, String>,
) -> Result<RegionIndex, String> {
    let (whole, mut layers) = scene::load_with_layers(path, body_of, textures, sun_strength, style)?;
    layers.sort();
    layers.dedup();
    let (mut base, cells) = scene::split_grid(whole, grid);
    let lamps = std::mem::take(&mut base.lamps);
    let semantics = scene::Semantics {
        objects: std::mem::take(&mut base.semantics.objects),
        classes: std::mem::take(&mut base.semantics.classes),
        ..Default::default()
    };
    let keys: Vec<scene::GridKey> = cells.iter().map(|(key, _)| *key).collect();
    let mut infos = Vec::with_capacity(cells.len());
    for (i, ((x, y), cell)) in cells.into_iter().enumerate() {
        let key = format!("{x}_{y}");
        let file = piece(&format!("grid:{grid}:{key}"))?;
        write(&file, &cell, &layers)?;
        let neighbors = (0..keys.len()).filter(|&j| j != i && (keys[j].0 - x).abs() <= 1 && (keys[j].1 - y).abs() <= 1).collect();
        infos.push(CellInfo { key, file, bounds: cell.bounds, neighbors, proxy: None });
    }
    let base_file = piece(&format!("grid:{grid}:base"))?;
    write(&base_file, &base, &layers)?;
    Ok(RegionIndex { base: base_file, cells: infos, lamps, semantics, cell_size: grid, layers: stamped(&layers)? })
}

/// `cook` of a stage with payloads: its base, then each region alone (`load`'s loop, keeping no region's geometry).
#[allow(clippy::too_many_arguments)]
fn cook_regions(
    path: &str,
    regions: &[String],
    previous: Option<RegionIndex>,
    body_of: &BodyOf,
    textures: bool,
    sun_strength: f32,
    style: &Style,
    piece: &dyn Fn(&str) -> Result<PathBuf, String>,
) -> Result<RegionIndex, String> {
    let shared = scene::shared_layers();
    let (mut base, mut base_layers, exposure, mut held) = scene::load_portion(path, scene::Portion::Base, Some(&shared), body_of, textures, sun_strength, style)?;
    // A region's cooked cell names its objects by the last cook's ids: it is read back only when there is that table to
    // start from, else every region is cooked again.
    let reuse = previous.is_some();
    let mut semantics = previous.map(|i| i.semantics).unwrap_or_default();
    semantics.object_of.clear();
    semantics.adopt(&mut base.semantics);
    let mut lamps = std::mem::take(&mut base.lamps);
    let mut layers = base_layers.clone();
    let mut read = Vec::with_capacity(regions.len());
    for region in regions {
        let file = piece(region)?;
        let cached = reuse.then(|| read_header(&file)).flatten().and_then(|h| {
            let exposure = h.exposure?;
            let layers = h.layers.into_iter().map(|l| l.file).collect();
            Some(((h.bounds.0.into(), h.bounds.1.into()), layers, h.lamps, exposure, h.sun, h.fill_suns, h.dome))
        });
        let (bounds, region_layers, region_lamps, region_exposure, sun, fill_suns, dome) = match cached {
            Some(cached) => cached,
            None => {
                let (mut scene, region_layers, region_exposure, stage) = scene::load_portion(path, scene::Portion::Region(region), Some(&shared), body_of, textures, sun_strength, style)?;
                // Held until the next region's is: the layers they share stay read.
                held = stage;
                semantics.adopt(&mut scene.semantics);
                write_with_exposure(&file, &scene, &region_layers, region_exposure)?;
                (scene.bounds, region_layers, std::mem::take(&mut scene.lamps), region_exposure, scene.sun.take(), std::mem::take(&mut scene.fill_suns), scene.dome.take())
            }
        };
        let scale = if region_exposure > 0.0 { exposure / region_exposure } else { 1.0 };
        lamps.extend(region_lamps.into_iter().map(|mut l| {
            l.intensity *= scale;
            l
        }));
        base.sun = base.sun.take().or(sun);
        base.fill_suns.extend(fill_suns);
        base.dome = base.dome.take().or(dome);
        layers.extend(region_layers.iter().cloned());
        read.push((region.clone(), file, bounds, region_layers));
    }
    drop(held);
    let extent = |b: &(glam::Vec3, glam::Vec3)| (b.1.x - b.0.x).max(b.1.y - b.0.y);
    let mut extents: Vec<f32> = read.iter().map(|r| extent(&r.2)).filter(|e| *e >= 0.0).collect();
    extents.sort_by(f32::total_cmp);
    let median = extents.get(extents.len() / 2).copied().unwrap_or(0.0);
    let mut merged = scene::Merged::new(base, exposure);
    let mut folded_gprims = Vec::new();
    let mut cells = Vec::new();
    for (key, file, bounds, region_layers) in read {
        let span = extent(&bounds);
        if span >= 0.0 && span <= 3.0 * median {
            cells.push(CellInfo { key, file, bounds, neighbors: Vec::new(), proxy: None });
            continue;
        }
        // Too large to stream as a cell (a road across the map), or nothing to draw: drawn with the base.
        let (mut scene, _, region_exposure) = read_with_exposure(&file).ok_or_else(|| format!("the cooked region {key} could not be read back"))?;
        scene.lamps.clear();
        folded_gprims.extend(std::mem::take(&mut scene.semantics.object_of));
        merged.add(scene, region_exposure);
        base_layers.extend(region_layers);
    }
    let mut base = merged.finish();
    base.semantics.object_of.extend(folded_gprims);
    let base_file = piece("base")?;
    base_layers.sort();
    base_layers.dedup();
    write(&base_file, &base, &base_layers)?;
    // A cell's neighbors: those whose middle is within one and a half of the map's pitch of its own (on a grid, the
    // eight around it).
    let middle = |c: &CellInfo| (c.bounds.0 + c.bounds.1) / 2.0;
    let mut nearest: Vec<f32> = cells
        .iter()
        .map(|c| cells.iter().filter(|o| !std::ptr::eq(*o, c)).map(|o| (middle(o) - middle(c)).truncate().length()).fold(f32::INFINITY, f32::min))
        .filter(|d| d.is_finite())
        .collect();
    nearest.sort_by(f32::total_cmp);
    let cell_size = nearest.get(nearest.len() / 2).copied().unwrap_or(median);
    let middles: Vec<glam::Vec3> = cells.iter().map(middle).collect();
    for (i, cell) in cells.iter_mut().enumerate() {
        let apart = |j: usize| (middles[j] - middles[i]).truncate().abs().max_element();
        cell.neighbors = (0..middles.len()).filter(|&j| j != i && apart(j) <= 1.5 * cell_size).collect();
    }
    layers.sort();
    layers.dedup();
    semantics.object_of.clear();
    Ok(RegionIndex { base: base_file, cells, lamps, semantics, cell_size, layers: stamped(&layers)? })
}

const BAKE_MAGIC: &[u8; 8] = b"USDBAKE5";

/// A bake (`crate::bake`) kept on disk under `key`, the hash of all it was made from: read back when it is there,
/// else made by `make` and written.
pub fn baked(key: u64, make: impl FnOnce() -> crate::bake::Baked) -> crate::bake::Baked {
    let Some(dir) = directory() else { return make() };
    let file = dir.join(format!("{key:016x}.bake"));
    if let Some(baked) = read_bake(&file) {
        // Touched, so eviction keeps what is used.
        let _ = std::fs::File::options().append(true).open(&file).and_then(|f| f.set_modified(std::time::SystemTime::now()));
        return baked;
    }
    // One process bakes a key at a time (a robot's cameras start together): the others wait, then read its bake.
    let _baking = std::fs::create_dir_all(&dir)
        .and_then(|_| std::fs::File::create(file.with_extension("bake.lock")))
        .and_then(|lock| lock.lock().map(|_| lock));
    if let Some(baked) = read_bake(&file) {
        return baked;
    }
    let baked = make();
    if let Err(error) = write_bake(&file, &baked) {
        tracing::warn!(%error, file = %file.display(), "the bake could not be cached");
    }
    baked
}

/// Keeps `baked` under `key` (a streamed bake's layout, its pages already in `streamed_pages`).
pub fn store_bake(key: u64, baked: &crate::bake::Baked) {
    let Some(file) = directory().map(|d| d.join(format!("{key:016x}.bake"))) else { return };
    if let Err(error) = write_bake(&file, baked) {
        tracing::warn!(%error, file = %file.display(), "the bake could not be cached");
    }
}

/// The bake under `key` without its pages and slots (its layout and moon), when its pages are kept ready to stream
/// (`streamed_pages`): a large map's are gigabytes, read a page at a time as cameras come near.
pub fn baked_layout(key: u64) -> Option<crate::bake::Baked> {
    let file = directory()?.join(format!("{key:016x}.bake"));
    streamed_pages(key).filter(|p| p.exists())?;
    read_bake_as(&file, false)
}

/// Where the pages of the bake under `key` are kept ready to stream (`page_stream`).
pub fn streamed_pages(key: u64) -> Option<PathBuf> {
    Some(directory()?.join(format!("{key:016x}.pages")))
}

fn read_bake(file: &Path) -> Option<crate::bake::Baked> {
    read_bake_as(file, true)
}

/// `read_bake`, its pages and slots read when `pages` (else skipped).
fn read_bake_as(file: &Path, pages: bool) -> Option<crate::bake::Baked> {
    use std::io::{Read, Seek};
    // Read straight into the pages and slots (a street's bake is gigabytes: never the whole file and a copy at once).
    let mut input = std::io::BufReader::new(std::fs::File::open(file).ok()?);
    let size = std::fs::metadata(file).ok()?.len() as usize;
    let mut head = [0u8; 16];
    input.read_exact(&mut head).ok()?;
    if &head[..8] != BAKE_MAGIC {
        return None;
    }
    let length = u64::from_le_bytes(head[8..16].try_into().ok()?) as usize;
    let mut header = vec![0u8; length];
    input.read_exact(&mut header).ok()?;
    let mut baked = unpack_layout(&header)?;
    let texels = (baked.page_size as usize).pow(2);
    // The light's pages (8 bytes a texel), then as many of their slots.
    let slot_bytes = 2 * crate::bake::MAX_SLOTS;
    // Last, the moon's picture (`bake::MoonMap`, its depths after the slots).
    let moon_bytes = baked.moon.as_ref().map_or(0, |m| (m.size as usize).pow(2) * 4);
    let rest = size.checked_sub(16 + length + moon_bytes)?;
    let count = rest / (texels * (8 + slot_bytes)).max(1);
    if count * texels * (8 + slot_bytes) != rest {
        return None;
    }
    if !pages {
        input.seek(std::io::SeekFrom::Current((count * texels * (8 + slot_bytes)) as i64)).ok()?;
    }
    for _ in 0..if pages { count } else { 0 } {
        let mut page = vec![[half::f16::ZERO; 4]; texels];
        input.read_exact(bytemuck::cast_slice_mut(&mut page)).ok()?;
        baked.pages.push(page);
    }
    for _ in 0..if pages { count } else { 0 } {
        let mut page = vec![[0u8; 2 * crate::bake::MAX_SLOTS]; texels];
        input.read_exact(bytemuck::cast_slice_mut(&mut page)).ok()?;
        baked.slots.push(page);
    }
    if let Some(moon) = &mut baked.moon {
        let mut depth = vec![0f32; (moon.size as usize).pow(2)];
        input.read_exact(bytemuck::cast_slice_mut(&mut depth)).ok()?;
        moon.depth = depth;
    }
    Some(baked)
}

/// A bake's layout (all but its pages, slots and moon depths) as packed bytes: its arrays as they lie in memory, read
/// back with a copy each (the JSON it was took ~0.1 s a start to parse, 60 MB for a street).
fn pack_layout(baked: &crate::bake::Baked) -> Vec<u8> {
    let crate::bake::Baked { page_size, pages: _, slots: _, mesh_uvs, mesh_texels, placements, parts, moon, page_bounds } = baked;
    let mut out = Vec::new();
    let slot = |out: &mut Vec<u8>, s: &crate::bake::Slot| {
        out.extend_from_slice(&s.page.to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&s.rect));
        out.push(s.scale_exponent as u8);
    };
    out.extend_from_slice(&page_size.to_le_bytes());
    out.extend_from_slice(&(mesh_uvs.len() as u64).to_le_bytes());
    for uvs in mesh_uvs {
        out.extend_from_slice(&uvs.as_ref().map_or(u64::MAX, |u| u.len() as u64).to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(uvs.as_deref().unwrap_or_default()));
    }
    out.extend_from_slice(&(mesh_texels.len() as u64).to_le_bytes());
    for t in mesh_texels {
        out.push(u8::from(t.is_some()));
        out.extend_from_slice(bytemuck::cast_slice(&t.unwrap_or_default()));
    }
    out.extend_from_slice(&(placements.len() as u64).to_le_bytes());
    for p in placements {
        out.push(u8::from(p.is_some()));
        slot(&mut out, &p.unwrap_or(crate::bake::Slot { page: 0, rect: [0.0; 4], scale_exponent: 0 }));
    }
    out.extend_from_slice(&(parts.len() as u64).to_le_bytes());
    for tiles in parts {
        out.extend_from_slice(&(tiles.len() as u64).to_le_bytes());
        for t in tiles {
            slot(&mut out, &t.slot);
            out.extend_from_slice(&(t.triangles.len() as u64).to_le_bytes());
            out.extend_from_slice(bytemuck::cast_slice(&t.triangles));
            out.extend_from_slice(&(t.uvs.len() as u64).to_le_bytes());
            out.extend_from_slice(bytemuck::cast_slice(&t.uvs));
        }
    }
    out.push(u8::from(moon.is_some()));
    if let Some(m) = moon {
        let crate::bake::MoonMap { size, cell, origin, u, v, depth: _ } = m;
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&cell.to_le_bytes());
        for axis in [origin, u, v] {
            out.extend_from_slice(bytemuck::cast_slice(axis));
        }
    }
    out.extend_from_slice(&(page_bounds.len() as u64).to_le_bytes());
    out.extend_from_slice(bytemuck::cast_slice(page_bounds));
    out
}

/// Reads packed bytes in order (`pack_layout`'s, `world::MadeMeshes`'), None past their end.
pub(crate) struct Unpack<'a>(&'a [u8]);

impl<'a> Unpack<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Unpack<'a> {
        Unpack(bytes)
    }

    /// Whether every byte was read.
    pub(crate) fn done(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }

    pub(crate) fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    pub(crate) fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    pub(crate) fn f32(&mut self) -> Option<f32> {
        Some(f32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    pub(crate) fn len(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    /// `n` items of `T`, copied out (the bytes need not be aligned).
    pub(crate) fn items<T: bytemuck::Pod>(&mut self, n: u64) -> Option<Vec<T>> {
        let bytes = self.take(usize::try_from(n).ok()?.checked_mul(std::mem::size_of::<T>())?)?;
        Some(bytemuck::pod_collect_to_vec(bytes))
    }

    pub(crate) fn slot(&mut self) -> Option<crate::bake::Slot> {
        Some(crate::bake::Slot { page: self.u32()?, rect: [self.f32()?, self.f32()?, self.f32()?, self.f32()?], scale_exponent: self.u8()? as i8 })
    }
}

const BAKE_KEY_MAGIC: &[u8; 8] = b"USDBKK01";

fn bake_key_file(quick: u64) -> Option<PathBuf> {
    Some(directory()?.join(format!("{quick:016x}.bakekey")))
}

/// The bake key (`bake::key`) found for a bake's `quick` key (`bake::quick_key`), when one was kept.
pub(crate) fn bake_key(quick: u64) -> Option<u64> {
    let bytes = std::fs::read(bake_key_file(quick)?).ok()?;
    (bytes.len() == 24 && &bytes[..8] == BAKE_KEY_MAGIC && bytes[8..16] == quick.to_le_bytes()).then(|| u64::from_le_bytes(bytes[16..24].try_into().unwrap_or_default()))
}

/// Keeps `key` as the bake key of `quick` (`bake_key` reads it).
pub(crate) fn store_bake_key(quick: u64, key: u64) {
    let Some(file) = bake_key_file(quick) else { return };
    store_file(&file, &[&BAKE_KEY_MAGIC[..], &quick.to_le_bytes(), &key.to_le_bytes()].concat());
}

const MESHES_MAGIC: &[u8; 8] = b"USDMSH01";

fn meshes_file(key: u64) -> Option<PathBuf> {
    Some(directory()?.join(format!("{key:016x}.meshes")))
}

/// A scene's meshes as kept under `key` (`world::MadeMeshes`), after their file's magic and key; None when they are not kept.
pub(crate) fn meshes(key: u64) -> Option<Vec<u8>> {
    let file = meshes_file(key)?;
    let bytes = std::fs::read(&file).ok()?;
    if bytes.len() < 16 || &bytes[..8] != MESHES_MAGIC || bytes[8..16] != key.to_le_bytes() {
        return None;
    }
    // Touched, so eviction keeps what is used.
    let _ = std::fs::File::options().append(true).open(&file).and_then(|f| f.set_modified(std::time::SystemTime::now()));
    Some(bytes)
}

/// Writes `bytes` to the cached `file` whole (another file renamed over it), keeping the cache under its cap.
pub(crate) fn store_file(file: &Path, bytes: &[u8]) {
    let written = (|| -> Result<(), String> {
        let dir = file.parent().ok_or("no cache directory")?;
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let partial = partial_of(file);
        std::fs::write(&partial, bytes).map_err(|e| e.to_string())?;
        std::fs::rename(&partial, file).map_err(|e| e.to_string())?;
        evict(dir, file);
        Ok(())
    })();
    if let Err(error) = written {
        tracing::warn!(%error, file = %file.display(), "could not be cached");
    }
}

/// Keeps a scene's meshes (`world::MadeMeshes`' bytes) under `key`.
pub(crate) fn store_meshes(key: u64, bytes: &[u8]) {
    let Some(file) = meshes_file(key) else { return };
    let written = (|| -> Result<(), String> {
        let dir = file.parent().ok_or("no cache directory")?;
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let partial = partial_of(&file);
        let mut out = std::io::BufWriter::new(std::fs::File::create(&partial).map_err(|e| e.to_string())?);
        for part in [&MESHES_MAGIC[..], &key.to_le_bytes(), bytes] {
            out.write_all(part).map_err(|e| e.to_string())?;
        }
        out.flush().map_err(|e| e.to_string())?;
        drop(out);
        std::fs::rename(&partial, &file).map_err(|e| e.to_string())?;
        evict(dir, &file);
        Ok(())
    })();
    if let Err(error) = written {
        tracing::warn!(%error, file = %file.display(), "the scene's meshes could not be cached");
    }
}

/// `pack_layout`'s bytes back as a layout, None when they are not one.
fn unpack_layout(bytes: &[u8]) -> Option<crate::bake::Baked> {
    let mut r = Unpack(bytes);
    let page_size = r.u32()?;
    let mesh_uvs = (0..r.len()?)
        .map(|_| match r.len()? {
            u64::MAX => Some(None),
            n => Some(Some(r.items::<[f32; 2]>(n)?)),
        })
        .collect::<Option<Vec<_>>>()?;
    let mesh_texels = (0..r.len()?)
        .map(|_| {
            let present = r.u8()? != 0;
            let t = [r.f32()?, r.f32()?];
            Some(present.then_some(t))
        })
        .collect::<Option<Vec<_>>>()?;
    let placements = (0..r.len()?)
        .map(|_| {
            let present = r.u8()? != 0;
            let s = r.slot()?;
            Some(present.then_some(s))
        })
        .collect::<Option<Vec<_>>>()?;
    let parts = (0..r.len()?)
        .map(|_| {
            (0..r.len()?)
                .map(|_| {
                    let slot = r.slot()?;
                    let n = r.len()?;
                    let triangles = r.items::<u32>(n)?;
                    let n = r.len()?;
                    let uvs = r.items::<[f32; 2]>(n)?;
                    Some(crate::bake::Tile { triangles, uvs, slot })
                })
                .collect::<Option<Vec<_>>>()
        })
        .collect::<Option<Vec<_>>>()?;
    let moon = match r.u8()? {
        0 => None,
        _ => Some(crate::bake::MoonMap {
            size: r.u32()?,
            cell: r.f32()?,
            origin: [r.f32()?, r.f32()?, r.f32()?],
            u: [r.f32()?, r.f32()?, r.f32()?],
            v: [r.f32()?, r.f32()?, r.f32()?],
            depth: Vec::new(),
        }),
    };
    let n = r.len()?;
    let page_bounds = r.items::<[f32; 4]>(n)?;
    r.0.is_empty().then_some(crate::bake::Baked { page_size, pages: Vec::new(), slots: Vec::new(), mesh_uvs, mesh_texels, placements, parts, moon, page_bounds })
}

const READY_MAGIC: &[u8; 8] = b"USDRDY01";

/// A texture's texels: in memory, or a stretch of a file read only as they go to the GPU (`render::Engine::upload`).
pub(crate) enum Texels {
    Bytes(Vec<u8>),
    File(FileTexels),
}

/// `len` bytes at `offset` of a file, through its open handle (a file evicted from the cache meanwhile still reads).
#[derive(Clone)]
pub(crate) struct FileTexels {
    pub file: std::sync::Arc<std::fs::File>,
    pub offset: u64,
    pub len: usize,
}

impl Texels {
    pub(crate) fn len(&self) -> usize {
        match self {
            Texels::Bytes(bytes) => bytes.len(),
            Texels::File(f) => f.len,
        }
    }

    /// In memory (read whole when in a file).
    pub(crate) fn into_bytes(self) -> std::io::Result<Vec<u8>> {
        match self {
            Texels::Bytes(bytes) => Ok(bytes),
            Texels::File(f) => {
                let mut bytes = vec![0u8; f.len];
                f.read_into(0, &mut bytes)?;
                Ok(bytes)
            }
        }
    }
}

impl FileTexels {
    /// Fill `out` with the bytes from `at` on, in pieces read on every core.
    pub(crate) fn read_into(&self, at: usize, out: &mut [u8]) -> std::io::Result<()> {
        use rayon::prelude::*;
        const PIECE: usize = 4 << 20;
        out.par_chunks_mut(PIECE).enumerate().try_for_each(|(k, chunk)| read_at(&self.file, chunk, self.offset + (at + k * PIECE) as u64))
    }
}

/// Fill `out` from the file at `offset`, without moving a cursor another reader shares.
fn read_at(file: &std::fs::File, mut out: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;
    while !out.is_empty() {
        #[cfg(unix)]
        let n = file.read_at(out, offset)?;
        #[cfg(windows)]
        let n = file.seek_read(out, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        out = &mut out[n..];
        offset += n as u64;
    }
    Ok(())
}

/// A bake's textures as the GPU takes them (`world::build`): its atlas (BC6H or Rgb9e5), its lamp slots' pool and
/// their grid, kept beside the bake so a start reads them instead of the bake's pages (packing those took seconds).
#[derive(Serialize, Deserialize)]
pub(crate) struct ReadyLightmap {
    pub bc6h: bool,
    pub pages: u32,
    pub pool_height: u32,
    pub cells: u32,
    pub census: [[u32; 2]; 5],
    #[serde(skip, default = "no_texels")]
    pub atlas: Texels,
    #[serde(skip, default = "no_texels")]
    pub pool: Texels,
    #[serde(skip)]
    pub grid: Vec<u8>,
}

fn no_texels() -> Texels {
    Texels::Bytes(Vec::new())
}

fn ready_file(key: u64, how: u64) -> Option<PathBuf> {
    Some(directory()?.join(format!("{key:016x}-{how:016x}.ready")))
}

/// The bake under `key` without its pages and slots, and its textures as packed `how` (`ReadyLightmap`), when both are kept.
pub(crate) fn ready_lightmap(key: u64, how: u64) -> Option<(crate::bake::Baked, ReadyLightmap)> {
    read_ready(&ready_file(key, how)?, &directory()?.join(format!("{key:016x}.bake")))
}

/// `ready_lightmap` from these files.
fn read_ready(file: &Path, bake: &Path) -> Option<(crate::bake::Baked, ReadyLightmap)> {
    use std::io::Read;
    let mut input = std::fs::File::open(&file).ok()?;
    let mut head = [0u8; 16];
    input.read_exact(&mut head).ok()?;
    if &head[..8] != READY_MAGIC {
        return None;
    }
    let mut header = vec![0u8; u64::from_le_bytes(head[8..16].try_into().ok()?) as usize];
    input.read_exact(&mut header).ok()?;
    let mut ready: ReadyLightmap = serde_json::from_slice(&header).ok()?;
    let mut lengths = [0u8; 24];
    input.read_exact(&mut lengths).ok()?;
    let length = |i: usize| u64::from_le_bytes(lengths[8 * i..8 * i + 8].try_into().unwrap_or_default()) as usize;
    let size = std::fs::metadata(file).ok()?.len() as usize;
    if 16 + header.len() + 24 + length(0) + length(1) + length(2) != size {
        return None;
    }
    let layout = read_bake_as(bake, false)?;
    // The atlas and the slots' pool (most of it: ~0.5 GB of a street's) read only as they go to the GPU; the grid now.
    let atlas_at = (16 + header.len() + 24) as u64;
    let handle = std::sync::Arc::new(input);
    ready.grid = vec![0u8; length(2)];
    read_at(&handle, &mut ready.grid, atlas_at + (length(0) + length(1)) as u64).ok()?;
    ready.pool = Texels::File(FileTexels { file: std::sync::Arc::clone(&handle), offset: atlas_at + length(0) as u64, len: length(1) });
    ready.atlas = Texels::File(FileTexels { file: handle, offset: atlas_at, len: length(0) });
    // Touched, so eviction keeps what is used.
    for f in [file, bake] {
        let _ = std::fs::File::options().append(true).open(f).and_then(|f| f.set_modified(std::time::SystemTime::now()));
    }
    Some((layout, ready))
}

/// Keeps `ready` beside the bake under `key`, as packed `how`.
pub(crate) fn store_ready_lightmap(key: u64, how: u64, ready: &ReadyLightmap) {
    let Some(file) = ready_file(key, how) else { return };
    if let Err(error) = write_ready(&file, ready) {
        tracing::warn!(%error, file = %file.display(), "the bake's packed textures could not be cached");
    }
}

fn write_ready(file: &Path, ready: &ReadyLightmap) -> Result<(), String> {
    let header = serde_json::to_vec(ready).map_err(|e| e.to_string())?;
    let dir = file.parent().ok_or("no cache directory")?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let partial = partial_of(file);
    let mut out = std::io::BufWriter::new(std::fs::File::create(&partial).map_err(|e| e.to_string())?);
    let mut put = |bytes: &[u8]| out.write_all(bytes).map_err(|e| e.to_string());
    put(READY_MAGIC)?;
    put(&(header.len() as u64).to_le_bytes())?;
    put(&header)?;
    let (Texels::Bytes(atlas), Texels::Bytes(pool)) = (&ready.atlas, &ready.pool) else { return Err("only textures in memory are written".into()) };
    for blob in [atlas, pool, &ready.grid] {
        put(&(blob.len() as u64).to_le_bytes())?;
    }
    for blob in [atlas, pool, &ready.grid] {
        put(blob)?;
    }
    out.flush().map_err(|e| e.to_string())?;
    drop(out);
    std::fs::rename(&partial, file).map_err(|e| e.to_string())?;
    evict(dir, file);
    Ok(())
}

fn write_bake(file: &Path, baked: &crate::bake::Baked) -> Result<(), String> {
    let header = pack_layout(baked);
    let dir = file.parent().ok_or("no cache directory")?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let partial = partial_of(file);
    let mut out = std::io::BufWriter::new(std::fs::File::create(&partial).map_err(|e| e.to_string())?);
    let mut put = |bytes: &[u8]| out.write_all(bytes).map_err(|e| e.to_string());
    put(BAKE_MAGIC)?;
    put(&(header.len() as u64).to_le_bytes())?;
    put(&header)?;
    for page in &baked.pages {
        put(bytemuck::cast_slice(page))?;
    }
    for page in &baked.slots {
        put(bytemuck::cast_slice(page))?;
    }
    if let Some(moon) = &baked.moon {
        put(bytemuck::cast_slice(&moon.depth))?;
    }
    out.flush().map_err(|e| e.to_string())?;
    drop(out);
    std::fs::rename(&partial, file).map_err(|e| e.to_string())?;
    evict(dir, file);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layer_written_again_with_the_same_bytes_is_unchanged_and_other_bytes_are_not() {
        let file = std::env::temp_dir().join(format!("usdcam-layer-{}.usda", std::process::id()));
        std::fs::write(&file, "#usda 1.0\ndef Xform \"a\" {}\n").unwrap();
        let path = file.to_string_lossy().into_owned();
        let layer = Layer::of(&path).unwrap();
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(60);
        std::fs::write(&file, "#usda 1.0\ndef Xform \"a\" {}\n").unwrap();
        std::fs::File::options().append(true).open(&file).unwrap().set_modified(later).unwrap();
        assert_ne!(stamp(&path).map(|s| s.1), Some(layer.modified), "the rewrite moved its time");
        assert!(layer.unchanged(), "same bytes, new time: unchanged");
        std::fs::write(&file, "#usda 1.0\ndef Xform \"b\" {}\n").unwrap();
        assert!(!layer.unchanged(), "other bytes of the same size: changed");
        let _ = std::fs::remove_file(&file);
    }

    #[test]
    fn a_bake_reads_back_as_written_whatever_its_header_length() {
        let dir = std::env::temp_dir().join(format!("usdcam-bake-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for extra in 0..3 {
            let texel = |i: usize| [i as f32, 0.5, 2.0, 1.0].map(half::f16::from_f32);
            let baked = crate::bake::Baked {
                page_size: 4,
                pages: vec![(0..16).map(texel).collect(), (16..32).map(texel).collect()],
                slots: vec![(0..16).map(|i| [i as u8, 1, 2, 3, 4, 5, 6, 7]).collect(), (16..32).map(|i| [i as u8, 4, 5, 6, 7, 8, 9, 10]).collect()],
                mesh_uvs: vec![Some(vec![[0.25; 2]; 3 + extra])],
                mesh_texels: vec![Some([8.0, 4.0])],
                placements: (0..extra).map(|i| (i != 1).then_some(crate::bake::Slot { page: i as u32, rect: [0.1, 0.2, 0.3, 0.4], scale_exponent: -2 })).collect(),
                parts: vec![Vec::new(), (0..extra).map(|i| crate::bake::Tile { triangles: vec![i as u32, 7], uvs: vec![[0.5, 0.25]; 6], slot: crate::bake::Slot { page: 1, rect: [0.0, 0.5, 1.0, 0.75], scale_exponent: 3 } }).collect()],
                page_bounds: vec![[1.0, 2.0, 3.0, 4.0]; extra],
                moon: (extra == 1).then(|| crate::bake::MoonMap { size: 2, cell: 1.0, origin: [1.0, 2.0, 3.0], u: [0.0, 1.0, 0.0], v: [1.0, 0.0, 0.0], depth: vec![1.0, 2.0, 3.0, 4.0] }),
            };
            let file = dir.join(format!("{extra}.bake"));
            write_bake(&file, &baked).unwrap();
            let back = read_bake(&file).expect("reads back");
            assert_eq!(back.pages, baked.pages);
            assert_eq!(back.slots, baked.slots);
            assert_eq!(back.mesh_uvs, baked.mesh_uvs);
            // Every field of its layout, as written.
            assert_eq!(format!("{:?}", back.clone_without_pages()), format!("{:?}", baked.clone_without_pages()));
            assert!(unpack_layout(&pack_layout(&baked)[1..]).is_none());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_bakes_packed_textures_read_back_with_its_layout() {
        let dir = std::env::temp_dir().join(format!("usdcam-ready-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let baked = crate::bake::Baked {
            page_size: 4,
            pages: vec![vec![[half::f16::ONE; 4]; 16]],
            slots: vec![vec![[1, 2, 3, 4, 5, 6, 7, 8]; 16]],
            mesh_uvs: vec![Some(vec![[0.25; 2]; 3])],
            mesh_texels: vec![Some([8.0, 4.0])],
            placements: Vec::new(),
            parts: Vec::new(),
            page_bounds: Vec::new(),
            moon: None,
        };
        let (bake, file) = (dir.join("k.bake"), dir.join("k.ready"));
        write_bake(&bake, &baked).unwrap();
        let ready = ReadyLightmap { bc6h: true, pages: 1, pool_height: 2, cells: 3, census: [[1, 2]; 5], atlas: Texels::Bytes(vec![7; 16]), pool: Texels::Bytes(vec![9; 8]), grid: vec![1, 2, 3] };
        write_ready(&file, &ready).unwrap();
        let (layout, back) = read_ready(&file, &bake).expect("reads back");
        assert!(layout.pages.is_empty() && layout.slots.is_empty());
        assert_eq!(layout.mesh_uvs, baked.mesh_uvs);
        assert_eq!((back.bc6h, back.pages, back.pool_height, back.cells, back.census), (true, 1, 2, 3, [[1, 2]; 5]));
        assert!(matches!(back.atlas, Texels::File(_)), "the atlas is read as it goes to the GPU");
        assert_eq!((back.atlas.into_bytes().unwrap(), back.pool.into_bytes().unwrap(), back.grid), (vec![7; 16], vec![9; 8], ready.grid));
        // Cut short, it is not read.
        let bytes = std::fs::read(&file).unwrap();
        std::fs::write(&file, &bytes[..bytes.len() - 1]).unwrap();
        assert!(read_ready(&file, &bake).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
