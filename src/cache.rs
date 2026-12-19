//! A loaded scene kept on disk, so the next load of an unchanged stage reads its triangles back instead of composing the USD again.
//!
//! One file per stage and load settings, in `$USDCAM_CACHE` (`off` turns it off), else `$XDG_CACHE_HOME/usdcam` or `~/.cache/usdcam`. It is used only while every layer the stage composed has the size and modification time it had when the file was written.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use crate::scene::{self, BodyOf, Grade, Material, Part, Scene, Style, Vertex};

const MAGIC: &[u8; 8] = b"USDCAM02";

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

/// A file's size and modification time (ns), what says it changed.
fn stamp(path: &str) -> Option<(u64, u128)> {
    let meta = std::fs::metadata(path).ok()?;
    let modified = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_nanos();
    Some((meta.len(), modified))
}

#[derive(Serialize, Deserialize)]
struct Header {
    layers: Vec<(String, u64, u128)>,
    materials: Vec<Material>,
    parts: Vec<(Option<usize>, usize, usize)>,
    sun: Option<scene::Sun>,
    dome: Option<scene::Dome>,
    lamps: Vec<scene::Lamp>,
    tone_map: Option<String>,
    scene_lamps: Option<bool>,
    grade: Grade,
    bounds: ([f32; 3], [f32; 3]),
}

fn file_for(
    path: &str,
    textures: bool,
    sun_strength: f32,
    style: &Style,
    bodies_key: &str,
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
    )
        .hash(&mut hasher);
    let name = absolute.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    Some(directory()?.join(format!("{name}-{:016x}.scene", hasher.finish())))
}

fn read(file: &Path) -> Option<Scene> {
    let bytes = std::fs::read(file).ok()?;
    let rest = bytes.strip_prefix(MAGIC.as_slice())?;
    let (length, rest) = rest.split_first_chunk::<8>()?;
    let length = usize::try_from(u64::from_le_bytes(*length)).ok()?;
    let (header, mut vertices) = (rest.get(..length)?, rest.get(length..)?);
    let header: Header = serde_json::from_slice(header).ok()?;
    for (layer, size, modified) in &header.layers {
        if stamp(layer) != Some((*size, *modified)) {
            return None;
        }
    }
    let width = std::mem::size_of::<Vertex>();
    let mut parts = Vec::with_capacity(header.parts.len());
    for &(body, material, count) in &header.parts {
        let (these, after) = vertices.split_at_checked(count * width)?;
        vertices = after;
        parts.push(Part {
            body,
            material,
            vertices: bytemuck::pod_collect_to_vec(these),
        });
    }
    Some(Scene {
        materials: header.materials,
        parts,
        sun: header.sun,
        dome: header.dome,
        lamps: header.lamps,
        tone_map: header.tone_map,
        scene_lamps: header.scene_lamps,
        grade: header.grade,
        bounds: (header.bounds.0.into(), header.bounds.1.into()),
    })
}

fn write(file: &Path, scene: &Scene, layers: &[String]) -> Result<(), String> {
    let header = Header {
        layers: layers
            .iter()
            .map(|l| stamp(l).map(|(size, modified)| (l.clone(), size, modified)))
            .collect::<Option<_>>()
            .ok_or("a layer has no file to stamp")?,
        materials: scene.materials.clone(),
        parts: scene
            .parts
            .iter()
            .map(|p| (p.body, p.material, p.vertices.len()))
            .collect(),
        sun: scene.sun.clone(),
        dome: scene.dome.clone(),
        lamps: scene.lamps.clone(),
        tone_map: scene.tone_map.clone(),
        scene_lamps: scene.scene_lamps,
        grade: scene.grade,
        bounds: (scene.bounds.0.into(), scene.bounds.1.into()),
    };
    let header = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    let dir = file.parent().ok_or("no cache directory")?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    // Written aside and moved in, so a reader never sees half a file.
    let partial = file.with_extension(format!("{}.partial", std::process::id()));
    let mut out = std::io::BufWriter::new(std::fs::File::create(&partial).map_err(|e| e.to_string())?);
    let mut put = |bytes: &[u8]| out.write_all(bytes).map_err(|e| e.to_string());
    put(MAGIC)?;
    put(&(header.len() as u64).to_le_bytes())?;
    put(&header)?;
    for part in &scene.parts {
        put(bytemuck::cast_slice(&part.vertices))?;
    }
    out.flush().map_err(|e| e.to_string())?;
    drop(out);
    std::fs::rename(&partial, file).map_err(|e| e.to_string())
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
    let file = file_for(path, textures, sun_strength, style, bodies_key);
    if let Some(scene) = file.as_deref().and_then(read) {
        return Ok(scene);
    }
    let (scene, layers) = scene::load_with_layers(path, body_of, textures, sun_strength, style)?;
    if let Some(file) = &file {
        if let Err(error) = write(file, &scene, &layers) {
            tracing::warn!(%error, file = %file.display(), "the loaded scene was not cached");
        }
    }
    Ok(scene)
}
