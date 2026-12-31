//! A bake larger than the GPU holds (`bake::Settings::stream_pages`, more than `bake::MAX_PAGES` pages), streamed as
//! games stream their light maps: every page is kept on disk ready to upload (`PagesWriter`: its light
//! block-compressed, its lamp slots packed) and read as it is needed, and the GPU's atlas holds the `MAX_PAGES` pages
//! nearest the cameras, a slot each. A page going into
//! a slot is written there (its light, its slots' grid and pool cells) and the instances on it are tagged with that
//! slot; an instance whose page is out is drawn lit live (its tag without `render::BAKED_TAG`).

use bevy::prelude::*;

/// One page, ready to upload from the pages file: its light as the atlas holds it (BC6H blocks, or Rgb9e5 texels,
/// row by row), its tiles' grid entries (two a tile: its lamps, its moon, cell numbers from 0 within the page) and its
/// pool cells (`SLOT_POOL_ACROSS` a row), each that many bytes from `at`.
pub(crate) struct Page {
    pub at: u64,
    pub lengths: [u64; 3],
    /// The ground it covers (x and y, min then max).
    pub bounds: [f32; 4],
    /// The instances on it, each with its tag but for the page bits.
    pub instances: Vec<(Entity, u32)>,
    /// The pool cells its lamp slots take.
    pub cells: u32,
}

const MAGIC: &[u8; 8] = b"USDPAGE1";

/// Writes pages ready to upload (light, grid, pool, bounds each) to a file, a record a page (its lengths, its bounds,
/// its bytes), as they come (a bake hands each over as it is lit), through a partial file renamed into place.
pub(crate) struct PagesWriter {
    out: std::io::BufWriter<std::fs::File>,
    partial: std::path::PathBuf,
    file: std::path::PathBuf,
}

impl PagesWriter {
    pub fn create(file: &std::path::Path) -> std::io::Result<PagesWriter> {
        use std::io::Write;
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let partial = file.with_extension(format!("pages.{}.partial", std::process::id()));
        let mut out = std::io::BufWriter::new(std::fs::File::create(&partial)?);
        out.write_all(MAGIC)?;
        Ok(PagesWriter { out, partial, file: file.to_path_buf() })
    }

    pub fn push(&mut self, light: &[u8], grid: &[u8], pool: &[u8], bounds: [f32; 4]) -> std::io::Result<()> {
        use std::io::Write;
        for length in [light.len(), grid.len(), pool.len()] {
            self.out.write_all(&(length as u64).to_le_bytes())?;
        }
        self.out.write_all(bytemuck::cast_slice(&bounds))?;
        self.out.write_all(light)?;
        self.out.write_all(grid)?;
        self.out.write_all(pool)
    }

    pub fn finish(mut self) -> std::io::Result<()> {
        use std::io::Write;
        self.out.flush()?;
        std::fs::rename(&self.partial, &self.file)
    }
}

/// The pages of a pages file (`PagesWriter`), their bytes left on disk.
pub(crate) fn read_pages(file: &std::path::Path) -> Option<Vec<Page>> {
    use std::io::{Read, Seek};
    let mut input = std::io::BufReader::new(std::fs::File::open(file).ok()?);
    let mut magic = [0u8; 8];
    input.read_exact(&mut magic).ok()?;
    if &magic != MAGIC {
        return None;
    }
    let size = std::fs::metadata(file).ok()?.len();
    let mut pages = Vec::new();
    let mut at = 8u64;
    while at < size {
        let mut head = [0u8; 40];
        input.read_exact(&mut head).ok()?;
        let lengths = [0, 1, 2].map(|k| u64::from_le_bytes(head[8 * k..8 * k + 8].try_into().unwrap_or_default()));
        let bounds = [0, 1, 2, 3].map(|k| f32::from_le_bytes(head[24 + 4 * k..28 + 4 * k].try_into().unwrap_or_default()));
        at += 40;
        // Its grid names its pool cells (plus one): the most is how many it takes.
        input.seek(std::io::SeekFrom::Current(lengths[0] as i64)).ok()?;
        let mut grid = vec![0u8; lengths[1] as usize];
        input.read_exact(&mut grid).ok()?;
        let cells = grid.chunks_exact(4).map(|e| u32::from(u16::from_le_bytes([e[0], e[1]]))).max().unwrap_or(0);
        pages.push(Page { at, lengths, bounds, instances: Vec::new(), cells });
        input.seek(std::io::SeekFrom::Current(lengths[2] as i64)).ok()?;
        at += lengths.iter().sum::<u64>();
    }
    Some(pages)
}

pub(crate) struct PageStreamer {
    /// Every page streamed from, by its number (a large map's cells bring theirs and take them away again).
    pages: std::collections::HashMap<usize, Page>,
    next_page: usize,
    /// Each pages file (held open) and its pages, by who brought it: None the stage's own bake, Some a large map's cell.
    files: std::collections::HashMap<Option<usize>, (std::sync::Arc<std::fs::File>, Vec<usize>)>,
    /// The page each GPU slot holds or is reading in, and each page's slot once it is in.
    slot_page: Vec<Option<usize>>,
    page_slot: std::collections::HashMap<usize, usize>,
    /// Pages being read off disk (`reads`), each sent as (page, slot, regions) when ready; None when idle.
    reading: Option<std::sync::mpsc::Receiver<(usize, usize, [Staged; 3])>>,
    /// Pages read but not yet put in, and the bytes a frame puts in (`look::Memory::upload_piece_megabytes`; one
    /// page at least): a slot's worth of pages arriving at once would stall a frame.
    arrived: std::collections::VecDeque<(usize, usize, [Staged; 3])>,
    pub upload_piece: usize,
    /// Where each slot's light, grid and pool cells are (`Slots`), and whether its light is BC6H.
    slots: Slots,
    bc6h: bool,
    /// The pool cells a slot is to own once the pool is made again that large (a page come in that needs more).
    grow_to: Option<u32>,
    pub atlas: Handle<Image>,
    pub pool: Handle<Image>,
    pub grid: Handle<Image>,
    /// Where the eyes were when the slots were last chosen, and whether pages came or went since.
    judged: Vec<glam::Vec3>,
    changed: bool,
}

/// Where a page's part goes in one of the atlas, pool and grid images: (x, y, width, height, bytes).
type Region = (u32, u32, u32, u32, Vec<u8>);

/// A region's bytes in a GPU buffer, filled on the reading thread, rows `row_bytes` apart (padded to wgpu's copy
/// alignment): the frame only records its copy into the image.
struct Staged {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    buffer: wgpu::Buffer,
    row_bytes: u32,
    rows: u32,
}

/// Texels on a side of the atlas at most (Metal's largest texture).
const ATLAS: u32 = 16384;

/// Slots across the atlas (and down) for pages `size` texels on a side: as many as fit, a power of two, at most 16.
pub(crate) fn across(size: u32) -> u32 {
    let mut across = 1;
    while across < 16 && 2 * across * size <= ATLAS {
        across *= 2;
    }
    across
}

/// The atlas's `across` x `across` slots of `size`-texel pages, each slot's pool cells a block `wide` x `high` in the pool's rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Slots {
    size: u32,
    across: u32,
    wide: u32,
    high: u32,
}

impl Slots {
    /// Slots for pages `size` texels on a side, each owning at least `cells` pool cells.
    fn new(size: u32, cells: u32) -> Slots {
        let across = across(size);
        // Sixteen slots' blocks a whole row each, more slots' narrower: the pool's least is the same.
        let wide = (crate::world::SLOT_POOL_ACROSS * 16 / (across * across)).clamp(1, crate::world::SLOT_POOL_ACROSS);
        Slots { size, across, wide, high: cells.div_ceil(wide).max(1) }
    }

    fn count(&self) -> usize {
        (self.across * self.across) as usize
    }

    fn cells(&self) -> u32 {
        self.wide * self.high
    }

    /// Slot `slot`'s block of pool cells: its first column and row, in cells.
    fn block(&self, slot: usize) -> (u32, u32) {
        let per_row = crate::world::SLOT_POOL_ACROSS / self.wide;
        (slot as u32 % per_row * self.wide, slot as u32 / per_row * self.high)
    }

    /// The pool's texels across and down.
    fn pool_size(&self) -> (u32, u32) {
        let per_row = crate::world::SLOT_POOL_ACROSS / self.wide;
        let tile = crate::world::SLOT_TILE;
        (crate::world::SLOT_POOL_ACROSS * tile, (self.count() as u32).div_ceil(per_row) * self.high * tile)
    }

    /// An instance's tag in `slot` (`rest` laid out as for 16 slots); more slots take more bits, the corner fewer (baked_ao.wesl).
    fn tag(&self, slot: usize, rest: u32) -> u32 {
        if self.across <= 4 {
            return crate::render::BAKED_TAG | slot as u32 | rest;
        }
        let bits = 2 * self.across.trailing_zeros();
        let corner = (28 - bits) / 2;
        let (x, y, scale) = ((rest >> 4) & 0xfff, (rest >> 16) & 0xfff, rest >> 28);
        crate::render::BAKED_TAG | slot as u32 | x << bits | y << (bits + corner) | scale << 28
    }
}

/// The slots' pool for `slots`, blank.
fn pool_image(slots: &Slots) -> Image {
    let (w, h) = slots.pool_size();
    rgba8(w, h.max(1))
}

fn rgba8(w: u32, h: u32) -> Image {
    let mut image = Image::new(
        bevy::render::render_resource::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        bevy::render::render_resource::TextureDimension::D2,
        vec![0; (w * h * 4) as usize],
        bevy::render::render_resource::TextureFormat::Rgba8Unorm,
        bevy::asset::RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = bevy::image::ImageSampler::nearest();
    image
}

impl PageStreamer {
    /// The stage's own bake's pages (in `file`), the first slots' worth in the slots to start, and the atlas, pool and grid images.
    pub fn new(file: std::path::PathBuf, pages: Vec<Page>, size: u32, bc6h: bool) -> (PageStreamer, Image, Image, Image) {
        // A slot's cells: the most any page needs.
        let layout = Slots::new(size, pages.iter().map(|p| p.cells).max().unwrap_or(0));
        let slots = layout.count();
        let width = layout.across * size;
        let light_bytes = |w: u32, h: u32| if bc6h { (w / 4 * h / 4 * 16) as usize } else { (w * h * 4) as usize };
        let mut atlas = Image::new_uninit(
            bevy::render::render_resource::Extent3d { width, height: width, depth_or_array_layers: 1 },
            bevy::render::render_resource::TextureDimension::D2,
            if bc6h { bevy::render::render_resource::TextureFormat::Bc6hRgbUfloat } else { bevy::render::render_resource::TextureFormat::Rgb9e5Ufloat },
            bevy::asset::RenderAssetUsages::RENDER_WORLD,
        );
        atlas.data = Some(vec![0; light_bytes(width, width)]);
        atlas.sampler = bevy::image::ImageSampler::linear();
        let tiles = width / crate::world::SLOT_TILE;
        let (mut pool, mut grid) = (pool_image(&layout), rgba8(2 * tiles, tiles));
        let mut streamer = PageStreamer {
            pages: std::collections::HashMap::new(),
            next_page: 0,
            files: std::collections::HashMap::new(),
            reading: None,
            arrived: std::collections::VecDeque::new(),
            upload_piece: usize::MAX,
            slot_page: vec![None; slots],
            page_slot: std::collections::HashMap::new(),
            slots: layout,
            bc6h,
            grow_to: None,
            atlas: Handle::default(),
            pool: Handle::default(),
            grid: Handle::default(),
            judged: Vec::new(),
            changed: false,
        };
        let numbers = streamer.add(None, &file, pages);
        for (slot, &page) in numbers.iter().enumerate().take(slots) {
            let [light, pool_part, grid_part] = streamer.regions(page, slot);
            for (image, (x, y, w, h, bytes)) in [(&mut atlas, light), (&mut pool, pool_part), (&mut grid, grid_part)] {
                write_cpu(image, x, y, w, h, &bytes);
            }
            streamer.slot_page[slot] = Some(page);
            streamer.page_slot.insert(page, slot);
        }
        (streamer, atlas, pool, grid)
    }

    /// The pages of `file` brought by `owner` (a cell, None the stage), streamed with the rest from now on: their numbers, in order.
    pub fn add(&mut self, owner: Option<usize>, file: &std::path::Path, pages: Vec<Page>) -> Vec<usize> {
        let Ok(handle) = std::fs::File::open(file) else {
            tracing::warn!(file = %file.display(), "a bake's pages file could not be opened: its pages are lit live");
            return Vec::new();
        };
        self.remove(owner);
        let most = pages.iter().map(|p| p.cells).max().unwrap_or(0);
        if most > self.slots.cells().max(self.grow_to.unwrap_or(0)) {
            self.grow_to = Some(most);
        }
        let numbers: Vec<usize> = pages
            .into_iter()
            .map(|p| {
                let n = self.next_page;
                self.next_page += 1;
                self.pages.insert(n, p);
                n
            })
            .collect();
        self.files.insert(owner, (std::sync::Arc::new(handle), numbers.clone()));
        self.changed = true;
        numbers
    }

    /// The pages `owner` brought (`add`) taken away: their slots free, what was drawn on them lit live.
    pub fn remove(&mut self, owner: Option<usize>) {
        let Some((_, numbers)) = self.files.remove(&owner) else { return };
        for n in numbers {
            if let Some(slot) = self.page_slot.remove(&n) {
                self.slot_page[slot] = None;
            }
            if let Some(slot) = self.slot_page.iter().position(|p| *p == Some(n)) {
                self.slot_page[slot] = None;
            }
            self.pages.remove(&n);
        }
        self.changed = true;
    }

    /// An instance on page `page` (its corner and scale in `rest`): kept to retag as its page comes and goes; its tag now.
    pub fn instance(&mut self, page: usize, entity: Entity, rest: u32) -> u32 {
        if let Some(p) = self.pages.get_mut(&page) {
            p.instances.push((entity, rest));
        }
        self.tag(page, rest)
    }

    /// The tag an instance on `page` has now: in its slot, or lit live while its page is out.
    pub fn tag(&self, page: usize, rest: u32) -> u32 {
        match self.page_slot.get(&page) {
            Some(&slot) => self.slots.tag(slot, rest),
            None => 0,
        }
    }

    /// Whether every page `owner` brought is in a slot; None when it brought none.
    pub fn ready(&self, owner: Option<usize>) -> Option<bool> {
        let (_, numbers) = self.files.get(&owner).filter(|(_, n)| !n.is_empty())?;
        Some(numbers.iter().all(|n| self.page_slot.contains_key(n)))
    }

    /// The numbers of the pages `owner` brought, in order.
    pub fn numbers(&self, owner: Option<usize>) -> Vec<usize> {
        self.files.get(&owner).map_or_else(Vec::new, |(_, numbers)| numbers.clone())
    }

    /// The pages `owner` brought, and the slot each is in now (tests).
    #[cfg(test)]
    pub fn of(&self, owner: Option<usize>) -> Vec<(usize, Option<usize>)> {
        self.files.get(&owner).map_or_else(Vec::new, |(_, numbers)| numbers.iter().map(|n| (*n, self.page_slot.get(n).copied())).collect())
    }

    /// How many pages are streamed from, and how many slots hold one (tests).
    #[cfg(test)]
    pub fn counts(&self) -> (usize, usize) {
        (self.pages.len(), self.page_slot.len())
    }

    fn regions(&self, page: usize, slot: usize) -> [Region; 3] {
        let Some(p) = self.pages.get(&page) else { return [(0, 0, 0, 0, Vec::new()), (0, 0, 0, 0, Vec::new()), (0, 0, 0, 0, Vec::new())] };
        let file = self.file_of(page);
        regions(file.as_deref(), p.at, p.lengths, p.cells, slot, self.slots)
    }

    /// The pages file page `page` is read from.
    fn file_of(&self, page: usize) -> Option<std::sync::Arc<std::fs::File>> {
        self.files.values().find(|(_, numbers)| numbers.contains(&page)).map(|(file, _)| file.clone())
    }

    /// The pages nearest the eyes into the slots once an eye moved or pages came or went, read on a thread; whether any page moved.
    pub fn update(&mut self, world: &mut World, render: &World, device: &wgpu::Device, queue: &wgpu::Queue, eyes: &[glam::Vec3]) -> bool {
        if let Some(cells) = self.grow_to.take() {
            self.grow(world, cells);
        }
        let mut moved_any = self.put_in_arrived(world, render, device, queue, false);
        if self.reading.is_some() || !self.arrived.is_empty() || eyes.is_empty() {
            return moved_any;
        }
        let rejudge = self.pages.values().map(|p| (p.bounds[2] - p.bounds[0]).min(p.bounds[3] - p.bounds[1])).fold(f32::INFINITY, f32::min).max(1.0) / 8.0;
        let moved = self.changed || eyes.len() != self.judged.len() || eyes.iter().zip(&self.judged).any(|(a, b)| a.distance(*b) > rejudge);
        if !moved {
            return moved_any;
        }
        self.changed = false;
        self.judged = eyes.to_vec();
        let near = |b: &[f32; 4]| eyes.iter().map(|e| glam::Vec2::new(e.x.clamp(b[0], b[2]), e.y.clamp(b[1], b[3])).distance(e.truncate())).fold(f32::INFINITY, f32::min);
        let mut order: Vec<(f32, usize)> = self.pages.iter().map(|(&n, p)| (near(&p.bounds), n)).collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let wanted: Vec<usize> = order.into_iter().take(self.slot_page.len()).map(|(_, n)| n).collect();
        let incoming: Vec<usize> = wanted.iter().copied().filter(|&p| !self.slot_page.contains(&Some(p))).collect();
        let mut reads = Vec::new();
        for page in incoming {
            let slot = (0..self.slot_page.len()).find(|&s| self.slot_page[s].is_none_or(|p| !wanted.contains(&p))).expect("a slot not wanted");
            if let Some(out) = self.slot_page[slot].take() {
                self.page_slot.remove(&out);
                for &(e, _) in self.pages.get(&out).map_or(&[][..], |p| &p.instances[..]) {
                    if let Ok(mut entity) = world.get_entity_mut(e) {
                        entity.insert(bevy::mesh::MeshTag::new(0));
                    }
                }
            }
            self.slot_page[slot] = Some(page);
            let p = &self.pages[&page];
            reads.push((page, slot, self.file_of(page), p.at, p.lengths, p.cells));
            moved_any = true;
        }
        if !reads.is_empty() {
            let (send, receive) = std::sync::mpsc::channel();
            let (layout, bc6h, device) = (self.slots, self.bc6h, device.clone());
            std::thread::spawn(move || {
                for (page, slot, file, at, lengths, cells) in reads {
                    let mut k = 0;
                    let staged = regions(file.as_deref(), at, lengths, cells, slot, layout).map(|part| {
                        k += 1;
                        stage(&device, part, k == 1 && bc6h)
                    });
                    if send.send((page, slot, staged)).is_err() {
                        return;
                    }
                }
            });
            self.reading = Some(receive);
        }
        moved_any
    }

    /// Every page on its way read and put in now (a view waiting for its cells); whether any wait for their images on the GPU.
    pub fn settle(&mut self, world: &mut World, render: &World, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if let Some(receive) = self.reading.take() {
            self.arrived.extend(receive.iter());
        }
        self.put_in_arrived(world, render, device, queue, true);
        !self.arrived.is_empty()
    }

    /// Whether pages are being read or wait to be put in.
    pub fn busy(&self) -> bool {
        self.reading.is_some() || !self.arrived.is_empty()
    }

    /// The pool made again with `cells` cells a slot (blank, same handle), every slot emptied to be read in again.
    fn grow(&mut self, world: &mut World, cells: u32) {
        let was = self.slots.cells();
        self.slots = Slots::new(self.slots.size, cells);
        tracing::info!(cells_per_slot = self.slots.cells(), was, "the bake's slots' pool made larger for a page that needs it");
        let _ = world.resource_mut::<Assets<Image>>().insert(self.pool.id(), pool_image(&self.slots));
        for slot in 0..self.slot_page.len() {
            if let Some(out) = self.slot_page[slot].take() {
                self.page_slot.remove(&out);
                for &(e, _) in self.pages.get(&out).map_or(&[][..], |p| &p.instances[..]) {
                    if let Ok(mut entity) = world.get_entity_mut(e) {
                        entity.insert(bevy::mesh::MeshTag::new(0));
                    }
                }
            }
        }
        self.reading = None;
        self.arrived.clear();
        self.changed = true;
    }

    /// The pages read off disk into their slots, `upload_piece` bytes a frame (all with `all`), their instances retagged.
    fn put_in_arrived(&mut self, world: &mut World, render: &World, device: &wgpu::Device, queue: &wgpu::Queue, all: bool) -> bool {
        if let Some(receive) = &self.reading {
            loop {
                match receive.try_recv() {
                    Ok(one) => self.arrived.push_back(one),
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        self.reading = None;
                        break;
                    }
                }
            }
        }
        if self.arrived.is_empty() {
            return false;
        }
        let Some(images) = render.get_resource::<bevy::render::render_asset::RenderAssets<bevy::render::texture::GpuImage>>() else { return false };
        let (Some(atlas), Some(pool), Some(grid)) = (images.get(&self.atlas), images.get(&self.pool), images.get(&self.grid)) else { return false };
        // The pool made again larger is not on the GPU until its next frame.
        if pool.texture_descriptor.size.height != self.slots.pool_size().1.max(1) {
            return false;
        }
        let textures = [atlas.texture.clone(), pool.texture.clone(), grid.texture.clone()];
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("usdcam page stream") });
        let mut put = 0;
        while all || put < self.upload_piece {
            let Some((page, slot, parts)) = self.arrived.pop_front() else { break };
            if self.slot_page[slot] != Some(page) || !self.pages.contains_key(&page) {
                continue;
            }
            put += parts.iter().map(|part| part.buffer.size() as usize).sum::<usize>();
            for (texture, part) in textures.iter().zip(&parts) {
                encoder.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo { buffer: &part.buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(part.row_bytes), rows_per_image: Some(part.rows) } },
                    wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d { x: part.x, y: part.y, z: 0 }, aspect: wgpu::TextureAspect::All },
                    wgpu::Extent3d { width: part.w, height: part.h, depth_or_array_layers: 1 },
                );
            }
            self.page_slot.insert(page, slot);
            for &(e, rest) in &self.pages[&page].instances {
                if let Ok(mut entity) = world.get_entity_mut(e) {
                    entity.insert(bevy::mesh::MeshTag::new(self.slots.tag(slot, rest)));
                }
            }
        }
        queue.submit([encoder.finish()]);
        true
    }
}

/// A region's bytes into a new mapped buffer, each row padded to wgpu's copy alignment (BC6H rows are rows of blocks).
fn stage(device: &wgpu::Device, (x, y, w, h, bytes): Region, block: bool) -> Staged {
    let (row, rows) = if block { (w / 4 * 16, h / 4) } else { (w * 4, h) };
    let row_bytes = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some("usdcam page"), size: u64::from(row_bytes * rows.max(1)), usage: wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true });
    if let Ok(mut mapped) = buffer.slice(..).get_mapped_range_mut() {
        for r in 0..rows as usize {
            let from = &bytes[(r * row as usize).min(bytes.len())..((r + 1) * row as usize).min(bytes.len())];
            mapped.slice(r * row_bytes as usize..r * row_bytes as usize + from.len()).copy_from_slice(from);
        }
    }
    buffer.unmap();
    Staged { x, y, w, h, buffer, row_bytes, rows }
}

/// A page's light, pool and grid read off disk and placed for `slot` (empty when it cannot be read: the page goes dark).
fn regions(file: Option<&std::fs::File>, at: u64, lengths: [u64; 3], cells: u32, slot: usize, slots: Slots) -> [Region; 3] {
    let [light, mut grid, page_pool] = read_page(file, at, lengths).unwrap_or_else(|error| {
        tracing::warn!(%error, "a streamed bake page could not be read");
        [Vec::new(), Vec::new(), Vec::new()]
    });
    let (sx, sy) = (slot as u32 % slots.across, slot as u32 / slots.across);
    let tile = crate::world::SLOT_TILE;
    let pool_across = crate::world::SLOT_POOL_ACROSS;
    let (column, row) = slots.block(slot);
    // The page's cell numbers (stored plus one, 0 none), as the slot's block of the pool numbers them.
    let numbered = |c: u32| (row + c / slots.wide) * pool_across + column + c % slots.wide;
    for entry in grid.chunks_exact_mut(4) {
        let cell = u16::from_le_bytes([entry[0], entry[1]]);
        if cell != 0 {
            entry[..2].copy_from_slice(&((numbered(u32::from(cell) - 1) + 1) as u16).to_le_bytes());
        }
    }
    // Its pool cells (a row of `SLOT_POOL_ACROSS` in the page) moved into the block's rows of `wide`.
    let (block_w, block_h) = (slots.wide * tile, slots.high * tile);
    let mut pool = vec![0u8; (block_w * block_h * 4) as usize];
    let page_row = (pool_across * tile * 4) as usize;
    for c in 0..cells.min(slots.cells()) {
        let (from_x, from_y) = ((c % pool_across * tile) as usize * 4, (c / pool_across * tile) as usize);
        let (to_x, to_y) = ((c % slots.wide * tile) as usize * 4, (c / slots.wide * tile) as usize);
        for r in 0..tile as usize {
            let from = (from_y + r) * page_row + from_x;
            let Some(src) = page_pool.get(from..from + tile as usize * 4) else { break };
            let to = (to_y + r) * block_w as usize * 4 + to_x;
            pool[to..to + tile as usize * 4].copy_from_slice(src);
        }
    }
    let tiles = slots.size / tile;
    [
        (sx * slots.size, sy * slots.size, slots.size, slots.size, light),
        (column * tile, row * tile, block_w, block_h, pool),
        (2 * sx * tiles, sy * tiles, 2 * tiles, tiles, grid),
    ]
}

/// A page's light, grid and pool from the pages file, read at their offsets (threads share the one handle).
fn read_page(file: Option<&std::fs::File>, at: u64, lengths: [u64; 3]) -> std::io::Result<[Vec<u8>; 3]> {
    let file = file.ok_or(std::io::ErrorKind::NotFound)?;
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    let mut offset = at;
    for (bytes, &length) in out.iter_mut().zip(&lengths) {
        bytes.resize(length as usize, 0);
        #[cfg(unix)]
        std::os::unix::fs::FileExt::read_exact_at(file, bytes, offset)?;
        #[cfg(windows)]
        {
            let mut done = 0;
            while done < bytes.len() {
                let n = std::os::windows::fs::FileExt::seek_read(file, &mut bytes[done..], offset + done as u64)?;
                if n == 0 {
                    return Err(std::io::ErrorKind::UnexpectedEof.into());
                }
                done += n;
            }
        }
        offset += length;
    }
    Ok(out)
}

/// Writes `bytes` (rows `w` texels wide; BC6H rows of blocks for a block-compressed image) into `image` at `x`, `y`.
fn write_cpu(image: &mut Image, x: u32, y: u32, w: u32, h: u32, bytes: &[u8]) {
    let width = image.texture_descriptor.size.width;
    let block = image.texture_descriptor.format.is_compressed();
    let Some(data) = image.data.as_mut() else { return };
    if block {
        let (row_bytes, image_row) = ((w / 4 * 16) as usize, (width / 4 * 16) as usize);
        for r in 0..(h / 4) as usize {
            let at = (y / 4) as usize * image_row + r * image_row + (x / 4 * 16) as usize;
            data[at..at + row_bytes].copy_from_slice(&bytes[r * row_bytes..(r + 1) * row_bytes]);
        }
    } else {
        let (row_bytes, image_row) = ((w * 4) as usize, (width * 4) as usize);
        for r in 0..h as usize {
            let at = (y as usize + r) * image_row + (x * 4) as usize;
            data[at..at + row_bytes].copy_from_slice(&bytes[r * row_bytes..(r + 1) * row_bytes]);
        }
    }
}
