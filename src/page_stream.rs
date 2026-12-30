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
        pages.push(Page { at, lengths, bounds, instances: Vec::new() });
        let total: u64 = lengths.iter().sum();
        input.seek(std::io::SeekFrom::Current(total as i64)).ok()?;
        at += total;
    }
    Some(pages)
}

pub(crate) struct PageStreamer {
    pub pages: Vec<Page>,
    /// The pages file their bytes are read from, held open (the cache may evict it meanwhile).
    file: Option<std::sync::Arc<std::fs::File>>,
    /// The page each GPU slot holds or is reading in, and each page's slot once it is in.
    slot_page: Vec<Option<usize>>,
    page_slot: Vec<Option<usize>>,
    /// Pages being read off disk (`reads`), each sent as (page, slot, regions) when ready; None when idle.
    reading: Option<std::sync::mpsc::Receiver<(usize, usize, [Staged; 3])>>,
    /// Pages read but not yet put in, and the bytes a frame puts in (`look::Memory::upload_piece_megabytes`; one
    /// page at least): a slot's worth of pages arriving at once would stall a frame.
    arrived: std::collections::VecDeque<(usize, usize, [Staged; 3])>,
    pub upload_piece: usize,
    /// A page's texels on a side, whether its light is BC6H, and pool cells a slot owns.
    size: u32,
    bc6h: bool,
    cells_per_slot: u32,
    pub atlas: Handle<Image>,
    pub pool: Handle<Image>,
    pub grid: Handle<Image>,
    /// Where the eyes were when the slots were last chosen.
    judged: Vec<glam::Vec3>,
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

/// Slots across the atlas (and down): `bake::MAX_PAGES` of them.
pub(crate) const ACROSS: u32 = 4;

impl PageStreamer {
    /// Every page's data, its first `MAX_PAGES` in the slots to start (`atlas`, `pool`, `grid` the images, made
    /// here, sized for all the slots).
    pub fn new(file: std::path::PathBuf, pages: Vec<Page>, size: u32, bc6h: bool) -> (PageStreamer, Image, Image, Image) {
        let slots = (ACROSS * ACROSS) as usize;
        let pool_across = crate::world::SLOT_POOL_ACROSS;
        let tile = crate::world::SLOT_TILE;
        // A slot's cells: the most any page needs, in whole rows of the pool.
        let most = pages.iter().map(|p| (p.lengths[2] / u64::from(tile * tile * 4)) as u32).max().unwrap_or(1).max(1);
        let cells_per_slot = most.div_ceil(pool_across) * pool_across;
        let width = ACROSS * size;
        let light_bytes = |w: u32, h: u32| if bc6h { (w / 4 * h / 4 * 16) as usize } else { (w * h * 4) as usize };
        let mut atlas = Image::new_uninit(
            bevy::render::render_resource::Extent3d { width, height: width, depth_or_array_layers: 1 },
            bevy::render::render_resource::TextureDimension::D2,
            if bc6h { bevy::render::render_resource::TextureFormat::Bc6hRgbUfloat } else { bevy::render::render_resource::TextureFormat::Rgb9e5Ufloat },
            bevy::asset::RenderAssetUsages::RENDER_WORLD,
        );
        atlas.data = Some(vec![0; light_bytes(width, width)]);
        atlas.sampler = bevy::image::ImageSampler::linear();
        let pool_width = pool_across * tile;
        let pool_rows = cells_per_slot / pool_across * slots as u32 * tile;
        let tiles = width / tile;
        let rgba8 = |w: u32, h: u32| {
            let mut image = Image::new(
                bevy::render::render_resource::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                bevy::render::render_resource::TextureDimension::D2,
                vec![0; (w * h * 4) as usize],
                bevy::render::render_resource::TextureFormat::Rgba8Unorm,
                bevy::asset::RenderAssetUsages::RENDER_WORLD,
            );
            image.sampler = bevy::image::ImageSampler::nearest();
            image
        };
        let (mut pool, mut grid) = (rgba8(pool_width, pool_rows.max(1)), rgba8(2 * tiles, tiles));
        let mut streamer = PageStreamer {
            file: std::fs::File::open(&file).ok().map(std::sync::Arc::new),
            reading: None,
            arrived: std::collections::VecDeque::new(),
            upload_piece: usize::MAX,
            slot_page: vec![None; slots],
            page_slot: vec![None; pages.len()],
            pages,
            size,
            bc6h,
            cells_per_slot,
            atlas: Handle::default(),
            pool: Handle::default(),
            grid: Handle::default(),
            judged: Vec::new(),
        };
        for page in 0..streamer.pages.len().min(slots) {
            let [light, pool_part, grid_part] = streamer.regions(page, page);
            for (image, (x, y, w, h, bytes)) in [(&mut atlas, light), (&mut pool, pool_part), (&mut grid, grid_part)] {
                write_cpu(image, x, y, w, h, &bytes);
            }
            streamer.slot_page[page] = Some(page);
            streamer.page_slot[page] = Some(page);
        }
        (streamer, atlas, pool, grid)
    }

    /// The tag an instance on `page` has now: in its slot, or lit live while its page is out.
    pub fn tag(&self, page: usize, rest: u32) -> u32 {
        match self.page_slot[page] {
            Some(slot) => crate::render::BAKED_TAG | slot as u32 | rest,
            None => 0,
        }
    }

    fn regions(&self, page: usize, slot: usize) -> [Region; 3] {
        let p = &self.pages[page];
        regions(self.file.as_deref(), p.at, p.lengths, slot, self.size, self.cells_per_slot)
    }

    /// The `MAX_PAGES` pages nearest the eyes into the slots (those already in kept), once an eye has moved an
    /// eighth of the smallest page's ground: the pages going out retagged lit live at once, those coming in read off
    /// disk on a thread and put in as they arrive (a frame never waits on the disk); while any are still on their
    /// way, the slots are not chosen again. Whether any page moved.
    pub fn update(&mut self, world: &mut World, render: &World, device: &wgpu::Device, queue: &wgpu::Queue, eyes: &[glam::Vec3]) -> bool {
        let mut moved_any = self.put_in_arrived(world, render, device, queue);
        if self.reading.is_some() || !self.arrived.is_empty() || eyes.is_empty() {
            return moved_any;
        }
        let rejudge = self.pages.iter().map(|p| (p.bounds[2] - p.bounds[0]).min(p.bounds[3] - p.bounds[1])).fold(f32::INFINITY, f32::min).max(1.0) / 8.0;
        let moved = eyes.len() != self.judged.len() || eyes.iter().zip(&self.judged).any(|(a, b)| a.distance(*b) > rejudge);
        if !moved {
            return moved_any;
        }
        self.judged = eyes.to_vec();
        let near = |b: &[f32; 4]| eyes.iter().map(|e| glam::Vec2::new(e.x.clamp(b[0], b[2]), e.y.clamp(b[1], b[3])).distance(e.truncate())).fold(f32::INFINITY, f32::min);
        let mut order: Vec<usize> = (0..self.pages.len()).collect();
        order.sort_by(|&a, &b| near(&self.pages[a].bounds).total_cmp(&near(&self.pages[b].bounds)));
        let wanted: Vec<usize> = order.into_iter().take(self.slot_page.len()).collect();
        let incoming: Vec<usize> = wanted.iter().copied().filter(|&p| !self.slot_page.contains(&Some(p))).collect();
        let mut reads = Vec::new();
        for page in incoming {
            let slot = (0..self.slot_page.len()).find(|&s| self.slot_page[s].is_none_or(|p| !wanted.contains(&p))).expect("a slot not wanted");
            if let Some(out) = self.slot_page[slot].take() {
                self.page_slot[out] = None;
                for &(e, _) in &self.pages[out].instances {
                    if let Ok(mut entity) = world.get_entity_mut(e) {
                        entity.insert(bevy::mesh::MeshTag::new(0));
                    }
                }
            }
            self.slot_page[slot] = Some(page);
            reads.push((page, slot, self.pages[page].at, self.pages[page].lengths));
            moved_any = true;
        }
        if !reads.is_empty() {
            let (send, receive) = std::sync::mpsc::channel();
            let (file, size, cells, bc6h, device) = (self.file.clone(), self.size, self.cells_per_slot, self.bc6h, device.clone());
            std::thread::spawn(move || {
                for (page, slot, at, lengths) in reads {
                    let mut k = 0;
                    let staged = regions(file.as_deref(), at, lengths, slot, size, cells).map(|part| {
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

    /// The pages read off disk, into their slots (unless the slot has been given another page) up to `upload_piece`
    /// bytes a frame, their instances retagged; done reading once the thread has sent its last.
    fn put_in_arrived(&mut self, world: &mut World, render: &World, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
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
        let textures = [atlas.texture.clone(), pool.texture.clone(), grid.texture.clone()];
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("usdcam page stream") });
        let mut put = 0;

        while put < self.upload_piece {
            let Some((page, slot, parts)) = self.arrived.pop_front() else { break };
            if self.slot_page[slot] != Some(page) {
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
            self.page_slot[page] = Some(slot);
            for &(e, rest) in &self.pages[page].instances {
                if let Ok(mut entity) = world.get_entity_mut(e) {
                    entity.insert(bevy::mesh::MeshTag::new(crate::render::BAKED_TAG | slot as u32 | rest));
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

/// Where a page (its bytes `lengths` long from `at` in the pages file) goes into `slot` in the atlas, the pool and
/// the grid; read off disk (empty when it cannot be read: the page goes dark, it does not stop the camera).
fn regions(file: Option<&std::fs::File>, at: u64, lengths: [u64; 3], slot: usize, size: u32, cells_per_slot: u32) -> [Region; 3] {
    let [light, mut grid, mut pool] = read_page(file, at, lengths).unwrap_or_else(|error| {
        tracing::warn!(%error, "a streamed bake page could not be read");
        [Vec::new(), Vec::new(), Vec::new()]
    });
    let (sx, sy) = (slot as u32 % ACROSS, slot as u32 / ACROSS);
    let tile = crate::world::SLOT_TILE;
    let pool_across = crate::world::SLOT_POOL_ACROSS;
    // The page's cell numbers, offset to its slot's cells (stored plus one, 0 none).
    let first = slot as u32 * cells_per_slot;
    for entry in grid.chunks_exact_mut(4) {
        let cell = u16::from_le_bytes([entry[0], entry[1]]);
        if cell != 0 {
            entry[..2].copy_from_slice(&((u32::from(cell) + first) as u16).to_le_bytes());
        }
    }
    let tiles = size / tile;
    let pool_rows = cells_per_slot / pool_across * tile;
    pool.resize((pool_across * tile * pool_rows * 4) as usize, 0);
    [
        (sx * size, sy * size, size, size, light),
        (0, slot as u32 * pool_rows, pool_across * tile, pool_rows, pool),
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
