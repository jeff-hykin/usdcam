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

//! The bake's texels lit on the GPU (`bake::Settings::gpu`), as Unity's and Unreal's GPU lightmappers light theirs:
//! `bake::texel_light` ray for ray in a compute shader (`shaders/bake.wgsl`), with hardware ray queries against still
//! geometry two levels deep as `occluders` holds it (a BLAS a mesh, a TLAS of its placements). Its own device, made
//! for the bake and let go after it; None where the GPU has no ray queries (the CPU lights the texels then).

use wgpu::util::DeviceExt;

use crate::bake::{Light, Settings, MAX_SLOTS};

/// A texel to light, as the shader reads it.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuJob {
    pub point: [f32; 3],
    pub texel: f32,
    pub normal: [f32; 3],
    pub lamp_offset: u32,
    pub face: [f32; 3],
    pub lamp_count: u32,
    pub seed: [u32; 2],
    pub pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuLit {
    light: [f32; 3],
    pad: f32,
    slots: [u32; 2],
    pad2: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    sky_rays: u32,
    bounce_rays: u32,
    second_bounce_rays: u32,
    bounces: u32,
    slot_lamps: u32,
    lamp_count: u32,
    job_count: u32,
    row_threads: u32,
    job_base: u32,
    far: f32,
    bounce_clamp: f32,
    pad: u32,
    moon_way: [f32; 3],
    has_moon: u32,
    moon_irradiance: [f32; 3],
    lamp_near: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuLamp {
    position: [f32; 3],
    reach: f32,
    axis: [f32; 3],
    cone: f32,
    intensity: [f32; 3],
    softness: f32,
    omni: u32,
    pad: [u32; 3],
}

/// A material as rays meet it: its color as light bounces off it, and whether (and where) it lets light through.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuMaterial {
    pub albedo: [f32; 3],
    pub clear: u32,
    pub mask: i32,
    pub wrap: [u32; 2],
    pub has_st: u32,
    pub st0: [f32; 4],
    pub st1: [f32; 4],
    /// Alpha's scale and bias, the material's opacity, the threshold.
    pub alpha: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuPlaced {
    first_vertex: u32,
    material: u32,
}

/// The sky's radiance as the shader samples it: a latitude-longitude picture (z up) of `Light::sky`.
const SKY_SIZE: (u32, u32) = (1024, 512);

pub(crate) struct GpuBaker {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    /// Rays traced as they are (`probe`), for checking the GPU's hits against the CPU's.
    #[cfg_attr(not(test), allow(dead_code))]
    probe: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    tlas: wgpu::Tlas,
    // Kept alive while the TLAS points at them.
    _blases: Vec<wgpu::Blas>,
    positions: wgpu::Buffer,
    uvs: wgpu::Buffer,
    placed: wgpu::Buffer,
    materials: wgpu::Buffer,
    lamps: wgpu::Buffer,
    sky: wgpu::TextureView,
    sampler: wgpu::Sampler,
    masks: wgpu::TextureView,
    params: Params,
    /// Texels lit a submission (`Settings::gpu_texels_per_submit`): a long dispatch would trip a driver's watchdog.
    per_submit: u32,
}

/// What the GPU bake reads of the stage: the occluders' shapes (triangles in their own space, their texture
/// coordinates) and placements (shape, material, transform), the materials, the cut-out masks' alpha pictures.
pub(crate) struct Inputs<'a> {
    pub shapes: Vec<(&'a [obvhs::triangle::Triangle], &'a [[[f32; 2]; 3]])>,
    pub placements: Vec<(usize, usize, bevy::math::Affine3A)>,
    pub materials: Vec<GpuMaterial>,
    pub masks: Vec<&'a image::GrayImage>,
    /// Longer than any ray within the stage (rays to the sky end there).
    pub far: f32,
}

/// Whether a GPU here has ray queries (asked once a process).
pub(crate) fn available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        pollster::block_on(wgpu::Instance::default().request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }))
            .is_ok_and(|a| a.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY))
    })
}

/// The bake's device, queue and limits, made once a process for every bake (a device a bake stalled NVIDIA's driver).
fn device() -> Result<(wgpu::Device, wgpu::Queue, wgpu::Limits), String> {
    static DEVICE: std::sync::OnceLock<Result<(wgpu::Device, wgpu::Queue, wgpu::Limits), String>> = std::sync::OnceLock::new();
    DEVICE
        .get_or_init(|| {
            let instance = wgpu::Instance::default();
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }))
                .map_err(|e| format!("no GPU adapter: {e}"))?;
            if !adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
                return Err(format!("{} has no ray queries", adapter.get_info().name));
            }
            let limits = wgpu::Limits {
                max_storage_buffer_binding_size: adapter.limits().max_storage_buffer_binding_size,
                max_buffer_size: adapter.limits().max_buffer_size,
                max_texture_array_layers: adapter.limits().max_texture_array_layers,
                ..wgpu::Limits::default().using_acceleration_structure_values(adapter.limits())
            };
            let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("usdcam bake"),
                required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY,
                required_limits: limits.clone(),
                // SAFETY: ray queries are wgpu's experimental feature; the bake's shader is checked by naga as any other.
                experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
                ..Default::default()
            }))
            .map_err(|e| format!("no bake device: {e}"))?;
            // An error no scope takes (one bake's out of memory) is logged, not a panic of the thread baking.
            device.on_uncaptured_error(std::sync::Arc::new(|error: wgpu::Error| tracing::error!(%error, "the bake's GPU")));
            Ok((device, queue, limits))
        })
        .clone()
}

/// Whether `USDCAM_TEST_BAKE_OOM` asks the bake to fail as out of GPU memory at `at` ("build" or "light"), for tests.
fn out_of_memory_asked(at: &str) -> bool {
    std::env::var("USDCAM_TEST_BAKE_OOM").is_ok_and(|v| v == at)
}

/// A buffer holding `bytes`, written through the queue (`create_buffer_init` panics out of memory; this leaves it to the scope).
fn filled(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    let size = (bytes.len() as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT).max(wgpu::COPY_BUFFER_ALIGNMENT);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut padded = bytes.to_vec();
    padded.resize(size as usize, 0);
    queue.write_buffer(&buffer, 0, &padded);
    buffer
}

impl GpuBaker {
    /// The GPU bake for these occluders and this light, or why there is none (no adapter with ray queries, too many
    /// placements for its TLAS, too many cut-out masks).
    pub fn new(inputs: &Inputs, light: &Light, reaches: &[f32], settings: &Settings) -> Result<GpuBaker, String> {
        let (device, queue, limits) = device()?;
        // Out of GPU memory (a large map's cell and its neighbors beside the renderer's meshes): the bake goes to the CPU.
        let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        if inputs.placements.len() as u64 > u64::from(limits.max_tlas_instance_count).min(1 << 24) {
            return Err(format!("{} placements, past the TLAS's {}", inputs.placements.len(), limits.max_tlas_instance_count));
        }
        if inputs.masks.len() as u32 > limits.max_texture_array_layers {
            return Err(format!("{} cut-out masks, past the GPU's {} layers", inputs.masks.len(), limits.max_texture_array_layers));
        }
        // The shapes' vertices one after another (each shape's from its first), positions and texture coordinates.
        let mut first = Vec::with_capacity(inputs.shapes.len());
        let (mut positions, mut uvs): (Vec<[f32; 3]>, Vec<[f32; 2]>) = (Vec::new(), Vec::new());
        for (triangles, tuvs) in &inputs.shapes {
            first.push(positions.len() as u32);
            for (t, uv) in triangles.iter().zip(tuvs.iter()) {
                positions.extend([t.v0, t.v1, t.v2].map(|v| v.to_array()));
                uvs.extend(uv);
            }
        }
        let positions = filled(&device, &queue, "bake positions", bytemuck::cast_slice(&positions), wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::STORAGE);
        let uvs = filled(&device, &queue, "bake uvs", bytemuck::cast_slice(&uvs), wgpu::BufferUsages::STORAGE);
        // Indexed (0, 1, 2, ... from each shape's first vertex), as the ray query prototype that ran on Metal and
        // Vulkan built them.
        let most = inputs.shapes.iter().map(|(t, _)| 3 * t.len() as u32).max().unwrap_or(0);
        let indices: Vec<u32> = (0..most.max(3)).collect();
        let indices = filled(&device, &queue, "bake indices", bytemuck::cast_slice(&indices), wgpu::BufferUsages::BLAS_INPUT);
        // A shape any placement of which lets light through somewhere is tested hit by hit (not opaque).
        let mut see_through = vec![false; inputs.shapes.len()];
        for &(shape, material, _) in &inputs.placements {
            let m = &inputs.materials[material];
            see_through[shape] |= m.clear != 0 || m.mask >= 0;
        }
        let sizes: Vec<wgpu::BlasTriangleGeometrySizeDescriptor> = inputs
            .shapes
            .iter()
            .zip(&see_through)
            .map(|((triangles, _), &see)| wgpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: wgpu::VertexFormat::Float32x3,
                vertex_count: 3 * triangles.len() as u32,
                index_format: Some(wgpu::IndexFormat::Uint32),
                index_count: Some(3 * triangles.len() as u32),
                flags: if see { wgpu::AccelerationStructureGeometryFlags::empty() } else { wgpu::AccelerationStructureGeometryFlags::OPAQUE },
            })
            .collect();
        let blases: Vec<wgpu::Blas> = sizes
            .iter()
            .map(|size| {
                device.create_blas(
                    &wgpu::CreateBlasDescriptor { label: None, flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE, update_mode: wgpu::AccelerationStructureUpdateMode::Build },
                    wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
                )
            })
            .collect();
        // In encoders of a few hundred builds each (a street has tens of thousands of meshes).
        for start in (0..blases.len()).step_by(512) {
            let end = (start + 512).min(blases.len());
            let entries: Vec<wgpu::BlasBuildEntry> = (start..end)
                .map(|k| wgpu::BlasBuildEntry {
                    blas: &blases[k],
                    geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                        size: &sizes[k],
                        vertex_buffer: &positions,
                        first_vertex: first[k],
                        vertex_stride: 12,
                        index_buffer: Some(&indices),
                        first_index: Some(0),
                        transform_buffer: None,
                        transform_buffer_offset: None,
                    }]),
                })
                .collect();
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.build_acceleration_structures(entries.iter(), std::iter::empty());
            queue.submit([encoder.finish()]);
        }
        // Built before the TLAS that names them is: on Metal the TLAS otherwise met nothing.
        device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| e.to_string())?;
        let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("bake placements"),
            max_instances: inputs.placements.len().max(1) as u32,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        for (k, &(shape, _, to_world)) in inputs.placements.iter().enumerate() {
            let (m, t) = (to_world.matrix3, to_world.translation);
            let row = |r: usize| [m.x_axis[r], m.y_axis[r], m.z_axis[r], t[r]];
            let [a, b, c] = [row(0), row(1), row(2)];
            let transform = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], c[0], c[1], c[2], c[3]];
            tlas[k] = Some(wgpu::TlasInstance::new(&blases[shape], transform, k as u32, 0xFF));
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.build_acceleration_structures(std::iter::empty(), std::iter::once(&tlas));
        queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| e.to_string())?;
        let placed: Vec<GpuPlaced> = inputs.placements.iter().map(|&(shape, material, _)| GpuPlaced { first_vertex: first[shape], material: material as u32 }).collect();
        let storage = |label: &str, bytes: &[u8]| {
            // An empty storage binding is not allowed: one zeroed element stands in.
            let bytes = if bytes.is_empty() { &[0u8; 64][..] } else { bytes };
            filled(&device, &queue, label, bytes, wgpu::BufferUsages::STORAGE)
        };
        let placed = storage("bake placed", bytemuck::cast_slice(&placed));
        let materials = storage("bake materials", bytemuck::cast_slice(&inputs.materials));
        let lamp_list: Vec<GpuLamp> = light
            .lamps
            .iter()
            .zip(reaches)
            .map(|(l, &reach)| GpuLamp {
                position: l.position.to_array(),
                reach,
                axis: l.axis.normalize_or(glam::Vec3::NEG_Z).to_array(),
                cone: l.cone,
                intensity: l.intensity.to_array(),
                softness: l.softness,
                omni: u32::from(l.omni),
                pad: [0; 3],
            })
            .collect();
        let lamps = storage("bake lamps", bytemuck::cast_slice(&lamp_list));
        // The sky, sampled at each texel's direction.
        let (w, h) = SKY_SIZE;
        let sky_texels: Vec<[half::f16; 4]> = {
            use rayon::prelude::*;
            (0..w * h)
                .into_par_iter()
                .map(|k| {
                    let (u, v) = (((k % w) as f32 + 0.5) / w as f32, ((k / w) as f32 + 0.5) / h as f32);
                    let (phi, theta) = ((u - 0.5) * std::f32::consts::TAU, v * std::f32::consts::PI);
                    let dir = glam::Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos());
                    let c = (light.sky)(dir);
                    [c.x, c.y, c.z, 1.0].map(half::f16::from_f32)
                })
                .collect()
        };
        let sky = device
            .create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: Some("bake sky"),
                    size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                bytemuck::cast_slice(&sky_texels),
            )
            .create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        // The cut-out masks, each at the largest one's size (nearest texel, as the CPU bake reads them).
        let side = inputs.masks.iter().map(|m| m.width().max(m.height())).max().unwrap_or(1).clamp(1, limits.max_texture_dimension_2d);
        let mut layers: Vec<u8> = Vec::with_capacity((side * side) as usize * inputs.masks.len().max(1));
        for m in &inputs.masks {
            layers.extend_from_slice(&image::imageops::resize(*m, side, side, image::imageops::FilterType::Nearest));
        }
        if inputs.masks.is_empty() {
            layers.resize((side * side) as usize, 255);
        }
        let masks = device
            .create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: Some("bake masks"),
                    size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: inputs.masks.len().max(1) as u32 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &layers,
            )
            .create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        // The shader and pipeline checked: an error in either (a driver's limits) leaves the bake to the CPU.
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("bake"), source: wgpu::ShaderSource::Wgsl(include_str!("shaders/bake.wgsl").into()) });
        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bake"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::AccelerationStructure { vertex_return: false }, count: None },
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 7, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                storage_entry(10, true),
                storage_entry(11, true),
                storage_entry(12, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("bake"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bake"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("light_texels"),
            compilation_options: Default::default(),
            cache: None,
        });
        let probe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bake probe"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(format!("the bake's shader: {error}"));
        }
        let moon = light.moon.map(|(way, irradiance)| (way.normalize_or(glam::Vec3::NEG_Z), irradiance));
        let params = Params {
            sky_rays: settings.sky_rays.max(1),
            bounce_rays: settings.bounce_rays,
            second_bounce_rays: settings.second_bounce_rays,
            bounces: settings.bounces,
            slot_lamps: (settings.slot_lamps as usize).clamp(1, MAX_SLOTS) as u32,
            lamp_count: lamp_list.len() as u32,
            job_count: 0,
            row_threads: 0,
            job_base: 0,
            far: inputs.far,
            bounce_clamp: settings.bounce_clamp,
            pad: 0,
            moon_way: moon.map_or([0.0; 3], |m| m.0.to_array()),
            has_moon: u32::from(moon.is_some()),
            moon_irradiance: moon.map_or([0.0; 3], |m| m.1.to_array()),
            lamp_near: settings.lamp_near,
        };
        if let Some(error) = pollster::block_on(memory.pop()) {
            return Err(format!("the bake's acceleration structures: {error}"));
        }
        if out_of_memory_asked("build") {
            return Err("the bake's acceleration structures: out of GPU memory (USDCAM_TEST_BAKE_OOM)".into());
        }
        Ok(GpuBaker { device, queue, pipeline, probe, layout, tlas, _blases: blases, positions, uvs, placed, materials, lamps, sky, sampler, masks, params, per_submit: settings.gpu_texels_per_submit.max(1) })
    }

    /// `jobs` lit (their light and slots, as `bake::texel_light` gives them), `lamp_ids` the lamps their ranges name.
    pub fn light(&self, jobs: &[GpuJob], lamp_ids: &[u32]) -> Result<Vec<(glam::Vec3, [u8; 2 * MAX_SLOTS])>, String> {
        self.run(&self.pipeline, jobs, lamp_ids)
    }

    /// Rays' first solid hits (origin, direction, length each): the distance and the placement met, None for none.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn probe(&self, rays: &[(glam::Vec3, glam::Vec3, f32)]) -> Result<Vec<Option<(f32, u32)>>, String> {
        let jobs: Vec<GpuJob> = rays
            .iter()
            .map(|&(origin, dir, length)| GpuJob { point: origin.to_array(), texel: length, normal: dir.to_array(), ..bytemuck::Zeroable::zeroed() })
            .collect();
        Ok(self.run(&self.probe, &jobs, &[])?.into_iter().map(|(l, _)| (l.x >= 0.0).then_some((l.x, l.y as u32))).collect())
    }

    /// `run_jobs`, its batch left to the CPU when the GPU runs out of memory.
    fn run(&self, pipeline: &wgpu::ComputePipeline, jobs: &[GpuJob], lamp_ids: &[u32]) -> Result<Vec<(glam::Vec3, [u8; 2 * MAX_SLOTS])>, String> {
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let lit = self.run_jobs(pipeline, jobs, lamp_ids);
        match pollster::block_on(memory.pop()) {
            Some(error) => Err(format!("out of GPU memory: {error}")),
            None if out_of_memory_asked("light") => Err("out of GPU memory (USDCAM_TEST_BAKE_OOM)".into()),
            None => lit,
        }
    }

    fn run_jobs(&self, pipeline: &wgpu::ComputePipeline, jobs: &[GpuJob], lamp_ids: &[u32]) -> Result<Vec<(glam::Vec3, [u8; 2 * MAX_SLOTS])>, String> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        let job_buffer = filled(&self.device, &self.queue, "bake jobs", bytemuck::cast_slice(jobs), wgpu::BufferUsages::STORAGE);
        let ids: &[u32] = if lamp_ids.is_empty() { &[0] } else { lamp_ids };
        let id_buffer = filled(&self.device, &self.queue, "bake lamp ids", bytemuck::cast_slice(ids), wgpu::BufferUsages::STORAGE);
        let size = (jobs.len() * std::mem::size_of::<GpuLit>()) as u64;
        let out = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("bake lit"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("bake readback"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bake"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.tlas.as_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.positions.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.uvs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.placed.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.materials.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.lamps.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&self.sky) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&self.masks) },
                wgpu::BindGroupEntry { binding: 9, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: job_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: id_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: out.as_entire_binding() },
            ],
        });
        // A submission at a time, each waited for (its parameters written before it).
        let total = jobs.len() as u32;
        let mut base = 0u32;
        while base < total {
            let count = self.per_submit.min(total - base);
            let groups = count.div_ceil(64);
            let (gx, gy) = (groups.min(65535), groups.div_ceil(65535));
            let params = Params { job_count: base + count, row_threads: gx * 64, job_base: base, ..self.params };
            self.queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            let index = self.queue.submit([encoder.finish()]);
            self.device.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None }).map_err(|e| e.to_string())?;
            base += count;
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, size);
        let index = self.queue.submit([encoder.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None }).map_err(|e| e.to_string())?;
        let lit: Vec<(glam::Vec3, [u8; 2 * MAX_SLOTS])> = {
            let data = readback.slice(..).get_mapped_range().map_err(|e| e.to_string())?;
            bytemuck::cast_slice::<u8, GpuLit>(&data)
                .iter()
                .map(|l| {
                    let mut slots = [0u8; 2 * MAX_SLOTS];
                    slots[..4].copy_from_slice(&l.slots[0].to_le_bytes());
                    slots[4..].copy_from_slice(&l.slots[1].to_le_bytes());
                    (glam::Vec3::from_array(l.light), slots)
                })
                .collect()
        };
        readback.unmap();
        Ok(lit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Mesh, Part, Placement, Scene, Vertex};
    use glam::{Mat4, Vec3};

    fn quad(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> Vec<Vertex> {
        let n = (b - a).cross(c - a).normalize();
        [a, b, c, a, c, d].iter().map(|p| Vertex::new(*p, n, glam::Vec2::ZERO)).collect()
    }

    #[test]
    fn the_gpus_rays_meet_what_the_cpus_do() {
        if !available() {
            eprintln!("no GPU with ray queries: skipped");
            return;
        }
        let v = Vec3::new;
        let unit_box = [
            quad(v(0., 0., 1.), v(1., 0., 1.), v(1., 1., 1.), v(0., 1., 1.)),
            quad(v(0., 0., 0.), v(0., 1., 0.), v(1., 1., 0.), v(1., 0., 0.)),
            quad(v(0., 0., 0.), v(1., 0., 0.), v(1., 0., 1.), v(0., 0., 1.)),
            quad(v(1., 1., 0.), v(0., 1., 0.), v(0., 1., 1.), v(1., 1., 1.)),
            quad(v(1., 0., 0.), v(1., 1., 0.), v(1., 1., 1.), v(1., 0., 1.)),
            quad(v(0., 1., 0.), v(0., 0., 0.), v(0., 0., 1.), v(0., 1., 1.)),
        ]
        .concat();
        let ground = quad(v(-10., -10., 0.), v(10., -10., 0.), v(10., 10., 0.), v(-10., 10., 0.));
        let placed = |at: Vec3| Placement { mesh: 0, material: 0, body: None, transform: Mat4::from_scale_rotation_translation(Vec3::splat(2.0), Default::default(), at), lod: None, prim: String::new() };
        let scene = Scene {
            parts: vec![Part { body: None, material: 0, vertices: ground, prims: Vec::new(), lod: None }],
            meshes: vec![Mesh { vertices: unit_box, low: Vec3::ZERO, high: Vec3::ONE }],
            placements: vec![placed(v(4., -1., 0.)), placed(v(-6., 3., 1.))],
            shadowless: Default::default(),
            materials: Vec::new(),
            lods: Vec::new(),
            sun: None,
            fill_suns: Vec::new(),
            dome: None,
            lamps: Vec::new(),
            tone_map: None,
            scene_lamps: None,
            grade: Default::default(),
            bounds: (Vec3::splat(-10.), Vec3::splat(10.)),
            splats: Vec::new(),
            semantics: Default::default(),
        };
        let occluders = crate::occluders::Occluders::new(&scene, &|_| true);
        let (shapes, placements) = occluders.parts();
        let materials = vec![GpuMaterial { albedo: [1.0; 3], mask: -1, ..bytemuck::Zeroable::zeroed() }];
        let inputs = Inputs { shapes, placements, materials, masks: Vec::new(), far: 1000.0 };
        let sky = |_: Vec3| Vec3::ONE;
        let light = crate::bake::Light { lamps: &[], sky: &sky, moon: None };
        let gpu = GpuBaker::new(&inputs, &light, &[], &Default::default()).unwrap();
        // Rays from above and from the side at each box, and some that miss.
        let rays = [
            (v(5., 0., 10.), v(0., 0., -1.), 100.0),
            (v(-5., 4., 10.), v(0., 0., -1.), 100.0),
            (v(0., 0., 1.), v(1., 0., 0.), 100.0),
            (v(-20., 4., 2.), v(1., 0., 0.), 100.0),
            (v(0., 0., 5.), v(0., 0., 1.), 100.0),
            (v(5., 0., 10.), v(0., 0., -1.), 5.0),
        ];
        let solid = |_: usize, _: &[[f32; 2]; 3], _: &obvhs::triangle::Triangle, _: bevy::math::Vec3A| true;
        let gpu_hits = gpu.probe(&rays).unwrap();
        let mut agree = true;
        for (k, (&(origin, dir, length), got)) in rays.iter().zip(&gpu_hits).enumerate() {
            let ray = obvhs::ray::Ray::new(bevy::math::Vec3A::from_array(origin.to_array()), bevy::math::Vec3A::from_array(dir.to_array()), 0.0, length);
            let cpu = occluders.closest(ray, &solid).map(|h| h.t);
            eprintln!("ray {k}: cpu {cpu:?} gpu {got:?}");
            agree &= cpu.is_some() == got.is_some() && cpu.zip(*got).is_none_or(|(c, (g, _))| (c - g).abs() < 1e-3);
        }
        assert!(agree, "the GPU's hits differ from the CPU's");
    }
}
