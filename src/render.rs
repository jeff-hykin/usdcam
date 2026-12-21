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

//! A camera's frames drawn offscreen by a headless Bevy app (Metal, Vulkan, DX12, GL): the stage as Bevy entities
//! (`world`), each camera Bevy's HDR camera into a target of its own, then usdcam's tone curve, lens resample, YUV
//! and readback on the same GPU (`output`). The app runs one update per frame, synchronously: no pipelined render
//! thread, every frame drawn from the poses set before it.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, MutexGuard};

use bevy::{
    asset::AssetPath,
    pbr::{generate::RenderEnvironmentMap, ExtendedMaterial, MaterialExtension},
    render::render_resource::AsBindGroup,
    shader::ShaderRef,
    app::{AppLabel, PluginsState, SubApps, TerminalCtrlCHandlerPlugin},
    camera::{CameraProjection, Exposure, Hdr, ManualTextureViewHandle, RenderTarget},
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    light::{EnvironmentMapLight, GeneratedEnvironmentMapLight, Skybox},
    log::LogPlugin,
    math::Vec3A,
    prelude::*,
    render::{
        pipelined_rendering::PipelinedRenderingPlugin,
        render_asset::RenderAssets,
        render_resource::{CachedPipelineState, PipelineCache},
        renderer::{RenderAdapterInfo, RenderDevice, RenderQueue},
        settings::WgpuSettings,
        texture::{GpuImage, ManualTextureView, ManualTextureViews},
        RenderApp, RenderPlugin,
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use glam::{Mat3, Mat4, Vec3};

use crate::lut::Agx;
use crate::output::Output;
use crate::scene::{Scene, Style};

/// How a camera draws.
#[derive(Clone, Debug)]
pub struct Options {
    /// The pinhole it draws through (a lens's distortion is the caller's: see `Camera`).
    pub lens: crate::lens::Pinhole,
    /// Nothing nearer the lens than this, meters.
    pub near: f32,
    pub shadows: bool,
    /// Texels on a side of the sun's shadow map (each of Bevy's cascades).
    pub shadow_size: u32,
    /// Multisamples a pixel (1 or 4).
    pub samples: u32,
    /// The tone curve: "agx", "neutral", "linear", "none" ("filmic" is shown without one), None: the raw clipped light MuJoCo writes.
    pub tone_map: Option<String>,
    /// MuJoCo's headlight; None: on only when the stage brings no lights.
    pub headlight: Option<bool>,
    /// The stage's lamps (RectLight, DiskLight, SphereLight) light it.
    pub lamps: bool,
    /// The stage's grade: AgX look contrast and saturation, and a vignette.
    pub grade: crate::scene::Grade,
    pub style: Style,
    /// Leave out what is outside the view (Bevy always does: kept for the API).
    pub cull: bool,
    /// The image handed back: packed RGB, or YUV 4:2:0 converted on the GPU for a video encoder.
    pub format: Format,
    /// A lod group is drawn a level coarser each time its bounding sphere's size on screen halves below this many pixels (0: always the most detailed).
    pub lod_pixels: f32,
    /// How far past a threshold (a share of it) a group's size must go before its level changes, so it does not flicker.
    pub lod_hysteresis: f32,
    /// A distorted lens: the image handed back is resampled on the GPU from `lens` (the larger pinhole drawn) through this.
    pub remap: Option<std::sync::Arc<crate::lens::Remap>>,
}

/// The image a renderer hands back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Format {
    /// Packed 8-bit sRGB, 3 bytes a pixel.
    #[default]
    Rgb,
    /// Planar 4:2:0 YUV (I420: Y, then U, then V), BT.601 limited range, converted on the GPU; even width and height.
    I420,
    /// 4:2:0 YUV with interleaved chroma (NV12: Y, then UV pairs), as hardware video encoders take it.
    Nv12,
}

/// A material as it goes on an entity: Bevy's standard one, or with the mesh's baked occlusion (`shaders/baked_ao.wesl`).
#[derive(Clone)]
pub(crate) enum MaterialHandle {
    Standard(Handle<StandardMaterial>),
    Baked(Handle<ExtendedMaterial<StandardMaterial, BakedOcclusion>>),
}

impl MaterialHandle {
    pub(crate) fn new(world: &mut World, material: StandardMaterial, baked: bool) -> MaterialHandle {
        if baked {
            let extended = ExtendedMaterial { base: material, extension: BakedOcclusion {} };
            MaterialHandle::Baked(world.resource_mut::<Assets<ExtendedMaterial<StandardMaterial, BakedOcclusion>>>().add(extended))
        } else {
            MaterialHandle::Standard(world.resource_mut::<Assets<StandardMaterial>>().add(material))
        }
    }

    pub(crate) fn insert(&self, entity: &mut EntityWorldMut) {
        match self {
            MaterialHandle::Standard(h) => entity.insert(MeshMaterial3d(h.clone())),
            MaterialHandle::Baked(h) => entity.insert(MeshMaterial3d(h.clone())),
        };
    }
}

/// A mesh's `primvars:ao` (its second uv set's x) on the ambient and environment light.
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone, Default)]
pub(crate) struct BakedOcclusion {}

impl MaterialExtension for BakedOcclusion {
    fn fragment_shader() -> ShaderRef {
        ShaderRef::Path(AssetPath::from_path_buf(bevy::asset::embedded_path!("shaders/baked_ao.wesl")).with_source("embedded"))
    }

    fn deferred_fragment_shader() -> ShaderRef {
        Self::fragment_shader()
    }
}

/// An OpenCV pinhole (any principal point, fx and fy apart) as Bevy's projection: usdcam's reversed-depth, far-less
/// matrix, which is the form Bevy's own perspective takes.
#[derive(Clone, Debug)]
struct PinholeProjection {
    lens: crate::lens::Pinhole,
    near: f32,
}

impl CameraProjection for PinholeProjection {
    fn get_clip_from_view(&self) -> bevy::math::Mat4 {
        bevy::math::Mat4::from_cols_array(&self.lens.projection(self.near).to_cols_array())
    }

    fn get_clip_from_view_for_sub(&self, _sub_view: &bevy::camera::SubCameraView) -> bevy::math::Mat4 {
        self.get_clip_from_view()
    }

    fn update(&mut self, _width: f32, _height: f32) {}

    fn far(&self) -> f32 {
        f32::MAX
    }

    fn get_frustum_corners(&self, z_near: f32, z_far: f32) -> [Vec3A; 8] {
        // The view's corners at depths z_near and z_far (both negative: Bevy looks down -z), from the pixel grid's edges.
        let p = &self.lens;
        let (w, h) = (p.width as f32, p.height as f32);
        // Pixel edges in OpenCV's frame (centres at integers): -0.5 and size - 0.5.
        let x = |u: f32| (u - 0.5 - p.cx) / p.fx;
        let y = |v: f32| -(v - 0.5 - p.cy) / p.fy;
        let corners = [(w, h), (w, 0.0), (0.0, 0.0), (0.0, h)];
        let at = |z: f32, (u, v): (f32, f32)| Vec3A::new(x(u) * z.abs(), y(v) * z.abs(), z);
        let mut out = [Vec3A::ZERO; 8];
        for (i, c) in corners.into_iter().enumerate() {
            out[i] = at(z_near, c);
            out[4 + i] = at(z_far, c);
        }
        out
    }
}

/// The Bevy app a stage is drawn in, shared by every camera made on it.
pub(crate) struct Engine {
    apps: SubApps,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: wgpu::AdapterInfo,
    built: crate::world::Built,
    /// Each camera's entity, by its index.
    cameras: Vec<Entity>,
    splats: bool,
    /// The lod rule's focal length (the first camera's), threshold and hysteresis.
    lod: (f32, f32, f32),
    environment: Environment,
}

/// Where the sky's environment map is in being made (see `Engine::settle_environment`).
#[derive(Clone, Copy)]
enum Environment {
    Generating,
    Swapped { uniform: AssetId<Image>, present: bool },
    Done,
}

/// The tracing subscriber, Ctrl-C handler, window loop and render thread are the host's or not wanted: Bevy's own are left out.
fn headless() -> Result<SubApps, String> {
    let mut app = App::new();
    let backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() })
            .set(RenderPlugin {
                render_creation: WgpuSettings {
                    backends: Some(backends),
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..default()
                }
                .into(),
                synchronous_pipeline_compilation: true,
                ..default()
            })
            .disable::<WinitPlugin>()
            .disable::<LogPlugin>()
            .disable::<TerminalCtrlCHandlerPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    );
    bevy::asset::embedded_asset!(app, "shaders/baked_ao.wesl");
    app.add_plugins(MaterialPlugin::<ExtendedMaterial<StandardMaterial, BakedOcclusion>>::default());
    crate::gaussians::add(&mut app);
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    if app.get_sub_app(RenderApp).is_none() {
        return Err("no GPU adapter: Bevy's renderer did not start".into());
    }
    Ok(std::mem::take(app.sub_apps_mut()))
}

impl Engine {
    fn new(scene: &Scene, moving: &BTreeSet<usize>, hidden: &BTreeSet<usize>, options: &Options) -> Result<Engine, String> {
        let mut apps = headless()?;
        let render = apps.sub_apps.get(&RenderApp.intern()).ok_or("no render app")?.world();
        let device = render.resource::<RenderDevice>().wgpu_device().clone();
        let queue: wgpu::Queue = (**render.resource::<RenderQueue>()).clone();
        let adapter: wgpu::AdapterInfo = (**render.resource::<RenderAdapterInfo>()).clone();
        let world = apps.main.world_mut();
        let built = crate::world::build(world, scene, moving, hidden, options);
        let splats = crate::gaussians::spawn(world, scene);
        tracing::info!(adapter = %adapter.name, backend = ?adapter.backend, parts = scene.parts.len(), placed = scene.placements.len(), lamps = scene.lamps.len(), "camera renderer ready");
        Ok(Engine { apps, device, queue, adapter, built, cameras: Vec::new(), splats, lod: (options.lens.fy, options.lod_pixels, options.lod_hysteresis), environment: Environment::Generating })
    }

    /// A camera drawing into `output`'s light target as `options` say; its index.
    fn add_camera(&mut self, output: &Output, options: &Options, scene: &Scene) -> usize {
        let index = self.cameras.len();
        let world = self.apps.main.world_mut();
        let handle = ManualTextureViewHandle(index as u32);
        let size = UVec2::new(options.lens.width, options.lens.height);
        world.resource_mut::<ManualTextureViews>().insert(
            handle,
            ManualTextureView {
                texture_view: output.light.create_view(&Default::default()).into(),
                size,
                view_format: crate::output::LIGHT,
            },
        );
        let clear = self.built.clear;
        let mut camera = world.spawn((
            Camera3d::default(),
            RenderTarget::TextureView(handle),
            Projection::custom(PinholeProjection { lens: options.lens, near: options.near }),
            Hdr,
            // usdcam's own tone curve and grade follow (output.rs); Bevy hands over linear light.
            Tonemapping::None,
            DebandDither::Disabled,
            // Bevy's exposure is 1 / (1.2 2^ev100): 1 here, usdcam's light as it is.
            Exposure { ev100: -(1.2f32.log2()) },
            Camera {
                // The splat plugin indexes its per-camera sort buffers by order.
                order: index as isize,
                is_active: false,
                clear_color: ClearColorConfig::Custom(Color::linear_rgb(clear.x, clear.y, clear.z)),
                ..default()
            },
            if options.samples > 1 { Msaa::Sample4 } else { Msaa::Off },
            Transform::IDENTITY,
        ));
        if let Some(sky) = &self.built.sky {
            self.environment = Environment::Generating;
            camera.insert((
                Skybox { image: Some(sky.clone()), brightness: 1.0, ..default() },
                GeneratedEnvironmentMapLight { environment_map: sky.clone(), intensity: 1.0, ..default() },
            ));
        }
        let entity = camera.id();
        if self.splats {
            crate::gaussians::camera(world, entity, index, scene);
        }
        self.cameras.push(entity);
        index
    }

    /// Draw cameras `views` (index, eye, optical axes) with the moving bodies at `poses`, one Bevy update; the
    /// others stay idle.
    fn update(&mut self, views: &[(usize, Vec3, Mat3)], poses: &HashMap<usize, Mat4>) {
        let world = self.apps.main.world_mut();
        for (index, &entity) in self.cameras.iter().enumerate() {
            let view = views.iter().find(|v| v.0 == index);
            if let Some(mut camera) = world.get_mut::<Camera>(entity) {
                camera.is_active = view.is_some();
            }
            if let Some(&(_, eye, optical)) = view {
                if let Some(mut t) = world.get_mut::<Transform>(entity) {
                    *t = camera_transform(eye, optical);
                }
            }
        }
        for c in &self.built.carried {
            let pose = poses.get(&c.body).copied().unwrap_or(Mat4::IDENTITY);
            if let Some(mut t) = world.get_mut::<Transform>(c.entity) {
                let placed = Transform::from_matrix(crate::world::mat4(pose) * c.local);
                if *t != placed {
                    *t = placed;
                }
            }
        }
        // Each lod group's level, from the first camera (usdcam 0.1 chose per view; cameras drawn together share an eye in a rig).
        if let Some(&(_, eye, _)) = views.first() {
            let (focal, threshold, slack) = self.lod;
            for g in &mut self.built.lods {
                let center = match g.body.and_then(|b| poses.get(&b)) {
                    Some(pose) => pose.transform_point3(g.center),
                    None => g.center,
                };
                let level = g.choose(center, eye, focal, threshold, slack);
                if g.level != Some(level) {
                    for (k, entities) in g.entities.iter().enumerate() {
                        let shown = if k == usize::from(level) { Visibility::Inherited } else { Visibility::Hidden };
                        for &e in entities {
                            if let Some(mut v) = world.get_mut::<Visibility>(e) {
                                *v = shown;
                            }
                        }
                    }
                    g.level = Some(level);
                }
            }
        }
        // MuJoCo's headlight shines along the (first) camera's view.
        if let (Some(light), Some(&(_, _, optical))) = (self.built.headlight, views.first()) {
            if let Some(mut t) = world.get_mut::<Transform>(light) {
                let forward = bevy::math::Vec3::from_array(optical.z_axis.to_array());
                *t = Transform::IDENTITY.looking_to(forward, if forward.z.abs() > 0.99 { bevy::math::Vec3::Y } else { bevy::math::Vec3::Z });
            }
        }
        self.apps.update();
        // A frame drawn before every pipeline it needs exists (a shader still loading, a pipeline still compiling)
        // leaves things out, and one drawn before its environment map was made whole lights it otherwise: draw it
        // again until neither is so.
        for _ in 0..MAX_REDRAWS {
            let settling = self.settle_environment();
            if !settling && !self.waiting() {
                return;
            }
            self.apps.update();
        }
        tracing::warn!("pipelines still waiting after {MAX_REDRAWS} redraws of a frame");
    }

    /// The environment map's progress, after an update: once Bevy has filtered it (its reflections), its diffuse
    /// light is made the uniform ambient (as usdcam 0.1 lit a surface) and it is not filtered again every frame; the
    /// frame is drawn again until the frame drawn had that ambient in place. Whether to draw again.
    fn settle_environment(&mut self) -> bool {
        let render = self.apps.sub_apps.get_mut(&RenderApp.intern()).map(|r| r.world_mut());
        let Some(render) = render else { return false };
        match self.environment {
            Environment::Done => false,
            Environment::Generating => {
                let filtered = render.query::<&RenderEnvironmentMap>().iter(render).next().is_some();
                if !filtered {
                    // Nothing to filter (no sky) or not yet: only a camera with a sky waits for it.
                    return self.built.sky.is_some() && self.cameras_with_sky();
                }
                let a = self.built.ambient;
                let world = self.apps.main.world_mut();
                let uniform = EnvironmentMapLight::solid_color(&mut world.resource_mut::<Assets<Image>>(), Color::linear_rgb(a.x, a.y, a.z)).diffuse_map;
                let filtered: Vec<Entity> = world.query_filtered::<Entity, With<GeneratedEnvironmentMapLight>>().iter(world).collect();
                for e in filtered {
                    let mut entity = world.entity_mut(e);
                    entity.remove::<GeneratedEnvironmentMapLight>();
                    if let Some(mut light) = entity.get_mut::<EnvironmentMapLight>() {
                        light.diffuse_map = uniform.clone();
                    }
                }
                self.environment = Environment::Swapped { uniform: uniform.id(), present: false };
                true
            }
            Environment::Swapped { uniform, present } => {
                // Bevy reads a light's images before it prepares new ones: the frame after the image is on the GPU has it.
                if present {
                    self.environment = Environment::Done;
                    return false;
                }
                let now = render.resource::<RenderAssets<GpuImage>>().get(uniform).is_some();
                self.environment = Environment::Swapped { uniform, present: now };
                true
            }
        }
    }

    /// Whether any active camera has the sky's environment map still to filter.
    fn cameras_with_sky(&mut self) -> bool {
        let world = self.apps.main.world_mut();
        world.query::<(&Camera, &GeneratedEnvironmentMapLight)>().iter(world).any(|(c, _)| c.is_active)
    }

    /// Whether any of Bevy's pipelines is queued or compiling.
    fn waiting(&self) -> bool {
        self.apps
            .sub_apps
            .get(&RenderApp.intern())
            .and_then(|r| r.world().get_resource::<PipelineCache>())
            .is_some_and(|cache| cache.pipelines().any(|p| matches!(p.state, CachedPipelineState::Queued | CachedPipelineState::Creating(_))))
    }
}

/// How many times a frame is drawn again while its pipelines are still being made before it is handed back as it is (a shader that never loads).
const MAX_REDRAWS: usize = 1000;

/// A camera pose (eye, optical axes: x right, y down, z forward) as a Bevy transform (it looks down -z, y up).
fn camera_transform(eye: Vec3, optical: Mat3) -> Transform {
    let v = |v: Vec3| bevy::math::Vec3::from_array(v.to_array());
    Transform::from_matrix(bevy::math::Mat4::from_cols(
        v(optical.x_axis).extend(0.0),
        (-v(optical.y_axis)).extend(0.0),
        (-v(optical.z_axis)).extend(0.0),
        v(eye).extend(1.0),
    ))
}

fn locked(engine: &Mutex<Engine>) -> MutexGuard<'_, Engine> {
    engine.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// One camera on a stage drawn by Bevy, and what it hands back.
pub struct Renderer {
    engine: Arc<Mutex<Engine>>,
    camera: usize,
    output: Output,
    /// The readback buffer of the frame `render_into` started last.
    pending: Option<usize>,
    pub adapter: wgpu::AdapterInfo,
}

impl Renderer {
    /// A renderer of `scene` without the parts of `hidden` bodies, `moving` bodies posed each frame.
    pub fn new(
        scene: &Scene,
        moving: &BTreeSet<usize>,
        hidden: &BTreeSet<usize>,
        agx: &Agx,
        options: Options,
    ) -> Result<Renderer, String> {
        let engine = Arc::new(Mutex::new(Engine::new(scene, moving, hidden, &options)?));
        Renderer::on(engine, scene, agx, &options)
    }

    fn on(engine: Arc<Mutex<Engine>>, scene: &Scene, agx: &Agx, options: &Options) -> Result<Renderer, String> {
        let (output, camera, adapter) = {
            let mut e = locked(&engine);
            let output = Output::new(&e.device, &e.queue, agx, options)?;
            let camera = e.add_camera(&output, options, scene);
            (output, camera, e.adapter.clone())
        };
        Ok(Renderer { engine, camera, output, pending: None, adapter })
    }

    /// Another view of the same scene in the same Bevy app: its own lens, target and readback; the scene's entities, meshes, textures and materials shared with this one.
    pub fn view(&self, scene: &Scene, agx: &Agx, options: Options) -> Result<Renderer, String> {
        Renderer::on(Arc::clone(&self.engine), scene, agx, &options)
    }

    /// One frame (rows top down) seen from `eye` with the camera's optical axes `optical` (columns x right, y down, z forward in the world), each moving body at `poses` (its world-from-body, by body).
    pub fn render(&mut self, eye: Vec3, optical: Mat3, poses: &HashMap<usize, Mat4>) -> Result<Vec<u8>, String> {
        let at = Renderer::submit(&mut [&mut *self], &[(eye, optical)], poses)?[0];
        let mut rgb = Vec::new();
        self.collect(at, &mut rgb)?;
        Ok(rgb)
    }

    /// Streaming: draw this pose and hand back the frame drawn on the call before (false on the first call, `rgb` untouched), so the GPU draws one frame while the caller handles the last. `rgb` is reused.
    pub fn render_into(&mut self, eye: Vec3, optical: Mat3, poses: &HashMap<usize, Mat4>, rgb: &mut Vec<u8>) -> Result<bool, String> {
        let at = Renderer::submit(&mut [&mut *self], &[(eye, optical)], poses)?[0];
        let Some(last) = self.pending.replace(at) else {
            return Ok(false);
        };
        self.collect(last, rgb)?;
        Ok(true)
    }

    /// The last frame `render_into` started, waited for (true when there was one).
    pub fn flush_into(&mut self, rgb: &mut Vec<u8>) -> Result<bool, String> {
        let Some(last) = self.pending.take() else {
            return Ok(false);
        };
        self.collect(last, rgb)?;
        Ok(true)
    }

    /// Draw `renderers` (all on one engine) from `views` in one Bevy update and one submit of their outputs; each one's readback buffer index.
    pub(crate) fn submit(renderers: &mut [&mut Renderer], views: &[(Vec3, Mat3)], poses: &HashMap<usize, Mat4>) -> Result<Vec<usize>, String> {
        let Some(first) = renderers.first() else {
            return Ok(Vec::new());
        };
        let engine = Arc::clone(&first.engine);
        if renderers.iter().any(|r| !Arc::ptr_eq(&r.engine, &engine)) {
            return Err("cameras drawn together must share a stage: make them with `another`".into());
        }
        let mut e = locked(&engine);
        let cameras: Vec<(usize, Vec3, Mat3)> = renderers.iter().zip(views).map(|(r, &(eye, optical))| (r.camera, eye, optical)).collect();
        e.update(&cameras, poses);
        let mut encoder = e.device.create_command_encoder(&Default::default());
        let at: Vec<usize> = renderers.iter_mut().map(|r| r.output.encode(&e.queue, &mut encoder)).collect();
        let index = e.queue.submit([encoder.finish()]);
        for (r, &at) in renderers.iter_mut().zip(&at) {
            r.output.submitted(at, index.clone());
        }
        Ok(at)
    }

    /// Wait for readback buffer `at`'s frame and copy it into `out`.
    pub(crate) fn collect(&mut self, at: usize, out: &mut Vec<u8>) -> Result<(), String> {
        let device = locked(&self.engine).device.clone();
        self.output.wait(&device, at)?;
        self.output.take(at, out)
    }

    /// The image handed back, width and height.
    pub fn size(&self) -> (u32, u32) {
        self.output.size
    }
}
