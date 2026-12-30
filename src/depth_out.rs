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

//! A camera's depth in meters along the optical axis per pixel (0 where nothing is), from Bevy's depth buffer once
//! its main pass is drawn, for depth of field (`look::Focus`). Its projection
//! is infinite and reversed (`lens::Pinhole::projection`), so the buffer holds near / depth.

use bevy::prelude::*;
use bevy::render::{
    extract_component::{ExtractComponent, ExtractComponentPlugin},
    camera::ExtractedCamera,
    renderer::{RenderContext, RenderDevice, ViewQuery},
    view::ViewDepthStencilTexture,
    RenderApp, RenderStartup,
};

/// On a camera: where its depth in meters goes (an R32Float texture its target's size), and its near plane.
#[derive(Component, Clone, ExtractComponent)]
#[extract_app(RenderApp)]
pub(crate) struct DepthTarget {
    pub view: wgpu::TextureView,
    pub near: f32,
}

pub(crate) struct DepthOutPlugin;

impl Plugin for DepthOutPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ExtractComponentPlugin::<DepthTarget>::default());
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else { return };
        render_app.add_systems(RenderStartup, init_pipelines).add_systems(
            bevy::core_pipeline::schedule::Core3d,
            depth_out.in_set(bevy::core_pipeline::Core3dSystems::EarlyPostProcess),
        );
    }
}

const SHADER: &str = r#"
struct Near { near: f32, _a: f32, _b: f32, _c: f32 };
@group(0) @binding(1) var<uniform> near: Near;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

fn meters(d: f32) -> f32 {
    return select(near.near / d, 0.0, d <= 0.0);
}
"#;

const SINGLE: &str = r#"
@group(0) @binding(0) var depth: texture_depth_2d;
@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(meters(textureLoad(depth, vec2<i32>(p.xy), 0)), 0.0, 0.0, 1.0);
}
"#;

// Multisampled: the nearest of the pixel's samples (a depth camera reports the surface in front at an edge).
const MULTI: &str = r#"
@group(0) @binding(0) var depth: texture_depth_multisampled_2d;
@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    var d = 0.0;
    for (var s = 0; s < i32(textureNumSamples(depth)); s++) {
        d = max(d, textureLoad(depth, vec2<i32>(p.xy), s));
    }
    return vec4<f32>(meters(d), 0.0, 0.0, 1.0);
}
"#;

#[derive(Resource)]
struct DepthPipelines {
    /// One sample a pixel, and multisampled.
    single: (wgpu::RenderPipeline, wgpu::BindGroupLayout),
    multi: (wgpu::RenderPipeline, wgpu::BindGroupLayout),
}

fn init_pipelines(mut commands: Commands, device: Res<RenderDevice>) {
    let device = device.wgpu_device();
    let make = |source: &str, multisampled: bool| {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("usdcam depth"), source: wgpu::ShaderSource::Wgsl(format!("{SHADER}{source}").into()) });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("usdcam depth"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("usdcam depth"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("usdcam depth"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::TextureFormat::R32Float.into())] }),
            multiview_mask: None,
            cache: None,
        });
        (pipeline, layout)
    };
    commands.insert_resource(DepthPipelines { single: make(SINGLE, false), multi: make(MULTI, true) });
}

/// The current view's depth buffer, in meters, into its `DepthTarget`.
fn depth_out(view: ViewQuery<(&ViewDepthStencilTexture, &DepthTarget, &ExtractedCamera)>, pipelines: Res<DepthPipelines>, device: Res<RenderDevice>, mut ctx: RenderContext) {
    let (depth, target, camera) = view.into_inner();
    let texture: &wgpu::Texture = depth.texture();
    let (pipeline, layout) = if texture.sample_count() > 1 { &pipelines.multi } else { &pipelines.single };
    let device = device.wgpu_device();
    let near = wgpu::util::DeviceExt::create_buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor { label: Some("usdcam depth near"), contents: bytemuck::cast_slice(&[target.near, 0.0, 0.0, 0.0]), usage: wgpu::BufferUsages::UNIFORM },
    );
    let depth_view = texture.create_view(&wgpu::TextureViewDescriptor { aspect: wgpu::TextureAspect::DepthOnly, ..Default::default() });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("usdcam depth"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&depth_view) },
            wgpu::BindGroupEntry { binding: 1, resource: near.as_entire_binding() },
        ],
    });
    let encoder: &mut wgpu::CommandEncoder = ctx.command_encoder();
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("usdcam depth"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &target.view,
            depth_slice: None,
            resolve_target: None,
            // A wide fisheye's faces each write their part (`camera.viewport`); every pixel is some face's each frame.
            ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    if let Some(v) = &camera.viewport {
        pass.set_viewport(v.physical_position.x as f32, v.physical_position.y as f32, v.physical_size.x as f32, v.physical_size.y as f32, 0.0, 1.0);
    }
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &bind, &[]);
    pass.draw(0..3, 0..1);
}
