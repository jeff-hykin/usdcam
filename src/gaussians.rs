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

//! The scene's Gaussian splat clouds (`Scene.splats`) drawn by bevy_gaussian_splatting.
//!
//! The plugin's own .ply loader is not used: it puts three of the 45 `f_rest` coefficients in the wrong channel (it
//! divides by 16, not 15) and clamps each log-scale to its splat's mean ± 4. usdcam reads the splats itself
//! (`crate::splat`) and hands them over as a `PlanarGaussian3d`. What the plugin needs around it:
//! - `SortConfig { period_ms: 0 }`: it re-sorts a camera at most once a second otherwise.
//! - a `SortTrigger` seeded with each camera's position: its first sort is from (0, 0, 0) and it re-sorts only when a camera moves, so a still camera keeps a wrong order.
//! - `Camera.order` running 0..N-1 over the `GaussianCamera`s: the plugin indexes its per-camera sort buffers by it.

use bevy::{camera::primitives::Aabb, camera::visibility::RenderLayers, prelude::*};
use bevy_gaussian_splatting::{
    gaussian::f32::{PositionVisibility, Rotation, ScaleOpacity},
    gaussian::settings::{GaussianColorSpace, RasterizeMode},
    sort::SortTrigger,
    CloudSettings, Gaussian3d, GaussianCamera, PlanarGaussian3d, PlanarGaussian3dHandle, SphericalHarmonicCoefficients,
};

use crate::scene::Scene;
use crate::splat::Splats;

/// One cloud's splats (3DGS's: linear scales and opacities, unit quaternions w first, coefficient-major RGB harmonics) as the plugin's, padded to a multiple of 32 (as its loaders pad) with transparent copies of the first.
pub fn planar(splats: &Splats) -> PlanarGaussian3d {
    let per = splats.coefficients();
    let count = splats.len();
    (0..count)
        .map(|i| {
            let mut harmonics = SphericalHarmonicCoefficients::default();
            // The plugin keeps degree 3's 16 coefficients, interleaved RGB; a lower degree leaves the rest 0.
            for (k, c) in splats.sh[i * per..(i + 1) * per].iter().enumerate().take(16) {
                for (channel, v) in c.iter().enumerate() {
                    harmonics.set(k * 3 + channel, *v);
                }
            }
            Gaussian3d {
                position_visibility: PositionVisibility { position: splats.positions[i], visibility: 1.0 },
                spherical_harmonic: harmonics,
                rotation: Rotation { rotation: splats.rotations[i] },
                scale_opacity: ScaleOpacity { scale: splats.scales[i], opacity: splats.opacities[i] },
            }
        })
        .chain(std::iter::repeat_n(
            Gaussian3d {
                position_visibility: PositionVisibility { position: splats.positions.first().copied().unwrap_or_default(), visibility: 1.0 },
                scale_opacity: ScaleOpacity { scale: [1e-3; 3], opacity: 0.0 },
                ..Gaussian3d::default()
            },
            (32 - count % 32) % 32,
        ))
        .collect::<Vec<_>>()
        .into()
}

/// The plugin, re-sorting every camera's splats on every frame it moves (it waits a second between sorts otherwise).
pub(crate) fn add(app: &mut App) {
    app.add_plugins(bevy_gaussian_splatting::GaussianSplattingPlugin);
    app.insert_resource(bevy_gaussian_splatting::sort::SortConfig { period_ms: 0 });
}

/// The render layer the splats' position pass is drawn on (the clouds again, seen by the depth camera alone).
pub(crate) const DEPTH_LAYER: usize = 1;

/// A cloud's twin in the position pass: its entity and the box its positions are encoded in (the plugin writes
/// `(world position - low) / size`, `low` and `size` the entity's Aabb, which this sets).
pub(crate) struct DepthCloud {
    pub entity: Entity,
    pub low: glam::Vec3,
    pub size: glam::Vec3,
}

/// `splats` lit as a surface of their color: each splat's color (sRGB) taken as its albedo, times `light` at its
/// position in the world (`transform` places the cloud), and written back as sRGB. The view-dependent harmonics
/// scale with the base color, so a splat keeps its sheen.
pub fn lit(splats: &Splats, transform: glam::Mat4, light: impl Fn(glam::Vec3) -> glam::Vec3) -> Splats {
    let to_linear = |c: f32| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    let to_srgb = |c: f32| if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    let per = splats.coefficients();
    let mut out = splats.clone();
    for i in 0..splats.len() {
        let e = light(transform.transform_point3(glam::Vec3::from(splats.positions[i])));
        let dc = splats.sh[i * per];
        for c in 0..3 {
            // The color seen from every way at once: 0.5 plus the constant harmonic.
            let base = (0.5 + crate::splat::SH_C0 * dc[c]).max(1e-4);
            let k = to_srgb(to_linear(base) * e[c]) / base;
            out.sh[i * per][c] = (k * base - 0.5) / crate::splat::SH_C0;
            for j in 1..per {
                out.sh[i * per + j][c] *= k;
            }
        }
    }
    out
}

/// An entity per splat cloud, placed by its prim's world transform, and its twin in the position pass. Their colors are lit by the stage's light at each splat (`light`, see `lit`), taken as sRGB and blended in the camera's linear light (before its tone curve), like any other surface.
pub(crate) fn spawn(world: &mut World, scene: &Scene, light: impl Fn(glam::Vec3) -> glam::Vec3) -> Vec<DepthCloud> {
    let mut twins = Vec::new();
    for cloud in scene.splats.iter().filter(|c| !c.splats.is_empty()) {
        let handle = world.resource_mut::<Assets<PlanarGaussian3d>>().add(planar(&lit(&cloud.splats, cloud.transform, &light)));
        let transform = Transform::from_matrix(Mat4::from_cols_array(&cloud.transform.to_cols_array()));
        let settings = CloudSettings {
            color_space: GaussianColorSpace::SrgbRec709Display,
            // The plugin's opacity-adaptive quad shrinks the splat's falloff with it (its OBB path assumes 3 sigma); a fixed 3-sigma quad keeps the falloff right.
            opacity_adaptive_radius: false,
            // The sort key is distance squared's float bits: 24 of them keep 15 bits of mantissa (a tenth of a
            // millimeter at 10 m), as good an order as 32, in three radix passes instead of four.
            radix_sort_depth_bits: bevy_gaussian_splatting::gaussian::settings::RadixSortDepthBits::Bits24,
            sort_mode: if std::env::var_os("USDCAM_DIAG_SPLAT_NOSORT").is_some() { bevy_gaussian_splatting::sort::SortMode::None } else { Default::default() },
            ..default()
        };
        world.spawn((PlanarGaussian3dHandle(handle.clone()), settings.clone(), transform));
        let (mut low, mut high) = (glam::Vec3::splat(f32::MAX), glam::Vec3::splat(f32::MIN));
        for p in &cloud.splats.positions {
            low = low.min(glam::Vec3::from(*p));
            high = high.max(glam::Vec3::from(*p));
        }
        // A flat cloud still spans a little in each axis, so its encoding divides by something.
        let size = (high - low).max(glam::Vec3::splat(1e-3));
        let entity = world
            .spawn((
                PlanarGaussian3dHandle(handle),
                CloudSettings { rasterize_mode: RasterizeMode::Position, ..settings },
                transform,
                RenderLayers::layer(DEPTH_LAYER),
                Aabb::from_min_max(Vec3::from_array(low.to_array()), Vec3::from_array((low + size).to_array())),
            ))
            .id();
        twins.push(DepthCloud { entity, low, size });
    }
    twins
}

/// Camera `entity` (its `Camera.order` is `index`) made the plugin's, its first sort from where it is.
pub(crate) fn camera(world: &mut World, entity: Entity, index: usize) {
    let eye = world.get::<Transform>(entity).map_or(Vec3::ZERO, |t| t.translation);
    world.entity_mut(entity).insert((
        GaussianCamera::default(),
        SortTrigger { camera_index: index, needs_sort: true, last_camera_position: eye.into(), last_sort_time: None },
    ));
}
