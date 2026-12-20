//! usdcam's Gaussian splat clouds (`Scene.splats`) drawn by bevy_gaussian_splatting 9.0.1.
//!
//! The plugin's own .ply loader is not used: it puts three of the 45 `f_rest` coefficients in the wrong channel (it divides by 16, not 15) and clamps each log-scale to its splat's mean ± 4. usdcam reads the splats itself (`usdcam::splat`) and hands them over as a `PlanarGaussian3d`.
//!
//! `add` puts the plugin in an app; `spawn` adds the clouds and makes the given cameras its cameras. What the plugin needs around it:
//! - `SortConfig { period_ms: 0 }`: it re-sorts a camera at most once a second otherwise.
//! - a `SortTrigger` seeded with each camera's position: its first sort is from (0, 0, 0) and it re-sorts only when a camera moves, so a still camera keeps a wrong order.
//! - `Camera.order` running 0..N-1 over the `GaussianCamera`s: the plugin indexes its per-camera sort buffers by it.

use bevy::prelude::*;
use bevy_gaussian_splatting::{
    gaussian::f32::{PositionVisibility, Rotation, ScaleOpacity},
    gaussian::settings::GaussianColorSpace,
    sort::SortTrigger,
    CloudSettings, Gaussian3d, GaussianCamera, PlanarGaussian3d, PlanarGaussian3dHandle, SphericalHarmonicCoefficients,
};

/// One cloud's splats (3DGS's: linear scales and opacities, unit quaternions w first, coefficient-major RGB harmonics) as the plugin's, padded to a multiple of 32 (as its loaders pad) with transparent copies of the first.
pub fn planar(splats: &usdcam::Splats) -> PlanarGaussian3d {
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
pub fn add(app: &mut App) {
    app.add_plugins(bevy_gaussian_splatting::GaussianSplattingPlugin);
    app.insert_resource(bevy_gaussian_splatting::sort::SortConfig { period_ms: 0 });
}

/// An entity per splat cloud, placed by its prim's world transform, and `cameras` made the plugin's cameras. Their colors are taken as sRGB and blended in the camera's linear light (before its tone curve), like any other surface. Each camera's `Camera.order` must be its index among the `GaussianCamera`s (0..N-1).
pub fn spawn(world: &mut World, scene: &usdcam::Scene, cameras: &[Entity]) {
    for cloud in scene.splats.iter().filter(|c| !c.splats.is_empty()) {
        let handle = world.resource_mut::<Assets<PlanarGaussian3d>>().add(planar(&cloud.splats));
        world.spawn((
            PlanarGaussian3dHandle(handle),
            CloudSettings {
                color_space: GaussianColorSpace::SrgbRec709Display,
                // The plugin's opacity-adaptive quad shrinks the splat's falloff with it (its OBB path assumes 3 sigma); a fixed 3-sigma quad keeps the falloff right.
                opacity_adaptive_radius: false,
                ..default()
            },
            Transform::from_matrix(Mat4::from_cols_array(&cloud.transform.to_cols_array())),
        ));
    }
    if scene.splats.is_empty() {
        return;
    }
    for &camera in cameras {
        let order = world.get::<Camera>(camera).map_or(0, |c| c.order.max(0) as usize);
        let eye = world.get::<Transform>(camera).map_or(Vec3::ZERO, |t| t.translation);
        world.entity_mut(camera).insert((GaussianCamera::default(), sort_trigger(order, eye)));
    }
}

/// A sort trigger for the `GaussianCamera` whose `Camera.order` is `order`, from where it is: the plugin's own first sort is from (0, 0, 0), and it re-sorts only when the camera moves.
fn sort_trigger(order: usize, eye: Vec3) -> SortTrigger {
    SortTrigger { camera_index: order, needs_sort: true, last_camera_position: eye.into(), last_sort_time: None }
}
