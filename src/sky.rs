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

//! The dome as a cubemap, one image for both Bevy's skybox and its generated environment light.

use bevy::{
    asset::RenderAssetUsages,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension},
};

use crate::scene::Scene;

/// The textured dome as cubemaps (half floats, linear, in usdcam's radiance units): its latlong texture above the
/// horizon (looked up as usdcam 0.1's sky pass did, Hydra Storm's latlong through the dome's world-to-dome rotation),
/// and below it, when the look layer gives `groundAlbedo`, a ground of that albedo lit by the sky's cosine-weighted
/// mean, in place of the texture's lower half (often a bright band added to carry ambient light, which shiny
/// surfaces would otherwise reflect). None without a textured dome.
/// Also the texture's mean radiance over the whole sphere (each row weighted by the solid angle it spans), the uniform
/// ambient usdcam 0.1 lit every surface with.
pub(crate) fn cubemap(world: &mut World, texture: Option<&SkyTexture>) -> Option<Dome> {
    let texture = texture?;
    let look = |d: Vec3| texture.look(d);
    // A face as many texels across as the latlong has per quarter turn.
    let size = (texture.width / 4).clamp(16, 1024);
    let (sky, reflected) = match texture.ground {
        Some(ground) => rayon::join(|| cube(size, &look, None), || cube(size, &look, Some(ground))),
        None => {
            let sky = cube(size, &look, None);
            (sky.clone(), sky)
        }
    };
    let mut images = world.resource_mut::<Assets<Image>>();
    Some(Dome { sky: images.add(sky), reflected: images.add(reflected), mean: texture.mean })
}

/// The dome's texture as radiance by direction (its RenderSettings' ground below the horizon when it names one),
/// and its mean over the sphere.
pub(crate) struct SkyTexture {
    image: image::Rgb32FImage,
    width: u32,
    rotation: Mat3,
    radiance: Vec3,
    /// What lights a downward face: a ground of the look's albedo under this sky.
    pub ground: Option<Vec3>,
    pub mean: Vec3,
}

impl SkyTexture {
    /// The stage's dome texture, None without a textured dome or when it does not open.
    pub(crate) fn open(scene: &Scene) -> Option<SkyTexture> {
        let dome = scene.dome.as_ref()?;
        let (file, dome_from_world) = dome.texture.as_ref()?;
        let image = match image::open(file) {
            Ok(img) => img.to_rgb32f(),
            Err(e) => {
                tracing::warn!(file, %e, "the dome's texture does not open; its radiance alone lights the stage");
                return None;
            }
        };
        let (w, h) = image.dimensions();
        let mut texture = SkyTexture {
            image,
            width: w,
            rotation: Mat3::from_cols_array(&dome_from_world.to_cols_array()),
            radiance: Vec3::from_array(dome.radiance.to_array()),
            ground: None,
            mean: Vec3::ZERO,
        };
        let mut sphere = Vec3::ZERO;
        let mut solid = 0.0;
        for y in 0..h {
            let weight = ((y as f32 + 0.5) / h as f32 * std::f32::consts::PI).sin();
            for x in 0..w {
                let p = texture.image.get_pixel(x, y);
                sphere += Vec3::new(p[0], p[1], p[2]) * weight;
            }
            solid += weight * w as f32;
        }
        texture.mean = texture.radiance * sphere / solid.max(1e-6);
        let albedo = scene.grade.ground_albedo.map(|a| Vec3::from_array(a.to_array()));
        texture.ground = albedo.map(|albedo| {
            // The sky's cosine-weighted mean over the upper hemisphere (what lights a ground facing up), on a grid fine
            // enough for the texture's own resolution.
            let (rings, around) = ((h / 4).max(16), (w / 4).max(32));
            let (mut sum, mut weight) = (Vec3::ZERO, 0.0);
            for j in 0..rings {
                for i in 0..around {
                    let theta = (j as f32 + 0.5) / rings as f32 * std::f32::consts::FRAC_PI_2;
                    let phi = (i as f32 + 0.5) / around as f32 * std::f32::consts::TAU;
                    let d = Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos());
                    let wgt = theta.cos() * theta.sin();
                    sum += texture.look(d) * wgt;
                    weight += wgt;
                }
            }
            albedo * sum / weight.max(1e-6)
        });
        Some(texture)
    }

    /// The texture's radiance from direction `d` (z up).
    pub(crate) fn look(&self, d: Vec3) -> Vec3 {
        let (w, h) = self.image.dimensions();
        let v = self.rotation * d;
        let u = (v.z.atan2(v.x) + 0.5 * std::f32::consts::PI) / std::f32::consts::TAU;
        let t = v.y.clamp(-1.0, 1.0).acos() / std::f32::consts::PI;
        let (x, y) = ((u.rem_euclid(1.0) * w as f32) as u32 % w, ((t * h as f32) as u32).min(h - 1));
        let p = self.image.get_pixel(x, y);
        self.radiance * Vec3::new(p[0], p[1], p[2])
    }

    /// What surfaces see from `d`: the texture, or the ground below the horizon when the look names one.
    pub(crate) fn reflected(&self, d: Vec3) -> Vec3 {
        match self.ground {
            Some(g) if d.z < 0.0 => g,
            _ => self.look(d),
        }
    }
}

/// The skybox (the texture all round) and what surfaces reflect (the ground below the horizon when there is one), and the texture's mean radiance over the sphere.
pub(crate) struct Dome {
    pub sky: Handle<Image>,
    pub reflected: Handle<Image>,
    pub mean: Vec3,
}

/// A cubemap of `look` (a direction's radiance), with `ground` below the horizon when given.
fn cube(size: u32, look: &(dyn Fn(Vec3) -> Vec3 + Sync), ground: Option<Vec3>) -> Image {
    // wgpu's cube faces: +X, -X, +Y, -Y, +Z, -Z, each seen from the centre with its own (u, v) axes. Bevy's world is y up; the stage's z is.
    let faces: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::NEG_Z, Vec3::NEG_Y),
        (Vec3::NEG_X, Vec3::Z, Vec3::NEG_Y),
        (Vec3::Y, Vec3::X, Vec3::Z),
        (Vec3::NEG_Y, Vec3::X, Vec3::NEG_Z),
        (Vec3::Z, Vec3::X, Vec3::NEG_Y),
        (Vec3::NEG_Z, Vec3::NEG_X, Vec3::NEG_Y),
    ];
    // Each face's rows on their own threads, joined in order.
    use rayon::prelude::*;
    let rows: Vec<((Vec3, Vec3, Vec3), u32)> = faces.iter().flat_map(|&f| (0..size).map(move |y| (f, y))).collect();
    let data: Vec<u8> = rows
        .into_par_iter()
        .flat_map_iter(|((forward, right, down), y)| {
            let mut data = Vec::with_capacity(size as usize * 8);
            for x in 0..size {
                let (s, t) = ((x as f32 + 0.5) / size as f32 * 2.0 - 1.0, (y as f32 + 0.5) / size as f32 * 2.0 - 1.0);
                // Bevy samples its cubemaps left-handed (z negated); the world's frame is the stage's (usdcam poses Bevy's camera in it directly).
                let cube = (forward + right * s + down * t).normalize();
                let d = Vec3::new(cube.x, cube.y, -cube.z);
                let c = match ground {
                    Some(g) if d.z < 0.0 => g,
                    _ => look(d),
                };
                for v in [c.x, c.y, c.z, 1.0] {
                    data.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                }
            }
            data
        })
        .collect();
    let mut cube = Image::new(
        Extent3d { width: size, height: size, depth_or_array_layers: 6 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::RENDER_WORLD,
    );
    cube.texture_view_descriptor = Some(TextureViewDescriptor { dimension: Some(TextureViewDimension::Cube), ..default() });
    cube
}
