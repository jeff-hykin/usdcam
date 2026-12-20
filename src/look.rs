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

//! How a camera draws: shadows, multisampling, textures, the tone curve, the headlight and the lights' strengths.

use serde::{Deserialize, Serialize};

use crate::lens::Pinhole;
use crate::render::Options;
use crate::scene::{Scene, Style};

/// The tone curve a camera shows its light through.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ToneMap {
    /// The curve the stage's RenderSettings name, else the raw light clipped at 1 (as MuJoCo writes it).
    Stage,
    Agx,
    Neutral,
    Linear,
    None,
}

/// A light from the camera itself, as MuJoCo's headlight.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Headlight {
    On,
    Off,
    /// On only when the stage brings no lights of its own.
    Unlit,
}

/// How a camera draws.
#[derive(Debug, Clone, Serialize, Deserialize)]
/// Missing fields take their defaults.
#[serde(deny_unknown_fields, default)]
pub struct Look {
    pub shadows: bool,
    /// Texels on a side of the sun's shadow map.
    pub shadow_size: u32,
    /// Multisamples a pixel (1 or 4).
    pub samples: u32,
    pub textures: bool,
    pub tone_map: ToneMap,
    pub headlight: Headlight,
    /// Nothing nearer the lens than this, meters.
    pub near: f32,
    /// A sun (DistantLight) shines this many times its USD irradiance (4 matches Blender's renders of the same stage).
    pub sun_strength: f32,
    /// The stage's lamps (Rect/Disk/SphereLight) light it; None: as its RenderSettings say (`dimos:look:sceneLamps`), else off.
    pub scene_lamps: Option<bool>,
    /// A prim with a `lod` variant set is drawn a variant coarser each time its size on screen halves below this many pixels (0: always the most detailed).
    pub lod_pixels: f32,
    /// How far past a threshold, as a share of it, a prim's size must go before its variant changes.
    pub lod_hysteresis: f32,
}

impl Default for Look {
    fn default() -> Self {
        Look {
            shadows: true,
            shadow_size: 4096,
            samples: 4,
            textures: true,
            tone_map: ToneMap::Stage,
            headlight: Headlight::Unlit,
            near: 0.01,
            sun_strength: 4.0,
            scene_lamps: None,
            lod_pixels: 60.0,
            lod_hysteresis: 0.15,
        }
    }
}

impl Look {
    /// The renderer's options for drawing `scene` through `lens` with this look.
    pub fn options(&self, scene: &Scene, lens: Pinhole, style: &Style) -> Options {
        let tone_map = match self.tone_map {
            ToneMap::Stage => scene.tone_map.clone(),
            ToneMap::Agx => Some("agx".into()),
            ToneMap::Neutral => Some("neutral".into()),
            ToneMap::Linear => Some("linear".into()),
            ToneMap::None => Some("none".into()),
        };
        let headlight = match self.headlight {
            Headlight::On => Some(true),
            Headlight::Off => Some(false),
            Headlight::Unlit => None,
        };
        Options {
            lens,
            near: self.near,
            shadows: self.shadows,
            shadow_size: self.shadow_size,
            samples: self.samples,
            tone_map,
            headlight,
            lamps: self.scene_lamps.or(scene.scene_lamps).unwrap_or(false),
            grade: scene.grade,
            style: style.clone(),
            cull: true,
            format: crate::render::Format::Rgb,
            lod_pixels: self.lod_pixels,
            lod_hysteresis: self.lod_hysteresis,
            remap: None,
        }
    }
}
