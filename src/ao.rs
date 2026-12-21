//! Ambient occlusion as the stage's RenderSettings ask for it, drawn by Bevy's screen-space ambient occlusion (its
//! ambient and environment light only; direct light is untouched).

/// How much ambient light each pixel loses to what is near it, as the stage's RenderSettings say.
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Occlusion {
    /// How much of the ambient a fully occluded pixel loses (0: off).
    pub strength: f32,
    /// How far around a pixel occluders count, meters.
    pub radius: f32,
    /// How much of the ambient a pixel loses with something straight above it (0: off).
    pub contact: f32,
    /// How far up that ray looks, meters.
    pub contact_distance: f32,
}

impl Occlusion {
    pub fn on(&self) -> bool {
        self.strength > 0.0 || self.contact > 0.0
    }
}
