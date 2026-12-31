//! Drawing at a time of the caller's choosing from the timestamped states a simulator publishes.
//!
//! Each moving thing, a body (`Kind::Body`, its id the body index `Renderer` poses) or a camera (`Kind::Camera`),
//! gets states through `Timeline::update`: a pose, its linear and angular velocity (world axes) and optionally its
//! accelerations, stamped with the simulator's time. Drawing at `now` asks each id's `Interpolator` (one for all, or
//! per kind, or per id) for its `Motion` at `now` from its `History` of recent states, then draws those poses. Each
//! id's last `Motion` (its velocity and acceleration as drawn) stays readable, for effects that need how things move.
//!
//! The built-in `Predictor` carries the last state forward (off, linear, quadratic or Hermite), the lead clamped and
//! optionally damped, and blends a new state's disagreement with the course drawn so far away over a share of the
//! measured simulator step.

use std::collections::{HashMap, VecDeque};
use std::ops::{Add, Mul};

use glam::{DQuat, DVec3, Mat3, Mat4};
use serde::{Deserialize, Serialize};

use crate::render::Renderer;
use crate::Pose;

/// What an id names: a camera, or a moving body (by the body index its parts are placed on).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Camera,
    Body,
}

/// A moving thing's state as the simulator sent it: pose and velocities in world axes, accelerations when it has them.
/// A camera's rotation turns its optical axes (x right, y down, z forward) into the world's, as `Pose::optical`;
/// a body's is its world-from-body rotation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct State {
    pub position: DVec3,
    pub rotation: DQuat,
    pub velocity: DVec3,
    /// World axes: a turn by ω·dt is applied on the left.
    pub angular_velocity: DVec3,
    pub acceleration: Option<DVec3>,
    pub angular_acceleration: Option<DVec3>,
}

impl State {
    /// Still at a pose.
    pub fn at(position: DVec3, rotation: DQuat) -> State {
        State::moving(position, rotation, DVec3::ZERO, DVec3::ZERO)
    }

    pub fn moving(position: DVec3, rotation: DQuat, velocity: DVec3, angular_velocity: DVec3) -> State {
        State { position, rotation, velocity, angular_velocity, acceleration: None, angular_acceleration: None }
    }

    pub fn with_acceleration(self, acceleration: DVec3, angular_acceleration: DVec3) -> State {
        State { acceleration: Some(acceleration), angular_acceleration: Some(angular_acceleration), ..self }
    }

    /// A camera still at `pose`.
    pub fn of_pose(pose: &Pose) -> State {
        State::at(pose.eye.as_dvec3(), DQuat::from_mat3(&pose.optical.as_dmat3()).normalize())
    }

    /// A body still at its world-from-body `matrix` (rotation and translation).
    pub fn of_matrix(matrix: Mat4) -> State {
        let (_, rotation, translation) = matrix.as_dmat4().to_scale_rotation_translation();
        State::at(translation, rotation)
    }
}

/// A state and the simulator time it was taken at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stamped {
    pub time: f64,
    pub state: State,
}

/// An id's last few states, oldest first, never empty.
#[derive(Debug, Clone)]
pub struct History {
    states: VecDeque<Stamped>,
    updated: f64,
    count: u64,
}

impl History {
    /// How many states are kept.
    pub const KEPT: usize = 4;

    fn new(time: f64, state: State) -> History {
        History { states: VecDeque::from([Stamped { time, state }]), updated: time, count: 1 }
    }

    /// Takes a state: a new one unless it repeats the last (which keeps its time: the simulator saying the same
    /// again is not a newer state) or is older than it.
    fn push(&mut self, time: f64, state: State) {
        self.updated = self.updated.max(time);
        let last = self.last();
        if time < last.time || last.state == state {
            return;
        }
        if self.states.len() == History::KEPT {
            self.states.pop_front();
        }
        self.states.push_back(Stamped { time, state });
        self.count += 1;
    }

    pub fn last(&self) -> &Stamped {
        // Never empty: made with a state and only ever grown before it is trimmed.
        &self.states[self.states.len() - 1]
    }

    /// The state before the last.
    pub fn previous(&self) -> Option<&Stamped> {
        self.states.len().checked_sub(2).map(|i| &self.states[i])
    }

    /// The states kept, oldest first.
    pub fn states(&self) -> impl Iterator<Item = &Stamped> {
        self.states.iter()
    }

    /// The latest time an update was stamped with, a repeated state's too.
    pub fn updated(&self) -> f64 {
        self.updated
    }

    /// States taken so far: it changes exactly when a new state arrives.
    pub fn count(&self) -> u64 {
        self.count
    }
}

/// Where a thing is drawn at a time, and how it moves there: velocity and acceleration are the rates of the drawn pose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Motion {
    pub position: DVec3,
    pub rotation: DQuat,
    pub velocity: DVec3,
    pub angular_velocity: DVec3,
    pub acceleration: DVec3,
    pub angular_acceleration: DVec3,
}

impl Motion {
    /// Still where `state` is.
    pub fn held(state: &State) -> Motion {
        Motion {
            position: state.position,
            rotation: state.rotation,
            velocity: DVec3::ZERO,
            angular_velocity: DVec3::ZERO,
            acceleration: DVec3::ZERO,
            angular_acceleration: DVec3::ZERO,
        }
    }

    /// A body's world-from-body.
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.rotation.as_quat(), self.position.as_vec3())
    }

    /// A camera's pose.
    pub fn pose(&self) -> Pose {
        Pose { eye: self.position.as_vec3(), optical: Mat3::from_quat(self.rotation.as_quat()) }
    }
}

/// How an id's motion at a time comes from its recent states. It may keep state of its own per id (a blend under
/// way, a filter).
pub trait Interpolator: Send {
    fn at(&mut self, id: usize, kind: Kind, history: &History, now: f64) -> Motion;
}

impl<F: FnMut(usize, Kind, &History, f64) -> Motion + Send> Interpolator for F {
    fn at(&mut self, id: usize, kind: Kind, history: &History, now: f64) -> Motion {
        self(id, kind, history, now)
    }
}

/// How a state is carried forward to now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Predict {
    /// Held where the simulator last said.
    Off,
    /// p + v·dt, the turn by ω·dt.
    #[default]
    Linear,
    /// p + v·dt + ½a·dt², the turn by ω·dt + ½α·dt² (with no acceleration sent, from the last two velocities).
    Quadratic,
    /// The cubic Hermite through the last two states (position and velocity each), Linear without two.
    Hermite,
}

/// The built-in `Predictor`'s settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Prediction {
    pub predict: Predict,
    /// The most seconds a state is carried forward.
    pub predict_max_s: f64,
    /// Seconds over which velocity decays (0: never): a carried dt becomes τ(1 − e^{−dt/τ}).
    pub damping_s: f64,
    /// How long a new state's disagreement with where the states before would draw it now is blended away over, in the simulator's mean step
    /// measured over the last 2 s (0: snapped to).
    pub catch_up: f64,
}

impl Default for Prediction {
    fn default() -> Self {
        Prediction {
            predict: Predict::Linear,
            predict_max_s: 0.1,
            damping_s: 0.0,
            // Hand picked, not calculated by anything special: under 1 is a fast correction (about one sim step), over 1 a smooth one.
            catch_up: 1.2,
        }
    }
}

/// How far past a state taken at `state_time` the target `now` is, kept within [0, max_s].
pub fn lead(now: f64, state_time: f64, max_s: f64) -> f64 {
    (now - state_time).min(max_s).max(0.0)
}

/// The time a motion moves for over `dt`: dt itself, or under damping τ, τ(1 − e^{−dt/τ}).
pub fn carried(dt: f64, damping_s: f64) -> f64 {
    if damping_s > 0.0 {
        damping_s * (1.0 - (-dt / damping_s).exp())
    } else {
        dt
    }
}

/// The cubic Hermite through (p0, v0) at s = 0 and (p1, v1) at s = 1, `h` seconds apart, at s.
pub fn hermite<T: Copy + Add<Output = T> + Mul<f64, Output = T>>(p0: T, v0: T, p1: T, v1: T, h: f64, s: f64) -> T {
    let (s2, s3) = (s * s, s * s * s);
    p0 * (2.0 * s3 - 3.0 * s2 + 1.0) + v0 * ((s3 - 2.0 * s2 + s) * h) + p1 * (-2.0 * s3 + 3.0 * s2) + v1 * ((s3 - s2) * h)
}

/// `hermite`'s first derivative in s.
fn hermite_ds<T: Copy + Add<Output = T> + Mul<f64, Output = T>>(p0: T, v0: T, p1: T, v1: T, h: f64, s: f64) -> T {
    let s2 = s * s;
    p0 * (6.0 * s2 - 6.0 * s) + v0 * ((3.0 * s2 - 4.0 * s + 1.0) * h) + p1 * (-6.0 * s2 + 6.0 * s) + v1 * ((3.0 * s2 - 2.0 * s) * h)
}

/// `hermite`'s second derivative in s.
fn hermite_ds2<T: Copy + Add<Output = T> + Mul<f64, Output = T>>(p0: T, v0: T, p1: T, v1: T, h: f64, s: f64) -> T {
    p0 * (12.0 * s - 6.0) + v0 * ((6.0 * s - 4.0) * h) + p1 * (-12.0 * s + 6.0) + v1 * ((6.0 * s - 2.0) * h)
}

/// A rotation as a rotation vector, the shorter way round.
fn scaled_axis(q: DQuat) -> DVec3 {
    if q.w < 0.0 { (-q).to_scaled_axis() } else { q.to_scaled_axis() }
}

/// A pose: position and rotation, world axes.
pub type Placement = (DVec3, DQuat);

/// The accelerations a state carries forward with: its own, else the change between the last two velocities, else none.
fn accelerations(previous: Option<&Stamped>, last: &Stamped) -> (DVec3, DVec3) {
    let m = &last.state;
    let before = previous.filter(|before| last.time > before.time);
    let derived = |now: DVec3, then: fn(&State) -> DVec3| before.map_or(DVec3::ZERO, |b| (now - then(&b.state)) / (last.time - b.time));
    (
        m.acceleration.unwrap_or_else(|| derived(m.velocity, |s| s.velocity)),
        m.angular_acceleration.unwrap_or_else(|| derived(m.angular_velocity, |s| s.angular_velocity)),
    )
}

/// Where a thing last at `last` (and at `previous` before it) is `dt` seconds (already carried) past `last`; ω is in
/// world axes, so a turn is applied on the left.
pub fn extrapolate(predict: Predict, previous: Option<&Stamped>, last: &Stamped, dt: f64) -> Placement {
    let m = &last.state;
    let (p, q) = (m.position, m.rotation);
    let linear = || (p + m.velocity * dt, DQuat::from_scaled_axis(m.angular_velocity * dt) * q);
    match predict {
        Predict::Off => (p, q),
        Predict::Linear => linear(),
        Predict::Quadratic => {
            let (a, alpha) = accelerations(previous, last);
            (
                p + m.velocity * dt + a * (0.5 * dt * dt),
                DQuat::from_scaled_axis(m.angular_velocity * dt + alpha * (0.5 * dt * dt)) * q,
            )
        }
        Predict::Hermite => {
            let Some(before) = previous.filter(|before| last.time > before.time) else {
                return linear();
            };
            let h = last.time - before.time;
            let s = 1.0 + dt / h;
            let b = &before.state;
            let position = hermite(b.position, b.velocity, p, m.velocity, h, s);
            // The turn as a rotation vector from the last rotation (exp(r)·q): the earlier one at r0, the last at 0, ω as r's rate (small-angle).
            let r0 = scaled_axis(b.rotation * q.inverse());
            let r = hermite(r0, b.angular_velocity, DVec3::ZERO, m.angular_velocity, h, s);
            (position, DQuat::from_scaled_axis(r) * q)
        }
    }
}

/// `extrapolate` at `now`, with the velocity and acceleration of the pose drawn: the lead's own rate (1, less under
/// damping, 0 once clamped) times the carried motion's.
pub fn motion(prediction: &Prediction, previous: Option<&Stamped>, last: &Stamped, now: f64) -> Motion {
    let since = now - last.time;
    let led = lead(now, last.time, prediction.predict_max_s);
    let dt = carried(led, prediction.damping_s);
    // d(dt)/d(now) and its derivative.
    let moving = since >= 0.0 && since < prediction.predict_max_s;
    let (rate, rate_change) = match (moving, prediction.damping_s > 0.0) {
        (false, _) => (0.0, 0.0),
        (true, false) => (1.0, 0.0),
        (true, true) => {
            let decay = (-led / prediction.damping_s).exp();
            (decay, -decay / prediction.damping_s)
        }
    };
    let (position, rotation) = extrapolate(prediction.predict, previous, last, dt);
    let m = &last.state;
    let (velocity, angular_velocity, acceleration, angular_acceleration) = match prediction.predict {
        Predict::Off => (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO, DVec3::ZERO),
        Predict::Linear => (m.velocity * rate, m.angular_velocity * rate, m.velocity * rate_change, m.angular_velocity * rate_change),
        Predict::Quadratic => {
            let (a, alpha) = accelerations(previous, last);
            let (v, w) = (m.velocity + a * dt, m.angular_velocity + alpha * dt);
            (v * rate, w * rate, a * (rate * rate) + v * rate_change, alpha * (rate * rate) + w * rate_change)
        }
        Predict::Hermite => match previous.filter(|before| last.time > before.time) {
            None => (m.velocity * rate, m.angular_velocity * rate, m.velocity * rate_change, m.angular_velocity * rate_change),
            Some(before) => {
                let h = last.time - before.time;
                let s = 1.0 + dt / h;
                let b = &before.state;
                let r0 = scaled_axis(b.rotation * m.rotation.inverse());
                let (p0, v0, p1, v1) = (b.position, b.velocity, m.position, m.velocity);
                let (r1, w0, w1) = (DVec3::ZERO, b.angular_velocity, m.angular_velocity);
                let (dp, ddp) = (hermite_ds(p0, v0, p1, v1, h, s) / h, hermite_ds2(p0, v0, p1, v1, h, s) / (h * h));
                let (dr, ddr) = (hermite_ds(r0, w0, r1, w1, h, s) / h, hermite_ds2(r0, w0, r1, w1, h, s) / (h * h));
                (dp * rate, dr * rate, ddp * (rate * rate) + dp * rate_change, ddr * (rate * rate) + dr * rate_change)
            }
        },
    };
    Motion { position, rotation, velocity, angular_velocity, acceleration, angular_acceleration }
}

/// The share of a correction still shown `since` seconds after it began: all at first, none once `catch_up_s` has passed.
pub fn remaining(since: f64, catch_up_s: f64) -> f64 {
    if catch_up_s > 0.0 {
        (1.0 - since / catch_up_s).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// `pose` with `share` of a correction (what was drawn less the new prediction: a shift, and a turn on the left) added back.
pub fn corrected(pose: &Placement, correction: &Placement, share: f64) -> Placement {
    (pose.0 + correction.0 * share, DQuat::from_scaled_axis(scaled_axis(correction.1) * share) * pose.1)
}

/// What was drawn less what is predicted: the shift and the turn (on the left) from the prediction to the drawing.
pub fn correction(drawn: &Placement, predicted: &Placement) -> Placement {
    (drawn.0 - predicted.0, drawn.1 * predicted.1.inverse())
}

/// The seconds a simulator step took on average over the last `WINDOW_S` of the drawing clock, from when each new
/// simulator time was first seen.
#[derive(Debug, Clone)]
pub struct StepMeter {
    seen: VecDeque<f64>,
    world_time: f64,
}

impl Default for StepMeter {
    fn default() -> Self {
        StepMeter { seen: VecDeque::new(), world_time: f64::NAN }
    }
}

impl StepMeter {
    const WINDOW_S: f64 = 2.0;

    /// Notes the simulator at `world_time` seen at `now`.
    pub fn note(&mut self, world_time: f64, now: f64) {
        if world_time != self.world_time {
            self.world_time = world_time;
            self.seen.push_back(now);
        }
        while self.seen.len() > 2 && self.seen[0] < now - Self::WINDOW_S {
            self.seen.pop_front();
        }
    }

    /// The mean step, None until two steps were seen.
    pub fn mean_s(&self) -> Option<f64> {
        let (first, last) = (self.seen.front()?, self.seen.back()?);
        (self.seen.len() > 1).then(|| (last - first) / (self.seen.len() - 1) as f64)
    }
}

/// What the predictor keeps of an id: the newest state it has seen, the states it last carried forward, the
/// correction being blended away (and when it began), and the simulator's step as this id's updates show it.
#[derive(Debug, Clone)]
struct Track {
    seen: u64,
    basis: Option<(Option<Stamped>, Stamped)>,
    correction: Option<(Placement, f64)>,
    steps: StepMeter,
}

/// The built-in interpolator: each id's last state carried to now as `prediction` says; when a new state lands, its
/// disagreement with where the states before would draw the id now is blended away, so nothing jumps.
#[derive(Debug, Clone, Default)]
pub struct Predictor {
    pub prediction: Prediction,
    tracks: HashMap<(Kind, usize), Track>,
}

impl Predictor {
    pub fn new(prediction: Prediction) -> Predictor {
        Predictor { prediction, tracks: HashMap::new() }
    }

    /// The simulator's mean step as `id`'s updates show it (None until two were seen).
    pub fn mean_step_s(&self, kind: Kind, id: usize) -> Option<f64> {
        self.tracks.get(&(kind, id))?.steps.mean_s()
    }
}

impl Interpolator for Predictor {
    fn at(&mut self, id: usize, kind: Kind, history: &History, now: f64) -> Motion {
        let prediction = self.prediction;
        let track = self.tracks.entry((kind, id)).or_insert_with(|| Track { seen: history.count(), basis: None, correction: None, steps: StepMeter::default() });
        track.steps.note(history.updated(), now);
        let catch_up_s = prediction.catch_up * track.steps.mean_s().unwrap_or(0.0);
        let (previous, last) = (history.previous(), history.last());
        let mut motion = motion(&prediction, previous, last, now);
        let fresh = (motion.position, motion.rotation);
        // Where the states carried before would draw it now, with the blend under way.
        let shown = |track: &Track, basis: &(Option<Stamped>, Stamped)| {
            let old = self::motion(&prediction, basis.0.as_ref(), &basis.1, now);
            let old = (old.position, old.rotation);
            match &track.correction {
                Some((blend, since)) => corrected(&old, blend, remaining(now - since, catch_up_s)),
                None => old,
            }
        };
        if history.count() != track.seen {
            track.seen = history.count();
            if let (Some(basis), true) = (&track.basis, catch_up_s > 0.0) {
                track.correction = Some((correction(&shown(track, basis), &fresh), now));
            }
        }
        track.basis = Some((previous.copied(), *last));
        if let Some((blend, since)) = &track.correction {
            let share = remaining(now - since, catch_up_s);
            (motion.position, motion.rotation) = corrected(&fresh, blend, share);
            // The share falls at 1/catch_up_s while the blend runs: its rate is part of what is drawn.
            if share > 0.0 && share < 1.0 {
                motion.velocity -= blend.0 / catch_up_s;
                motion.angular_velocity -= scaled_axis(blend.1) / catch_up_s;
            }
        }
        motion
    }
}

/// Every moving thing's recent states, the interpolators that carry them to a time, and what each was last drawn as.
pub struct Timeline {
    histories: HashMap<(Kind, usize), History>,
    default: Box<dyn Interpolator>,
    kinds: HashMap<Kind, Box<dyn Interpolator>>,
    ids: HashMap<(Kind, usize), Box<dyn Interpolator>>,
    motions: HashMap<(Kind, usize), Motion>,
}

impl Default for Timeline {
    /// Every id predicted with the default `Prediction` (linear, catch-up 1.2 steps).
    fn default() -> Self {
        Timeline::new(Predictor::default())
    }
}

impl Timeline {
    /// Every id carried to a time by `default`.
    pub fn new(default: impl Interpolator + 'static) -> Timeline {
        Timeline { histories: HashMap::new(), default: Box::new(default), kinds: HashMap::new(), ids: HashMap::new(), motions: HashMap::new() }
    }

    /// Every id of `kind` without one of its own carried by `interpolator`.
    pub fn set_kind(&mut self, kind: Kind, interpolator: impl Interpolator + 'static) {
        self.kinds.insert(kind, Box::new(interpolator));
    }

    /// `id` carried by `interpolator`.
    pub fn set_id(&mut self, kind: Kind, id: usize, interpolator: impl Interpolator + 'static) {
        self.ids.insert((kind, id), Box::new(interpolator));
    }

    /// `id` carried by its kind's interpolator (or the default) again.
    pub fn clear_id(&mut self, kind: Kind, id: usize) {
        self.ids.remove(&(kind, id));
    }

    /// `id`'s state at simulator time `t`.
    pub fn update(&mut self, t: f64, kind: Kind, id: usize, state: State) {
        match self.histories.get_mut(&(kind, id)) {
            Some(history) => history.push(t, state),
            None => {
                self.histories.insert((kind, id), History::new(t, state));
            }
        }
    }

    pub fn update_body(&mut self, t: f64, id: usize, state: State) {
        self.update(t, Kind::Body, id, state);
    }

    pub fn update_camera(&mut self, t: f64, id: usize, state: State) {
        self.update(t, Kind::Camera, id, state);
    }

    /// Many bodies' states, all at simulator time `t`.
    pub fn update_bodies(&mut self, t: f64, states: impl IntoIterator<Item = (usize, State)>) {
        for (id, state) in states {
            self.update(t, Kind::Body, id, state);
        }
    }

    /// Drops an id: its states and last motion (not an interpolator set for it).
    pub fn forget(&mut self, kind: Kind, id: usize) {
        self.histories.remove(&(kind, id));
        self.motions.remove(&(kind, id));
    }

    pub fn history(&self, kind: Kind, id: usize) -> Option<&History> {
        self.histories.get(&(kind, id))
    }

    /// Every id's motion at `now`, each by its interpolator.
    pub fn interpolate(&mut self, now: f64) {
        let Timeline { histories, default, kinds, ids, motions } = self;
        for (&(kind, id), history) in histories.iter() {
            let interpolator = match ids.get_mut(&(kind, id)) {
                Some(own) => own,
                None => kinds.get_mut(&kind).unwrap_or(default),
            };
            motions.insert((kind, id), interpolator.at(id, kind, history, now));
        }
    }

    /// `id`'s motion as last interpolated.
    pub fn motion(&self, kind: Kind, id: usize) -> Option<&Motion> {
        self.motions.get(&(kind, id))
    }

    /// Every id's motion as last interpolated.
    pub fn motions(&self) -> impl Iterator<Item = (Kind, usize, &Motion)> {
        self.motions.iter().map(|(&(kind, id), motion)| (kind, id, motion))
    }

    /// Each body's world-from-body as last interpolated, as `Renderer` takes them.
    pub fn body_poses(&self) -> HashMap<usize, Mat4> {
        self.motions.iter().filter(|((kind, _), _)| *kind == Kind::Body).map(|(&(_, id), motion)| (id, motion.matrix())).collect()
    }

    /// Camera `id`'s pose as last interpolated.
    pub fn camera_pose(&self, id: usize) -> Result<Pose, String> {
        self.motion(Kind::Camera, id).map(Motion::pose).ok_or_else(|| format!("camera {id} has no state yet"))
    }

    /// Interpolated to `now`: cameras `ids`' views and the bodies' poses.
    pub(crate) fn views_at(&mut self, ids: &[usize], now: f64) -> Result<(Vec<Pose>, HashMap<usize, Mat4>), String> {
        self.interpolate(now);
        let views = ids.iter().map(|&id| self.camera_pose(id)).collect::<Result<Vec<_>, _>>()?;
        Ok((views, self.body_poses()))
    }
}

impl Renderer {
    /// `render` at `now`: every id in `timeline` interpolated to it, seen from camera `camera`.
    pub fn render_at(&mut self, timeline: &mut Timeline, camera: usize, now: f64) -> Result<Vec<u8>, String> {
        let (views, bodies) = timeline.views_at(&[camera], now)?;
        self.render(views[0].eye, views[0].optical, &bodies)
    }

    /// `render_into` at `now`: every id in `timeline` interpolated to it, seen from camera `camera`.
    pub fn render_into_at(&mut self, timeline: &mut Timeline, camera: usize, now: f64, rgb: &mut Vec<u8>) -> Result<bool, String> {
        let (views, bodies) = timeline.views_at(&[camera], now)?;
        self.render_into(views[0].eye, views[0].optical, &bodies, rgb)
    }

    /// `render_all_into` at `now`: renderer i seen from camera `cameras[i]`.
    pub fn render_all_into_at(renderers: &mut [&mut Renderer], timeline: &mut Timeline, cameras: &[usize], now: f64, images: &mut [Vec<u8>]) -> Result<bool, String> {
        let (views, bodies) = timeline.views_at(cameras, now)?;
        let views: Vec<_> = views.iter().map(|p| (p.eye, p.optical)).collect();
        Renderer::render_all_into(renderers, &views, &bodies, images)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_2;

    fn stamped(time: f64, x: f64, vx: f64, ax: f64, wz: f64, bz: f64) -> Stamped {
        Stamped {
            time,
            state: State::moving(DVec3::new(x, 0.0, 0.0), DQuat::IDENTITY, DVec3::new(vx, 0.0, 0.0), DVec3::new(0.0, 0.0, wz))
                .with_acceleration(DVec3::new(ax, 0.0, 0.0), DVec3::new(0.0, 0.0, bz)),
        }
    }

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    /// The turn about z of a rotation that only turns about z.
    fn yaw(q: DQuat) -> f64 {
        scaled_axis(q).z
    }

    #[test]
    fn linear_moves_by_velocity_and_off_holds() {
        let state = stamped(1.0, 2.0, 3.0, 10.0, 0.0, 0.0);
        assert!(near(extrapolate(Predict::Linear, None, &state, 0.1).0.x, 2.3));
        assert!(near(extrapolate(Predict::Off, None, &state, 0.1).0.x, 2.0));
    }

    #[test]
    fn quadratic_adds_half_acceleration_dt_squared() {
        let state = stamped(1.0, 2.0, 3.0, 10.0, 0.0, 0.0);
        assert!(near(extrapolate(Predict::Quadratic, None, &state, 0.1).0.x, 2.0 + 0.3 + 0.05));
    }

    #[test]
    fn quadratic_without_acceleration_takes_it_from_the_last_two_velocities() {
        let mut before = stamped(1.0, 1.0, 3.0, 0.0, 0.0, 0.0);
        let mut last = stamped(2.0, 8.0, 12.0, 0.0, 0.0, 0.0);
        before.state.acceleration = None;
        last.state.acceleration = None;
        // 9 m/s² from the two velocities.
        assert!(near(extrapolate(Predict::Quadratic, Some(&before), &last, 0.5).0.x, 14.0 + 0.5 * 9.0 * 0.25));
        assert!(near(extrapolate(Predict::Quadratic, None, &last, 0.5).0.x, 14.0));
    }

    #[test]
    fn hermite_follows_a_cubic_exactly_and_falls_back_to_linear() {
        // x = t³: at t = 1 (1, 3) and t = 2 (8, 12); at t = 2.5 it is 15.625.
        let (before, last) = (stamped(1.0, 1.0, 3.0, 0.0, 0.0, 0.0), stamped(2.0, 8.0, 12.0, 0.0, 0.0, 0.0));
        assert!(near(extrapolate(Predict::Hermite, Some(&before), &last, 0.5).0.x, 15.625));
        assert!(near(extrapolate(Predict::Hermite, None, &last, 0.5).0.x, 14.0));
        let same_time = stamped(2.0, 7.0, 0.0, 0.0, 0.0, 0.0);
        assert!(near(extrapolate(Predict::Hermite, Some(&same_time), &last, 0.5).0.x, 14.0));
    }

    #[test]
    fn hermite_turns_at_a_steady_spin_like_linear() {
        // Spinning at 1 rad/s about z: a quarter turn of rotation before, so the last pose is turned 0.1 rad on from it.
        let mut before = stamped(0.0, 0.0, 0.0, 0.0, 1.0, 0.0);
        let mut last = stamped(0.1, 0.0, 0.0, 0.0, 1.0, 0.0);
        before.state.rotation = DQuat::from_rotation_z(FRAC_PI_2);
        last.state.rotation = DQuat::from_rotation_z(FRAC_PI_2 + 0.1);
        let (_, q) = extrapolate(Predict::Hermite, Some(&before), &last, 0.05);
        assert!(near(yaw(q), FRAC_PI_2 + 0.15));
    }

    #[test]
    fn rotation_integrates_world_angular_velocity_on_the_left() {
        // Turned a quarter about z, then spun about the world's x: a body-frame turn would spin about the world's y instead.
        let mut state = stamped(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        state.state.rotation = DQuat::from_rotation_z(FRAC_PI_2);
        state.state.angular_velocity = DVec3::new(FRAC_PI_2, 0.0, 0.0);
        let (_, q) = extrapolate(Predict::Linear, None, &state, 1.0);
        let expected = DQuat::from_rotation_x(FRAC_PI_2) * DQuat::from_rotation_z(FRAC_PI_2);
        assert!(q.angle_between(expected) < 1e-7);
        // Quadratic adds ½α·dt² to the turn: 1 rad/s and 2 rad/s² about z over 0.5 s is 0.75 rad.
        let spun = stamped(0.0, 0.0, 0.0, 0.0, 1.0, 2.0);
        let (_, q) = extrapolate(Predict::Quadratic, None, &spun, 0.5);
        assert!(near(yaw(q), 0.75));
    }

    #[test]
    fn lead_is_clamped_and_damping_decays() {
        assert!(near(lead(10.05, 10.0, 0.1), 0.05));
        assert!(near(lead(11.0, 10.0, 0.1), 0.1));
        assert!(near(lead(9.0, 10.0, 0.1), 0.0));
        assert!(near(carried(0.05, 0.0), 0.05));
        assert!(near(carried(0.1, 0.1), 0.1 * (1.0 - (-1.0f64).exp())));
        // Far past τ it moves v·τ at most.
        assert!(near(carried(100.0, 0.2), 0.2));
    }

    #[test]
    fn catch_up_blends_the_correction_away() {
        assert!(near(remaining(0.0, 0.2), 1.0));
        assert!(near(remaining(0.1, 0.2), 0.5));
        assert!(near(remaining(0.3, 0.2), 0.0));
        assert!(near(remaining(0.0, 0.0), 0.0));
        let drawn = (DVec3::new(1.0, 0.0, 0.0), DQuat::from_rotation_z(0.2));
        let predicted = (DVec3::new(2.0, 0.0, 0.0), DQuat::IDENTITY);
        let blend = correction(&drawn, &predicted);
        let (p, q) = corrected(&predicted, &blend, 1.0);
        assert!(near(p.x, 1.0) && q.angle_between(drawn.1) < 1e-7);
        let (p, q) = corrected(&predicted, &blend, 0.5);
        assert!(near(p.x, 1.5) && near(yaw(q), 0.1));
    }

    #[test]
    fn steps_are_measured_over_the_last_two_seconds() {
        let mut meter = StepMeter::default();
        meter.note(0.0, 10.0);
        assert_eq!(meter.mean_s(), None);
        meter.note(0.0, 10.01);
        meter.note(0.025, 10.025);
        assert!(near(meter.mean_s().unwrap(), 0.025));
        // A stall makes the mean step longer, and it falls back once the stall leaves the window.
        meter.note(0.05, 10.525);
        assert!(near(meter.mean_s().unwrap(), 0.2625));
        for k in 1..=100 {
            meter.note(0.05 + 0.025 * k as f64, 10.525 + 0.025 * k as f64);
        }
        assert!(near(meter.mean_s().unwrap(), 0.025));
    }

    #[test]
    fn prediction_reads_from_json_with_defaults() {
        let prediction: Prediction = serde_json::from_str(r#"{"predict": "hermite"}"#).unwrap();
        assert_eq!(prediction.predict, Predict::Hermite);
        assert!(near(prediction.predict_max_s, 0.1) && near(prediction.catch_up, 1.2) && near(prediction.damping_s, 0.0));
        assert!(serde_json::from_str::<Prediction>(r#"{"predikt": "off"}"#).is_err());
    }

    #[test]
    fn motion_reports_the_drawn_velocity() {
        let state = stamped(1.0, 2.0, 3.0, 10.0, 0.5, 0.0);
        let linear = Prediction { predict: Predict::Linear, ..Prediction::default() };
        let m = motion(&linear, None, &state, 1.05);
        assert!(near(m.position.x, 2.15) && near(m.velocity.x, 3.0) && near(m.angular_velocity.z, 0.5) && near(m.acceleration.x, 0.0));
        // Clamped past predict_max_s it stops.
        let m = motion(&linear, None, &state, 1.5);
        assert!(near(m.position.x, 2.3) && near(m.velocity.x, 0.0));
        // Damped, it slows by e^{-dt/τ}.
        let damped = Prediction { damping_s: 0.1, ..linear };
        let m = motion(&damped, None, &state, 1.05);
        assert!(near(m.velocity.x, 3.0 * (-0.5f64).exp()) && near(m.acceleration.x, -30.0 * (-0.5f64).exp()));
        // Quadratic: v + a·dt, and a.
        let quadratic = Prediction { predict: Predict::Quadratic, ..linear };
        let m = motion(&quadratic, None, &state, 1.05);
        assert!(near(m.velocity.x, 3.5) && near(m.acceleration.x, 10.0));
        // Hermite on x = t³: 3t² and 6t at t = 2.05.
        let hermite = Prediction { predict: Predict::Hermite, ..linear };
        let (before, last) = (stamped(1.0, 1.0, 3.0, 0.0, 0.0, 0.0), stamped(2.0, 8.0, 12.0, 0.0, 0.0, 0.0));
        let m = motion(&hermite, Some(&before), &last, 2.05);
        assert!(near(m.position.x, 2.05f64.powi(3)) && near(m.velocity.x, 3.0 * 2.05 * 2.05) && near(m.acceleration.x, 6.0 * 2.05));
        // Off holds still.
        let off = Prediction { predict: Predict::Off, ..linear };
        assert_eq!(motion(&off, None, &state, 1.05).velocity, DVec3::ZERO);
    }

    #[test]
    fn a_repeated_state_keeps_its_time_and_an_older_one_is_ignored() {
        let mut timeline = Timeline::default();
        let state = State::moving(DVec3::ZERO, DQuat::IDENTITY, DVec3::X, DVec3::ZERO);
        timeline.update_body(1.0, 7, state);
        timeline.update_body(1.025, 7, state);
        timeline.update_body(0.5, 7, State::at(DVec3::Y, DQuat::IDENTITY));
        let history = timeline.history(Kind::Body, 7).unwrap();
        assert!(history.count() == 1 && near(history.last().time, 1.0) && near(history.updated(), 1.025));
        timeline.update_body(1.05, 7, State { position: DVec3::new(0.05, 0.0, 0.0), ..state });
        let history = timeline.history(Kind::Body, 7).unwrap();
        assert!(history.count() == 2 && near(history.previous().unwrap().time, 1.0));
    }

    #[test]
    fn a_late_state_is_blended_in_over_catch_up_steps() {
        // Steps every 25 ms on the drawing clock; the body moves at 1 m/s until a state at 0.1 s says it is back at 0.
        let mut predictor = Predictor::default();
        let mut timeline = Timeline::default();
        let v = DVec3::X;
        let draw = |timeline: &mut Timeline, predictor: &mut Predictor, now: f64| {
            let history = timeline.history(Kind::Body, 0).unwrap();
            predictor.at(0, Kind::Body, history, now)
        };
        for k in 0..4 {
            let t = 0.025 * k as f64;
            timeline.update_body(t, 0, State::moving(v * t, DQuat::IDENTITY, v, DVec3::ZERO));
            draw(&mut timeline, &mut predictor, t);
        }
        assert!(near(predictor.mean_step_s(Kind::Body, 0).unwrap(), 0.025));
        let drawn = draw(&mut timeline, &mut predictor, 0.09);
        assert!(near(drawn.position.x, 0.09));
        timeline.update_body(0.1, 0, State::moving(v * 0.0, DQuat::IDENTITY, v, DVec3::ZERO));
        // At first it is drawn where the states before put it now (0.1 m), then the jump back is blended away over 1.2 steps (30 ms).
        let first = draw(&mut timeline, &mut predictor, 0.1);
        assert!(near(first.position.x, 0.1), "{}", first.position.x);
        let halfway = draw(&mut timeline, &mut predictor, 0.115);
        assert!(near(halfway.position.x, 0.015 + 0.05), "{}", halfway.position.x);
        assert!(near(halfway.velocity.x, 1.0 - 0.1 / 0.03), "{}", halfway.velocity.x);
        let after = draw(&mut timeline, &mut predictor, 0.14);
        assert!(near(after.position.x, 0.04) && near(after.velocity.x, 1.0));
    }

    #[test]
    fn states_on_the_course_drawn_need_no_correction() {
        // 40 Hz states of a steady motion drawn at 120 Hz: every frame on the true line, no stall when a state lands.
        let mut timeline = Timeline::default();
        let (v, w) = (DVec3::new(1.0, 0.5, 0.0), DVec3::new(0.0, 0.0, 0.8));
        for frame in 0..120 {
            let now = frame as f64 / 120.0;
            if frame % 3 == 0 {
                timeline.update_body(now, 0, State::moving(v * now, DQuat::from_scaled_axis(w * now), v, w));
            }
            timeline.interpolate(now);
            let m = timeline.motion(Kind::Body, 0).unwrap();
            assert!((m.position - v * now).length() < 1e-9 && m.rotation.angle_between(DQuat::from_scaled_axis(w * now)) < 1e-6, "frame {frame}");
            assert!((m.velocity - v).length() < 1e-9 && (m.angular_velocity - w).length() < 1e-9, "frame {frame}");
        }
    }

    #[test]
    fn interpolators_are_picked_by_id_then_kind_then_default() {
        let fixed = |x: f64| move |_: usize, _: Kind, h: &History, _: f64| Motion { position: DVec3::splat(x), ..Motion::held(&h.last().state) };
        let mut timeline = Timeline::new(fixed(1.0));
        timeline.set_kind(Kind::Camera, fixed(2.0));
        timeline.set_id(Kind::Body, 3, fixed(3.0));
        for (kind, id) in [(Kind::Body, 0), (Kind::Body, 3), (Kind::Camera, 0), (Kind::Camera, 3)] {
            timeline.update(0.0, kind, id, State::at(DVec3::ZERO, DQuat::IDENTITY));
        }
        timeline.interpolate(1.0);
        let x = |kind, id| timeline.motion(kind, id).unwrap().position.x;
        assert_eq!([x(Kind::Body, 0), x(Kind::Body, 3), x(Kind::Camera, 0), x(Kind::Camera, 3)], [1.0, 3.0, 2.0, 2.0]);
        assert_eq!(timeline.body_poses().len(), 2);
        assert!(timeline.camera_pose(5).is_err());
    }

    #[test]
    fn a_pose_round_trips_through_a_state() {
        let pose = Pose::look_at([4.0, -4.0, 2.0], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]);
        let back = Motion::held(&State::of_pose(&pose)).pose();
        assert!(back.eye == pose.eye && back.optical.abs_diff_eq(pose.optical, 1e-6));
        let matrix = Mat4::from_rotation_translation(glam::Quat::from_rotation_z(0.3), glam::Vec3::new(1.0, 2.0, 3.0));
        assert!(Motion::held(&State::of_matrix(matrix)).matrix().abs_diff_eq(matrix, 1e-6));
    }
}
