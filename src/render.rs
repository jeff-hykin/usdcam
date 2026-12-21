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

//! A camera's frames drawn offscreen with wgpu (Metal, Vulkan, GL; lavapipe without a GPU): the sun's shadow map, linear light in half floats with multisampling, then the stage's tone curve to 8-bit sRGB.

use std::collections::{BTreeSet, HashMap};

use glam::{Mat3, Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::lut::Agx;
use crate::scene::{Map, Style, Scene, Vertex, Wrap};

const LIGHT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SHOWN: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// How a camera draws.
#[derive(Clone, Debug)]
pub struct Options {
    /// The pinhole it draws through (a lens's distortion is the caller's: see `Camera`).
    pub lens: crate::lens::Pinhole,
    /// Nothing nearer the lens than this, meters.
    pub near: f32,
    pub shadows: bool,
    /// Texels on a side of the sun's shadow map.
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
    /// Leave out what is outside the view: a static part's triangles a world cell at a time.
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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniform {
    view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    /// Toward the sun, and 1 when it casts shadows.
    to_sun: [f32; 4],
    /// The sun's irradiance, and 1 when there is a sun.
    sun: [f32; 4],
    /// Ambient light, and the number of lamps.
    ambient: [f32; 4],
    /// The headlight's diffuse (its ambient is in `ambient`).
    headlight: [f32; 4],
    /// A shadow-map texel's width in the world, which a lookup steps off its surface.
    shadow_texel: [f32; 4],
    /// The rotation taking a world direction into the dome texture's frame (columns, padded).
    dome_from_world: [[f32; 4]; 3],
    /// The dome texture's radiance scale, and its mip levels (0: no texture, reflections see `ambient`).
    dome: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LampUniform {
    /// Position, and 1 when it shines every way.
    position: [f32; 4],
    /// The way it faces, and its cone's cosine (-1: none).
    axis: [f32; 4],
    /// Intensity, and its cone's softness.
    intensity: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MaterialUniform {
    color: [f32; 4],
    /// Emission, and 1 when the vertices' color multiplies the diffuse color.
    emission: [f32; 4],
    /// Roughness, opacity, textured, physical (GGX).
    params: [f32; 4],
    /// The diffuse texture's scale and bias.
    diffuse_scale: [f32; 4],
    diffuse_bias: [f32; 4],
    /// Metallic, normal mapped, the roughness map's channel and the metallic map's (-1: none).
    pbr: [f32; 4],
    /// The roughness map's scale and bias, the metallic map's.
    maps: [f32; 4],
    normal_scale: [f32; 4],
    normal_bias: [f32; 4],
    /// A UsdTransform2d's rows, w 1 when there is one.
    st_u: [f32; 4],
    st_v: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ToneUniform {
    egamut: [[f32; 4]; 3],
    /// Low stop, high stop, curve, LUT size.
    range: [f32; 4],
    /// AgX look contrast and saturation, the vignette's darkening at the corners.
    grade: [f32; 4],
    /// The night grade: shadow tint and black point, highlight tint and shadow saturation, grain and the frame's number.
    night: [[f32; 4]; 3],
    /// x: 1 when each shown pixel reads the drawn light through the remap (a lens's distortion).
    remap: [f32; 4],
}

const SHADER: &str = r#"
struct Frame { view_proj: mat4x4<f32>, light_view_proj: mat4x4<f32>, eye: vec4<f32>, to_sun: vec4<f32>, sun: vec4<f32>, ambient: vec4<f32>, headlight: vec4<f32>, shadow_texel: vec4<f32>, dome_from_world: mat3x3<f32>, dome: vec4<f32> };
struct Lamp { position: vec4<f32>, axis: vec4<f32>, intensity: vec4<f32> };
struct Mat { color: vec4<f32>, emission: vec4<f32>, params: vec4<f32>, diffuse_scale: vec4<f32>, diffuse_bias: vec4<f32>, pbr: vec4<f32>, maps: vec4<f32>, normal_scale: vec4<f32>, normal_bias: vec4<f32>, st_u: vec4<f32>, st_v: vec4<f32> };
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var<storage, read> lamps: array<Lamp>;
@group(0) @binding(4) var ambient_visible: texture_2d<f32>;
@group(0) @binding(5) var dome_texture: texture_2d<f32>;
@group(0) @binding(6) var dome_sampler: sampler;
@group(1) @binding(0) var<uniform> mat: Mat;
@group(1) @binding(1) var albedo: texture_2d<f32>;
@group(1) @binding(2) var albedo_sampler: sampler;
@group(1) @binding(3) var normal_map: texture_2d<f32>;
@group(1) @binding(4) var normal_sampler: sampler;
@group(1) @binding(5) var roughness_map: texture_2d<f32>;
@group(1) @binding(6) var roughness_sampler: sampler;
@group(1) @binding(7) var metallic_map: texture_2d<f32>;
@group(1) @binding(8) var metallic_sampler: sampler;
@group(2) @binding(0) var<uniform> model: mat4x4<f32>;

const SPECULAR: f32 = __SPECULAR__;
const PI: f32 = 3.14159265;

struct VOut { @builtin(position) clip: vec4<f32>, @location(0) world: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) uv: vec2<f32>, @location(3) color: vec4<f32> };

@vertex fn vs(@location(0) position: vec3<f32>, @location(1) normal: vec3<f32>, @location(2) uv: vec2<f32>, @location(10) color: vec4<f32>, @location(3) i0: vec4<f32>, @location(4) i1: vec4<f32>, @location(5) i2: vec4<f32>, @location(6) i3: vec4<f32>, @location(7) n0: vec4<f32>, @location(8) n1: vec4<f32>, @location(9) n2: vec4<f32>) -> VOut {
    var o: VOut;
    // A placed mesh's own frame (its instance), then its body's.
    let placed = mat4x4<f32>(i0, i1, i2, i3);
    let world = model * placed * vec4<f32>(position, 1.0);
    o.clip = frame.view_proj * world;
    o.world = world.xyz;
    // A body's model matrix is rigid, so it turns normals as it turns points; a placement's may scale, so its normals take its inverse transpose.
    o.normal = (model * vec4<f32>(mat3x3<f32>(n0.xyz, n1.xyz, n2.xyz) * normal, 0.0)).xyz;
    o.uv = uv;
    o.color = color;
    return o;
}

fn sunlit(world: vec3<f32>, n: vec3<f32>) -> f32 {
    if (frame.to_sun.w < 0.5) { return 1.0; }
    let texel = 1.0 / f32(textureDimensions(shadow_map).x);
    // Offset along the normal by a texel's width, so a surface does not shadow itself.
    let p = frame.light_view_proj * vec4<f32>(world + n * frame.shadow_texel.x, 1.0);
    let uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { return 1.0; }
    var lit = 0.0;
    for (var i = -1; i <= 1; i++) {
        for (var j = -1; j <= 1; j++) {
            lit += textureSampleCompareLevel(shadow_map, shadow_sampler, uv + vec2<f32>(f32(i), f32(j)) * texel, p.z);
        }
    }
    return lit / 9.0;
}

// MuJoCo's Phong: a light's diffuse times n.l, and its specular times pow(n.h, shininess * 128) where n.l > 0.
fn phong(n: vec3<f32>, l: vec3<f32>, view: vec3<f32>, base: vec3<f32>) -> vec3<f32> {
    let ndl = max(dot(n, l), 0.0);
    let shininess = 1.0 - mat.params.x;
    let spec = select(0.0, SPECULAR * shininess * pow(max(dot(n, normalize(l + view)), 0.0), max(shininess * 128.0, 1.0)), ndl > 0.0);
    return base * ndl + vec3<f32>(spec);
}

// Lambert diffuse (none from metal) and GGX specular (Trowbridge-Reitz, height-correlated Smith, Schlick's Fresnel) times n.l; lights carry irradiance over pi, as MuJoCo's diffuse.
fn ggx(n: vec3<f32>, l: vec3<f32>, view: vec3<f32>, base: vec3<f32>, rough: f32, metal: f32) -> vec3<f32> {
    let ndl = max(dot(n, l), 0.0);
    if (ndl <= 0.0) { return vec3<f32>(0.0); }
    let h = normalize(l + view);
    let ndh = max(dot(n, h), 0.0);
    let ndv = max(dot(n, view), 1e-4);
    let a = max(rough * rough, 2e-3);
    let a2 = a * a;
    let q = ndh * ndh * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * q * q);
    let vis = 0.5 / (ndl * sqrt(ndv * ndv * (1.0 - a2) + a2) + ndv * sqrt(ndl * ndl * (1.0 - a2) + a2));
    let f0 = mix(vec3<f32>(0.04), base, metal);
    let f = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - max(dot(view, h), 0.0), 5.0);
    return (base * (1.0 - metal) + PI * d * vis * f) * ndl;
}

fn reflected(n: vec3<f32>, l: vec3<f32>, view: vec3<f32>, base: vec3<f32>, rough: f32, metal: f32) -> vec3<f32> {
    if (mat.params.w > 0.5) { return ggx(n, l, view, base, rough, metal); }
    return phong(n, l, view, base);
}

// The split-sum environment BRDF, Karis's analytic fit (Unreal mobile).
fn env_brdf(f0: vec3<f32>, rough: f32, ndv: f32) -> vec3<f32> {
    let r = rough * vec4<f32>(-1.0, -0.0275, -0.572, 0.022) + vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let a004 = min(r.x * r.x, exp2(-9.28 * ndv)) * r.x + r.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + vec3<f32>(ab.y);
}

// The dome's radiance along a world direction, blurred by roughness (its texture's mips), or its flat radiance without a texture.
fn dome_light(d: vec3<f32>, rough: f32) -> vec3<f32> {
    if (frame.dome.w < 0.5) { return frame.ambient.rgb; }
    let v = normalize(frame.dome_from_world * d);
    let uv = vec2<f32>((atan2(v.z, v.x) + 0.5 * PI) / (2.0 * PI), acos(clamp(v.y, -1.0, 1.0)) / PI);
    return frame.dome.rgb * textureSampleLevel(dome_texture, dome_sampler, uv, rough * (frame.dome.w - 1.0)).rgb;
}

fn channel(t: vec4<f32>, c: f32) -> f32 {
    if (c > 2.5 && c < 3.5) { return t.a; }
    if (c > 1.5 && c < 2.5) { return t.b; }
    if (c > 0.5 && c < 1.5) { return t.g; }
    return t.r;
}

fn shade(v: VOut, front: bool) -> vec4<f32> {
    var st = v.uv;
    if (mat.st_u.w > 0.5) { st = vec2<f32>(dot(mat.st_u.xyz, vec3<f32>(st, 1.0)), dot(mat.st_v.xyz, vec3<f32>(st, 1.0))); }
    let uv = vec2<f32>(st.x, 1.0 - st.y);
    var base = mat.color.rgb;
    if (mat.params.z > 0.5) { base *= textureSample(albedo, albedo_sampler, uv).rgb * mat.diffuse_scale.rgb + mat.diffuse_bias.rgb; }
    if (mat.emission.w > 0.5) { base *= v.color.rgb; }
    // The texture's frame on the surface from screen derivatives (no authored tangents needed): Schüler's cotangent frame.
    let dp1 = dpdx(v.world);
    let dp2 = dpdy(v.world);
    let duv1 = dpdx(st);
    let duv2 = dpdy(st);
    var bump = vec3<f32>(0.0, 0.0, 1.0);
    if (mat.pbr.y > 0.5) { bump = textureSample(normal_map, normal_sampler, uv).xyz * mat.normal_scale.xyz + mat.normal_bias.xyz; }
    var rough = mat.params.x;
    if (mat.pbr.z > -0.5) { rough = channel(textureSample(roughness_map, roughness_sampler, uv), mat.pbr.z) * mat.maps.x + mat.maps.y; }
    var metal = mat.pbr.x;
    if (mat.pbr.w > -0.5) { metal = channel(textureSample(metallic_map, metallic_sampler, uv), mat.pbr.w) * mat.maps.z + mat.maps.w; }
    rough = clamp(rough, 0.0, 1.0);
    metal = clamp(metal, 0.0, 1.0);
    var geometric = normalize(v.normal);
    if (!front) { geometric = -geometric; }
    var n = geometric;
    if (mat.pbr.y > 0.5) {
        let across = cross(dp2, n);
        let down = cross(n, dp1);
        let t = across * duv1.x + down * duv2.x;
        let b = across * duv1.y + down * duv2.y;
        // Divided by n . (dp1 x dp2), which is negative: the framebuffer's y runs down.
        let scale = -inverseSqrt(max(max(dot(t, t), dot(b, b)), 1e-30));
        let bumped = (t * bump.x + b * bump.y) * scale + n * bump.z;
        n = select(n, normalize(bumped), dot(bumped, bumped) > 1e-12);
    }
    let view = normalize(frame.eye.xyz - v.world);
    // A bumped normal turned away from the eye on a face toward it is brought back to the horizon, so a steep normal map does not go black.
    if (mat.pbr.y > 0.5) { n = normalize(n + view * max(0.02 - dot(n, view), 0.0)); }
    // Ambient occlusion and contact shadows (ao.rs), and the vertices' baked occlusion, take ambient light away where something is near or above.
    let visible = textureLoad(ambient_visible, vec2<i32>(v.clip.xy), 0).r * v.color.a;
    var light = base * frame.ambient.rgb * visible + mat.emission.rgb;
    if (mat.params.w > 0.5) {
        // Metal has no diffuse; the dome reflects in the specular, and what it reflects the diffuse does not get.
        let f0 = mix(vec3<f32>(0.04), base, metal);
        let reflected_ray = reflect(-view, n);
        // Horizon occlusion (Russell, Marmoset): a bumped normal's reflection that dips under the surface sees the surface, not the dome.
        let horizon = clamp(1.0 + 1.3 * dot(reflected_ray, geometric), 0.0, 1.0);
        let specular = clamp(env_brdf(f0, rough, max(dot(n, view), 1e-4)), vec3<f32>(0.0), vec3<f32>(1.0)) * horizon * horizon;
        light = base * (1.0 - metal) * (vec3<f32>(1.0) - specular) * frame.ambient.rgb * visible + mat.emission.rgb
            + dome_light(reflected_ray, rough) * specular * visible;
    }
    if (frame.sun.w > 0.5) {
        light += frame.sun.rgb * reflected(n, frame.to_sun.xyz, view, base, rough, metal) * sunlit(v.world, geometric);
    }
    light += frame.headlight.rgb * reflected(n, view, view, base, rough, metal);
    let count = u32(frame.ambient.w);
    for (var i = 0u; i < count; i++) {
        let lamp = lamps[i];
        let to_lamp = lamp.position.xyz - v.world;
        let d2 = max(dot(to_lamp, to_lamp), 1e-6);
        let l = to_lamp * inverseSqrt(d2);
        let off_axis = dot(lamp.axis.xyz, -l);
        var facing = select(max(off_axis, 0.0), 1.0, lamp.position.w > 0.5);
        // UsdLux shaping: nothing outside the cone, its outer `softness` share fading in.
        if (lamp.axis.w > -1.0) {
            let edge = lamp.axis.w;
            facing *= smoothstep(edge, mix(edge, 1.0, lamp.intensity.w) + 1e-4, off_axis);
        }
        light += lamp.intensity.rgb * facing / d2 * reflected(n, l, view, base, rough, metal);
    }
    return vec4<f32>(light, mat.params.y);
}

@fragment fn fs(v: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    return shade(v, front);
}
"#;

// The dome's latlong texture behind everything, looked up along each pixel's ray as Hydra Storm does (+Y its top row, +Z its middle column).
const SKY: &str = r#"
struct Sky { inverse_view_proj: mat4x4<f32>, eye: vec4<f32>, dome_from_world: mat3x3<f32>, radiance: vec4<f32> };
@group(0) @binding(0) var<uniform> sky: Sky;
@group(0) @binding(1) var dome: texture_2d<f32>;
@group(0) @binding(2) var dome_sampler: sampler;

struct VOut { @builtin(position) clip: vec4<f32>, @location(0) ndc: vec2<f32> };

@vertex fn vs(@builtin(vertex_index) i: u32) -> VOut {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    var o: VOut;
    o.clip = vec4<f32>(xy, 0.0, 1.0);
    o.ndc = xy;
    return o;
}

@fragment fn fs(v: VOut) -> @location(0) vec4<f32> {
    // A point on the near plane (depth 1, reversed) along the pixel's ray.
    let near = sky.inverse_view_proj * vec4<f32>(v.ndc, 1.0, 1.0);
    let d = normalize(sky.dome_from_world * (near.xyz / near.w - sky.eye.xyz));
    let pi = 3.14159265;
    let uv = vec2<f32>((atan2(d.z, d.x) + 0.5 * pi) / (2.0 * pi), acos(clamp(d.y, -1.0, 1.0)) / pi);
    return vec4<f32>(sky.radiance.rgb * textureSampleLevel(dome, dome_sampler, fract(uv), 0.0).rgb, 1.0);
}
"#;

const SHADOW: &str = r#"
struct Frame { view_proj: mat4x4<f32>, light_view_proj: mat4x4<f32> };
@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var<uniform> model: mat4x4<f32>;

@vertex fn vs(@location(0) position: vec3<f32>, @location(3) i0: vec4<f32>, @location(4) i1: vec4<f32>, @location(5) i2: vec4<f32>, @location(6) i3: vec4<f32>, @location(7) n0: vec4<f32>, @location(8) n1: vec4<f32>, @location(9) n2: vec4<f32>) -> @builtin(position) vec4<f32> {
    return frame.light_view_proj * model * mat4x4<f32>(i0, i1, i2, i3) * vec4<f32>(position, 1.0);
}
"#;

/// The shown image as 4:2:0 YUV: luma at full size, and each 2x2 block's averaged chroma (BT.601 limited range, the coefficients and truncation openh264's RGB conversion uses).
const YUV: &str = r#"
@group(0) @binding(0) var shown: texture_2d<f32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

fn rgb(at: vec2<i32>) -> vec3<f32> {
    return floor(textureLoad(shown, at, 0).rgb * 255.0 + 0.5);
}

@fragment fn luma(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let c = rgb(vec2<i32>(p.xy));
    let y = floor(0.2578125 * c.r + 0.50390625 * c.g + 0.09765625 * c.b + 16.0);
    return vec4<f32>(y / 255.0, 0.0, 0.0, 1.0);
}

@fragment fn chroma(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let at = vec2<i32>(p.xy) * 2;
    let c = (rgb(at) + rgb(at + vec2<i32>(1, 0)) + rgb(at + vec2<i32>(0, 1)) + rgb(at + vec2<i32>(1, 1))) / 4.0;
    let u = floor(-0.1484375 * c.r - 0.2890625 * c.g + 0.4375 * c.b + 128.0);
    let v = floor(0.4375 * c.r - 0.3671875 * c.g - 0.0703125 * c.b + 128.0);
    return vec4<f32>(u / 255.0, v / 255.0, 0.0, 1.0);
}
"#;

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

/// The YUV conversion's targets and passes.
struct Yuv {
    luma: wgpu::Texture,
    chroma: wgpu::Texture,
    luma_view: wgpu::TextureView,
    chroma_view: wgpu::TextureView,
    luma_pipeline: wgpu::RenderPipeline,
    chroma_pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    /// Bytes a row of each plane takes in the readback buffer, and where the chroma plane starts.
    luma_row: u32,
    chroma_row: u32,
    chroma_at: u64,
}

const TONE: &str = r#"
struct Tone { egamut: mat3x3<f32>, range: vec4<f32>, grade: vec4<f32>, night: array<vec4<f32>, 3>, remap: vec4<f32> };
@group(0) @binding(4) var remap: texture_2d<f32>;
@group(0) @binding(0) var light: texture_2d<f32>;
@group(0) @binding(1) var lut: texture_3d<f32>;
@group(0) @binding(2) var lut_sampler: sampler;
@group(0) @binding(3) var<uniform> tone: Tone;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

// The sRGB transfer curve IEC 61966-2-1 defines.
fn srgb(x: vec3<f32>) -> vec3<f32> {
    let c = clamp(x, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, 12.92 * c, c <= vec3<f32>(0.0031308));
}

// Khronos PBR Neutral (KhronosGroup/ToneMapping).
fn neutral(color: vec3<f32>) -> vec3<f32> {
    let start = 0.8 - 0.04;
    let desaturation = 0.15;
    let low = min(color.r, min(color.g, color.b));
    let offset = select(0.04, low - 6.25 * low * low, low < 0.08);
    var c = color - offset;
    let peak = max(c.r, max(c.g, c.b));
    if (peak < start) { return c; }
    let span = 1.0 - start;
    let new_peak = 1.0 - span * span / (peak + span - start);
    c *= new_peak / peak;
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(c, vec3<f32>(new_peak), g);
}

// The night grade on the shown image: the darks desaturated and tinted toward the shadow tint, the lights toward the highlight tint, a black point, and grain that changes every frame.
fn night(shown: vec3<f32>, p: vec2<f32>) -> vec4<f32> {
    let luma = dot(shown, vec3<f32>(0.2126, 0.7152, 0.0722));
    var o = vec3<f32>(luma) + mix(tone.night[1].w, 1.0, smoothstep(0.0, 0.5, luma)) * (shown - vec3<f32>(luma));
    o *= mix(tone.night[0].rgb, tone.night[1].rgb, smoothstep(0.1, 0.9, luma));
    o = max(o - vec3<f32>(tone.night[0].w), vec3<f32>(0.0)) / (1.0 - tone.night[0].w);
    let seed = dot(p + vec2<f32>(tone.night[2].y * 37.0, tone.night[2].y * 17.0), vec2<f32>(12.9898, 78.233));
    o += vec3<f32>(tone.night[2].x * (fract(sin(seed) * 43758.5453) - 0.5));
    return vec4<f32>(clamp(o, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// The drawn light a shown pixel sees: its own texel, or through a distorted lens the drawn pinhole's light at the remap's point (bilinear).
fn drawn(p: vec2<f32>) -> vec3<f32> {
    if (tone.remap.x < 0.5) { return textureLoad(light, vec2<i32>(p), 0).rgb; }
    let limit = vec2<i32>(textureDimensions(light)) - vec2<i32>(1);
    let at = textureLoad(remap, vec2<i32>(p), 0).xy;
    let low = clamp(vec2<i32>(floor(at)), vec2<i32>(0), limit);
    let high = min(low + vec2<i32>(1), limit);
    let f = clamp(at - floor(at), vec2<f32>(0.0), vec2<f32>(1.0));
    let top = mix(textureLoad(light, low, 0).rgb, textureLoad(light, vec2<i32>(high.x, low.y), 0).rgb, f.x);
    let bottom = mix(textureLoad(light, vec2<i32>(low.x, high.y), 0).rgb, textureLoad(light, high, 0).rgb, f.x);
    return mix(top, bottom, f.y);
}

@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    // A vignette: the light falls off as the squared distance from the middle, by `grade.z` at the corners.
    let size = vec2<f32>(textureDimensions(light));
    let off = (p.xy - 0.5 * size) / (0.5 * size);
    let c = drawn(p.xy) * (1.0 - tone.grade.z * 0.5 * dot(off, off));
    let curve = tone.range.z;
    // No curve: the light clipped at 1, as MuJoCo writes it.
    if (curve < 0.5) { return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0); }
    if (curve < 1.5) { return night(srgb(c), p.xy); }
    if (curve > 2.5) { return night(srgb(neutral(c)), p.xy); }
    // AgX: Linear Rec.709 -> E-Gamut, the lg2 allocation, the LUT, then Rec.1886's 2.4 power to sRGB.
    let low = tone.range.x;
    let high = tone.range.y;
    let stops = log2(max(tone.egamut * c, vec3<f32>(exp2(low))));
    var encoded = clamp((stops - low) / (high - low), vec3<f32>(0.0), vec3<f32>(1.0));
    // An AgX look in its log encoding (Blender's log-style grading): contrast about middle grey, then saturation.
    let pivot = (log2(0.18) - low) / (high - low);
    encoded = clamp(vec3<f32>(pivot) + tone.grade.x * (encoded - vec3<f32>(pivot)), vec3<f32>(0.0), vec3<f32>(1.0));
    let luma = dot(encoded, vec3<f32>(0.2126, 0.7152, 0.0722));
    encoded = clamp(vec3<f32>(luma) + tone.grade.y * (encoded - vec3<f32>(luma)), vec3<f32>(0.0), vec3<f32>(1.0));
    let n = tone.range.w;
    let at = (encoded * (n - 1.0) + 0.5) / n;
    // The LUT's red runs slowest, so it is the texture's depth.
    let code = textureSampleLevel(lut, lut_sampler, vec3<f32>(at.b, at.g, at.r), 0.0).rgb;
    return night(srgb(pow(clamp(code, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.4))), p.xy);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SkyUniform {
    inverse_view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    dome_from_world: [[f32; 4]; 3],
    radiance: [f32; 4],
}

/// The dome's texture drawn behind the stage.
struct Sky {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    buffer: wgpu::Buffer,
    uniform: SkyUniform,
}

#[derive(Clone)]
struct Draw {
    buffer: wgpu::Buffer,
    count: u32,
    material: usize,
    /// Its body's slot in the bodies' uniform buffer, 0 for the world's own.
    slot: u32,
    /// Its triangles a cell of the world at a time (first vertex, vertex count, bounds), for culling; one covering everything for a moving body's.
    chunks: Vec<Chunk>,
    /// A shared mesh's placements (indices into the renderer's `placed`), None for geometry drawn once.
    placements: Option<std::sync::Arc<Vec<u32>>>,
    /// The instances this view draws it with this frame (0..1, the identity, for geometry drawn once).
    visible: std::ops::Range<u32>,
    /// The instances the sun's shadow of the still world draws it with.
    shadowed: std::ops::Range<u32>,
}

/// A placement as the GPU takes it: its frame and the inverse transpose turning its normals (columns, padded).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    model: [[f32; 4]; 4],
    normal: [[f32; 4]; 3],
}

impl Instance {
    const IDENTITY: Instance = Instance {
        model: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        normal: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
    };

    fn of(transform: &Mat4) -> Instance {
        let n = Mat3::from_mat4(*transform).inverse().transpose();
        Instance {
            model: transform.to_cols_array_2d(),
            normal: [n.x_axis.extend(0.0).to_array(), n.y_axis.extend(0.0).to_array(), n.z_axis.extend(0.0).to_array()],
        }
    }
}

/// A placement as a view culls and picks it: its instance, its world bounding sphere, and its level of detail.
struct Placed {
    instance: Instance,
    center: Vec3,
    radius: f32,
    moves: bool,
    lod: Option<(u32, u8)>,
}

/// The instance buffer's layout: a placement's frame (locations 3-6) and its normals' (7-9), one per instance.
const INSTANCE_ATTRIBUTES: [wgpu::VertexAttribute; 7] = wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32x4, 9 => Float32x4];

fn instance_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Instance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE_ATTRIBUTES,
    }
}

#[derive(Clone)]
struct Chunk {
    vertices: std::ops::Range<u32>,
    low: Vec3,
    high: Vec3,
}

/// The edge of a world cell a static part's triangles are culled by, meters.
const CELL: f32 = 16.0;

/// `vertices` (whole triangles) reordered a cell at a time by each triangle's center, and each cell's run and bounds.
fn chunked(vertices: &[Vertex]) -> (Vec<Vertex>, Vec<Chunk>) {
    let cell = |t: &[Vertex]| {
        let center = t.iter().fold(Vec3::ZERO, |sum, v| sum + Vec3::from(v.position)) / 3.0;
        (center / CELL).floor().as_ivec3().to_array()
    };
    let mut triangles: Vec<&[Vertex]> = vertices.chunks_exact(3).collect();
    triangles.sort_by_key(|t| cell(t));
    let mut ordered = Vec::with_capacity(vertices.len());
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut last = None;
    for t in triangles {
        let key = cell(t);
        if last != Some(key) {
            last = Some(key);
            let at = ordered.len() as u32;
            chunks.push(Chunk { vertices: at..at, low: Vec3::splat(f32::MAX), high: Vec3::splat(f32::MIN) });
        }
        if let Some(chunk) = chunks.last_mut() {
            for v in t {
                chunk.low = chunk.low.min(Vec3::from(v.position));
                chunk.high = chunk.high.max(Vec3::from(v.position));
            }
            chunk.vertices.end += 3;
        }
        ordered.extend_from_slice(t);
    }
    (ordered, chunks)
}

/// The four side planes of a view-projection's frustum (a point p is inside where plane . (p, 1) >= 0 for each).
fn frustum(view_proj: Mat4) -> [glam::Vec4; 4] {
    let rows = view_proj.transpose();
    [rows.w_axis + rows.x_axis, rows.w_axis - rows.x_axis, rows.w_axis + rows.y_axis, rows.w_axis - rows.y_axis]
}

/// Whether a box is at least partly inside the planes.
fn seen(planes: &[glam::Vec4; 4], low: Vec3, high: Vec3) -> bool {
    planes.iter().all(|p| {
        let far = Vec3::new(
            if p.x >= 0.0 { high.x } else { low.x },
            if p.y >= 0.0 { high.y } else { low.y },
            if p.z >= 0.0 { high.z } else { low.z },
        );
        p.truncate().dot(far) + p.w >= 0.0
    })
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Every shared mesh's placements, shared by the views.
    placed: std::sync::Arc<Vec<Placed>>,
    lods: std::sync::Arc<Vec<crate::scene::LodGroup>>,
    /// Each lod group's level this view draws (u8::MAX before its first frame).
    levels: Vec<u8>,
    /// This view's instances this frame: the identity first, then each shared draw's visible placements.
    instances: wgpu::Buffer,
    staged: Vec<Instance>,
    /// The still world's instances for the sun's shadow (every placement at its most detailed level).
    shadow_instances: wgpu::Buffer,
    pub adapter: wgpu::AdapterInfo,
    options: Options,
    frame_buffer: wgpu::Buffer,
    frame_bind: wgpu::BindGroup,
    /// Ambient occlusion and contact shadows, multiplied into the shade pass's ambient.
    ambient: crate::ao::Ambient,
    shadow_bind: wgpu::BindGroup,
    bodies_buffer: wgpu::Buffer,
    bodies_bind: wgpu::BindGroup,
    materials: Vec<(wgpu::BindGroup, bool)>,
    opaque: wgpu::RenderPipeline,
    blended: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    tone_pipeline: wgpu::RenderPipeline,
    tone_bind: wgpu::BindGroup,
    /// The tone pass's uniform, its grain reseeded each frame.
    tone_buffer: wgpu::Buffer,
    tone: ToneUniform,
    statics: Vec<Draw>,
    moving: Vec<Draw>,
    /// A model matrix's slot in the bodies' uniform buffer: the device's dynamic-offset alignment.
    slot: u64,
    /// The bodies that move, by the slot their model matrix has.
    slots: Vec<usize>,
    shadow: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    /// The shadow of the world's own parts, drawn once and copied under the moving bodies' each frame.
    static_shadow: Option<wgpu::Texture>,
    shadow_drawn: bool,
    multisampled: Option<wgpu::TextureView>,
    light: wgpu::TextureView,
    depth: wgpu::TextureView,
    shown: wgpu::Texture,
    shown_view: wgpu::TextureView,
    /// Two readback buffers, so one frame is drawn while the last is read; `next` is the one the next frame takes.
    readback: Vec<wgpu::Buffer>,
    ready: Vec<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    submissions: Vec<Option<wgpu::SubmissionIndex>>,
    next: usize,
    /// The readback buffer of the frame `render_into` started last.
    pending: Option<usize>,
    /// The image it hands back, the lens's (the drawn pinhole is larger when a distortion is resampled from it).
    output: (u32, u32),
    /// Its format, and the YUV conversion when it is one.
    format: Format,
    yuv: Option<Yuv>,
    row: u32,
    sky: Vec3,
    /// The dome's texture, drawn over `sky` when it has one.
    sky_texture: Option<Sky>,
    light_view_proj: Mat4,
    frame: FrameUniform,
}

/// A texture file decoded to RGBA and its mip chain down to 1x1 (each level the last one halved, a triangle filter).
fn mips(path: &str) -> Result<Vec<image::RgbaImage>, String> {
    let image = image::open(path)
        .map_err(|e| format!("{path}: {e}"))?
        .to_rgba8();
    let levels = 32 - image.width().max(image.height()).leading_zeros();
    let mut chain = Vec::with_capacity(levels as usize);
    let mut level = image;
    for _ in 1..levels {
        let (w, h) = ((level.width() / 2).max(1), (level.height() / 2).max(1));
        let next = image::imageops::resize(&level, w, h, image::imageops::FilterType::Triangle);
        chain.push(level);
        level = next;
    }
    chain.push(level);
    Ok(chain)
}

/// Every file's mip chain, decoded on all cores a batch at a time (so only a batch's pixels are held at once), each batch handed to `upload` in order.
fn decode_all(
    files: &[(String, bool)],
    mut upload: impl FnMut(&(String, bool), Vec<image::RgbaImage>) -> Result<(), String>,
) -> Result<(), String> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    for batch in files.chunks(threads * 4) {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let decoded: Vec<std::sync::Mutex<Option<Result<Vec<image::RgbaImage>, String>>>> =
            batch.iter().map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            for _ in 0..threads.min(batch.len()) {
                scope.spawn(|| loop {
                    let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let (Some(file), Some(slot)) = (batch.get(at), decoded.get(at)) else {
                        break;
                    };
                    let chain = mips(&file.0);
                    *slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(chain);
                });
            }
        });
        for (file, slot) in batch.iter().zip(decoded) {
            let chain = slot
                .into_inner()
                .unwrap_or_else(|p| p.into_inner())
                .ok_or_else(|| format!("{}: not decoded", file.0))??;
            upload(file, chain)?;
        }
    }
    Ok(())
}

/// A texture of `chain`'s levels, sRGB unless `raw`.
fn texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: &str,
    raw: bool,
    chain: &[image::RgbaImage],
) -> Result<wgpu::TextureView, String> {
    let top = chain.first().ok_or_else(|| format!("{path}: no pixels"))?;
    let format = if raw {
        wgpu::TextureFormat::Rgba8Unorm
    } else {
        wgpu::TextureFormat::Rgba8UnormSrgb
    };
    let made = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(path),
        size: wgpu::Extent3d {
            width: top.width(),
            height: top.height(),
            depth_or_array_layers: 1,
        },
        mip_level_count: chain.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (mip, level) in chain.iter().enumerate() {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &made,
                mip_level: mip as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            level,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * level.width()),
                rows_per_image: Some(level.height()),
            },
            wgpu::Extent3d {
                width: level.width(),
                height: level.height(),
                depth_or_array_layers: 1,
            },
        );
    }
    Ok(made.create_view(&Default::default()))
}

/// A latlong HDR image (half floats, linear, with its mips: rougher reflections read blurrier levels), its mean radiance over the sphere (each row weighted by the solid angle it spans), and its mip count.
fn latlong(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: &str,
) -> Result<(wgpu::TextureView, Vec3, u32), String> {
    let image = image::open(path)
        .map_err(|e| format!("{path}: {e}"))?
        .to_rgba32f();
    let (width, height) = image.dimensions();
    let (mut sum, mut weights) = (Vec3::ZERO, 0.0);
    for (y, row) in image.rows().enumerate() {
        let weight = (std::f32::consts::PI * (y as f32 + 0.5) / height as f32).sin();
        for pixel in row {
            sum += Vec3::new(pixel[0], pixel[1], pixel[2]) * weight;
            weights += weight;
        }
    }
    let levels = 32 - width.max(height).leading_zeros();
    let made = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(path),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    // Each level the last one's 2x2 boxes averaged.
    let (mut level, mut size) = (image.into_raw(), (width, height));
    for mip in 0..levels {
        let texels: Vec<u16> = level.iter().map(|&c| half(c)).collect();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &made, mip_level: mip, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8 * size.0), rows_per_image: Some(size.1) },
            wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
        );
        let next = ((size.0 / 2).max(1), (size.1 / 2).max(1));
        let mut smaller = vec![0.0f32; (next.0 * next.1 * 4) as usize];
        for y in 0..next.1 {
            for x in 0..next.0 {
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (sx, sy) = ((2 * x + dx).min(size.0 - 1), (2 * y + dy).min(size.1 - 1));
                    for c in 0..4 {
                        smaller[((y * next.0 + x) * 4 + c) as usize] += level[((sy * size.0 + sx) * 4 + c) as usize] / 4.0;
                    }
                }
            }
        }
        (level, size) = (smaller, next);
    }
    Ok((made.create_view(&Default::default()), sum / weights.max(f32::EPSILON), levels))
}

fn uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    dynamic: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
    dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: dimension,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32, kind: wgpu::SamplerBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(kind),
        count: None,
    }
}

fn curve(tone_map: Option<&str>) -> f32 {
    match tone_map {
        None => 0.0,
        Some("agx") => 2.0,
        Some("neutral") => 3.0,
        Some("linear" | "none") => 1.0,
        Some(other) => {
            tracing::warn!("{other} tone mapping is not implemented; showing it without a curve");
            1.0
        }
    }
}

impl Renderer {
    /// A renderer of `scene` without the parts of `hidden` bodies; `slot_of` names each moving body's parts.
    pub fn new(
        scene: &Scene,
        moving: &BTreeSet<usize>,
        hidden: &BTreeSet<usize>,
        agx: &Agx,
        options: Options,
    ) -> Result<Renderer, String> {
        Renderer::build(scene, moving, hidden, agx, options, None)
    }

    /// Another view of the same scene on the same GPU: its own lens, targets, culling, occlusion and readback; the scene's buffers, textures and materials shared with this one.
    pub fn view(&self, scene: &Scene, agx: &Agx, options: Options) -> Result<Renderer, String> {
        Renderer::build(scene, &BTreeSet::new(), &BTreeSet::new(), agx, options, Some(self))
    }

    /// The GPU device every view of a scene shares.
    fn gpu() -> Result<(wgpu::AdapterInfo, wgpu::Device, wgpu::Queue), String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .map_err(|e| {
            format!(
                "no GPU adapter (a software one, lavapipe or llvmpipe, does without a GPU): {e}"
            )
        })?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("usdcam"),
            // A "black" wrap clamps to a transparent border where the GPU has one.
            required_features: adapter.features() & wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER,
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| e.to_string())?;
        Ok((adapter.get_info(), device, queue))
    }

    fn build(
        scene: &Scene,
        moving: &BTreeSet<usize>,
        hidden: &BTreeSet<usize>,
        agx: &Agx,
        options: Options,
        shared: Option<&Renderer>,
    ) -> Result<Renderer, String> {
        let (info, device, queue) = match shared {
            Some(r) => (r.adapter.clone(), r.device.clone(), r.queue.clone()),
            None => Renderer::gpu()?,
        };
        let samples = if options.samples > 1 { 4 } else { 1 };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shade"),
            source: wgpu::ShaderSource::Wgsl(
                SHADER
                    .replace("__SPECULAR__", &format!("{:?}", options.style.specular))
                    .into(),
            ),
        });
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow"),
            source: wgpu::ShaderSource::Wgsl(SHADOW.into()),
        });
        let tone_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("tone"),
            source: wgpu::ShaderSource::Wgsl(TONE.into()),
        });

        let shadow_size = if options.shadows {
            options.shadow_size.max(1)
        } else {
            1
        };
        let shadow_texture = |usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("shadow"),
                size: wgpu::Extent3d {
                    width: shadow_size,
                    height: shadow_size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH,
                usage,
                view_formats: &[],
            })
        };
        let shadow = shadow_texture(
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
        );
        let shadow_view = shadow.create_view(&Default::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame"),
            size: std::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lamps: Vec<LampUniform> = if options.lamps {
            scene
                .lamps
                .iter()
                .map(|l| LampUniform {
                    position: [
                        l.position.x,
                        l.position.y,
                        l.position.z,
                        if l.omni { 1.0 } else { 0.0 },
                    ],
                    axis: [l.axis.x, l.axis.y, l.axis.z, l.cone],
                    intensity: [l.intensity.x, l.intensity.y, l.intensity.z, l.softness],
                })
                .collect()
        } else {
            Vec::new()
        };
        // A storage buffer may not be empty, so a stage without lamps has one dark one.
        let lamp_data = if lamps.is_empty() {
            vec![LampUniform::zeroed_lamp()]
        } else {
            lamps.clone()
        };
        let lamp_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lamps"),
            contents: bytemuck::cast_slice(&lamp_data),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, false),
                texture_entry(
                    1,
                    wgpu::TextureSampleType::Depth,
                    wgpu::TextureViewDimension::D2,
                ),
                sampler_entry(2, wgpu::SamplerBindingType::Comparison),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture_entry(4, wgpu::TextureSampleType::Float { filterable: false }, wgpu::TextureViewDimension::D2),
                texture_entry(5, wgpu::TextureSampleType::Float { filterable: true }, wgpu::TextureViewDimension::D2),
                sampler_entry(6, wgpu::SamplerBindingType::Filtering),
            ],
        });
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX, false)],
        });
        let shadow_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow"),
            layout: &shadow_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buffer.as_entire_binding(),
            }],
        });

        // Slot 0 is the world's own frame; each moving body that is drawn has the next.
        let slot = u64::from(device.limits().min_uniform_buffer_offset_alignment)
            .max(std::mem::size_of::<Mat4>() as u64);
        let slots: Vec<usize> = match shared {
            Some(r) => r.slots.clone(),
            None => moving
            .iter()
            .copied()
            .filter(|body| {
                // Drawn as a baked part or as a placed (instanced) mesh.
                !hidden.contains(body)
                    && (scene.parts.iter().any(|p| p.body == Some(*body)) || scene.placements.iter().any(|p| p.body == Some(*body)))
            })
            .collect(),
        };
        let slot_of: HashMap<usize, u32> = slots
            .iter()
            .enumerate()
            .map(|(i, &body)| (body, i as u32 + 1))
            .collect();
        let bodies_buffer = match shared {
            Some(r) => r.bodies_buffer.clone(),
            None => device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bodies"),
                size: slot * (slots.len() as u64 + 1),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };
        queue.write_buffer(
            &bodies_buffer,
            0,
            bytemuck::bytes_of(&Mat4::IDENTITY.to_cols_array()),
        );
        let model_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX, true)],
        });
        let bodies_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bodies"),
            layout: &model_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &bodies_buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(64),
                }),
            }],
        });

        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT, false),
                texture_entry(
                    1,
                    wgpu::TextureSampleType::Float { filterable: true },
                    wgpu::TextureViewDimension::D2,
                ),
                sampler_entry(2, wgpu::SamplerBindingType::Filtering),
                texture_entry(3, wgpu::TextureSampleType::Float { filterable: true }, wgpu::TextureViewDimension::D2),
                sampler_entry(4, wgpu::SamplerBindingType::Filtering),
                texture_entry(5, wgpu::TextureSampleType::Float { filterable: true }, wgpu::TextureViewDimension::D2),
                sampler_entry(6, wgpu::SamplerBindingType::Filtering),
                texture_entry(7, wgpu::TextureSampleType::Float { filterable: true }, wgpu::TextureViewDimension::D2),
                sampler_entry(8, wgpu::SamplerBindingType::Filtering),
            ],
        });
        // One sampler per pair of UsdUVTexture wrap modes ("black" clamps to a transparent border where the GPU can).
        let border = device.features().contains(wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER);
        let address = |wrap: Wrap| match wrap {
            Wrap::Repeat => wgpu::AddressMode::Repeat,
            Wrap::Clamp => wgpu::AddressMode::ClampToEdge,
            Wrap::Mirror => wgpu::AddressMode::MirrorRepeat,
            Wrap::Black if border => wgpu::AddressMode::ClampToBorder,
            Wrap::Black => wgpu::AddressMode::ClampToEdge,
        };
        let mut samplers: HashMap<[Wrap; 2], wgpu::Sampler> = HashMap::new();
        let mut sampler = |wrap: [Wrap; 2]| {
            samplers
                .entry(wrap)
                .or_insert_with(|| {
                    device.create_sampler(&wgpu::SamplerDescriptor {
                        address_mode_u: address(wrap[0]),
                        address_mode_v: address(wrap[1]),
                        mag_filter: wgpu::FilterMode::Linear,
                        min_filter: wgpu::FilterMode::Linear,
                        mipmap_filter: wgpu::FilterMode::Linear,
                        border_color: wrap.contains(&Wrap::Black).then_some(wgpu::SamplerBorderColor::TransparentBlack),
                        ..Default::default()
                    })
                })
                .clone()
        };
        let white = device
            .create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: Some("white"),
                    size: wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &[255, 255, 255, 255],
            )
            .create_view(&Default::default());
        let materials = match shared {
            Some(r) => r.materials.clone(),
            None => {
        let mut wanted: Vec<(String, bool)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for material in &scene.materials {
            let maps = [&material.normal_map, &material.roughness_map, &material.metallic_map];
            let files = material.texture.iter().cloned().chain(maps.into_iter().flatten().map(|m| (m.file.clone(), m.raw)));
            for file in files {
                if seen.insert(file.clone()) {
                    wanted.push(file);
                }
            }
        }
        let mut files: HashMap<(String, bool), wgpu::TextureView> = HashMap::new();
        decode_all(&wanted, |file, chain| {
            files.insert(file.clone(), texture(&device, &queue, &file.0, file.1, &chain)?);
            Ok(())
        })?;
        let mut materials = Vec::new();
        for material in &scene.materials {
            let view = match &material.texture {
                Some(file) => files.get(file).unwrap_or(&white),
                None => &white,
            };
            let map = |map: &Option<Map>| match map {
                Some(m) => (files.get(&(m.file.clone(), m.raw)).unwrap_or(&white), m.wrap),
                None => (&white, [Wrap::Repeat; 2]),
            };
            let (normal_view, normal_wrap) = map(&material.normal_map);
            let (roughness_view, roughness_wrap) = map(&material.roughness_map);
            let (metallic_view, metallic_wrap) = map(&material.metallic_map);
            // A map's channel (an rgb output reads red) and that channel's scale and bias.
            let terms = |map: &Option<Map>| match map {
                Some(m) => {
                    let c = usize::from(m.channel.min(3)) * usize::from(m.channel < 4);
                    (f32::from(m.channel.min(3)) * f32::from(u8::from(m.channel < 4)), m.scale[c], m.bias[c])
                }
                None => (-1.0, 1.0, 0.0),
            };
            let (roughness_channel, roughness_scale, roughness_bias) = terms(&material.roughness_map);
            let (metallic_channel, metallic_scale, metallic_bias) = terms(&material.metallic_map);
            let (normal_scale, normal_bias) =
                material.normal_map.as_ref().map_or(([2.0, 2.0, 2.0, 1.0], [-1.0, -1.0, -1.0, 0.0]), |m| (m.scale, m.bias));
            let transform = material.st_transform.unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
            let transformed = if material.st_transform.is_some() { 1.0 } else { 0.0 };
            let uniform = MaterialUniform {
                color: [material.color[0], material.color[1], material.color[2], 1.0],
                emission: [
                    material.emission[0],
                    material.emission[1],
                    material.emission[2],
                    if material.vertex_color { 1.0 } else { 0.0 },
                ],
                params: [
                    material.roughness,
                    material.opacity,
                    if material.texture.is_some() { 1.0 } else { 0.0 },
                    if material.physical() { 1.0 } else { 0.0 },
                ],
                diffuse_scale: material.texture_scale,
                diffuse_bias: material.texture_bias,
                pbr: [
                    material.metallic.unwrap_or(0.0),
                    if material.normal_map.is_some() { 1.0 } else { 0.0 },
                    roughness_channel,
                    metallic_channel,
                ],
                maps: [roughness_scale, roughness_bias, metallic_scale, metallic_bias],
                normal_scale,
                normal_bias,
                st_u: [transform[0][0], transform[0][1], transform[0][2], transformed],
                st_v: [transform[1][0], transform[1][1], transform[1][2], transformed],
            };
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("material"),
                contents: bytemuck::bytes_of(&uniform),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("material"),
                layout: &material_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&sampler(material.texture_wrap)),
                    },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(normal_view) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&sampler(normal_wrap)) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(roughness_view) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&sampler(roughness_wrap)) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(metallic_view) },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&sampler(metallic_wrap)) },
                ],
            });
            materials.push((bind, material.opacity < 1.0));
        }
        materials
            }
        };

        let (mut statics, moved) = match shared {
            Some(r) => (r.statics.clone(), r.moving.clone()),
            None => {
        let (mut statics, mut moved) = (Vec::new(), Vec::new());
        for part in &scene.parts {
            let shown = part.body.is_none_or(|body| !hidden.contains(&body));
            let opacity = scene
                .materials
                .get(part.material)
                .map_or(1.0, |m| m.opacity);
            if !shown || part.vertices.is_empty() || opacity <= 0.0 {
                continue;
            }
            let slot = part
                .body
                .and_then(|body| slot_of.get(&body).copied())
                .unwrap_or(0);
            let count = part.vertices.len() as u32;
            let (ordered, chunks) = if slot == 0 && options.cull {
                chunked(&part.vertices)
            } else {
                let everywhere = Chunk { vertices: 0..count, low: Vec3::splat(f32::MIN), high: Vec3::splat(f32::MAX) };
                (part.vertices.clone(), vec![everywhere])
            };
            let draw = Draw {
                buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("part"),
                    contents: bytemuck::cast_slice(&ordered),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
                count,
                material: part.material,
                slot,
                chunks,
                placements: None,
                visible: 0..1,
                shadowed: 0..1,
            };
            if slot == 0 {
                statics.push(draw)
            } else {
                moved.push(draw)
            }
        }
        // Each shared mesh's placements by material and body: one vertex buffer per mesh, one instanced draw per group.
        let buffers: Vec<wgpu::Buffer> = scene
            .meshes
            .iter()
            .map(|m| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mesh"),
                    contents: bytemuck::cast_slice(&m.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                })
            })
            .collect();
        let mut groups: std::collections::BTreeMap<(usize, usize, u32), Vec<u32>> = Default::default();
        for (index, p) in scene.placements.iter().enumerate() {
            let shown = p.body.is_none_or(|body| !hidden.contains(&body));
            let opacity = scene.materials.get(p.material).map_or(1.0, |m| m.opacity);
            if !shown || opacity <= 0.0 {
                continue;
            }
            let slot = p.body.and_then(|body| slot_of.get(&body).copied()).unwrap_or(0);
            groups.entry((p.mesh, p.material, slot)).or_default().push(index as u32);
        }
        for ((mesh, material, slot), placements) in groups {
            let count = scene.meshes[mesh].vertices.len() as u32;
            let draw = Draw {
                buffer: buffers[mesh].clone(),
                count,
                material,
                slot,
                chunks: vec![Chunk { vertices: 0..count, low: Vec3::splat(f32::MIN), high: Vec3::splat(f32::MAX) }],
                placements: Some(std::sync::Arc::new(placements)),
                visible: 0..0,
                shadowed: 0..0,
            };
            if slot == 0 {
                statics.push(draw)
            } else {
                moved.push(draw)
            }
        }
        (statics, moved)
            }
        };

        let (placed, lods, shadow_instances) = match shared {
            Some(r) => (r.placed.clone(), r.lods.clone(), r.shadow_instances.clone()),
            None => {
                let placed: Vec<Placed> = scene
                    .placements
                    .iter()
                    .map(|p| {
                        let mesh = &scene.meshes[p.mesh];
                        let center = p.transform.transform_point3((mesh.low + mesh.high) / 2.0);
                        let scale = Mat3::from_mat4(p.transform).to_cols_array().chunks(3).map(|c| Vec3::from_slice(c).length()).fold(0.0, f32::max);
                        Placed {
                            instance: Instance::of(&p.transform),
                            center,
                            radius: (mesh.high - mesh.low).length() / 2.0 * scale,
                            moves: p.body.is_some_and(|b| slot_of.contains_key(&b)),
                            lod: p.lod,
                        }
                    })
                    .collect();
                // The still world's shadow draws each placement at its most detailed level, after the identity.
                let mut shadowing = vec![Instance::IDENTITY];
                for draw in statics.iter_mut() {
                    if let Some(placements) = &draw.placements {
                        let first = shadowing.len() as u32;
                        shadowing.extend(
                            placements
                                .iter()
                                .map(|&i| &placed[i as usize])
                                .filter(|p| p.lod.is_none_or(|(_, level)| level == 0))
                                .map(|p| p.instance),
                        );
                        draw.shadowed = first..shadowing.len() as u32;
                    }
                }
                let shadow_instances = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("shadow instances"),
                    contents: bytemuck::cast_slice(&shadowing),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                (std::sync::Arc::new(placed), std::sync::Arc::new(scene.lods.clone()), shadow_instances)
            }
        };
        let (statics, moved) = (statics, moved);
        let instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances"),
            size: (std::mem::size_of::<Instance>() * (placed.len() + 1)) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let levels = vec![u8::MAX; lods.len()];
        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 10 => Unorm8x4],
        };
        let occlusion = crate::ao::Ambient::new(
            &device,
            options.grade.occlusion,
            (options.lens.width, options.lens.height),
            &frame_buffer,
            &model_layout,
            &[vertex_layout.clone(), instance_layout()],
            DEPTH,
        );
        // The dome's texture: the sky drawn behind the stage, and what physical materials reflect.
        let dome_texture = match scene.dome.as_ref().and_then(|d| d.texture.as_ref()) {
            Some((file, dome_from_world)) => Some((latlong(&device, &queue, file)?, *dome_from_world)),
            None => None,
        };
        let black = device
            .create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: Some("no dome"),
                    size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &[0; 8],
            )
            .create_view(&Default::default());
        let dome_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let frame_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame"),
            layout: &frame_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: lamp_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&occlusion.visible),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(dome_texture.as_ref().map_or(&black, |((view, _, _), _)| view)),
                },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&dome_sampler) },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shade"),
            bind_group_layouts: &[&frame_layout, &material_layout, &model_layout],
            push_constant_ranges: &[],
        });
        // Reversed depth (1 near, 0 at infinity): even across a building, a hair's breadth in front stays in front.
        let shade_pipeline = |label: &str, blend: Option<wgpu::BlendState>, write: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[vertex_layout.clone(), instance_layout()],
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: write,
                    depth_compare: wgpu::CompareFunction::Greater,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: samples,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: LIGHT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview: None,
                cache: None,
            })
        };
        let opaque = shade_pipeline("opaque", None, true);
        let blended = shade_pipeline("blended", Some(wgpu::BlendState::ALPHA_BLENDING), false);
        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow"),
                bind_group_layouts: &[&shadow_layout, &model_layout],
                push_constant_ranges: &[],
            });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow"),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[vertex_layout.clone(), instance_layout()],
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: None,
            multiview: None,
            cache: None,
        });

        let lut = device.create_texture_with_data(
            &queue,
            &wgpu::TextureDescriptor {
                label: Some("agx"),
                size: wgpu::Extent3d {
                    width: agx.size,
                    height: agx.size,
                    depth_or_array_layers: agx.size,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                // Half floats: filterable on every backend, and finer than the LUT's 16-bit code values need near 1.
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(
                &agx.lut
                    .iter()
                    .map(|c| c.map(|v| half(v.clamp(0.0, 1.0))))
                    .map(|[r, g, b]| [r, g, b, half(1.0)])
                    .collect::<Vec<[u16; 4]>>(),
            ),
        );
        let lut_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let column = |j: usize| {
            [
                agx.rec709_to_egamut[0][j],
                agx.rec709_to_egamut[1][j],
                agx.rec709_to_egamut[2][j],
                0.0,
            ]
        };
        let tone = ToneUniform {
            egamut: [column(0), column(1), column(2)],
            range: [
                agx.log2_range[0],
                agx.log2_range[1],
                curve(options.tone_map.as_deref()),
                agx.size as f32,
            ],
            grade: [
                options.grade.contrast,
                options.grade.saturation,
                options.grade.vignette,
                0.0,
            ],
            night: [
                options.grade.shadow_tint.extend(options.grade.black_point).to_array(),
                options.grade.highlight_tint.extend(options.grade.shadow_saturation).to_array(),
                [options.grade.grain, 0.0, 0.0, 0.0],
            ],
            remap: [if options.remap.is_some() { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
        };
        let tone_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tone"),
            contents: bytemuck::bytes_of(&tone),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let tone_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tone"),
            entries: &[
                texture_entry(
                    0,
                    wgpu::TextureSampleType::Float { filterable: false },
                    wgpu::TextureViewDimension::D2,
                ),
                texture_entry(
                    1,
                    wgpu::TextureSampleType::Float { filterable: true },
                    wgpu::TextureViewDimension::D3,
                ),
                sampler_entry(2, wgpu::SamplerBindingType::Filtering),
                uniform_entry(3, wgpu::ShaderStages::FRAGMENT, false),
                texture_entry(
                    4,
                    wgpu::TextureSampleType::Float { filterable: false },
                    wgpu::TextureViewDimension::D2,
                ),
            ],
        });
        let tone_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tone"),
            bind_group_layouts: &[&tone_layout],
            push_constant_ranges: &[],
        });
        let tone_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tone"),
            layout: Some(&tone_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &tone_shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &tone_shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(SHOWN.into())],
            }),
            multiview: None,
            cache: None,
        });

        let size = wgpu::Extent3d {
            width: options.lens.width,
            height: options.lens.height,
            depth_or_array_layers: 1,
        };
        let target = |format, count, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: count,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let multisampled = (samples > 1).then(|| {
            target(LIGHT, samples, wgpu::TextureUsages::RENDER_ATTACHMENT)
                .create_view(&Default::default())
        });
        let light = target(
            LIGHT,
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        )
        .create_view(&Default::default());
        let depth = target(DEPTH, samples, wgpu::TextureUsages::RENDER_ATTACHMENT)
            .create_view(&Default::default());
        let output = options
            .remap
            .as_ref()
            .map_or((options.lens.width, options.lens.height), |r| r.size());
        let shown = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shown"),
            size: wgpu::Extent3d { width: output.0, height: output.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHOWN,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let output_format = options.format;
        if options.format != Format::Rgb && (output.0 % 2 != 0 || output.1 % 2 != 0) {
            return Err(format!("a YUV 4:2:0 image is an even size, not {}x{}", output.0, output.1));
        }
        // Where each shown pixel reads the drawn light: the lens's distortion, or a 1x1 stand-in when there is none.
        let (remap_size, remap_data): ((u32, u32), Vec<[f32; 2]>) = match &options.remap {
            Some(r) => (r.size(), r.points().to_vec()),
            None => ((1, 1), vec![[0.0, 0.0]]),
        };
        let remap_view = device
            .create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: Some("remap"),
                    size: wgpu::Extent3d { width: remap_size.0, height: remap_size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rg32Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                bytemuck::cast_slice(&remap_data),
            )
            .create_view(&Default::default());
        let shown_view = shown.create_view(&Default::default());
        let aligned = |bytes: u32| {
            bytes.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
        };
        let row = aligned(output.0 * 4);
        let yuv = (options.format != Format::Rgb).then(|| {
            let plane = |label, format, size: (u32, u32)| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                })
            };
            let luma = plane("luma", wgpu::TextureFormat::R8Unorm, output);
            let chroma = plane("chroma", wgpu::TextureFormat::Rg8Unorm, (output.0 / 2, output.1 / 2));
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("yuv"),
                source: wgpu::ShaderSource::Wgsl(YUV.into()),
            });
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("yuv"),
                entries: &[texture_entry(
                    0,
                    wgpu::TextureSampleType::Float { filterable: false },
                    wgpu::TextureViewDimension::D2,
                )],
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("yuv"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
            let pipeline = |entry, format: wgpu::TextureFormat| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        targets: &[Some(format.into())],
                    }),
                    multiview: None,
                    cache: None,
                })
            };
            let shown_view = shown.create_view(&Default::default());
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("yuv"),
                layout: &layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&shown_view),
                }],
            });
            let (luma_row, chroma_row) = (aligned(output.0), aligned(output.0));
            Yuv {
                luma_view: luma.create_view(&Default::default()),
                chroma_view: chroma.create_view(&Default::default()),
                luma,
                chroma,
                luma_pipeline: pipeline("luma", wgpu::TextureFormat::R8Unorm),
                chroma_pipeline: pipeline("chroma", wgpu::TextureFormat::Rg8Unorm),
                bind,
                luma_row,
                chroma_row,
                chroma_at: u64::from(luma_row) * u64::from(output.1),
            }
        });
        let readback_size = match &yuv {
            Some(y) => y.chroma_at + u64::from(y.chroma_row) * u64::from(output.1 / 2),
            None => u64::from(row) * u64::from(output.1),
        };
        let readback: Vec<wgpu::Buffer> = (0..2)
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("readback"),
                    size: readback_size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let ready = (0..2).map(|_| std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))).collect();
        let lut_view = lut.create_view(&Default::default());
        let tone_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tone"),
            layout: &tone_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&light),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&lut_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tone_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&remap_view),
                },
            ],
        });

        // The sun's shadow covers the whole stage from outside it.
        let (low, high) = scene.bounds;
        let center = (low + high) / 2.0;
        let reach = ((high - low).length() / 2.0).max(f32::EPSILON);
        let shadows = options.shadows && scene.sun.as_ref().is_some_and(|s| s.shadows);
        let (light_view_proj, to_sun, sun) = match &scene.sun {
            Some(s) => {
                let d = s.direction.normalize_or(Vec3::NEG_Z);
                let up = if d.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
                let view = Mat4::look_at_rh(center - d * reach, center, up);
                let proj = Mat4::orthographic_rh(-reach, reach, -reach, reach, 0.0, 2.0 * reach);
                (
                    proj * view,
                    [-d.x, -d.y, -d.z, if shadows { 1.0 } else { 0.0 }],
                    [s.irradiance.x, s.irradiance.y, s.irradiance.z, 1.0],
                )
            }
            None => (Mat4::IDENTITY, [0.0, 0.0, 1.0, 0.0], [0.0; 4]),
        };
        let lit_by_stage = scene.sun.is_some() || scene.dome.is_some() || !lamps.is_empty();
        let headlight = options.headlight.unwrap_or(!lit_by_stage);
        let dome = scene.dome.as_ref().map_or(Vec3::ZERO, |d| d.radiance);
        // A textured dome lights a surface with its mean radiance; its sky is drawn from the texture itself.
        let (sky_texture, dome_light) = match &dome_texture {
            Some(((view, mean, _), dome_from_world)) => {
                tracing::info!(?mean, "the dome's sky is its texture");
                let sky = Self::sky(&device, view, dome, *dome_from_world, samples);
                (Some(sky), dome * *mean)
            }
            None => (None, dome),
        };
        let (dome_from_world, dome_levels) = dome_texture.as_ref().map_or((Mat3::IDENTITY, 0), |((_, _, levels), m)| (*m, *levels));
        let ambient = dome_light
            + if headlight {
                Vec3::splat(options.style.headlight_ambient)
            } else {
                Vec3::ZERO
            };
        let diffuse = if headlight {
            options.style.headlight_diffuse
        } else {
            0.0
        };
        let frame = FrameUniform {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            eye: [0.0; 4],
            to_sun,
            sun,
            ambient: [ambient.x, ambient.y, ambient.z, lamps.len() as f32],
            headlight: [diffuse, diffuse, diffuse, 0.0],
            shadow_texel: [2.0 * reach / shadow_size as f32, 0.0, 0.0, 0.0],
            dome_from_world: [
                dome_from_world.x_axis.extend(0.0).to_array(),
                dome_from_world.y_axis.extend(0.0).to_array(),
                dome_from_world.z_axis.extend(0.0).to_array(),
            ],
            dome: [dome.x, dome.y, dome.z, dome_levels as f32],
        };
        let static_shadow = (shadows && !moved.is_empty()).then(|| {
            shadow_texture(wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC)
        });
        tracing::info!(adapter = %info.name, backend = ?info.backend, parts = statics.len() + moved.len(), moving = slots.len(), lamps = lamps.len(), "camera renderer ready");
        Ok(Renderer {
            device,
            queue,
            adapter: info,
            options,
            frame_buffer,
            frame_bind,
            ambient: occlusion,
            shadow_bind,
            bodies_buffer,
            bodies_bind,
            materials,
            opaque,
            blended,
            shadow_pipeline,
            tone_pipeline,
            tone_bind,
            tone_buffer,
            tone,
            statics,
            slot,
            moving: moved,
            placed,
            lods,
            levels,
            instances,
            staged: Vec::new(),
            shadow_instances,
            slots,
            shadow,
            shadow_view,
            static_shadow,
            shadow_drawn: !shadows,
            multisampled,
            light,
            depth,
            shown,
            shown_view,
            readback,
            ready,
            submissions: vec![None, None],
            next: 0,
            pending: None,
            output,
            format: output_format,
            yuv,
            row,
            // MuJoCo's skybox shows the dome; without one, black.
            sky: dome_light,
            sky_texture,
            light_view_proj,
            frame,
        })
    }

    /// The pipeline drawing a dome's latlong `texture` times `radiance` behind the stage.
    fn sky(
        device: &wgpu::Device,
        texture: &wgpu::TextureView,
        radiance: Vec3,
        dome_from_world: Mat3,
        samples: u32,
    ) -> Sky {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky"),
            source: wgpu::ShaderSource::Wgsl(SKY.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT, false),
                texture_entry(
                    1,
                    wgpu::TextureSampleType::Float { filterable: true },
                    wgpu::TextureViewDimension::D2,
                ),
                sampler_entry(2, wgpu::SamplerBindingType::Filtering),
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sky"),
            address_mode_u: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let columns = dome_from_world.to_cols_array_2d();
        let uniform = SkyUniform {
            inverse_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            eye: [0.0; 4],
            dome_from_world: columns.map(|[x, y, z]| [x, y, z, 0.0]),
            radiance: radiance.extend(1.0).to_array(),
        };
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sky"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(texture),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            // Under everything: it neither tests nor writes depth, and is drawn first.
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(LIGHT.into())],
            }),
            multiview: None,
            cache: None,
        });
        Sky {
            pipeline,
            bind,
            buffer,
            uniform,
        }
    }

    /// The sun's shadow of `draws`: the still world's (`still`, every placement at full detail, from the shadow's own instances) or the moving bodies' (this frame's instances).
    fn draw_shadows<'a>(
        &'a self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clear: bool,
        draws: &'a [Draw],
    ) {
        let still = clear;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("shadow"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: target,
                depth_ops: Some(wgpu::Operations {
                    load: if clear {
                        wgpu::LoadOp::Clear(1.0)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.shadow_pipeline);
        pass.set_bind_group(0, &self.shadow_bind, &[]);
        for draw in draws {
            pass.set_bind_group(1, &self.bodies_bind, &[draw.slot * self.slot as u32]);
            let instances = if still { draw.shadowed.clone() } else { draw.visible.clone() };
            if instances.is_empty() {
                continue;
            }
            pass.set_vertex_buffer(0, draw.buffer.slice(..));
            pass.set_vertex_buffer(1, if still { self.shadow_instances.slice(..) } else { self.instances.slice(..) });
            pass.draw(0..draw.count, instances);
        }
    }

    /// This frame's instances: each lod group's level from how large it looks (a level coarser each time its size halves below `lod_pixels`, with hysteresis so it does not flicker), then each shared draw's placements at their level that the view can see.
    fn place(&mut self, eye: Vec3, planes: &[glam::Vec4; 4], poses: &HashMap<usize, Mat4>) {
        let focal = self.options.lens.fy;
        let (threshold, slack) = (self.options.lod_pixels, self.options.lod_hysteresis);
        for (group, level) in self.lods.iter().zip(self.levels.iter_mut()) {
            // a group a body carries is as far away as that body is posed now (its center is in the body's frame)
            let center = match group.body.and_then(|b| poses.get(&b)) {
                Some(pose) => pose.transform_point3(group.center),
                None => group.center,
            };
            let distance = (center - eye).length().max(1e-3);
            let pixels = group.radius * focal / distance;
            let last = group.levels.saturating_sub(1);
            let wanted = |pixels: f32| -> u8 {
                if threshold <= 0.0 {
                    return 0;
                }
                let mut at = 0u8;
                while at < last && pixels < threshold / 2f32.powi(i32::from(at)) {
                    at += 1;
                }
                at
            };
            *level = if *level == u8::MAX {
                wanted(pixels)
            } else {
                // Coarser only once it is clearly smaller, finer only once clearly larger.
                let coarser = wanted(pixels * (1.0 + slack));
                let finer = wanted(pixels * (1.0 - slack));
                if coarser > *level {
                    coarser
                } else if finer < *level {
                    finer
                } else {
                    *level
                }
            };
        }
        self.staged.clear();
        self.staged.push(Instance::IDENTITY);
        let (placed, levels) = (&self.placed, &self.levels);
        for draw in self.statics.iter_mut().chain(self.moving.iter_mut()) {
            let Some(placements) = &draw.placements else {
                continue;
            };
            let first = self.staged.len() as u32;
            self.staged.extend(
                placements
                    .iter()
                    .map(|&i| &placed[i as usize])
                    .filter(|p| p.lod.is_none_or(|(group, level)| levels.get(group as usize) == Some(&level)))
                    .filter(|p| {
                        p.moves
                            || seen(planes, p.center - Vec3::splat(p.radius), p.center + Vec3::splat(p.radius))
                    })
                    .map(|p| p.instance),
            );
            draw.visible = first..self.staged.len() as u32;
        }
        self.queue
            .write_buffer(&self.instances, 0, bytemuck::cast_slice(&self.staged));
    }

    /// One RGB frame (rows top down) seen from `eye` with the camera's optical axes `optical` (columns x right, y down, z forward in the world), each moving body at `poses` (its world-from-body, by body).
    pub fn render(
        &mut self,
        eye: Vec3,
        optical: glam::Mat3,
        poses: &HashMap<usize, Mat4>,
    ) -> Result<Vec<u8>, String> {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let at = self.encode(&mut encoder, eye, optical, poses);
        let index = self.queue.submit([encoder.finish()]);
        self.submitted(at, index);
        self.map(at);
        self.wait(at)?;
        let mut rgb = Vec::new();
        self.take(at, &mut rgb)?;
        Ok(rgb)
    }

    /// Streaming: draw this pose and hand back the frame drawn on the call before (false on the first call, `rgb` untouched), so the GPU draws one frame while the caller handles the last. `rgb` is reused.
    pub fn render_into(
        &mut self,
        eye: Vec3,
        optical: glam::Mat3,
        poses: &HashMap<usize, Mat4>,
        rgb: &mut Vec<u8>,
    ) -> Result<bool, String> {
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let at = self.encode(&mut encoder, eye, optical, poses);
        let index = self.queue.submit([encoder.finish()]);
        self.submitted(at, index);
        self.map(at);
        let Some(last) = self.pending.replace(at) else {
            return Ok(false);
        };
        self.wait(last)?;
        self.take(last, rgb)?;
        Ok(true)
    }

    /// The last frame `render_into` started, waited for (true when there was one).
    pub fn flush_into(&mut self, rgb: &mut Vec<u8>) -> Result<bool, String> {
        let Some(last) = self.pending.take() else {
            return Ok(false);
        };
        self.wait(last)?;
        self.take(last, rgb)?;
        Ok(true)
    }

    /// Ask for readback buffer `at` to be mapped once the GPU is done with it.
    pub(crate) fn map(&self, at: usize) {
        let ready = std::sync::Arc::clone(&self.ready[at]);
        ready.store(false, std::sync::atomic::Ordering::Release);
        self.readback[at]
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |_| ready.store(true, std::sync::atomic::Ordering::Release));
    }

    /// The submission readback buffer `at`'s frame went out in.
    pub(crate) fn submitted(&mut self, at: usize, index: wgpu::SubmissionIndex) {
        self.submissions[at] = Some(index);
    }

    /// Wait for readback buffer `at`'s frame alone (not frames submitted after it), until it is mapped.
    pub(crate) fn wait(&self, at: usize) -> Result<(), String> {
        if let Some(index) = &self.submissions[at] {
            self.device
                .poll(wgpu::PollType::WaitForSubmissionIndex(index.clone()))
                .map_err(|e| e.to_string())?;
        }
        while !self.ready[at].load(std::sync::atomic::Ordering::Acquire) {
            self.device.poll(wgpu::PollType::Poll).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub(crate) fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// The mapped readback buffer `at` as packed RGB into `rgb` (resized, reused), and unmapped.
    pub(crate) fn take(&mut self, at: usize, rgb: &mut Vec<u8>) -> Result<(), String> {
        let (width, height) = self.output;
        if let Some(yuv) = &self.yuv {
            let (w, h) = (width as usize, height as usize);
            let (half_w, half_h) = (w / 2, h / 2);
            rgb.resize(w * h + 2 * half_w * half_h, 0);
            {
                let data = self.readback[at].slice(..).get_mapped_range();
                let (luma_plane, chroma_out) = rgb.split_at_mut(w * h);
                for (line, out) in data.chunks(yuv.luma_row as usize).take(h).zip(luma_plane.chunks_exact_mut(w)) {
                    out.copy_from_slice(&line[..w]);
                }
                let chroma = &data[yuv.chroma_at as usize..];
                match self.format {
                    Format::Nv12 => {
                        for (line, out) in chroma
                            .chunks(yuv.chroma_row as usize)
                            .take(half_h)
                            .zip(chroma_out.chunks_exact_mut(2 * half_w))
                        {
                            out.copy_from_slice(&line[..2 * half_w]);
                        }
                    }
                    _ => {
                        let (u_plane, v_plane) = chroma_out.split_at_mut(half_w * half_h);
                        for ((line, u), v) in chroma
                            .chunks(yuv.chroma_row as usize)
                            .take(half_h)
                            .zip(u_plane.chunks_exact_mut(half_w))
                            .zip(v_plane.chunks_exact_mut(half_w))
                        {
                            for ((pair, u), v) in line.as_chunks::<2>().0.iter().zip(u.iter_mut()).zip(v.iter_mut()) {
                                *u = pair[0];
                                *v = pair[1];
                            }
                        }
                    }
                }
            }
            self.readback[at].unmap();
            return Ok(());
        }
        rgb.resize((width * height * 3) as usize, 0);
        {
            let data = self.readback[at].slice(..).get_mapped_range();
            for (line, out) in data
                .chunks_exact(self.row as usize)
                .take(height as usize)
                .zip(rgb.chunks_exact_mut((width * 3) as usize))
            {
                for (pixel, to) in line.as_chunks::<4>().0.iter().zip(out.as_chunks_mut::<3>().0) {
                    *to = [pixel[0], pixel[1], pixel[2]];
                }
            }
        }
        self.readback[at].unmap();
        Ok(())
    }

    /// Record one frame from `eye` into `encoder`, ending with its copy into a readback buffer, whose index it returns.
    pub(crate) fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        eye: Vec3,
        optical: glam::Mat3,
        poses: &HashMap<usize, Mat4>,
    ) -> usize {
        let options = &self.options;
        // The optical frame's y is down and z forward; a GL camera's y is up and it looks down -z.
        let camera = Mat4::from_cols(
            optical.x_axis.extend(0.0),
            (-optical.y_axis).extend(0.0),
            (-optical.z_axis).extend(0.0),
            eye.extend(1.0),
        );
        let projection = options.lens.projection(options.near);
        self.frame.view_proj = (projection * camera.inverse()).to_cols_array_2d();
        self.frame.eye = [eye.x, eye.y, eye.z, 1.0];
        self.frame.light_view_proj = self.light_view_proj.to_cols_array_2d();
        self.queue
            .write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&self.frame));
        if let Some(sky) = &mut self.sky_texture {
            sky.uniform.inverse_view_proj =
                (projection * camera.inverse()).inverse().to_cols_array_2d();
            sky.uniform.eye = self.frame.eye;
            self.queue
                .write_buffer(&sky.buffer, 0, bytemuck::bytes_of(&sky.uniform));
        }
        for (index, body) in self.slots.iter().enumerate() {
            let pose = poses.get(body).copied().unwrap_or(Mat4::IDENTITY);
            self.queue.write_buffer(
                &self.bodies_buffer,
                self.slot * (index as u64 + 1),
                bytemuck::bytes_of(&pose.to_cols_array()),
            );
        }
        if self.tone.night[2][0] > 0.0 {
            self.tone.night[2][1] = (self.tone.night[2][1] + 1.0) % 1024.0;
            self.queue
                .write_buffer(&self.tone_buffer, 0, bytemuck::bytes_of(&self.tone));
        }
        let planes = frustum(projection * camera.inverse());
        self.place(eye, &planes, poses);
        let encoder = &mut *encoder;
        let size = self.shadow.size();
        if let Some(static_shadow) = &self.static_shadow {
            if !self.shadow_drawn {
                let view = static_shadow.create_view(&Default::default());
                self.draw_shadows(encoder, &view, true, &self.statics);
                self.shadow_drawn = true;
            }
            encoder.copy_texture_to_texture(
                static_shadow.as_image_copy(),
                self.shadow.as_image_copy(),
                size,
            );
            self.draw_shadows(encoder, &self.shadow_view, false, &self.moving);
        } else if !self.shadow_drawn {
            self.draw_shadows(encoder, &self.shadow_view, true, &self.statics);
            self.shadow_drawn = true;
        }
        let materials = &self.materials;
        let slot = self.slot as u32;
        self.ambient.encode(
            &self.queue,
            encoder,
            projection * camera.inverse(),
            eye,
            &self.bodies_bind,
            self.statics
                .iter()
                .chain(&self.moving)
                .filter(|d| materials.get(d.material).is_some_and(|m| !m.1))
                .filter(|d| !d.visible.is_empty())
                .flat_map(|d| {
                    d.chunks
                        .iter()
                        .filter(|c| seen(&planes, c.low, c.high))
                        .map(move |c| (&d.buffer, c.vertices.clone(), d.visible.clone(), d.slot * slot))
                }),
            &self.instances,
        );
        {
            let (view, resolve) = match &self.multisampled {
                Some(multisampled) => (multisampled, Some(&self.light)),
                None => (&self.light, None),
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shade"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: resolve,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: f64::from(self.sky.x),
                            g: f64::from(self.sky.y),
                            b: f64::from(self.sky.z),
                            a: 1.0,
                        }),
                        store: if resolve.is_some() {
                            wgpu::StoreOp::Discard
                        } else {
                            wgpu::StoreOp::Store
                        },
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if let Some(sky) = &self.sky_texture {
                pass.set_pipeline(&sky.pipeline);
                pass.set_bind_group(0, &sky.bind, &[]);
                pass.draw(0..3, 0..1);
            }
            pass.set_bind_group(0, &self.frame_bind, &[]);
            // Opaque first, then what shows through, over it.
            for blend in [false, true] {
                pass.set_pipeline(if blend { &self.blended } else { &self.opaque });
                for draw in self.statics.iter().chain(&self.moving) {
                    let Some((material, translucent)) = self.materials.get(draw.material) else {
                        continue;
                    };
                    if *translucent != blend
                        || draw.visible.is_empty()
                        || !draw.chunks.iter().any(|c| seen(&planes, c.low, c.high))
                    {
                        continue;
                    }
                    pass.set_bind_group(1, material, &[]);
                    pass.set_bind_group(2, &self.bodies_bind, &[draw.slot * self.slot as u32]);
                    pass.set_vertex_buffer(0, draw.buffer.slice(..));
                    pass.set_vertex_buffer(1, self.instances.slice(..));
                    for chunk in draw.chunks.iter().filter(|c| seen(&planes, c.low, c.high)) {
                        pass.draw(chunk.vertices.clone(), draw.visible.clone());
                    }
                }
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tone"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.shown_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.tone_pipeline);
            pass.set_bind_group(0, &self.tone_bind, &[]);
            pass.draw(0..3, 0..1);
        }
        let (width, height) = self.output;
        let at = self.next;
        self.next = (self.next + 1) % self.readback.len();
        if let Some(yuv) = &self.yuv {
            for (view, pipeline) in [(&yuv.luma_view, &yuv.luma_pipeline), (&yuv.chroma_view, &yuv.chroma_pipeline)] {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("yuv"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &yuv.bind, &[]);
                pass.draw(0..3, 0..1);
            }
            for (texture, offset, row, size) in [
                (&yuv.luma, 0, yuv.luma_row, (width, height)),
                (&yuv.chroma, yuv.chroma_at, yuv.chroma_row, (width / 2, height / 2)),
            ] {
                encoder.copy_texture_to_buffer(
                    texture.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &self.readback[at],
                        layout: wgpu::TexelCopyBufferLayout {
                            offset,
                            bytes_per_row: Some(row),
                            rows_per_image: Some(size.1),
                        },
                    },
                    wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                );
            }
            return at;
        }
        encoder.copy_texture_to_buffer(
            self.shown.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback[at],
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        at
    }
}

/// A value in [0, 65504] (half's largest) as IEEE half-float bits, rounded to nearest.
fn half(value: f32) -> u16 {
    let value = value.clamp(0.0, 65504.0);
    if value < f32::powi(2.0, -14) {
        // Subnormal: steps of 2^-24.
        return (value * f32::powi(2.0, 24)).round() as u16;
    }
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x7f_ffff;
    // Round the 23-bit mantissa to 10 bits; a carry rolls into the exponent, as the bit layout allows.
    let rounded = (((exponent as u32) << 10) | (mantissa >> 13)) + ((mantissa >> 12) & 1);
    rounded as u16
}

impl LampUniform {
    fn zeroed_lamp() -> LampUniform {
        bytemuck::Zeroable::zeroed()
    }
}
