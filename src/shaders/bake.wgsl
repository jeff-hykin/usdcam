// The bake's texels lit on the GPU (`gpu_bake`): `bake::texel_light`, `first_bounce` and `bounced`, ray for ray, with
// hardware ray queries against still geometry (a BLAS a mesh, a TLAS of its placements).
enable wgpu_ray_query;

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
    // Past the stage's far side from anywhere in it: a ray to the sky ends there (an infinite one meets nothing).
    far: f32,
    // `bake::Settings::bounce_clamp`.
    bounce_clamp: f32,
    _c: u32,
    moon_way: vec3<f32>,
    has_moon: u32,
    moon_irradiance: vec3<f32>,
    lamp_near: f32,
};

struct Lamp {
    position: vec3<f32>,
    reach: f32,
    axis: vec3<f32>,
    cone: f32,
    intensity: vec3<f32>,
    softness: f32,
    omni: u32,
    _a: u32,
    _b: u32,
    _c: u32,
};

struct Material {
    albedo: vec3<f32>,
    // 1: lets light through everywhere (opacity below half).
    clear: u32,
    // Its cut-out mask's layer, or -1 when it is solid.
    mask: i32,
    wrap_s: u32,
    wrap_t: u32,
    has_st: u32,
    st0: vec4<f32>,
    st1: vec4<f32>,
    // Alpha's scale and bias, the material's opacity, the threshold alpha times opacity must reach.
    alpha: vec4<f32>,
};

struct Placed {
    first_vertex: u32,
    material: u32,
};

struct Job {
    point: vec3<f32>,
    texel: f32,
    normal: vec3<f32>,
    lamp_offset: u32,
    face: vec3<f32>,
    lamp_count: u32,
    seed: vec2<u32>,
    _a: u32,
    _b: u32,
};

struct Lit {
    light: vec3<f32>,
    _a: f32,
    slots: vec2<u32>,
    _b: vec2<u32>,
};

@group(0) @binding(0) var tlas: acceleration_structure;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> uvs: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> placed: array<Placed>;
@group(0) @binding(4) var<storage, read> materials: array<Material>;
@group(0) @binding(5) var<storage, read> lamps: array<Lamp>;
@group(0) @binding(6) var sky: texture_2d<f32>;
@group(0) @binding(7) var sky_sampler: sampler;
@group(0) @binding(8) var masks: texture_2d_array<f32>;
@group(0) @binding(9) var<uniform> params: Params;
@group(0) @binding(10) var<storage, read> jobs: array<Job>;
@group(0) @binding(11) var<storage, read> lamp_ids: array<u32>;
@group(0) @binding(12) var<storage, read_write> lit: array<Lit>;

const TAU: f32 = 6.2831853;
const PI: f32 = 3.14159265;
// Must match `bake::SLOT_LAMPS` and `bake::MOON_SLOT`.
const SLOT_LAMPS: u32 = 64u;
const MOON_SLOT: u32 = 65u;
const MAX_SLOTS: u32 = 4u;

fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn next(seed: ptr<function, u32>) -> f32 {
    *seed = pcg(*seed);
    return f32(*seed >> 8u) * (1.0 / 16777216.0);
}

fn any_orthonormal(v: vec3<f32>) -> vec3<f32> {
    // glam's any_orthonormal_vector.
    let sign = select(-1.0, 1.0, v.z >= 0.0);
    let a = -1.0 / (sign + v.z);
    let b = v.x * v.y * a;
    return vec3<f32>(b, sign + v.y * v.y * a, -v.y);
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn sky_radiance(dir: vec3<f32>) -> vec3<f32> {
    let u = atan2(dir.y, dir.x) / TAU + 0.5;
    let v = acos(clamp(dir.z, -1.0, 1.0)) / PI;
    return textureSampleLevel(sky, sky_sampler, vec2<f32>(u, v), 0.0).rgb;
}

fn lamp_shaping(off_axis: f32, cone: f32, softness: f32) -> f32 {
    if (cone <= -1.0) {
        return max(off_axis, 0.0);
    }
    let blend = (1.0 - cone) * clamp(softness, 0.0, 1.0);
    if (blend <= 0.0) {
        return select(0.0, 1.0, off_axis > cone);
    }
    let f = clamp((off_axis - cone) / blend, 0.0, 1.0);
    return f * f * (3.0 - 2.0 * f);
}

fn wrap(v: f32, mode: u32) -> f32 {
    // 0 repeat, 1 clamp, 2 mirror, 3 black (outside: -1).
    if (mode == 0u) {
        return fract(v);
    }
    if (mode == 1u) {
        return clamp(v, 0.0, 1.0);
    }
    if (mode == 2u) {
        let f = v - 2.0 * floor(v / 2.0);
        return select(f, 2.0 - f, f > 1.0);
    }
    return select(-1.0, v, v >= 0.0 && v <= 1.0);
}

// Whether the surface a ray met (placement `custom`, triangle `primitive`, at `bary`) stops light there.
fn solid(custom: u32, primitive: u32, bary: vec2<f32>) -> bool {
    let p = placed[custom];
    let m = materials[p.material];
    if (m.clear != 0u) {
        return false;
    }
    if (m.mask < 0) {
        return true;
    }
    let first = p.first_vertex + 3u * primitive;
    let w = vec3<f32>(1.0 - bary.x - bary.y, bary.x, bary.y);
    var st = uvs[first] * w.x + uvs[first + 1u] * w.y + uvs[first + 2u] * w.z;
    if (m.has_st != 0u) {
        st = vec2<f32>(dot(m.st0.xyz, vec3<f32>(st, 1.0)), dot(m.st1.xyz, vec3<f32>(st, 1.0)));
    }
    let s = wrap(st.x, m.wrap_s);
    let t = wrap(st.y, m.wrap_t);
    if (s < 0.0 || t < 0.0) {
        return false;
    }
    let size = vec2<f32>(textureDimensions(masks));
    // USD's st has v up; the image's rows run down.
    let at = vec2<i32>(min(vec2<f32>(s, 1.0 - t) * size, size - 1.0));
    let alpha = textureLoad(masks, at, m.mask, 0).r * m.alpha.x + m.alpha.y;
    return alpha * m.alpha.z >= m.alpha.w;
}

// Whether nothing still stops light origin `origin` along `dir` (normalized) before `length`.
fn open_along(origin: vec3<f32>, dir: vec3<f32>, length: f32) -> bool {
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0xFFu, 0.0, length, origin, dir));
    while (rayQueryProceed(&rq)) {
        let c = rayQueryGetCandidateIntersection(&rq);
        if (solid(c.instance_custom_data, c.primitive_index, c.barycentrics)) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    return rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_NONE;
}

fn open(origin: vec3<f32>, to: vec3<f32>, stop_short: f32) -> bool {
    let d = to - origin;
    let length = length(d);
    if (length <= stop_short) {
        return true;
    }
    return open_along(origin, d / length, length - stop_short);
}

fn sky_open(origin: vec3<f32>, dir: vec3<f32>) -> bool {
    return open_along(origin, dir, params.far);
}

struct Bounce {
    met: bool,
    given: vec3<f32>,
    off: vec3<f32>,
    normal: vec3<f32>,
    albedo: vec3<f32>,
};

// `bake::first_bounce`: the light the still surface first met along `dir` gives back.
fn first_bounce(origin: vec3<f32>, dir: vec3<f32>) -> Bounce {
    var out: Bounce;
    out.met = false;
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_NONE, 0xFFu, 0.0, params.far, origin, dir));
    while (rayQueryProceed(&rq)) {
        let c = rayQueryGetCandidateIntersection(&rq);
        if (solid(c.instance_custom_data, c.primitive_index, c.barycentrics)) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    let hit = rayQueryGetCommittedIntersection(&rq);
    if (hit.kind == RAY_QUERY_INTERSECTION_NONE) {
        return out;
    }
    let p = placed[hit.instance_custom_data];
    let first = p.first_vertex + 3u * hit.primitive_index;
    var corners: array<vec3<f32>, 3>;
    for (var k = 0u; k < 3u; k++) {
        let i = 3u * (first + k);
        corners[k] = hit.object_to_world * vec4<f32>(positions[i], positions[i + 1u], positions[i + 2u], 1.0);
    }
    var normal = normalize(cross(corners[1] - corners[0], corners[2] - corners[0]));
    if (dot(normal, dir) > 0.0) {
        normal = -normal;
    }
    let at = origin + dir * hit.t;
    let off = at + normal * (1e-3 + max(abs(at.x), max(abs(at.y), abs(at.z))) * 2e-6);
    var e = vec3<f32>(0.0);
    for (var i = 0u; i < params.lamp_count; i++) {
        let l = lamps[i];
        let to = at - l.position;
        let d2 = max(dot(to, to), 1e-4);
        let reach2 = l.reach * l.reach;
        if (d2 >= reach2) {
            continue;
        }
        let toward = -normalize(to);
        let cosine = dot(normal, toward);
        if (cosine <= 0.0) {
            continue;
        }
        var shaping = 1.0;
        if (l.omni == 0u) {
            shaping = lamp_shaping(-dot(toward, normalize(l.axis)), l.cone, l.softness);
        }
        let window = pow(clamp(1.0 - pow(d2 / reach2, 2.0), 0.0, 1.0), 2.0);
        let incoming = l.intensity * shaping * window * cosine / d2;
        if (max(incoming.x, max(incoming.y, incoming.z)) > 0.0 && open(off, l.position, params.lamp_near)) {
            e += incoming;
        }
    }
    if (params.has_moon != 0u) {
        let cosine = dot(normal, -params.moon_way);
        if (cosine > 0.0 && sky_open(off, -params.moon_way)) {
            e += params.moon_irradiance * cosine;
        }
    }
    if (params.second_bounce_rays > 0u) {
        let up = normalize(normal + vec3<f32>(0.0, 0.0, 1.0));
        if (normal.z > -0.99 && sky_open(off, up)) {
            e += sky_radiance(up) * (0.5 + 0.5 * normal.z);
        }
    }
    let albedo = materials[p.material].albedo;
    out.met = true;
    out.given = e * albedo;
    out.off = off;
    out.normal = normal;
    out.albedo = albedo;
    return out;
}

// `bake::bounced`: what a still surface met along `dir` gives back, with its second (and further) bounces.
fn bounced(origin: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let first = first_bounce(origin, dir);
    if (!first.met) {
        return vec3<f32>(0.0);
    }
    var k = 0u;
    if (params.bounces >= 2u) {
        k = params.second_bounce_rays;
    }
    if (k == 0u) {
        return first.given;
    }
    let tangent = any_orthonormal(first.normal);
    let bitangent = cross(first.normal, tangent);
    let off = first.off;
    let spin = abs(fract(sin(off.x * 12.9898 + off.y * 78.233 + off.z * 37.719))) * TAU;
    var second = vec3<f32>(0.0);
    for (var j = 0u; j < k; j++) {
        let r = sqrt((f32(j) + 0.5) / f32(k));
        let phi = spin + f32(j) * 2.399963;
        let x = r * cos(phi);
        let y = r * sin(phi);
        let d = normalize(tangent * x + bitangent * y + first.normal * sqrt(max(1.0 - x * x - y * y, 0.0)));
        var b = first_bounce(off, d);
        if (!b.met) {
            continue;
        }
        var leaving = b.given;
        var carried = b.albedo;
        var at = b.off;
        var facing = b.normal;
        for (var extra = 2u; extra < params.bounces; extra++) {
            let t = any_orthonormal(facing);
            let bt = cross(facing, t);
            let u = abs(fract(sin(at.x * 39.346 + at.y * 11.135 + at.z * 83.155 + f32(extra) * 7.31)));
            let v = abs(fract(sin(at.x * 73.156 + at.y * 52.235 + at.z * 9.151 + f32(extra) * 3.17)));
            let rr = sqrt(u);
            let ph = v * TAU;
            let xx = rr * cos(ph);
            let yy = rr * sin(ph);
            let onward = normalize(t * xx + bt * yy + facing * sqrt(max(1.0 - xx * xx - yy * yy, 0.0)));
            let n = first_bounce(at, onward);
            if (!n.met) {
                break;
            }
            leaving += carried * n.given;
            carried *= n.albedo;
            at = n.off;
            facing = n.normal;
        }
        second += leaving;
    }
    return first.given + first.albedo * second / f32(k);
}

@compute @workgroup_size(64)
fn light_texels(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = params.job_base + gid.y * params.row_threads + gid.x;
    if (index >= params.job_count) {
        return;
    }
    let job = jobs[index];
    let point = job.point;
    let normal = job.normal;
    let face = job.face;
    let origin = point + face * (1e-3 + max(abs(point.x), max(abs(point.y), abs(point.z))) * 2e-6);
    // The slots: the brightest lamps (and moon) a slot may name, by light before shadow; the rest in the light.
    var slot_id: array<u32, 4>;
    var slot_key: array<f32, 4>;
    var slot_seen: array<f32, 4>;
    var slot_light: array<vec3<f32>, 4>;
    var taken = 0u;
    let keep = clamp(params.slot_lamps, 1u, MAX_SLOTS);
    var e = vec3<f32>(0.0);
    for (var n = 0u; n <= job.lamp_count; n++) {
        var id: u32;
        var incoming: vec3<f32>;
        var shaped: f32;
        var seen: f32;
        if (n < job.lamp_count) {
            id = lamp_ids[job.lamp_offset + n];
            let l = lamps[id];
            let to = point - l.position;
            let d2 = max(dot(to, to), 1e-4);
            let reach2 = l.reach * l.reach;
            if (d2 >= reach2) {
                continue;
            }
            let toward = -normalize(to);
            let cosine = dot(normal, toward);
            if (cosine <= 0.0) {
                continue;
            }
            var shaping = 1.0;
            if (l.omni == 0u) {
                shaping = lamp_shaping(-dot(toward, normalize(l.axis)), l.cone, l.softness);
            }
            let window = pow(clamp(1.0 - pow(d2 / reach2, 2.0), 0.0, 1.0), 2.0);
            incoming = l.intensity * cosine / d2;
            shaped = shaping * window;
            if (max(incoming.x, max(incoming.y, incoming.z)) * shaped <= 0.0) {
                continue;
            }
            seen = select(0.0, 1.0, open(origin, l.position, params.lamp_near));
        } else {
            if (params.has_moon == 0u) {
                continue;
            }
            let cosine = dot(normal, -params.moon_way);
            if (cosine <= 0.0) {
                continue;
            }
            // A 4x4 grid of rays across the texel, so a shadow's edge is a gradient.
            let u = any_orthonormal(face);
            let v = cross(face, u);
            var count = 0u;
            for (var k = 0u; k < 16u; k++) {
                let at = origin + (u * (f32(k % 4u) - 1.5) + v * (f32(k / 4u) - 1.5)) * (job.texel / 4.0);
                if (sky_open(at, -params.moon_way)) {
                    count++;
                }
            }
            id = MOON_SLOT - 1u;
            incoming = params.moon_irradiance * cosine;
            shaped = 1.0;
            seen = f32(count) / 16.0;
        }
        let shown = incoming * shaped * seen;
        e += shown;
        if (id >= SLOT_LAMPS && id != MOON_SLOT - 1u) {
            continue;
        }
        // Into the slots by its light before shadow (the dimmest slotted one dropped when full); `e` holds every
        // lamp's light, the slotted ones taken back out below.
        let key = luminance(incoming * shaped);
        var at = taken;
        if (taken == keep) {
            if (key <= slot_key[keep - 1u]) {
                continue;
            }
            at = keep - 1u;
        } else {
            taken++;
        }
        while (at > 0u && slot_key[at - 1u] < key) {
            slot_id[at] = slot_id[at - 1u];
            slot_key[at] = slot_key[at - 1u];
            slot_seen[at] = slot_seen[at - 1u];
            slot_light[at] = slot_light[at - 1u];
            at--;
        }
        slot_id[at] = id;
        slot_key[at] = key;
        slot_seen[at] = seen;
        slot_light[at] = shown;
    }
    var slots = vec2<u32>(0u);
    for (var k = 0u; k < taken; k++) {
        e -= slot_light[k];
        let pair = (id_byte(slot_id[k]) | (u32(round(slot_seen[k] * 255.0)) << 8u)) << (16u * (k % 2u));
        slots[k / 2u] |= pair;
    }
    var seed = pcg(job.seed.x ^ pcg(job.seed.y));
    let tangent = any_orthonormal(normal);
    let bitangent = cross(normal, tangent);
    let count = max(params.sky_rays, 1u);
    let side = u32(ceil(sqrt(f32(count))));
    var sky_light = vec3<f32>(0.0);
    for (var k = 0u; k < count; k++) {
        let sx = f32(k % side) + next(&seed);
        let sy = f32(k / side) + next(&seed);
        let r = sqrt(min(sx / f32(side), 1.0));
        let phi = sy / f32(side) * TAU;
        let x = r * cos(phi);
        let y = r * sin(phi);
        let dir = normalize(tangent * x + bitangent * y + normal * sqrt(max(1.0 - x * x - y * y, 0.0)));
        if (dot(dir, face) > 0.0 && sky_open(origin, dir)) {
            sky_light += sky_radiance(dir);
        }
    }
    let k = params.bounce_rays;
    var bounce = vec3<f32>(0.0);
    var brightest = vec3<f32>(0.0);
    for (var j = 0u; j < k; j++) {
        let r = sqrt((f32(j) + next(&seed)) / f32(k));
        let phi = next(&seed) * TAU;
        let x = r * cos(phi);
        let y = r * sin(phi);
        let dir = normalize(tangent * x + bitangent * y + normal * sqrt(max(1.0 - x * x - y * y, 0.0)));
        if (dot(dir, face) > 0.0) {
            let given = bounced(origin, dir);
            bounce += given;
            if (luminance(given) > luminance(brightest)) {
                brightest = given;
            }
        }
    }
    // The brightest sample capped at bounce_clamp times the others' mean (a firefly).
    if (params.bounce_clamp > 0.0 && k > 1u) {
        let cap = params.bounce_clamp * luminance(bounce - brightest) / f32(k - 1u);
        let peak = luminance(brightest);
        if (peak > cap) {
            bounce -= brightest * (1.0 - cap / peak);
        }
    }
    var total = e + sky_light / f32(count);
    if (k > 0u) {
        total += bounce / f32(k);
    }
    lit[index].light = total;
    lit[index].slots = slots;
}

// A slot's lamp byte: its index plus one.
fn id_byte(id: u32) -> u32 {
    return (id + 1u) & 0xFFu;
}

// A ray's first solid hit (job: point the origin, normal the direction, texel the length): its distance and the
// placement it met (light.x and .y; -1 when none), for checking the GPU's rays against the CPU's.
@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = params.job_base + gid.y * params.row_threads + gid.x;
    if (index >= params.job_count) {
        return;
    }
    let job = jobs[index];
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, RayDesc(RAY_FLAG_NONE, 0xFFu, 0.0, job.texel, job.point, job.normal));
    while (rayQueryProceed(&rq)) {
        let c = rayQueryGetCandidateIntersection(&rq);
        if (solid(c.instance_custom_data, c.primitive_index, c.barycentrics)) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    let hit = rayQueryGetCommittedIntersection(&rq);
    lit[index].light = vec3<f32>(-1.0, -1.0, 0.0);
    if (hit.kind != RAY_QUERY_INTERSECTION_NONE) {
        lit[index].light = vec3<f32>(hit.t, f32(hit.instance_custom_data), f32(hit.primitive_index));
    }
}
