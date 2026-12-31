// A StandardMaterial whose ambient and environment light (never direct light, as usdcam 0.1 drew it) is multiplied by
// the mesh's baked occlusion (USD's `primvars:ao`, its second uv set's x) and by the look's contact occlusion: what
// lies above the surface within the camera's ContactShadows length, marched straight up through the depth prepass.
// Where lamps or the sun light a surface the ambient is a small share of it and the darkening fades with that share;
// where nothing direct reaches, the ambient is all of it and the darkening is whole.
import bevy_pbr::render::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::alpha_discard,
};

@if(PREPASS_PIPELINE)
import bevy_pbr::{
    prepass::io::{VertexOutput, FragmentOutput},
    deferred::functions::deferred_output,
};
@else
import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};

@if(!PREPASS_PIPELINE)
import bevy_pbr::render::{
    mesh_view_bindings as view_bindings,
    mesh_view_types,
    clustered_forward as clustering,
    shadows,
};

@if(!PREPASS_PIPELINE && CONTACT_SHADOWS && DEPTH_PREPASS)
import bevy_pbr::{
    render::{mesh_view_bindings::{contact_shadows_settings, depth_prepass_texture}, view_transformations::position_world_to_ndc},
    ssr::raymarch,
};

@if(BINDLESS)
import bevy_pbr::render::mesh_bindings::mesh;
@if(!PREPASS_PIPELINE)
import bevy_pbr::render::mesh_functions::get_tag;
@if(BINDLESS && !PREPASS_PIPELINE)
import bevy_render::bindless::{bindless_samplers_filtering, bindless_textures_2d};

// How much of the ambient a surface loses with something straight above it (the look's contactShadow).
struct BakedOcclusionUniform {
    contact: vec4<f32>,
    // x: meters from the camera within which what the contact ray meets is not an occluder (render.rs).
    near: vec4<f32>,
    // Three per lamp a texel's slots name (render.rs `lamp_entry`): position and softness, intensity and reach
    // (negative while its live shadow stands in for the bake's), axis and cone (-2: omni).
    // Then the moon's way (w: 1 lit live, 2 baked) and irradiance, then its still shadow picture's corner and meters a
    // texel, across axis and texels on a side, down axis (render.rs `moon_map_entry`).
    lamps: array<vec4<f32>, 197>,
}
@if(BINDLESS) {
struct BakedOcclusionIndices {
    material: u32,
    lightmap_texture: u32,
    lightmap_sampler: u32,
    slots_texture: u32,
    slots_sampler: u32,
    more_slots_texture: u32,
    more_slots_sampler: u32,
    still_texture: u32,
    still_sampler: u32,
    moon_texture: u32,
    moon_sampler: u32,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<storage> occlusion_indices: array<BakedOcclusionIndices>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var<storage> occlusion_array: array<BakedOcclusionUniform>;
}
@else {
@group(constants::MATERIAL_BIND_GROUP) @binding(50) var<uniform> occlusion_uniform: BakedOcclusionUniform;
@group(constants::MATERIAL_BIND_GROUP) @binding(51) var lightmap_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(52) var lightmap_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(53) var slots_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(54) var slots_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(55) var more_slots_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(56) var more_slots_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(57) var still_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(58) var still_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(59) var moon_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(60) var moon_sampler: sampler;
}

// A mesh instance's tag when it is baked (render.rs BAKED_TAG): this bit, its page (bits 0..4), its texels' corner
// in that page (x bits 4..16, y bits 16..28) and 2 to (bits 28..31 less 4) times its second uv set is its texels
// from that corner. An atlas of more than 4 pages across gives the page more bits and the corner fewer.
const BAKED_TAG: u32 = 0x80000000u;

// How open the way straight up from `p` is (1: nothing within the ray, 0: something), as Bevy's contact shadow
// marches it, without its jitter (a still has no frames after it to average a jitter out).
@if(!PREPASS_PIPELINE && CONTACT_SHADOWS && DEPTH_PREPASS)
fn open_above(p: vec3<f32>, near: f32) -> f32 {
    var rm = raymarch::depth_ray_march_new_from_depth(vec2<f32>(textureDimensions(depth_prepass_texture)));
    raymarch::depth_ray_march_from_cs(&rm, position_world_to_ndc(p));
    raymarch::depth_ray_march_to_ws(&rm, p + vec3(0.0, 0.0, contact_shadows_settings.length));
    rm.linear_steps = contact_shadows_settings.linear_steps;
    rm.depth_thickness_linear_z = contact_shadows_settings.thickness;
    rm.march_behind_surfaces = true;
    rm.jitter = 1.0;
    let hit = raymarch::depth_ray_march_march(&rm);
    if hit.hit {
        // What it meets right at the lens (a robot's own shell) is not above anything it lights: no occluder. The
        // depth is reversed and infinite, the near plane over it its distance (clip_from_view[3][2] is the near).
        let size = vec2<f32>(textureDimensions(depth_prepass_texture));
        let d = raymarch::depth_sample_nearest(hit.hit_uv, size);
        let meters = view_bindings::view.clip_from_view[3][2] / max(d, 1e-9);
        if meters < near {
            return 1.0;
        }
        return clamp((hit.hit_penetration_frac - 0.5) / 0.5, 0.0, 1.0);
    }
    return 1.0;
}

// A one-sided lamp's share of its axis' light `off_axis` (the cosine) away from it (world.rs `lamp_shaping`, as
// Blender lights it).
fn lamp_shaping(off_axis: f32, cone: f32, softness: f32) -> f32 {
    if cone <= -1.5 {
        return 1.0;
    }
    if cone <= -1.0 {
        return max(off_axis, 0.0);
    }
    let blend = (1.0 - cone) * clamp(softness, 0.0, 1.0);
    if blend <= 0.0 {
        return select(0.0, 1.0, off_axis > cone);
    }
    let f = clamp((off_axis - cone) / blend, 0.0, 1.0);
    return f * f * (3.0 - 2.0 * f);
}

// The live shadow of the lamp at `place` at this fragment: Bevy's shadow map of the clustered light there.
@if(!PREPASS_PIPELINE)
fn live_shadow(place: vec3<f32>, world_position: vec4<f32>, world_normal: vec3<f32>, frag_coord: vec4<f32>, is_orthographic: bool) -> f32 {
    let view_z = dot(vec4<f32>(
        view_bindings::view.view_from_world[0].z,
        view_bindings::view.view_from_world[1].z,
        view_bindings::view.view_from_world[2].z,
        view_bindings::view.view_from_world[3].z
    ), world_position);
    let ranges = clustering::unpack_clusterable_object_index_ranges(clustering::view_fragment_cluster_index(frag_coord.xy, view_z, is_orthographic));
    for (var i = ranges.first_point_light_index_offset; i < ranges.first_rect_light_index_offset; i++) {
        let id = clustering::get_clusterable_object_id(i);
        let light = &view_bindings::clustered_lights.data[id];
        let off = (*light).position_radius.xyz - place;
        if dot(off, off) > 1e-4 || ((*light).flags & mesh_view_types::POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) == 0u {
            continue;
        }
        if i < ranges.first_spot_light_index_offset {
            return shadows::fetch_point_shadow(id, world_position, world_normal, frag_coord.xy);
        }
        return shadows::fetch_spot_shadow(id, world_position, world_normal, (*light).shadow_map_near_z, frag_coord.xy);
    }
    // Not drawn here (outside its cluster): the light does not reach.
    return 1.0;
}

// The kept still shadows' picture (still_shadow.rs): its slots' squares, `side` texels each, then a row of state:
// per lamp 1 while it draws a live shadow, and from STATE_SLOTS_AT per slot its lamp plus one.
const STATE_SLOTS_AT: u32 = 64u;
const STILL_SLOTS: u32 = 4u;
// What lies this close to a lamp casts it no shadow (still_shadow.rs NEAR, Bevy's spot shadow near plane).
const STILL_NEAR: f32 = 0.1;

// Whether the stage keeps still shadows (its picture has the state row; a 1x1 fallback otherwise).
fn keeps_still(still: texture_2d<f32>) -> bool {
    return textureDimensions(still).y > 1u;
}

// Whether lamp `lamp` (its index in the lamp table) draws a live shadow, by the picture's state row.
fn live_in_still(still: texture_2d<f32>, lamp: u32) -> bool {
    let row = i32(textureDimensions(still).y) - 1;
    return abs(textureLoad(still, vec2<i32>(i32(lamp), row), 0).r - 1.0) < 0.25;
}

// How much of lamp `lamp`'s light its kept still shadow lets reach `p` (1: none kept): the picture of how far the
// lamp sees (its view from `place` along `aim`, as still_shadow.rs lamp_view), 3 by 3 texels around `p`'s, against
// how far `p` is.
fn kept_still(still: texture_2d<f32>, still_sampling: sampler, lamp: u32, p: vec3<f32>, normal: vec3<f32>, place: vec3<f32>, aim: vec4<f32>) -> f32 {
    let dims = textureDimensions(still);
    let row = i32(dims.y) - 1;
    let side = f32(dims.y - 1u);
    for (var s = 0u; s < STILL_SLOTS; s++) {
        let held = textureLoad(still, vec2<i32>(i32(STATE_SLOTS_AT + s), row), 0).r;
        if held < 0.5 || held > 1000.0 || u32(round(held)) != lamp + 1u {
            continue;
        }
        let axis = normalize(aim.xyz);
        let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(axis.z) > 0.9);
        let side_axis = normalize(cross(axis, up));
        let up_axis = cross(side_axis, axis);
        let half_angle = clamp(acos(clamp(aim.w, -1.0, 1.0)), 0.05, radians(85.0));
        let focal = 1.0 / tan(half_angle);
        // Pushed off the surface by a texel's width there, so it does not shadow itself.
        let texel = distance(place, p) * 2.0 / (focal * side);
        let q = p + normal * 1.5 * texel;
        let d = q - place;
        let depth = dot(d, axis);
        if depth <= STILL_NEAR {
            return 1.0;
        }
        let ndc = vec2<f32>(dot(d, side_axis), dot(d, up_axis)) * focal / depth;
        if any(abs(ndc) > vec2<f32>(1.0)) {
            return 1.0;
        }
        let size = vec2<f32>(dims);
        let at = vec2<f32>((f32(s) + ndc.x * 0.5 + 0.5) * side, (0.5 - ndc.y * 0.5) * side);
        let far = length(d) - texel;
        // 2 by 2 taps a texel apart, each blending the four texels around it by where it falls between them (as a
        // hardware comparison sampler does): a smooth edge however large a texel is, from 3 by 3 texels.
        let corner = vec2<i32>(floor(at - 0.5));
        let blend = fract(at - 0.5);
        let low = vec2<i32>(i32(f32(s) * side), 0);
        let high = vec2<i32>(i32((f32(s) + 1.0) * side) - 1, i32(side) - 1);
        var open: array<f32, 9>;
        for (var j = 0; j < 3; j++) {
            for (var i = 0; i < 3; i++) {
                let t = clamp(corner + vec2<i32>(i, j), low, high);
                open[j * 3 + i] = select(0.0, 1.0, far <= textureLoad(still, t, 0).r);
            }
        }
        var lit = 0.0;
        for (var j = 0; j < 2; j++) {
            for (var i = 0; i < 2; i++) {
                let top = mix(open[j * 3 + i], open[j * 3 + i + 1], blend.x);
                let bottom = mix(open[(j + 1) * 3 + i], open[(j + 1) * 3 + i + 1], blend.x);
                lit += mix(top, bottom, blend.y);
            }
        }
        lit *= 9.0 / 4.0;
        // Look spotShadowWeight (in the state row): a partly shadowed point darkened, its gradient kept (lit to a
        // power above 1), so a small picture's wider soft edge is as heavy as a large one's.
        let weight = textureLoad(still, vec2<i32>(i32(STATE_SLOTS_AT + STILL_SLOTS), row), 0).r;
        return pow(lit / 9.0, 1.0 + 2.0 * clamp(weight, 0.0, 1.0));
    }
    return 1.0;
}

// How much of the moon still geometry leaves `p` (`bake::MoonMap`, drawn once): its picture's depth along the light at
// The lamp slots' tiles (world.rs `SLOT_TILE`, `SLOT_POOL_ACROSS`).
const SLOT_TILE: i32 = 64;
const SLOT_POOL_ACROSS: u32 = 256u;

// `p`'s place against `p`'s own, over the four texels around it (smooth over a texel), from a texel off the surface.
fn moon_still_lit(map: texture_2d<f32>, corner: vec4<f32>, across: vec4<f32>, down: vec4<f32>, way: vec3<f32>, p: vec3<f32>, normal: vec3<f32>) -> f32 {
    let size = i32(across.w);
    if size < 1 {
        return 1.0;
    }
    let cell = corner.w;
    let rel = p + normal * (1.5 * cell) - corner.xyz;
    let at = vec2<f32>(dot(rel, across.xyz), dot(rel, down.xyz)) / cell - 0.5;
    let depth = dot(rel, way);
    let base = vec2<i32>(floor(at));
    let blend = at - floor(at);
    var lit = 0.0;
    for (var c = 0u; c < 4u; c++) {
        let offset = vec2<i32>(i32(c & 1u), i32(c >> 1u));
        let weight = select(1.0 - blend.x, blend.x, offset.x == 1) * select(1.0 - blend.y, blend.y, offset.y == 1);
        let stored = textureLoad(map, clamp(base + offset, vec2<i32>(0), vec2<i32>(size - 1)), 0).rg;
        lit += weight * select(0.0, 1.0, depth <= stored.r + stored.g + 2.0 * cell);
    }
    return lit;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    pbr_input.material.base_color = alpha_discard(pbr_input.material.flags, pbr_input.material.alpha_cutoff, pbr_input.material.base_color);
    // A baked instance's second uv set is its lightmap's (its occlusion is in the bake).
    @if(!PREPASS_PIPELINE)
    let tag = get_tag(in.instance_index);
    @if(PREPASS_PIPELINE)
    let tag = 0u;
    let baked = (tag & BAKED_TAG) != 0u;
    @if(VERTEX_UVS_B) {
        if !baked {
            pbr_input.diffuse_occlusion *= in.uv_b.x;
            pbr_input.specular_occlusion *= in.uv_b.x;
        }
    }
    var kept = 1.0;
    @if(!PREPASS_PIPELINE && CONTACT_SHADOWS && DEPTH_PREPASS) {
        @if(BINDLESS)
        let slot = mesh[in.instance_index].material_and_lightmap_bind_group_slot & 0xffffu;
        @if(BINDLESS)
        let contact = occlusion_array[occlusion_indices[slot].material].contact;
        @if(BINDLESS)
        let near = occlusion_array[occlusion_indices[slot].material].near.x;
        @else
        let contact = occlusion_uniform.contact;
        @if(!BINDLESS)
        let near = occlusion_uniform.near.x;
        // The ray straight up stands for the light from straight above, which a surface takes as much as it faces up
        // (Lambert): a wall or a leg takes none of it, the ground all. usdcam's world is z up.
        let facing = max(pbr_input.N.z, 0.0);
        // What faces sideways or down loses nothing, so it marches no ray.
        if contact.x > 0.0 && facing > 0.0 {
            let open = open_above(pbr_input.world_position.xyz, near);
            kept = 1.0 - contact.x * facing * (1.0 - open);
            pbr_input.diffuse_occlusion *= kept;
            pbr_input.specular_occlusion *= kept;
        }
    }
    // A baked instance's diffuse light is the bake's (the lamps' and the sky's through still geometry; what moves
    // above it, a robot or a person, takes its share as it takes the ambient): added as light the surface gives
    // off, its own diffuse color taken from the live lights, which then add only highlights.
    @if(!PREPASS_PIPELINE && VERTEX_UVS_B) {
        if baked {
            @if(BINDLESS)
            let slot2 = mesh[in.instance_index].material_and_lightmap_bind_group_slot & 0xffffu;
            @if(BINDLESS)
            let grid = occlusion_array[occlusion_indices[slot2].material].contact.zw;
            @else
            let grid = occlusion_uniform.contact.zw;
            let across = max(u32(grid.x), 1u);
            // Past 4 slots across (smaller pages), the page takes more bits and its corner fewer (page_stream.rs `Slots::tag`).
            let page_bits = select(4u, 2u * countTrailingZeros(across), across > 4u);
            let corner_bits = select(12u, (28u - page_bits) / 2u, across > 4u);
            let corner_mask = (1u << corner_bits) - 1u;
            let page = tag & ((1u << page_bits) - 1u);
            let corner = vec2<f32>(f32(page % across), f32(page / across)) * grid.y + vec2<f32>(f32((tag >> page_bits) & corner_mask), f32((tag >> (page_bits + corner_bits)) & corner_mask));
            @if(BINDLESS)
            let texture = bindless_textures_2d[occlusion_indices[slot2].lightmap_texture];
            @else
            let texture = lightmap_texture;
            @if(BINDLESS)
            let lightmap_sampler_used = bindless_samplers_filtering[occlusion_indices[slot2].lightmap_sampler];
            @else
            let lightmap_sampler_used = lightmap_sampler;
            let scale = exp2(f32(i32((tag >> 28u) & 0x7u) - 4));
            let uv = (corner + in.uv_b * scale) / vec2<f32>(textureDimensions(texture));
            // The lamps the bake left to the renderer (a shadowmask): each texel names up to four and how much of each its
            // still geometry leaves unshadowed. Their light (cone, fade, distance, and the surface's own normal-mapped
            // normal) is lit here, per lamp once, its unshadowed share blended over the four texels around as the
            // atlas's light is; a lamp drawing a live shadow takes that in place of the bake's.
            @if(BINDLESS)
            let slots = bindless_textures_2d[occlusion_indices[slot2].slots_texture];
            @else
            let slots = slots_texture;
            @if(BINDLESS)
            let more_slots = bindless_textures_2d[occlusion_indices[slot2].more_slots_texture];
            @else
            let more_slots = more_slots_texture;
            // `slots` is a pool of the atlas's tiles' lamp and moon bytes, packed narrow; `more_slots` names, two
            // texels an atlas tile (its lamps, then its moon), each one's cell there plus one (r, g), first channel (b)
            // and width (a) (world.rs `slot_tiles`).
            let tiles = vec2<i32>(textureDimensions(more_slots)) / vec2<i32>(2, 1);
            let atlas = tiles * SLOT_TILE;
            let texel = uv * vec2<f32>(atlas) - 0.5;
            let corner_texel = vec2<i32>(floor(texel));
            let blend = texel - floor(texel);
            var names: array<u32, 16>;
            var shares: array<f32, 16>;
            var covered: array<f32, 16>;
            var count = 0u;
            for (var c = 0u; c < 4u; c++) {
                let offset = vec2<i32>(i32(c & 1u), i32(c >> 1u));
                let weight = select(1.0 - blend.x, blend.x, offset.x == 1) * select(1.0 - blend.y, blend.y, offset.y == 1);
                // A byte a lamp (world.rs): the lamp plus one in its low seven bits, its top bit when unshadowed.
                let at = clamp(corner_texel + offset, vec2<i32>(0), atlas - 1);
                let tile = at / SLOT_TILE;
                let inner = at % SLOT_TILE;
                var packed = vec4<u32>(0u);
                for (var which = 0; which < 2; which++) {
                    let piece = vec4<u32>(round(textureLoad(more_slots, vec2<i32>(2 * tile.x + which, tile.y), 0) * 255.0));
                    let cell = piece.x + 256u * piece.y;
                    if cell == 0u {
                        continue;
                    }
                    let pooled = vec2<i32>(i32((cell - 1u) % SLOT_POOL_ACROSS), i32((cell - 1u) / SLOT_POOL_ACROSS));
                    let bytes = vec4<u32>(round(textureLoad(slots, pooled * SLOT_TILE + inner, 0) * 255.0));
                    if which == 0 {
                        for (var i = 0u; i < piece.w; i++) {
                            packed[i] = bytes[piece.z + i];
                        }
                    } else {
                        // The moon after a texel's lamps (at most three where it is there).
                        let moon = bytes[piece.z];
                        if moon != 0u {
                            packed.w = moon;
                        }
                    }
                }
                for (var k = 0u; k < 4u; k++) {
                    // 1 to 64 a lamp; 65 to 127 the moon (`bake::MOON_SLOT`), its share in the rest (world.rs).
                    let low = packed[k] & 0x7fu;
                    let is_moon = low > 64u;
                    let lamp = select(low, 65u, is_moon);
                    if lamp == 0u {
                        continue;
                    }
                    var j = 0u;
                    while j < count && names[j] != lamp {
                        j++;
                    }
                    if j == count {
                        names[j] = lamp;
                        count++;
                    }
                    shares[j] += weight * select(f32(packed[k] >> 7u), f32(low - 65u + 63u * (packed[k] >> 7u)) / 125.0, is_moon);
                    covered[j] += weight;
                }
            }
            var lamp_light = vec3<f32>(0.0);
            let p = pbr_input.world_position.xyz;
            for (var j = 0u; j < count; j++) {
                if names[j] == 65u {
                    continue;
                }
                let at = 3u * (names[j] - 1u);
                @if(BINDLESS)
                let place = occlusion_array[occlusion_indices[slot2].material].lamps[at];
                @if(BINDLESS)
                let power = occlusion_array[occlusion_indices[slot2].material].lamps[at + 1u];
                @if(BINDLESS)
                let aim = occlusion_array[occlusion_indices[slot2].material].lamps[at + 2u];
                @if(!BINDLESS)
                let place = occlusion_uniform.lamps[at];
                @if(!BINDLESS)
                let power = occlusion_uniform.lamps[at + 1u];
                @if(!BINDLESS)
                let aim = occlusion_uniform.lamps[at + 2u];
                let to = place.xyz - p;
                let d2 = max(dot(to, to), 1e-4);
                let reach2 = power.w * power.w;
                if d2 >= reach2 {
                    continue;
                }
                let toward = to * inverseSqrt(d2);
                let window = pow(clamp(1.0 - (d2 / reach2) * (d2 / reach2), 0.0, 1.0), 2.0);
                let shaped = lamp_shaping(dot(-toward, aim.xyz), aim.w, place.w) * window;
                var share = shares[j];
                // Its live shadow within its shadow range (only what lies there casts it), the bake's beyond.
                @if(BINDLESS)
                let shadow_range = occlusion_array[occlusion_indices[slot2].material].contact.y;
                @if(!BINDLESS)
                let shadow_range = occlusion_uniform.contact.y;
                @if(BINDLESS)
                let still = bindless_textures_2d[occlusion_indices[slot2].still_texture];
                @if(!BINDLESS)
                let still = still_texture;
                @if(BINDLESS)
                let still_sampling = bindless_samplers_filtering[occlusion_indices[slot2].still_sampler];
                @if(!BINDLESS)
                let still_sampling = still_sampler;
                // Drawing a live shadow: marked in the kept still shadows' state row when kept, else by the table.
                let live = select(power.w < 0.0, live_in_still(still, names[j] - 1u), keeps_still(still));
                if live && d2 < shadow_range * shadow_range {
                    // Bevy's live shadow holds what moves; the kept still one what does not (a spot lamp's).
                    let normal = normalize(pbr_input.world_normal);
                    let still_lit = kept_still(still, still_sampling, names[j] - 1u, p, normal, place.xyz, aim);
                    share = covered[j] * live_shadow(place.xyz, pbr_input.world_position, normal, pbr_input.frag_coord, pbr_input.is_orthographic) * still_lit;
                }
                lamp_light += power.xyz * (share * shaped * max(dot(pbr_input.N, toward), 0.0) / d2);
            }
            // The moon (the stage's sun, after the lamps in the table): its light live, its shadow of what moves.
            @if(BINDLESS)
            let moon_way = occlusion_array[occlusion_indices[slot2].material].lamps[192];
            @if(BINDLESS)
            let moon_irradiance = occlusion_array[occlusion_indices[slot2].material].lamps[193];
            @if(!BINDLESS)
            let moon_way = occlusion_uniform.lamps[192];
            @if(!BINDLESS)
            let moon_irradiance = occlusion_uniform.lamps[193];
            // Baked (way.w 2): its light is the bake's where no slot holds it, else the slot's share of it.
            var moon_share = 1.0;
            if moon_way.w > 1.5 {
                moon_share = 0.0;
                for (var j = 0u; j < count; j++) {
                    if names[j] == 65u {
                        moon_share = shares[j];
                    }
                }
            }
            if moon_way.w > 0.5 && moon_share > 0.0 {
                let toward_moon = -normalize(moon_way.xyz);
                let facing = max(dot(pbr_input.N, toward_moon), 0.0);
                if facing > 0.0 {
                    var moon_lit = moon_share;
                    if view_bindings::lights.n_directional_lights > 0u && (view_bindings::lights.directional_lights[0].flags & mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u {
                        let view_z = dot(vec4<f32>(view_bindings::view.view_from_world[0].z, view_bindings::view.view_from_world[1].z, view_bindings::view.view_from_world[2].z, view_bindings::view.view_from_world[3].z), pbr_input.world_position);
                        moon_lit *= shadows::fetch_directional_shadow(0u, pbr_input.world_position, normalize(pbr_input.world_normal), view_z, pbr_input.frag_coord.xy);
                    }
                    lamp_light += moon_irradiance.rgb * (facing * moon_lit);
                }
            }
            let light = (textureSampleLevel(texture, lightmap_sampler_used, uv, 0.0).rgb + lamp_light) * kept;
            let base = pbr_input.material.base_color;
            let diffuse = base.rgb * (1.0 - pbr_input.material.metallic);
            pbr_input.material.emissive = vec4<f32>(pbr_input.material.emissive.rgb + light * diffuse, pbr_input.material.emissive.a);
            pbr_input.material.base_color = vec4<f32>(base.rgb * pbr_input.material.metallic, base.a);
        }
    }
    // A surface lit live (what moves, small props) takes the kept still shadows too: Bevy's shadow of a kept lamp holds
    // only what moves, so the share of the lamp's diffuse light still geometry blocks is taken back out (as the bake's
    // lamp light is put in, as light the surface gives off).
    @if(!PREPASS_PIPELINE) {
        if !baked {
            @if(BINDLESS)
            let slot3 = mesh[in.instance_index].material_and_lightmap_bind_group_slot & 0xffffu;
            @if(BINDLESS)
            let still = bindless_textures_2d[occlusion_indices[slot3].still_texture];
            @if(!BINDLESS)
            let still = still_texture;
            @if(BINDLESS)
            let still_sampling = bindless_samplers_filtering[occlusion_indices[slot3].still_sampler];
            @if(!BINDLESS)
            let still_sampling = still_sampler;
            if keeps_still(still) {
                @if(BINDLESS)
                let shadow_range = occlusion_array[occlusion_indices[slot3].material].contact.y;
                @if(!BINDLESS)
                let shadow_range = occlusion_uniform.contact.y;
                let dims = textureDimensions(still);
                let row = i32(dims.y) - 1;
                let p = pbr_input.world_position.xyz;
                let normal = normalize(pbr_input.world_normal);
                var blocked = vec3<f32>(0.0);
                for (var s = 0u; s < STILL_SLOTS; s++) {
                    let held = textureLoad(still, vec2<i32>(i32(STATE_SLOTS_AT + s), row), 0).r;
                    if held < 0.5 || held > 1000.0 {
                        continue;
                    }
                    let lamp = u32(round(held)) - 1u;
                    let at = 3u * lamp;
                    @if(BINDLESS)
                    let place = occlusion_array[occlusion_indices[slot3].material].lamps[at];
                    @if(BINDLESS)
                    let power = occlusion_array[occlusion_indices[slot3].material].lamps[at + 1u];
                    @if(BINDLESS)
                    let aim = occlusion_array[occlusion_indices[slot3].material].lamps[at + 2u];
                    @if(!BINDLESS)
                    let place = occlusion_uniform.lamps[at];
                    @if(!BINDLESS)
                    let power = occlusion_uniform.lamps[at + 1u];
                    @if(!BINDLESS)
                    let aim = occlusion_uniform.lamps[at + 2u];
                    let to = place.xyz - p;
                    let d2 = max(dot(to, to), 1e-4);
                    let reach2 = power.w * power.w;
                    if d2 >= reach2 || d2 >= shadow_range * shadow_range {
                        continue;
                    }
                    let still_lit = kept_still(still, still_sampling, lamp, p, normal, place.xyz, aim);
                    if still_lit >= 1.0 {
                        continue;
                    }
                    let toward = to * inverseSqrt(d2);
                    let window = pow(clamp(1.0 - (d2 / reach2) * (d2 / reach2), 0.0, 1.0), 2.0);
                    let shaped = lamp_shaping(dot(-toward, aim.xyz), aim.w, place.w) * window;
                    let moving_lit = live_shadow(place.xyz, pbr_input.world_position, normal, pbr_input.frag_coord, pbr_input.is_orthographic);
                    blocked += power.xyz * (moving_lit * (1.0 - still_lit) * shaped * max(dot(pbr_input.N, toward), 0.0) / d2);
                }
                let diffuse = pbr_input.material.base_color.rgb * (1.0 - pbr_input.material.metallic);
                pbr_input.material.emissive = vec4<f32>(pbr_input.material.emissive.rgb - blocked * diffuse, pbr_input.material.emissive.a);
            }
            // The baked moon likewise: Bevy's shadow of it holds only what moves, so the share still geometry blocks
            // (its picture) is taken back out.
            @if(BINDLESS)
            let table3 = occlusion_indices[slot3].material;
            @if(BINDLESS)
            let moon_way3 = occlusion_array[table3].lamps[192];
            @if(!BINDLESS)
            let moon_way3 = occlusion_uniform.lamps[192];
            if moon_way3.w > 1.5 {
                let toward_moon = -normalize(moon_way3.xyz);
                let facing = max(dot(pbr_input.N, toward_moon), 0.0);
                if facing > 0.0 {
                    @if(BINDLESS)
                    let moon_irradiance3 = occlusion_array[table3].lamps[193];
                    @if(BINDLESS)
                    let corner = occlusion_array[table3].lamps[194];
                    @if(BINDLESS)
                    let across = occlusion_array[table3].lamps[195];
                    @if(BINDLESS)
                    let down = occlusion_array[table3].lamps[196];
                    @if(BINDLESS)
                    let moon_map = bindless_textures_2d[occlusion_indices[slot3].moon_texture];
                    @if(!BINDLESS)
                    let moon_irradiance3 = occlusion_uniform.lamps[193];
                    @if(!BINDLESS)
                    let corner = occlusion_uniform.lamps[194];
                    @if(!BINDLESS)
                    let across = occlusion_uniform.lamps[195];
                    @if(!BINDLESS)
                    let down = occlusion_uniform.lamps[196];
                    @if(!BINDLESS)
                    let moon_map = moon_texture;
                    let normal = normalize(pbr_input.world_normal);
                    let still_lit = moon_still_lit(moon_map, corner, across, down, normalize(moon_way3.xyz), pbr_input.world_position.xyz, normal);
                    if still_lit < 1.0 {
                        var moving_lit = 1.0;
                        if view_bindings::lights.n_directional_lights > 0u && (view_bindings::lights.directional_lights[0].flags & mesh_view_types::DIRECTIONAL_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u {
                            let view_z = dot(vec4<f32>(view_bindings::view.view_from_world[0].z, view_bindings::view.view_from_world[1].z, view_bindings::view.view_from_world[2].z, view_bindings::view.view_from_world[3].z), pbr_input.world_position);
                            moving_lit = shadows::fetch_directional_shadow(0u, pbr_input.world_position, normal, view_z, pbr_input.frag_coord.xy);
                        }
                        let diffuse = pbr_input.material.base_color.rgb * (1.0 - pbr_input.material.metallic);
                        let blocked_moon = moon_irradiance3.rgb * (facing * moving_lit * (1.0 - still_lit));
                        pbr_input.material.emissive = vec4<f32>(pbr_input.material.emissive.rgb - blocked_moon * diffuse, pbr_input.material.emissive.a);
                    }
                }
            }
        }
    }
    var out: FragmentOutput;
@if(PREPASS_PIPELINE) {
    out = deferred_output(in, pbr_input);
} @else {
    out.color = apply_pbr_lighting(pbr_input);
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
}
    return out;
}
