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
}
@if(BINDLESS) {
struct BakedOcclusionIndices {
    material: u32,
    lightmap_texture: u32,
    lightmap_sampler: u32,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<storage> occlusion_indices: array<BakedOcclusionIndices>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var<storage> occlusion_array: array<BakedOcclusionUniform>;
}
@else {
@group(constants::MATERIAL_BIND_GROUP) @binding(50) var<uniform> occlusion_uniform: BakedOcclusionUniform;
@group(constants::MATERIAL_BIND_GROUP) @binding(51) var lightmap_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(52) var lightmap_sampler: sampler;
}

// A mesh instance's tag when it is baked (render.rs BAKED_TAG): this bit, its page (bits 0..4), its texels' corner
// in that page (x bits 4..16, y bits 16..28) and 2 to (bits 28..31 less 4) times its second uv set is its texels
// from that corner.
const BAKED_TAG: u32 = 0x80000000u;

// How open the way straight up from `p` is (1: nothing within the ray, 0: something), as Bevy's contact shadow
// marches it, without its jitter (a still has no frames after it to average a jitter out).
@if(!PREPASS_PIPELINE && CONTACT_SHADOWS && DEPTH_PREPASS)
fn open_above(p: vec3<f32>) -> f32 {
    var rm = raymarch::depth_ray_march_new_from_depth(vec2<f32>(textureDimensions(depth_prepass_texture)));
    raymarch::depth_ray_march_from_cs(&rm, position_world_to_ndc(p));
    raymarch::depth_ray_march_to_ws(&rm, p + vec3(0.0, 0.0, contact_shadows_settings.length));
    rm.linear_steps = contact_shadows_settings.linear_steps;
    rm.depth_thickness_linear_z = contact_shadows_settings.thickness;
    rm.march_behind_surfaces = true;
    rm.jitter = 1.0;
    let hit = raymarch::depth_ray_march_march(&rm);
    if hit.hit {
        return clamp((hit.hit_penetration_frac - 0.5) / 0.5, 0.0, 1.0);
    }
    return 1.0;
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
        @else
        let contact = occlusion_uniform.contact;
        // The ray straight up stands for the light from straight above, which a surface takes as much as it faces up
        // (Lambert): a wall or a leg takes none of it, the ground all. usdcam's world is z up.
        let facing = max(pbr_input.N.z, 0.0);
        // What faces sideways or down loses nothing, so it marches no ray.
        if contact.x > 0.0 && facing > 0.0 {
            let open = open_above(pbr_input.world_position.xyz);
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
            let page = tag & 0xfu;
            let across = max(u32(grid.x), 1u);
            let corner = vec2<f32>(f32(page % across), f32(page / across)) * grid.y + vec2<f32>(f32((tag >> 4u) & 0xfffu), f32((tag >> 16u) & 0xfffu));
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
            let light = textureSampleLevel(texture, lightmap_sampler_used, uv, 0.0).rgb * kept;
            let base = pbr_input.material.base_color;
            let diffuse = base.rgb * (1.0 - pbr_input.material.metallic);
            pbr_input.material.emissive = vec4<f32>(pbr_input.material.emissive.rgb + light * diffuse, pbr_input.material.emissive.a);
            pbr_input.material.base_color = vec4<f32>(base.rgb * pbr_input.material.metallic, base.a);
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
