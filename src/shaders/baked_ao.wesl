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

// How much of the ambient a surface loses with something straight above it (the look's contactShadow).
struct BakedOcclusionUniform {
    contact: vec4<f32>,
}
@if(BINDLESS) {
struct BakedOcclusionIndices {
    material: u32,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<storage> occlusion_indices: array<BakedOcclusionIndices>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var<storage> occlusion_array: array<BakedOcclusionUniform>;
}
@else {
@group(constants::MATERIAL_BIND_GROUP) @binding(50) var<uniform> occlusion_uniform: BakedOcclusionUniform;
}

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
    @if(VERTEX_UVS_B) {
        pbr_input.diffuse_occlusion *= in.uv_b.x;
        pbr_input.specular_occlusion *= in.uv_b.x;
    }
    @if(!PREPASS_PIPELINE && CONTACT_SHADOWS && DEPTH_PREPASS) {
        @if(BINDLESS)
        let slot = mesh[in.instance_index].material_and_lightmap_bind_group_slot & 0xffffu;
        @if(BINDLESS)
        let contact = occlusion_array[occlusion_indices[slot].material].contact;
        @else
        let contact = occlusion_uniform.contact;
        if contact.x > 0.0 {
            // usdcam's world is z up.
            let open = open_above(pbr_input.world_position.xyz);
            // The ray straight up stands for the light from straight above, which a surface takes as much as it faces up
            // (Lambert): a wall or a leg takes none of it, the ground all.
            let facing = max(pbr_input.N.z, 0.0);
            let kept = 1.0 - contact.x * facing * (1.0 - open);
            pbr_input.diffuse_occlusion *= kept;
            pbr_input.specular_occlusion *= kept;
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
