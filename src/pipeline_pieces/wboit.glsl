#extension GL_EXT_scalar_block_layout : enable
#extension GL_EXT_buffer_reference : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable
#extension GL_EXT_shader_atomic_float : enable
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_GOOGLE_include_directive : enable

#include "./common.glsl"

layout(set = 1, binding = 0) uniform sampler cdf_sampler;
layout(set = 1, binding = 1) uniform texture3D cdf;
// TODO: should these be per view?
layout(scalar, set = 1, binding = 2) writeonly buffer _histogram {
    // TODO: does this need to be upgraded to a u64?
    uint32_t data[];
} histogram;

float optical_depth(float alpha) {
    return -log(max(1.0 - alpha, 1e-6));
}
// TODO: provide this ideally from the projection matrix, or something like that
const float NEAR_CLIP_PLANE = 0.001;
// TODO: provide this ideally from the projection matrix, or config option
const float HISTOGRAM_NEAR_CLIP_PLANE = 0.1;
// TODO: provide this ideally from a config option
const float HISTOGRAM_FAR_CLIP_PLANE = 100.0;
// TODO: play around with this to better allocate the depth bins
float bin_depth(vec4 frag_pos, uint32_t bins) {
    float clip_depth = NEAR_CLIP_PLANE / frag_pos.z;
    float t = log(clip_depth / HISTOGRAM_NEAR_CLIP_PLANE)
            / log(HISTOGRAM_FAR_CLIP_PLANE / HISTOGRAM_NEAR_CLIP_PLANE);
    return clamp(t, 0.0, 1.0);
}

const float WBOIT_WEIGHT_MULTIPLIER = pow(2, 16);

uint calc_histogram_buffer_index(uvec3 pos, uvec3 histogram_size) {
    return (pos.z * histogram_size.y + pos.y) * histogram_size.x + pos.x;
}
/// builds the next frames histogram and returns the value to be added to the wboit accum buffer
void wboit(vec4 frag_pos, vec4 color, out vec4 accum, out float revealage) {
    ivec3 size = textureSize(sampler3D(cdf, cdf_sampler), 0);
    float optical_depth = optical_depth(color.a);
    float bin_depth = bin_depth(frag_pos, size.z);

    float bin_pos = (bin_depth * float(size.z)) - 0.5;
    uint32_t bin_index = min(uint32_t(bin_depth * float(size.z)), uint32_t(size.z) - 1u);
    float high_bin_fraction = bin_pos - floor(bin_pos);

    uint32_t low_bin_index = clamp(uint32_t(floor(bin_pos)), 0, uint32_t(size.z) - 1u);
    uint32_t high_bin_index = clamp(uint32_t(floor(bin_pos) + 1.0), 0, uint32_t(size.z) - 1u);

    vec2 normalized_frag_pos = frag_pos.xy / vec2(pc.resolution);
    uvec2 xy = min(uvec2(normalized_frag_pos * vec2(size.xy)), uvec2(size.xy) - 1u);

    uint low_index = calc_histogram_buffer_index(uvec3(xy, low_bin_index), size);
    uint high_index = calc_histogram_buffer_index(uvec3(xy, high_bin_index), size);
    atomicAdd(histogram.data[high_index], uint32_t(optical_depth * pc.res_to_histogram_scale * WBOIT_WEIGHT_MULTIPLIER * high_bin_fraction));
    atomicAdd(histogram.data[low_index], uint32_t(optical_depth * pc.res_to_histogram_scale * WBOIT_WEIGHT_MULTIPLIER * (1.0 - high_bin_fraction)));

    float cdf_value = texture(sampler3D(cdf, cdf_sampler), vec3(normalized_frag_pos.xy, (bin_depth - (0.5 / float(size.z))))).r;
    // TODO: make sure this weight is correct
    float weight = exp(-cdf_value);
    accum = color * weight;
    revealage = optical_depth;
}
