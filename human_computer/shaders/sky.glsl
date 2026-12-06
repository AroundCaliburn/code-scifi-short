// Scene-linear equirectangular sky. The same Cartesian sun vectors light Cycles.
#version 330
uniform vec2 resolution;
uniform vec3 sun_direction[3];
uniform vec3 solar_radii;
out vec4 sky;

float hash_at(vec2 pos, float repeat_x) {
    pos.x = mod(pos.x, repeat_x);
    return fract(sin(dot(pos, vec2(127.1, 311.7))) * 43758.5453);
}

float value_noise(vec2 p, float repeat_x) {
    vec2 i = floor(p), t = fract(p);
    t = t * t * (3.0 - 2.0 * t);
    return mix(mix(hash_at(i, repeat_x), hash_at(i + vec2(1, 0), repeat_x), t.x),
               mix(hash_at(i + vec2(0, 1), repeat_x), hash_at(i + vec2(1, 1), repeat_x), t.x), t.y);
}

void main() {
    vec2 uv = gl_FragCoord.xy / resolution;
    float azimuth = (0.5 - uv.x) * radians(360.0);
    float altitude = (uv.y - 0.5) * radians(180.0);
    vec3 direction = vec3(cos(azimuth)*cos(altitude), sin(azimuth)*cos(altitude), sin(altitude));
    float above = max(direction.z, 0.0);
    float facing = pow(max(dot(direction, sun_direction[0]), 0.0), 7.0);
    vec3 zenith = vec3(0.020, 0.032, 0.070);
    vec3 low_sky = mix(vec3(0.29, 0.20, 0.165), vec3(1.53, 0.66, 0.25), facing);
    vec3 color = mix(zenith, low_sky, exp(-4.7 * above));
    float warp = value_noise(vec2(uv.x*18.0, altitude*10.0 + 26.0), 18.0) - 0.5;
    float layer = altitude + 0.052 * warp;
    float fbm = 0.53 * value_noise(vec2(uv.x*33.0, layer*53.0 + 19.0), 33.0)
              + 0.28 * value_noise(vec2(uv.x*72.0, layer*103.0 + 52.0), 72.0)
              + 0.13 * value_noise(vec2(uv.x*144.0, layer*191.0 + 72.0), 144.0);
    float clouds = smoothstep(0.42, 0.66, fbm) * smoothstep(0.009, 0.059, above)
                 * (1.0 - smoothstep(0.41, 0.72, above));
    float cloud_edge = smoothstep(0.4, 0.49, fbm) * (1.0 - smoothstep(0.5, 0.6, fbm))
                     * smoothstep(0.03, 0.10, above) * exp(-3.2 * above);
    color = mix(color, vec3(0.042, 0.039, 0.057) + 0.075 * facing, 0.83 * clouds);
    color += (0.25 + 0.85 * facing) * cloud_edge * vec3(0.46, 0.21, 0.08);
    if (altitude < 0.0) {
        color *= mix(0.115, 1.0, exp(-9.0 * abs(altitude)));
    }
    float energy[3] = float[](42.0, 12.0, 10.0);
    float edge_width = 0.74 * max(radians(360.0) / resolution.x, radians(180.0) / resolution.y);
    for (int i=0; i<3; ++i) {
        float angle = acos(clamp(dot(direction, sun_direction[i]), -1.0, 1.0));
        float radius = solar_radii[i];
        float disk = 1.0 - smoothstep(radius - edge_width, radius + edge_width, angle);
        float q = angle / radius;
        float limb = 0.48 + 0.52 * sqrt(max(0.0, 1.0 - q*q));
        float corona = exp(-0.125 * q*q);
        float halo = exp(-angle * (i == 0 ? 22.0 : 48.0));
        color += vec3(1.0, 0.57, 0.30) * (energy[i] * disk * limb + 0.29 * corona
                                          + (i == 0 ? 2.6 : 0.75) * halo);
    }
    sky = vec4(color, 1.0);
}
