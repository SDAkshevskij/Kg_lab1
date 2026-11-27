#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"
#include "model.glsl"

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec3 vertexColor;
layout(location = 3) in vec2 texCoord;
layout(location = 0) out vec4 outColor;

layout(set = 1, binding = 1) uniform sampler2D albedoMap;
layout(set = 1, binding = 2) uniform sampler2D specularMap;
layout(set = 1, binding = 3) uniform sampler2D emissiveMap;
layout(push_constant) uniform TextureEffect {
    layout(offset = 80) float time;
    uint enabled;
} effect;

struct PointLight { vec4 position; vec4 colorIntensity; };
struct SpotLight {
    vec4 position;
    vec4 colorIntensity;
    vec4 directionInner;
    vec4 outer;
};
layout(set = 0, binding = 1, std430) readonly buffer PointLights { PointLight points[]; };
layout(set = 0, binding = 2, std430) readonly buffer SpotLights { SpotLight spots[]; };
layout(set = 0, binding = 3) uniform sampler2DShadow sunDepth;
layout(set = 0, binding = 4) uniform sampler2DShadow spotDepth;

vec3 safeNormalize(vec3 v) { return v / max(length(v), 0.000001); }

float visibility(sampler2DShadow depthMap, mat4 lightVP) {
    vec4 clip = lightVP * vec4(worldPosition, 1.0);
    if (clip.w <= 0.0) return 1.0;
    vec3 p = clip.xyz / clip.w;
    p.xy = p.xy * 0.5 + 0.5;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(1.0)))) return 1.0;
    return textureLod(depthMap, p, 0.0);
}

vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, vec3 specular) {
    float diffuse = max(dot(N,L), 0.0);
    if (diffuse <= 0.0) return vec3(0.0);
    vec3 H = safeNormalize(L+V);
    float highlight = pow(max(dot(N,H),0.0), object.specular.w);
    return radiance * (albedo * diffuse + specular * highlight);
}

void main() {
    vec3 albedo = object.albedo.rgb;
    vec3 specular = object.specular.rgb;
    vec3 emissive = vec3(0.0);
    if (scene.texturingEnabled != 0u) {
        vec2 uv = texCoord;
        if (effect.enabled != 0u) {
            uv += 0.055 * sin(18.0 * uv.yx + vec2(-1.6, 1.1) * effect.time);
        }
        albedo = texture(albedoMap, uv).rgb;
        if (effect.enabled != 0u) {
            vec2 shift = vec2(0.034 * sin(2.0 * effect.time + 7.0 * texCoord.y), 0.0);
            albedo.r = texture(albedoMap, uv + shift).r;
            albedo.b = texture(albedoMap, uv - shift).b;
            albedo *= 0.83 + 0.17 * cos(effect.time + vec3(0.0, 2.0, 4.0));
        }
        specular *= texture(specularMap, uv).r;
        emissive = texture(emissiveMap, uv).rgb;
    }
    if (scene.lightingEnabled == 0u) {
        if (scene.texturingEnabled == 0u) albedo *= vertexColor;
        outColor = vec4(albedo + emissive, 1.0);
        return;
    }
    vec3 N = safeNormalize(worldNormal);
    vec3 V = safeNormalize(scene.cameraPosition.xyz-worldPosition);
    vec3 result = scene.ambient.rgb * scene.ambient.w * albedo;
    float sunVisibility = scene.sunShadowEnabled != 0u ? visibility(sunDepth, scene.lightViewProjection[0]) : 1.0;
    result += sunVisibility * blinnPhong(N,V,-scene.lightDirection.xyz,
                                        scene.directional.rgb * scene.directional.w,albedo,specular);
    for (uint i=0u; i<scene.pointCount; ++i) {
        vec3 delta = points[i].position.xyz-worldPosition;

        float distanceSquared = max(dot(delta,delta),0.01);
        result += blinnPhong(N,V,safeNormalize(delta),
                  points[i].colorIntensity.rgb * points[i].colorIntensity.w / distanceSquared,albedo,specular);
    }
    for (uint i=0u; i<scene.spotCount; ++i) {
        vec3 delta = spots[i].position.xyz-worldPosition;
        float distanceSquared = max(dot(delta,delta),0.01);
        vec3 L = safeNormalize(delta);
        float theta = dot(-L,spots[i].directionInner.xyz);
        float inner = spots[i].directionInner.w, outer = spots[i].outer.x;

        float cone = inner-outer > 1e-6 ? smoothstep(outer,inner,theta) : step(outer,theta);
        float spotVisibility = int(i) == scene.shadowSpot ? visibility(spotDepth, scene.lightViewProjection[1]) : 1.0;
        result += spotVisibility * blinnPhong(N,V,L,spots[i].colorIntensity.rgb *
                                            spots[i].colorIntensity.w * cone / distanceSquared,albedo,specular);
    }
    outColor = vec4(result + emissive,1.0);
}
