#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"
#include "model.glsl"

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec3 vertexColor;
layout(location = 0) out vec4 outColor;

struct PointLight { vec4 position; vec4 colorIntensity; };
struct SpotLight {
    vec4 position;
    vec4 colorIntensity;
    vec4 directionInner;
    vec4 outer;
};
layout(set = 0, binding = 1, std430) readonly buffer PointLights { PointLight points[]; };
layout(set = 0, binding = 2, std430) readonly buffer SpotLights { SpotLight spots[]; };

vec3 safeNormalize(vec3 v) { return v / max(length(v), 0.000001); }

vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo) {
    float diffuse = max(dot(N,L), 0.0);
    if (diffuse <= 0.0) return vec3(0.0);
    vec3 H = safeNormalize(L+V);
    float highlight = pow(max(dot(N,H),0.0), object.specular.w);
    return radiance * (albedo * diffuse + object.specular.rgb * highlight);
}

void main() {
    if (scene.lightingEnabled == 0u) {
        outColor = vec4(vertexColor * object.albedo.rgb,1.0);
        return;
    }
    vec3 albedo = object.albedo.rgb;
    vec3 N = safeNormalize(worldNormal);
    vec3 V = safeNormalize(scene.cameraPosition.xyz-worldPosition);
    vec3 result = scene.ambient.rgb * scene.ambient.w * albedo;
    result += blinnPhong(N,V,-scene.lightDirection.xyz,
                        scene.directional.rgb * scene.directional.w,albedo);
    for (uint i=0u; i<scene.pointCount; ++i) {
        vec3 delta = points[i].position.xyz-worldPosition;

        float distanceSquared = max(dot(delta,delta),0.01);
        result += blinnPhong(N,V,safeNormalize(delta),
                  points[i].colorIntensity.rgb * points[i].colorIntensity.w / distanceSquared,albedo);
    }
    for (uint i=0u; i<scene.spotCount; ++i) {
        vec3 delta = spots[i].position.xyz-worldPosition;
        float distanceSquared = max(dot(delta,delta),0.01);
        vec3 L = safeNormalize(delta);
        float theta = dot(-L,spots[i].directionInner.xyz);
        float inner = spots[i].directionInner.w, outer = spots[i].outer.x;

        float cone = inner-outer > 1e-6 ? smoothstep(outer,inner,theta) : step(outer,theta);
        result += blinnPhong(N,V,L,spots[i].colorIntensity.rgb *
                            spots[i].colorIntensity.w * cone / distanceSquared,albedo);
    }
    outColor = vec4(result,1.0);
}
