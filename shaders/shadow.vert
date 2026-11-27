#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"
#include "model.glsl"

layout(location = 0) in vec3 position;
layout(push_constant) uniform ShadowPass { uint mapIndex; } shadow;

void main() {
    gl_Position = scene.lightViewProjection[shadow.mapIndex] * object.model * vec4(position, 1.0);
}
