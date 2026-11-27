#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"
#include "model.glsl"

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec3 color;
layout(location = 3) in vec2 uv;
layout(location = 0) out vec3 worldPosition;
layout(location = 1) out vec3 worldNormal;
layout(location = 2) out vec3 vertexColor;
layout(location = 3) out vec2 texCoord;

void main() {
    vec4 world = object.model * vec4(position, 1.0);
    worldPosition = world.xyz;

    worldNormal = transpose(inverse(mat3(object.model))) * normal;
    vertexColor = color;
    texCoord = uv;
    gl_Position = scene.viewProjection * world;
}
