#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"
layout(location = 0) in vec3 position;
layout(push_constant) uniform Marker { mat4 model; vec4 color; } marker;
layout(location = 0) out vec3 markerColor;
void main() {
    gl_Position = scene.viewProjection * marker.model * vec4(position,1.0);
    markerColor = marker.color.rgb;
}
