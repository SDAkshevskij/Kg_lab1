layout(set = 0, binding = 0, std140) uniform SceneData {
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 ambient;
    vec4 lightDirection;
    vec4 directional;
    uint pointCount;
    uint spotCount;
    uint lightingEnabled;
    uint texturingEnabled;
    mat4 lightViewProjection[2];
    uint sunShadowEnabled;
    int shadowSpot;
} scene;
