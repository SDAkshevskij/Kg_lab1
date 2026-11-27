#include "application.hpp"
#include "geometry.hpp"
#include "graphics.hpp"
#include "math.hpp"

#include <imgui.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace application {
namespace {
using namespace math;
using graphics::Buffer;
using graphics::check;
auto& context = graphics::internal::context;


struct alignas(16) SceneUniform {
    Mat4 view_projection;
    Vec4 camera, ambient, direction, directional;
    uint32_t point_count{};
    uint32_t spot_count{};
    uint32_t lighting_enabled{};
    uint32_t texturing_enabled{};
    Mat4 light_view_projection[2];
    uint32_t sun_shadow_enabled{};
    int32_t shadow_spot=-1;
};
struct alignas(16) ModelUniform {
    Mat4 model;
    Vec4 albedo, specular;
};

struct PointGpu { Vec4 position, color_intensity; };
struct SpotGpu { Vec4 position, color_intensity, direction_inner, outer; };
struct Marker { Mat4 model; Vec4 color; };
struct TextureEffect { float time; uint32_t enabled; };
static_assert(sizeof(SceneUniform)==288 && offsetof(SceneUniform,light_view_projection)==144 &&
              offsetof(SceneUniform,shadow_spot)==276);
static_assert(sizeof(ModelUniform)==96 && offsetof(ModelUniform,specular)==80);
static_assert(sizeof(PointGpu)==32 && sizeof(SpotGpu)==64 && sizeof(Marker)==80);
static_assert(sizeof(TextureEffect)==8);

struct Settings {
    Vec3 position{};
    Vec3 rotation{20,30,0};
    Vec3 scale{1,1,1};
    Vec3 albedo{0.65f,0.65f,0.7f};
    Vec3 specular{0.8f,0.8f,0.8f};
    float shininess=32;
    int material=0;
    bool texture_effect=false;
    bool animated=false;
    float speed=1, radius=1, height=0.6f, phase=0;
};
enum TextureMap { Albedo, Specular, Emissive, MapCount };
struct Material {
    const char* name;
    const char* files[MapCount];
    graphics::Texture maps[MapCount];
    VkDescriptorSet descriptor{};
};
struct PointLight {
    Vec3 position{-3,2,3}, color{1,0.75f,0.4f};
    float intensity=20;
};
struct SpotLight {
    Vec3 position{3,4,-3}, color{0.4f,0.65f,1};
    float intensity=65, pitch=-49, yaw=-128, inner=22, outer=31;
};

constexpr uint32_t cube_count=2;
std::array<Settings,cube_count+1> objects;
Material materials[] = {
    {"Reactor", {"textures/reactor.png", "textures/reactor-specular.png", "textures/reactor-emissive.png"}},
    {"Ceramic", {"textures/ceramic.png"}},
    {"Signal", {"textures/signal.png"}},
};
graphics::Texture black_texture;
VkSampler texture_sampler{};
constexpr VkExtent2D shadow_extent{2048, 2048};
std::array<graphics::Texture, 2> shadow_maps;
VkSampler shadow_sampler{};
VkFormat shadow_format=VK_FORMAT_UNDEFINED;
VkPipeline shadow_pipeline{};
std::vector<PointLight> points;
std::vector<SpotLight> spots;
Buffer vertices, indices, scene_uniform, model_uniform, point_buffer, spot_buffer, cone_buffer, cone_staging;
VkDescriptorSetLayout scene_layout{}, material_layout{};
VkDescriptorPool descriptor_pool{};
VkDescriptorSet scene_set{};
VkPipelineLayout pipeline_layout{};
VkPipeline cube_pipeline{}, marker_pipeline{}, line_pipeline{};
VkDeviceSize max_storage_range{};
uint32_t model_stride{};

constexpr Vec3 default_camera_position{0,3.5f,11}, default_camera_rotation{-17,0,0};
Vec3 camera_position=default_camera_position, camera_rotation=default_camera_rotation;
Vec3 ambient_color{1,1,1}, directional_color{1,1,1};
float ambient_intensity=0.12f, directional_intensity=0.8f;
float light_pitch=-48, light_yaw=-108;
bool directional_enabled=true, lighting=true, perspective_projection=true;
bool texturing=true;
bool playing=true, show_markers=true, show_cones=true;
float fov=45, ortho_height=8;
bool sun_shadows=true, spot_shadows=true;
float shadow_area=14, shadow_bias=2;
constexpr float cone_length=3;
int selected_point=0, selected_spot=0, controls_tab=0;
double last_time=0;

void resetLights() {
    points.clear(); spots.clear();
    selected_point=selected_spot=0;
    ambient_color={1,1,1}; ambient_intensity=0.12f;
    directional_color={1,1,1}; directional_intensity=0.8f;
    light_pitch=-48; light_yaw=-108; directional_enabled=true;
}
void resetSettings() {
    for (size_t i=0; i<cube_count; ++i) {
        objects[i]=Settings{};
        objects[i].position.x=i==0 ? -1.8f : 1.8f;
    }
    objects[1].texture_effect=true;
    objects.back() = {.position={0,-1.7f,0}, .rotation={}, .scale={6,0.1f,4.8f}, .material=1};
    camera_position=default_camera_position; camera_rotation=default_camera_rotation;
    perspective_projection=true; lighting=true; playing=true;
    texturing=true;
    fov=45; ortho_height=8;
    show_markers=show_cones=true;
    sun_shadows=spot_shadows=true;
    shadow_area=14; shadow_bias=2;
    resetLights();
}

void createGeometry() {
    auto cube=geometry::makeCube();
    graphics::createGeometryBuffer(vertices,cube.vertices.data(),sizeof(cube.vertices),VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    graphics::createGeometryBuffer(indices,cube.indices.data(),sizeof(cube.indices),VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
}


void growBuffer(Buffer& buffer, VkDeviceSize bytes, VkBufferUsageFlags usage, bool device_local = false) {
    if (bytes <= buffer.size) {
        return;
    }
    Buffer replacement;
    graphics::createBuffer(replacement, bytes, usage, device_local);
    graphics::destroyBuffer(buffer);
    buffer = replacement;
}

VkDescriptorSet allocateDescriptorSet(VkDescriptorSetLayout layout) {
    const VkDescriptorSetAllocateInfo info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &layout,
    };
    VkDescriptorSet set{};
    check(vkAllocateDescriptorSets(context.device, &info, &set), "Descriptor set");
    return set;
}

void writeBufferDescriptor(VkDescriptorSet set, uint32_t binding,
                           VkDescriptorType type, const Buffer& buffer, VkDeviceSize range = VK_WHOLE_SIZE) {
    const VkDescriptorBufferInfo info = {buffer.handle, 0, range};
    const VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set,
        .dstBinding = binding,
        .descriptorCount = 1,
        .descriptorType = type,
        .pBufferInfo = &info,
    };
    vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
}

void writeImageDescriptor(VkDescriptorSet set, uint32_t binding, VkSampler sampler, VkImageView view) {
    const VkDescriptorImageInfo image = {sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = set, .dstBinding = binding, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &image,
    };
    vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
}

void createMaterials() {
    texture_sampler = graphics::createSampler();
    const uint8_t black[] = {0, 0, 0, 255};
    graphics::createTexture(black_texture, black, 1, 1, VK_FORMAT_R8G8B8A8_UNORM);
    for (Material& material : materials) {
        material.descriptor = allocateDescriptorSet(material_layout);
        writeBufferDescriptor(material.descriptor, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                              model_uniform, sizeof(ModelUniform));
        for (uint32_t map = 0; map < MapCount; ++map) {
            VkImageView view = black_texture.view;
            if (const char* path = material.files[map]) {
                VkFormat format = map == Specular ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R8G8B8A8_SRGB;
                graphics::loadTexture(material.maps[map], path, format);
                view = material.maps[map].view;
            }
            writeImageDescriptor(material.descriptor, 1 + map, texture_sampler, view);
        }
    }
}

void createShadowMaps() {
    constexpr VkFormatFeatureFlags2 required = VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
    for (VkFormat format : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM}) {
        VkFormatProperties3 features{.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
        VkFormatProperties2 properties{.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &features};
        vkGetPhysicalDeviceFormatProperties2(context.physical_device, format, &properties);
        if ((features.optimalTilingFeatures & required) == required) {
            shadow_format = format;
            break;
        }
    }
    if (shadow_format == VK_FORMAT_UNDEFINED) throw std::runtime_error("No supported shadow map format");

    shadow_sampler = graphics::createSampler(true);
    for (uint32_t i = 0; i < shadow_maps.size(); ++i) {
        graphics::createImage(shadow_maps[i], shadow_extent, shadow_format,
                              VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                              VK_IMAGE_ASPECT_DEPTH_BIT);
        writeImageDescriptor(scene_set, 3 + i, shadow_sampler, shadow_maps[i].view);
    }
}

void createDescriptors() {
    const VkDescriptorSetLayoutBinding scene_bindings[] = {
        {0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1,VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        {1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        {2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        {3,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        {4,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
    };
    const VkDescriptorSetLayoutCreateInfo scene_info = {
        .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount=std::size(scene_bindings), .pBindings=scene_bindings,
    };
    check(vkCreateDescriptorSetLayout(context.device,&scene_info,nullptr,&scene_layout),"Scene layout");
    const VkDescriptorSetLayoutBinding material_bindings[] = {
        {0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,1,VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        {1,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        {2,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        {3,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
    };
    const VkDescriptorSetLayoutCreateInfo material_info = {
        .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount=std::size(material_bindings), .pBindings=material_bindings,
    };
    check(vkCreateDescriptorSetLayout(context.device,&material_info,nullptr,&material_layout),"Material layout");
    constexpr uint32_t material_count = std::size(materials);
    const VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,material_count},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,material_count * MapCount + uint32_t(shadow_maps.size())},
    };
    const VkDescriptorPoolCreateInfo pool = {
        .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets=1 + material_count, .poolSizeCount=std::size(sizes), .pPoolSizes=sizes,
    };
    check(vkCreateDescriptorPool(context.device,&pool,nullptr,&descriptor_pool),"Descriptor pool");
    scene_set = allocateDescriptorSet(scene_layout);
    graphics::createBuffer(scene_uniform,sizeof(SceneUniform),VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    writeBufferDescriptor(scene_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, scene_uniform);

    growBuffer(point_buffer,sizeof(PointGpu),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    growBuffer(spot_buffer,sizeof(SpotGpu),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    graphics::createBuffer(model_uniform, model_stride * objects.size(), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    createMaterials();
    createShadowMaps();
}

void createPipelines() {
    const VkDescriptorSetLayout layouts[]={scene_layout,material_layout};
    const VkPushConstantRange push[] = {
        {VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Marker)},
        {VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(Marker), sizeof(TextureEffect)},
    };
    const VkPipelineLayoutCreateInfo info = {
        .sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount=2, .pSetLayouts=layouts,
        .pushConstantRangeCount=std::size(push), .pPushConstantRanges=push,
    };
    check(vkCreatePipelineLayout(context.device,&info,nullptr,&pipeline_layout),"Pipeline layout");
    cube_pipeline=graphics::createPipeline(pipeline_layout,"shaders/cube.vert.spv","shaders/cube.frag.spv",
                                           VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,true);
    marker_pipeline=graphics::createPipeline(pipeline_layout,"shaders/marker.vert.spv","shaders/marker.frag.spv",
                                             VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,false);
    line_pipeline=graphics::createPipeline(pipeline_layout,"shaders/marker.vert.spv","shaders/marker.frag.spv",
                                           VK_PRIMITIVE_TOPOLOGY_LINE_LIST,false);
    shadow_pipeline=graphics::createPipeline(pipeline_layout,"shaders/shadow.vert.spv",nullptr,
                                             VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,false,shadow_format);
}

Mat4 modelMatrix(const Settings& settings) {
    float phase = 0;
    Vec3 position = settings.position;
    if (settings.animated) {
        phase = settings.phase;
        position.x += settings.radius * std::sin(phase);
        position.y += settings.height * std::sin(2 * phase);
        position.z += 0.5f * settings.radius * std::sin(3 * phase);
    }

    Mat4 scale = scaling(settings.scale.x, settings.scale.y, settings.scale.z);
    Mat4 rotate_x = rotationX(radians(settings.rotation.x) + 0.5f * phase);
    Mat4 rotate_y = rotationY(radians(settings.rotation.y) + phase);
    Mat4 rotate_z = rotationZ(radians(settings.rotation.z) + 0.3f * phase);
    Mat4 move = translation(position.x, position.y, position.z);

    return move * rotate_z * rotate_y * rotate_x * scale;
}
float sidebarWidth() { return std::min(400.0f,ImGui::GetIO().DisplaySize.x*0.45f); }

void sceneControls() {
    ImGui::Checkbox("Blinn-Phong lighting",&lighting);
    ImGui::Checkbox("Textured materials",&texturing);
    if (ImGui::RadioButton("Perspective",perspective_projection)) perspective_projection=true;
    ImGui::SameLine();
    if (ImGui::RadioButton("Orthographic",!perspective_projection)) perspective_projection=false;
    ImGui::SliderFloat("FOV",&fov,20,90,"%.0f deg",ImGuiSliderFlags_AlwaysClamp);
    if (!perspective_projection) ImGui::SliderFloat("View height",&ortho_height,3,20,"%.3f",ImGuiSliderFlags_AlwaysClamp);
    ImGui::SeparatorText("Camera");
    ImGui::SliderFloat3("Position##camera",&camera_position.x,-20,20,"%.2f",ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat3("Rotation##camera",&camera_rotation.x,-180,180,"%.0f",ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::Button("Reset camera")) {
        camera_position=default_camera_position; camera_rotation=default_camera_rotation;
    }
    ImGui::SeparatorText("Ambient light");
    ImGui::ColorEdit3("Color##ambient",&ambient_color.x);
    ImGui::SliderFloat("Intensity##ambient",&ambient_intensity,0,1,"%.3f",ImGuiSliderFlags_AlwaysClamp);
    ImGui::SeparatorText("Visualization");
    ImGui::Checkbox("Show light markers",&show_markers);
    ImGui::Checkbox("Show spotlight cones",&show_cones);
    ImGui::SeparatorText("Shadows");
    ImGui::Checkbox("Sun shadows", &sun_shadows);
    ImGui::Checkbox("Spotlight shadows", &spot_shadows);
    ImGui::SliderFloat("Sun coverage", &shadow_area, 4, 30, "%.1f units", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Depth bias", &shadow_bias, 0, 8, "%.2f", ImGuiSliderFlags_AlwaysClamp);
}

void objectControls() {
    if (ImGui::Button(playing ? "Pause" : "Play")) playing=!playing;
    ImGui::SameLine();
    if (ImGui::Button("Restart")) {
        for (uint32_t i=0; i<cube_count; ++i) objects[i].phase = 0;
    }
    for (size_t i=0; i<cube_count; ++i) {
        ImGui::PushID(int(i));
        if (ImGui::CollapsingHeader(i==0 ? "Cube 1" : "Cube 2",ImGuiTreeNodeFlags_DefaultOpen)) {
            auto& s=objects[i];
            ImGui::SliderFloat3("Position",&s.position.x,-4,4,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat3("Rotation",&s.rotation.x,-180,180,"%.0f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat3("Scale",&s.scale.x,0.1f,2,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            if (texturing) {
                if (ImGui::BeginCombo("Texture", materials[s.material].name)) {
                    for (int j = 0; j < int(std::size(materials)); ++j) {
                        if (ImGui::Selectable(materials[j].name, s.material == j)) s.material = j;
                        if (s.material == j) ImGui::SetItemDefaultFocus();
                    }
                    ImGui::EndCombo();
                }
                ImGui::Checkbox("Animated texture",&s.texture_effect);
            } else {
                ImGui::ColorEdit3("Albedo / tint",&s.albedo.x);
            }
            ImGui::ColorEdit3("Specular color",&s.specular.x);
            ImGui::SliderFloat("Shininess",&s.shininess,1,256,"%.0f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::Checkbox("Animate",&s.animated);
            ImGui::SliderFloat("Speed",&s.speed,0,3,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Radius",&s.radius,0,2,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat("Height",&s.height,0,2,"%.2f",ImGuiSliderFlags_AlwaysClamp);
        }
        ImGui::PopID();
    }
}

void lightControls() {
    if (ImGui::Button("Directional only")) resetLights();
    ImGui::SameLine();
    if (ImGui::Button("Example lights")) {
        resetLights();
        points.emplace_back();
        spots.emplace_back();
    }
    ImGui::SameLine();
    if (ImGui::Button("Spot only")) {
        resetLights();
        directional_enabled = false;
        spots.emplace_back();
    }
    ImGui::SeparatorText("Directional light");
    ImGui::Checkbox("Enabled",&directional_enabled);
    ImGui::SliderFloat("Pitch##dir",&light_pitch,-89,89,"%.0f deg",ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Yaw##dir",&light_yaw,-180,180,"%.0f deg",ImGuiSliderFlags_AlwaysClamp);
    ImGui::ColorEdit3("Color##dir",&directional_color.x);
    ImGui::SliderFloat("Intensity##dir",&directional_intensity,0,3,"%.3f",ImGuiSliderFlags_AlwaysClamp);

    ImGui::SeparatorText("Point lights");
    ImGui::Text("Count: %zu",points.size());
    ImGui::BeginDisabled(points.size()>=max_storage_range/sizeof(PointGpu));
    if (ImGui::Button("Add point")) {
        points.emplace_back();
        selected_point = int(points.size()) - 1;
    }
    ImGui::EndDisabled();
    if (!points.empty()) {
        ImGui::SameLine();
        if (ImGui::Button("Remove point")) {
            points.erase(points.begin()+selected_point);
            selected_point=std::max(0,selected_point-1);
        }
    }
    if (!points.empty()) {
        if (points.size()>1) ImGui::SliderInt("Point index",&selected_point,0,int(points.size())-1,"%d",ImGuiSliderFlags_AlwaysClamp);
        auto& p=points[selected_point];
        ImGui::SliderFloat3("Position##point",&p.position.x,-8,8,"%.2f",ImGuiSliderFlags_AlwaysClamp);
        ImGui::ColorEdit3("Color##point",&p.color.x);
        ImGui::SliderFloat("Intensity##point",&p.intensity,0,100,"%.3f",ImGuiSliderFlags_AlwaysClamp);
    }

    ImGui::SeparatorText("Spotlights");
    ImGui::Text("Count: %zu",spots.size());
    ImGui::BeginDisabled(spots.size()>=max_storage_range/sizeof(SpotGpu));
    if (ImGui::Button("Add spot")) {
        spots.emplace_back();
        selected_spot = int(spots.size()) - 1;
    }
    ImGui::EndDisabled();
    if (!spots.empty()) {
        ImGui::SameLine();
        if (ImGui::Button("Remove spot")) {
            spots.erase(spots.begin()+selected_spot);
            selected_spot=std::max(0,selected_spot-1);
        }
    }
    if (!spots.empty()) {
        if (spots.size()>1) ImGui::SliderInt("Spot index",&selected_spot,0,int(spots.size())-1,"%d",ImGuiSliderFlags_AlwaysClamp);
        auto& s=spots[selected_spot];
        ImGui::SliderFloat3("Position##spot",&s.position.x,-8,8,"%.2f",ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Pitch##spot",&s.pitch,-89,89,"%.0f deg",ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Yaw##spot",&s.yaw,-180,180,"%.0f deg",ImGuiSliderFlags_AlwaysClamp);
        ImGui::ColorEdit3("Color##spot",&s.color.x);
        ImGui::SliderFloat("Intensity##spot",&s.intensity,0,150,"%.3f",ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Inner half-angle",&s.inner,0,80,"%.1f deg",ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Outer half-angle",&s.outer,0,80,"%.1f deg",ImGuiSliderFlags_AlwaysClamp);
        s.inner=std::clamp(s.inner,0.0f,80.0f);
        s.outer=std::clamp(s.outer,s.inner,80.0f);
        ImGui::TextWrapped("Outer >= inner. Equal angles produce a hard edge.");
    }
}

void addLine(std::vector<geometry::Vertex>& lines, Vec3 start, Vec3 end) {
    lines.push_back({start, {}, {}});
    lines.push_back({end, {}, {}});
}

std::vector<geometry::Vertex> coneVertices() {
    std::vector<geometry::Vertex> lines;
    for (const SpotLight& spot : spots) {
        Vec3 forward = direction(spot.pitch, spot.yaw);
        Vec3 up = {0, 1, 0};
        if (std::abs(forward.y) > 0.99f) {
            up = {1, 0, 0};
        }
        Vec3 right = normalized(cross(forward, up));
        up = cross(right, forward);

        Vec3 center = spot.position + forward * cone_length;
        float radius = cone_length * std::tan(radians(spot.outer));
        addLine(lines, spot.position, center);

        for (int i = 0; i < 32; ++i) {
            float angle = 2 * std::numbers::pi_v<float> * i / 32;
            float next_angle = 2 * std::numbers::pi_v<float> * (i + 1) / 32;
            Vec3 start = center + (right * std::cos(angle) + up * std::sin(angle)) * radius;
            Vec3 end = center + (right * std::cos(next_angle) + up * std::sin(next_angle)) * radius;
            addLine(lines, start, end);
            if (i % 8 == 0) {
                addLine(lines, spot.position, start);
            }
        }
    }
    return lines;
}

void uploadScene(float aspect) {
    Mat4 projection;
    if (perspective_projection) {
        projection = perspective(radians(fov), aspect, 0.1f, 100);
    } else {
        projection = orthographic(ortho_height, aspect, 0.1f, 100);
    }

    SceneUniform scene{};
    scene.view_projection = projection * cameraView(camera_position, camera_rotation);
    scene.camera = vec4(camera_position, 1);
    scene.ambient = vec4(ambient_color, ambient_intensity);
    const Vec3 sun_direction = direction(light_pitch, light_yaw);
    scene.direction = vec4(sun_direction);
    scene.directional = vec4(directional_color, directional_intensity);
    if (!directional_enabled) {
        scene.directional.w = 0;
    }
    scene.point_count = uint32_t(points.size());
    scene.spot_count = uint32_t(spots.size());
    scene.lighting_enabled = lighting;
    scene.texturing_enabled = texturing;

    const Vec3 center{0, -0.5f, 0};
    scene.light_view_projection[0] = orthographic(shadow_area, 1, 0.1f, 36) *
                                     lookAt(center - sun_direction * 16, center);
    scene.sun_shadow_enabled = sun_shadows && directional_enabled;
    if (spot_shadows && !spots.empty()) {
        const SpotLight& spot = spots[selected_spot];
        scene.shadow_spot = selected_spot;
        scene.light_view_projection[1] = perspective(radians(2 * std::max(spot.outer, 1.0f)), 1, 0.1f, 40) *
                                         lookAt(spot.position, spot.position + direction(spot.pitch, spot.yaw));
    }
    graphics::upload(scene_uniform, &scene, sizeof(scene));
}

void uploadLights() {
    std::vector<PointGpu> point_data;
    for (const PointLight& point : points) {
        PointGpu data{};
        data.position = vec4(point.position, 1);
        data.color_intensity = vec4(point.color, point.intensity);
        point_data.push_back(data);
    }

    std::vector<SpotGpu> spot_data;
    for (const SpotLight& spot : spots) {
        SpotGpu data{};
        data.position = vec4(spot.position, 1);
        data.color_intensity = vec4(spot.color, spot.intensity);
        data.direction_inner = vec4(direction(spot.pitch, spot.yaw), std::cos(radians(spot.inner)));
        data.outer.x = std::cos(radians(spot.outer));
        spot_data.push_back(data);
    }


    size_t point_bytes = std::max(size_t(1), point_data.size()) * sizeof(PointGpu);
    size_t spot_bytes = std::max(size_t(1), spot_data.size()) * sizeof(SpotGpu);
    growBuffer(point_buffer, point_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    growBuffer(spot_buffer, spot_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    if (!point_data.empty()) {
        graphics::upload(point_buffer, point_data.data(), point_data.size() * sizeof(PointGpu));
    }
    if (!spot_data.empty()) {
        graphics::upload(spot_buffer, spot_data.data(), spot_data.size() * sizeof(SpotGpu));
    }
    writeBufferDescriptor(scene_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, point_buffer);
    writeBufferDescriptor(scene_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, spot_buffer);
}

void uploadModels() {
    for (size_t i = 0; i < objects.size(); ++i) {
        const Settings& object = objects[i];
        ModelUniform model{};
        model.model = modelMatrix(object);
        model.albedo = vec4(object.albedo, 1);
        model.specular = vec4(object.specular, object.shininess);
        graphics::upload(model_uniform, &model, sizeof(model), i * model_stride);
    }
}

uint32_t uploadCones() {
    if (!show_cones || spots.empty()) {
        return 0;
    }
    std::vector<geometry::Vertex> lines = coneVertices();
    size_t bytes = lines.size() * sizeof(geometry::Vertex);
    growBuffer(cone_staging, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    growBuffer(cone_buffer, bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    graphics::upload(cone_staging, lines.data(), bytes);
    return uint32_t(lines.size());
}

void drawLightMarker(VkCommandBuffer cmd, Vec3 position, Vec3 color) {
    Marker marker{};
    marker.model = translation(position.x, position.y, position.z) * scaling(0.12f, 0.12f, 0.12f);
    marker.color = vec4(color, 1);
    vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(marker), &marker);
    vkCmdDrawIndexed(cmd, 36, 1, 0, 0, 0);
}

void drawLightMarkers(VkCommandBuffer cmd, uint32_t cone_vertices) {
    if (show_markers) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, marker_pipeline);
        for (const PointLight& point : points) {
            drawLightMarker(cmd, point.position, point.color);
        }
        for (const SpotLight& spot : spots) {
            drawLightMarker(cmd, spot.position, spot.color);
        }
    }
    if (cone_vertices > 0) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, line_pipeline);
        const Marker marker = {identity(), {1, 1, 1, 1}};
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(marker), &marker);
        const VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &cone_buffer.handle, &offset);
        vkCmdDraw(cmd, cone_vertices, 1, 0, 0);
    }
}

void drawObjects(VkCommandBuffer cmd, bool depth_only) {
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, &scene_set, 0, nullptr);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertices.handle, &offset);
    vkCmdBindIndexBuffer(cmd, indices.handle, 0, VK_INDEX_TYPE_UINT16);
    for (uint32_t i = 0; i < objects.size(); ++i) {
        const Settings& object = objects[i];
        const VkDescriptorSet material = materials[object.material].descriptor;
        const uint32_t model_offset = i * model_stride;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                1, 1, &material, 1, &model_offset);
        if (!depth_only) {
            const TextureEffect effect = {float(last_time), uint32_t(object.texture_effect)};
            vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
                               sizeof(Marker), sizeof(effect), &effect);
        }
        vkCmdDrawIndexed(cmd, 36, 1, 0, 0, 0);
    }
}

void renderShadowMap(VkCommandBuffer cmd, uint32_t index, bool draw) {
    const auto& map = shadow_maps[index];
    const VkPipelineStageFlags depth_stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                              VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = map.image, .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, depth_stages,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);

    const VkRenderingAttachmentInfo depth = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = map.view, .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .clearValue = {.depthStencil = {1.0f, 0}},
    };
    const VkRenderingInfo rendering = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, shadow_extent}, .layerCount = 1, .pDepthAttachment = &depth,
    };
    vkCmdBeginRendering(cmd, &rendering);
    if (draw) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
        const VkViewport viewport = {0, 0, float(shadow_extent.width), float(shadow_extent.height), 0, 1};
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &rendering.renderArea);
        vkCmdSetDepthBias(cmd, shadow_bias, 0, shadow_bias);
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(index), &index);
        drawObjects(cmd, true);
    }
    vkCmdEndRendering(cmd);

    barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cmd, depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
}
}

bool initialize() {
    resetSettings();
    ImGui::StyleColorsDark();
    try {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(context.physical_device,&properties);
        max_storage_range=properties.limits.maxStorageBufferRange;
        const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
        model_stride = uint32_t((sizeof(ModelUniform) + alignment - 1) / alignment * alignment);
        createGeometry();
        createDescriptors();
        createPipelines();
        return true;
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        shutdown();
        return false;
    }
}

void shutdown() {
    vkDeviceWaitIdle(context.device);
    vkDestroyPipeline(context.device,shadow_pipeline,nullptr);
    vkDestroyPipeline(context.device,line_pipeline,nullptr);
    vkDestroyPipeline(context.device,marker_pipeline,nullptr);
    vkDestroyPipeline(context.device,cube_pipeline,nullptr);
    vkDestroyPipelineLayout(context.device,pipeline_layout,nullptr);
    vkDestroyDescriptorPool(context.device,descriptor_pool,nullptr);
    vkDestroyDescriptorSetLayout(context.device,material_layout,nullptr);
    vkDestroyDescriptorSetLayout(context.device,scene_layout,nullptr);
    for (Material& material : materials) {
        for (graphics::Texture& map : material.maps) graphics::destroyTexture(map);
    }
    graphics::destroyTexture(black_texture);
    for (graphics::Texture& map : shadow_maps) graphics::destroyTexture(map);
    vkDestroySampler(context.device, shadow_sampler, nullptr);
    vkDestroySampler(context.device, texture_sampler, nullptr);
    graphics::destroyBuffer(model_uniform);
    graphics::destroyBuffer(vertices);
    graphics::destroyBuffer(indices);
    graphics::destroyBuffer(scene_uniform);
    graphics::destroyBuffer(point_buffer);
    graphics::destroyBuffer(spot_buffer);
    graphics::destroyBuffer(cone_buffer);
    graphics::destroyBuffer(cone_staging);
}

void update(double time) {
    float dt = 0;
    if (last_time > 0) {
        dt = float(std::clamp(time - last_time, 0.0, 0.1));
    }
    last_time = time;
    ImGui::SetNextWindowPos({0,0});
    ImGui::SetNextWindowSize({sidebarWidth(),ImGui::GetIO().DisplaySize.y});
    ImGui::Begin("Lab 4 - Shadow mapping",nullptr,ImGuiWindowFlags_NoMove|ImGuiWindowFlags_NoResize|ImGuiWindowFlags_NoCollapse);
    if (ImGui::Button("Reset all")) resetSettings();
    ImGui::SameLine(); ImGui::Text("%.0f FPS",ImGui::GetIO().Framerate);
    if (ImGui::Button("Scene")) controls_tab=0;
    ImGui::SameLine();
    if (ImGui::Button("Objects")) controls_tab=1;
    ImGui::SameLine();
    if (ImGui::Button("Lights")) controls_tab=2;
    ImGui::Separator();


    const char* panel_names[] = {"scene", "objects", "lights"};
    ImGui::BeginChild(panel_names[controls_tab]);
    if (controls_tab == 0) {
        sceneControls();
    } else if (controls_tab == 1) {
        objectControls();
    } else {
        lightControls();
    }
    ImGui::EndChild();
    ImGui::End();
    for (uint32_t i=0; i<cube_count; ++i) {
        Settings& cube = objects[i];
        if (playing && cube.animated) {
            cube.phase += dt * cube.speed;
        }
    }
}

void render(const graphics::internal::FrameData& fd) {

    const float width=float(context.swapchain_extent.width), height=float(context.swapchain_extent.height);
    const float left=width*sidebarWidth()/ImGui::GetIO().DisplaySize.x;
    uploadScene((width - left) / height);
    uploadLights();
    uploadModels();
    uint32_t cone_count = uploadCones();
    check(vkResetCommandBuffer(fd.command_buffer,0),"Reset command buffer");
    const VkCommandBufferBeginInfo begin={.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                          .flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    check(vkBeginCommandBuffer(fd.command_buffer,&begin),"Begin command buffer");
    if (cone_count > 0) {
        graphics::copyGeometry(fd.command_buffer, cone_staging, cone_buffer, cone_count * sizeof(geometry::Vertex));
    }
    renderShadowMap(fd.command_buffer, 0, true);
    renderShadowMap(fd.command_buffer, 1, spot_shadows && !spots.empty());
    const VkClearValue clear[] = {
        {.color = {.float32 = {0.025f, 0.03f, 0.045f, 1}}},
        {.depthStencil = {1, 0}},
    };
    const VkRenderPassBeginInfo pass={.sType=VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass=context.render_pass,.framebuffer=fd.framebuffer,
        .renderArea={.extent=context.swapchain_extent},.clearValueCount=2,.pClearValues=clear};
    vkCmdBeginRenderPass(fd.command_buffer,&pass,VK_SUBPASS_CONTENTS_INLINE);
    const VkViewport viewport={left,0,width-left,height,0,1};
    const VkRect2D scissor={{0,0},context.swapchain_extent};
    vkCmdSetViewport(fd.command_buffer,0,1,&viewport);
    vkCmdSetScissor(fd.command_buffer,0,1,&scissor);
    vkCmdBindPipeline(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,cube_pipeline);
    drawObjects(fd.command_buffer, false);
    drawLightMarkers(fd.command_buffer,cone_count);
    vkCmdEndRenderPass(fd.command_buffer);
    check(vkEndCommandBuffer(fd.command_buffer),"End command buffer");
}
}
