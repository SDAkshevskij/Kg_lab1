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
    uint32_t padding{};
};
struct alignas(16) ModelUniform {
    Mat4 model;
    Vec4 albedo, specular;
};

struct PointGpu { Vec4 position, color_intensity; };
struct SpotGpu { Vec4 position, color_intensity, direction_inner, outer; };
struct Marker { Mat4 model; Vec4 color; };
static_assert(sizeof(SceneUniform)==144 && offsetof(SceneUniform,point_count)==128);
static_assert(sizeof(ModelUniform)==96 && offsetof(ModelUniform,specular)==80);
static_assert(sizeof(PointGpu)==32 && sizeof(SpotGpu)==64 && sizeof(Marker)==80);

struct Settings {
    Vec3 position{};
    Vec3 rotation{20,30,0};
    Vec3 scale{1,1,1};
    Vec3 albedo{0.65f,0.65f,0.7f};
    Vec3 specular{0.8f,0.8f,0.8f};
    float shininess=32;
    bool animated=false;
    float speed=1, radius=1, height=0.6f, phase=0;
};
struct Cube { Settings settings; Buffer uniform; VkDescriptorSet descriptor{}; };
struct PointLight {
    Vec3 position{-3,2,3}, color{1,0.75f,0.4f};
    float intensity=20;
};
struct SpotLight {
    Vec3 position{2,2.5f,4}, color{0.4f,0.65f,1};
    float intensity=35, pitch=-35, yaw=-20, inner=15, outer=25;
};

std::array<Cube,2> cubes;
std::vector<PointLight> points;
std::vector<SpotLight> spots;
Buffer vertices, indices, scene_uniform, point_buffer, spot_buffer, cone_buffer;
VkDescriptorSetLayout scene_layout{}, model_layout{};
VkDescriptorPool descriptor_pool{};
VkDescriptorSet scene_set{};
VkPipelineLayout pipeline_layout{};
VkPipeline cube_pipeline{}, marker_pipeline{}, line_pipeline{};
VkDeviceSize max_storage_range{};

Vec3 camera_position{0,0,11}, camera_rotation{};
Vec3 ambient_color{1,1,1}, directional_color{1,1,1};
float ambient_intensity=0.12f, directional_intensity=0.8f;
float light_pitch=-35, light_yaw=-40;
bool directional_enabled=true, lighting=true, perspective_projection=true;
bool playing=true, show_markers=true, show_cones=true;
float fov=45, ortho_height=8;
constexpr float cone_length=3;
int selected_point=0, selected_spot=0, controls_tab=0;
double last_time=0;

void resetLights() {
    points.clear(); spots.clear();
    selected_point=selected_spot=0;
    ambient_color={1,1,1}; ambient_intensity=0.12f;
    directional_color={1,1,1}; directional_intensity=0.8f;
    light_pitch=-35; light_yaw=-40; directional_enabled=true;
}
void resetSettings() {
    for (size_t i=0; i<cubes.size(); ++i) {
        cubes[i].settings=Settings{};
        cubes[i].settings.position.x=i==0 ? -1.8f : 1.8f;
    }
    camera_position={0,0,11}; camera_rotation={};
    perspective_projection=true; lighting=true; playing=true;
    fov=45; ortho_height=8;
    show_markers=show_cones=true;
    resetLights();
}

void createGeometry() {
    auto cube=geometry::makeCube();
    graphics::createBuffer(vertices,sizeof(cube.vertices),VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    graphics::createBuffer(indices,sizeof(cube.indices),VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    graphics::upload(vertices,cube.vertices.data(),sizeof(cube.vertices));
    graphics::upload(indices,cube.indices.data(),sizeof(cube.indices));
}


void growBuffer(Buffer& buffer, VkDeviceSize bytes, VkBufferUsageFlags usage) {
    if (bytes <= buffer.size) {
        return;
    }
    Buffer replacement;
    graphics::createBuffer(replacement, bytes, usage);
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
                           VkDescriptorType type, const Buffer& buffer) {
    const VkDescriptorBufferInfo info = {buffer.handle, 0, buffer.size};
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

void createDescriptors() {
    const VkDescriptorSetLayoutBinding scene_bindings[] = {
        {0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1,VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        {1,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
        {2,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr},
    };
    const VkDescriptorSetLayoutCreateInfo scene_info = {
        .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount=3, .pBindings=scene_bindings,
    };
    check(vkCreateDescriptorSetLayout(context.device,&scene_info,nullptr,&scene_layout),"Scene layout");
    const VkDescriptorSetLayoutBinding model_binding = {
        0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,1,VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,nullptr
    };
    const VkDescriptorSetLayoutCreateInfo model_info = {
        .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount=1, .pBindings=&model_binding,
    };
    check(vkCreateDescriptorSetLayout(context.device,&model_info,nullptr,&model_layout),"Model layout");
    const VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,3}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2}
    };
    const VkDescriptorPoolCreateInfo pool = {
        .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets=3, .poolSizeCount=2, .pPoolSizes=sizes,
    };
    check(vkCreateDescriptorPool(context.device,&pool,nullptr,&descriptor_pool),"Descriptor pool");
    scene_set = allocateDescriptorSet(scene_layout);
    graphics::createBuffer(scene_uniform,sizeof(SceneUniform),VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);

    growBuffer(point_buffer,sizeof(PointGpu),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    growBuffer(spot_buffer,sizeof(SpotGpu),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    for (Cube& cube:cubes) {
        cube.descriptor = allocateDescriptorSet(model_layout);
        graphics::createBuffer(cube.uniform,sizeof(ModelUniform),VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        writeBufferDescriptor(cube.descriptor, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, cube.uniform);
    }
}

void createPipelines() {
    const VkDescriptorSetLayout layouts[]={scene_layout,model_layout};
    const VkPushConstantRange push={VK_SHADER_STAGE_VERTEX_BIT,0,sizeof(Marker)};
    const VkPipelineLayoutCreateInfo info = {
        .sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount=2, .pSetLayouts=layouts,
        .pushConstantRangeCount=1, .pPushConstantRanges=&push,
    };
    check(vkCreatePipelineLayout(context.device,&info,nullptr,&pipeline_layout),"Pipeline layout");
    cube_pipeline=graphics::createPipeline(pipeline_layout,"shaders/cube.vert.spv","shaders/cube.frag.spv",
                                           VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,true);
    marker_pipeline=graphics::createPipeline(pipeline_layout,"shaders/marker.vert.spv","shaders/marker.frag.spv",
                                             VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,false);
    line_pipeline=graphics::createPipeline(pipeline_layout,"shaders/marker.vert.spv","shaders/marker.frag.spv",
                                           VK_PRIMITIVE_TOPOLOGY_LINE_LIST,false);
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
    ImGui::TextWrapped("Off: Lab 1 procedural vertex colors.");
    if (ImGui::RadioButton("Perspective",perspective_projection)) perspective_projection=true;
    ImGui::SameLine();
    if (ImGui::RadioButton("Orthographic",!perspective_projection)) perspective_projection=false;
    ImGui::SliderFloat("FOV",&fov,20,90,"%.0f deg",ImGuiSliderFlags_AlwaysClamp);
    if (!perspective_projection) ImGui::SliderFloat("View height",&ortho_height,3,20,"%.3f",ImGuiSliderFlags_AlwaysClamp);
    ImGui::SeparatorText("Camera");
    ImGui::SliderFloat3("Position##camera",&camera_position.x,-20,20,"%.2f",ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat3("Rotation##camera",&camera_rotation.x,-180,180,"%.0f",ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::Button("Reset camera")) { camera_position={0,0,11}; camera_rotation={}; }
    ImGui::SeparatorText("Ambient light");
    ImGui::ColorEdit3("Color##ambient",&ambient_color.x);
    ImGui::SliderFloat("Intensity##ambient",&ambient_intensity,0,1,"%.3f",ImGuiSliderFlags_AlwaysClamp);
    ImGui::SeparatorText("Visualization");
    ImGui::Checkbox("Show light markers",&show_markers);
    ImGui::Checkbox("Show spotlight cones",&show_cones);
}

void objectControls() {
    if (ImGui::Button(playing ? "Pause" : "Play")) playing=!playing;
    ImGui::SameLine();
    if (ImGui::Button("Restart")) {
        for (Cube& cube : cubes) {
            cube.settings.phase = 0;
        }
    }
    for (size_t i=0; i<cubes.size(); ++i) {
        ImGui::PushID(int(i));
        if (ImGui::CollapsingHeader(i==0 ? "Cube 1" : "Cube 2",ImGuiTreeNodeFlags_DefaultOpen)) {
            auto& s=cubes[i].settings;
            ImGui::SliderFloat3("Position",&s.position.x,-4,4,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat3("Rotation",&s.rotation.x,-180,180,"%.0f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::SliderFloat3("Scale",&s.scale.x,0.1f,2,"%.2f",ImGuiSliderFlags_AlwaysClamp);
            ImGui::ColorEdit3("Albedo / tint",&s.albedo.x);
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
    scene.direction = vec4(direction(light_pitch, light_yaw));
    scene.directional = vec4(directional_color, directional_intensity);
    if (!directional_enabled) {
        scene.directional.w = 0;
    }
    scene.point_count = uint32_t(points.size());
    scene.spot_count = uint32_t(spots.size());
    scene.lighting_enabled = lighting;
    graphics::upload(scene_uniform, &scene, sizeof(scene));
    writeBufferDescriptor(scene_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, scene_uniform);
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
    for (Cube& cube : cubes) {
        ModelUniform model{};
        model.model = modelMatrix(cube.settings);
        model.albedo = vec4(cube.settings.albedo, 1);
        model.specular = vec4(cube.settings.specular, cube.settings.shininess);
        graphics::upload(cube.uniform, &model, sizeof(model));
    }
}

uint32_t uploadCones() {
    if (!show_cones || spots.empty()) {
        return 0;
    }
    std::vector<geometry::Vertex> lines = coneVertices();
    size_t bytes = lines.size() * sizeof(geometry::Vertex);
    growBuffer(cone_buffer, bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    graphics::upload(cone_buffer, lines.data(), bytes);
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
}

bool initialize() {
    resetSettings();
    ImGui::StyleColorsDark();
    try {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(context.physical_device,&properties);
        max_storage_range=properties.limits.maxStorageBufferRange;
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
    vkDestroyPipeline(context.device,line_pipeline,nullptr);
    vkDestroyPipeline(context.device,marker_pipeline,nullptr);
    vkDestroyPipeline(context.device,cube_pipeline,nullptr);
    vkDestroyPipelineLayout(context.device,pipeline_layout,nullptr);
    vkDestroyDescriptorPool(context.device,descriptor_pool,nullptr);
    vkDestroyDescriptorSetLayout(context.device,model_layout,nullptr);
    vkDestroyDescriptorSetLayout(context.device,scene_layout,nullptr);
    for (Cube& cube : cubes) {
        graphics::destroyBuffer(cube.uniform);
    }
    graphics::destroyBuffer(vertices);
    graphics::destroyBuffer(indices);
    graphics::destroyBuffer(scene_uniform);
    graphics::destroyBuffer(point_buffer);
    graphics::destroyBuffer(spot_buffer);
    graphics::destroyBuffer(cone_buffer);
}

void update(double time) {
    float dt = 0;
    if (last_time > 0) {
        dt = float(std::clamp(time - last_time, 0.0, 0.1));
    }
    last_time = time;
    ImGui::SetNextWindowPos({0,0});
    ImGui::SetNextWindowSize({sidebarWidth(),ImGui::GetIO().DisplaySize.y});
    ImGui::Begin("Labs 1 & 2 - Cube",nullptr,ImGuiWindowFlags_NoMove|ImGuiWindowFlags_NoResize|ImGuiWindowFlags_NoCollapse);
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
    for (Cube& cube : cubes) {
        if (playing && cube.settings.animated) {
            cube.settings.phase += dt * cube.settings.speed;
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
    vkCmdBindDescriptorSets(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline_layout,0,1,&scene_set,0,nullptr);
    const VkDeviceSize offset=0;
    vkCmdBindVertexBuffers(fd.command_buffer,0,1,&vertices.handle,&offset);
    vkCmdBindIndexBuffer(fd.command_buffer,indices.handle,0,VK_INDEX_TYPE_UINT16);
    for (const Cube& cube:cubes) {
        vkCmdBindDescriptorSets(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline_layout,1,1,&cube.descriptor,0,nullptr);
        vkCmdDrawIndexed(fd.command_buffer,36,1,0,0,0);
    }
    drawLightMarkers(fd.command_buffer,cone_count);
    vkCmdEndRenderPass(fd.command_buffer);
    check(vkEndCommandBuffer(fd.command_buffer),"End command buffer");
}
}
