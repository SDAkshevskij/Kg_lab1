#pragma once
#include "graphics_internal.hpp"
#include <cstddef>


namespace graphics {
struct Buffer {
    VkBuffer handle{};
    VmaAllocation allocation{};
    void* mapped{};
    VkDeviceSize size{};
};
void check(VkResult result, const char* operation);
void createBuffer(Buffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage);
void destroyBuffer(Buffer& buffer);
void upload(const Buffer& buffer, const void* data, size_t size);
VkPipeline createPipeline(VkPipelineLayout layout, const char* vertex, const char* fragment,
                          VkPrimitiveTopology topology, bool with_normals);
}
