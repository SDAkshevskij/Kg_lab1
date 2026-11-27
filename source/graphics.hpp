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
struct Texture {
    VkImage image{};
    VmaAllocation allocation{};
    VkImageView view{};
};
void check(VkResult result, const char* operation);
void createBuffer(Buffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage, bool device_local = false);
void destroyBuffer(Buffer& buffer);
void upload(const Buffer& buffer, const void* data, size_t size, VkDeviceSize offset = 0);
void createGeometryBuffer(Buffer& buffer, const void* data, size_t size, VkBufferUsageFlags usage);
void copyGeometry(VkCommandBuffer cmd, const Buffer& staging, const Buffer& target, VkDeviceSize size);
void createImage(Texture& texture, VkExtent2D extent, VkFormat format,
                 VkImageUsageFlags usage, VkImageAspectFlags aspect);
void createTexture(Texture& texture, const void* pixels, uint32_t width, uint32_t height, VkFormat format);
void loadTexture(Texture& texture, const char* path, VkFormat format);
void destroyTexture(Texture& texture);
VkSampler createSampler(bool compare_depth = false);
VkPipeline createPipeline(VkPipelineLayout layout, const char* vertex, const char* fragment,
                          VkPrimitiveTopology topology, bool with_normals,
                          VkFormat shadow_format = VK_FORMAT_UNDEFINED);
}
