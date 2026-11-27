#include "graphics.hpp"
#include "geometry.hpp"
#include <png.h>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace graphics {
namespace { auto& context = internal::context; }
using geometry::Vertex;

void check(VkResult result, const char* operation) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": VkResult " + std::to_string(result));
}

void createBuffer(Buffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage, bool device_local) {
    const VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VmaAllocationCreateInfo allocation{};
    if (device_local) {
        allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        allocation.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    } else {
        allocation.usage = VMA_MEMORY_USAGE_AUTO;
        allocation.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                           VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    }
    VmaAllocationInfo memory{};
    check(vmaCreateBuffer(context.allocator, &info, &allocation,
                          &buffer.handle, &buffer.allocation, &memory), "Create buffer");
    buffer.mapped = memory.pMappedData;
    buffer.size = size;
}

void upload(const Buffer& buffer, const void* data, size_t size, VkDeviceSize offset) {
    std::memcpy(static_cast<std::byte*>(buffer.mapped) + offset, data, size);
    check(vmaFlushAllocation(context.allocator, buffer.allocation, offset, size), "Flush buffer");
}

void destroyBuffer(Buffer& buffer) {
    vmaDestroyBuffer(context.allocator,buffer.handle,buffer.allocation);
    buffer = {};
}

namespace {
template<class Record>
void withStaging(const void* data, size_t size, Record record) {
    Buffer staging;
    VkCommandPool pool{};
    try {
        createBuffer(staging, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        upload(staging, data, size);
        const VkCommandPoolCreateInfo pool_info = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
            .queueFamilyIndex = context.graphics_queue_index,
        };
        check(vkCreateCommandPool(context.device, &pool_info, nullptr, &pool), "Create upload pool");
        const VkCommandBufferAllocateInfo allocation = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
        };
        VkCommandBuffer cmd{};
        check(vkAllocateCommandBuffers(context.device, &allocation, &cmd), "Allocate upload commands");
        const VkCommandBufferBeginInfo begin = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        check(vkBeginCommandBuffer(cmd, &begin), "Begin upload");
        record(cmd, staging);
        check(vkEndCommandBuffer(cmd), "End upload");
        const VkSubmitInfo submit = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd,
        };
        check(vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE), "Submit upload");
        check(vkQueueWaitIdle(context.graphics_queue), "Wait for upload");
    } catch (...) {
        vkDestroyCommandPool(context.device, pool, nullptr);
        destroyBuffer(staging);
        throw;
    }
    vkDestroyCommandPool(context.device, pool, nullptr);
    destroyBuffer(staging);
}
}

void copyGeometry(VkCommandBuffer cmd, const Buffer& staging, const Buffer& target, VkDeviceSize size) {
    const VkBufferCopy copy = {.size = size};
    vkCmdCopyBuffer(cmd, staging.handle, target.handle, 1, &copy);
    const VkBufferMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = target.handle, .size = size,
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                         0, 0, nullptr, 1, &barrier, 0, nullptr);
}

void createGeometryBuffer(Buffer& buffer, const void* data, size_t size, VkBufferUsageFlags usage) {
    createBuffer(buffer, size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    withStaging(data, size, [&](VkCommandBuffer cmd, const Buffer& staging) {
        copyGeometry(cmd, staging, buffer, size);
    });
}

void createImage(Texture& texture, VkExtent2D extent, VkFormat format,
                 VkImageUsageFlags usage, VkImageAspectFlags aspect) {
    const VkImageCreateInfo image = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D, .format = format, .extent = {extent.width, extent.height, 1},
        .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    const VmaAllocationCreateInfo allocation = {
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    };
    check(vmaCreateImage(context.allocator, &image, &allocation,
                         &texture.image, &texture.allocation, nullptr), "Create image");
    const VkImageViewCreateInfo view = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = texture.image, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format,
        .subresourceRange = {aspect, 0, 1, 0, 1},
    };
    check(vkCreateImageView(context.device, &view, nullptr, &texture.view), "Create image view");
}

void createTexture(Texture& texture, const void* pixels, uint32_t width, uint32_t height, VkFormat format) {
    createImage(texture, {width, height}, format, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                 VK_IMAGE_ASPECT_COLOR_BIT);
    const VkImageSubresourceRange color = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    withStaging(pixels, size_t(width) * height * 4, [&](VkCommandBuffer cmd, const Buffer& staging) {
        VkImageMemoryBarrier barrier = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = texture.image, .subresourceRange = color,
        };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
        const VkBufferImageCopy copy = {
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {width, height, 1},
        };
        vkCmdCopyBufferToImage(cmd, staging.handle, texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &barrier);
    });
}

void loadTexture(Texture& texture, const char* path, VkFormat format) {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    const std::unique_ptr<png_image, decltype(&png_image_free)> cleanup(&image, png_image_free);
    if (!png_image_begin_read_from_file(&image, path)) {
        throw std::runtime_error(std::string(path) + ": " + image.message);
    }
    image.format = PNG_FORMAT_RGBA;
    std::vector<uint8_t> pixels(PNG_IMAGE_SIZE(image));
    if (!png_image_finish_read(&image, nullptr, pixels.data(), 0, nullptr)) {
        throw std::runtime_error(std::string(path) + ": " + image.message);
    }
    createTexture(texture, pixels.data(), image.width, image.height, format);
}

void destroyTexture(Texture& texture) {
    vkDestroyImageView(context.device, texture.view, nullptr);
    vmaDestroyImage(context.allocator, texture.image, texture.allocation);
    texture = {};
}

VkSampler createSampler(bool compare_depth) {
    const auto filter = compare_depth ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    const auto addressing = compare_depth ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER : VK_SAMPLER_ADDRESS_MODE_REPEAT;
    const VkSamplerCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = filter, .minFilter = filter,
        .addressModeU = addressing, .addressModeV = addressing, .addressModeW = addressing,
        .compareEnable = compare_depth, .compareOp = VK_COMPARE_OP_LESS,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
    };
    VkSampler sampler{};
    check(vkCreateSampler(context.device, &info, nullptr, &sampler), "Create texture sampler");
    return sampler;
}

VkShaderModule loadShader(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error(std::string("Cannot open shader: ") + path);
    const auto size = file.tellg();
    if (size <= 0 || size % 4 != 0) throw std::runtime_error("Invalid SPIR-V file");
    std::vector<uint32_t> code(size_t(size) / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), size)) throw std::runtime_error("Cannot read shader");
    const VkShaderModuleCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = size_t(size),
        .pCode = code.data(),
    };
    VkShaderModule shader{};
    check(vkCreateShaderModule(context.device, &info, nullptr, &shader), "Create shader module");
    return shader;
}

VkPipeline createPipeline(VkPipelineLayout pipeline_layout, const char* vertex, const char* fragment,
                          VkPrimitiveTopology topology, bool with_normals, VkFormat shadow_format) {
    const bool shadow = shadow_format != VK_FORMAT_UNDEFINED;
    VkPipeline pipeline{};
    VkShaderModule vert = loadShader(vertex);
    VkShaderModule frag{};
    try {
        if (fragment) frag = loadShader(fragment);
        const VkPipelineShaderStageCreateInfo stages[] = {
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
              .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main" },
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
              .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main" },
        };
        const VkVertexInputBindingDescription binding = { 0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX };
        const VkVertexInputAttributeDescription attributes[] = {
            { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position) },
            { 1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal) },
            { 2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, color) },
            { 3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv) },
        };
        const VkPipelineVertexInputStateCreateInfo vertex_input = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
            .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
            .vertexAttributeDescriptionCount = with_normals ? 4u : 1u, .pVertexAttributeDescriptions = attributes,
        };
        const VkPipelineInputAssemblyStateCreateInfo assembly = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = topology,
        };
        const VkPipelineViewportStateCreateInfo viewport = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1, .scissorCount = 1,
        };
        const VkPipelineRasterizationStateCreateInfo raster = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = VK_CULL_MODE_NONE,
            .depthBiasEnable = shadow,
            .lineWidth = 1.0f,
        };
        const VkPipelineMultisampleStateCreateInfo multisample = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        };
        const VkPipelineDepthStencilStateCreateInfo depth = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE,
            .depthCompareOp = VK_COMPARE_OP_LESS,
        };
        const VkPipelineColorBlendAttachmentState attachment = {
            .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                              VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
        };
        const VkPipelineColorBlendStateCreateInfo blend = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = 1, .pAttachments = &attachment,
        };
        const VkDynamicState states[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS };
        const VkPipelineDynamicStateCreateInfo dynamic = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = shadow ? 3u : 2u, .pDynamicStates = states,
        };
        const VkPipelineRenderingCreateInfo rendering = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            .depthAttachmentFormat = shadow_format,
        };
        const VkGraphicsPipelineCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = shadow ? &rendering : nullptr,
            .stageCount = fragment ? 2u : 1u, .pStages = stages,
            .pVertexInputState = &vertex_input, .pInputAssemblyState = &assembly,
            .pViewportState = &viewport, .pRasterizationState = &raster,
            .pMultisampleState = &multisample, .pDepthStencilState = &depth,
            .pColorBlendState = shadow ? nullptr : &blend, .pDynamicState = &dynamic,
            .layout = pipeline_layout, .renderPass = shadow ? VK_NULL_HANDLE : context.render_pass,
        };
        check(vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline),
              "Create graphics pipeline");
    } catch (...) {
        vkDestroyShaderModule(context.device, vert, nullptr);
        vkDestroyShaderModule(context.device, frag, nullptr);
        throw;
    }
    vkDestroyShaderModule(context.device, vert, nullptr);
    vkDestroyShaderModule(context.device, frag, nullptr);
    return pipeline;
}

}
