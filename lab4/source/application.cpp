#include "application.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <imgui.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#ifndef SHADER_DIR
#define SHADER_DIR "shaders/"
#endif

#ifndef TEXTURE_DIR
#define TEXTURE_DIR "textures/"
#endif

namespace application {

namespace {

using graphics::internal::context;

constexpr uint32_t kSegments = 32;
constexpr float kRadius = 1.0f;
constexpr float kHeight = 2.0f;
constexpr uint32_t kObjectCount = 3; 
constexpr uint32_t kMaterialCount = 3;
constexpr uint32_t kMaxLights = 16;
constexpr uint32_t kMaxVisualizers = 48;
constexpr uint32_t kTotalModelSlots = kObjectCount + kMaxVisualizers;

constexpr uint32_t kShadowMapResolution = 2048;
constexpr VkFormat kShadowMapFormat = VK_FORMAT_D32_SFLOAT;

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 uv;
};

struct SceneUniforms {
    glm::mat4 view_projection;
    glm::mat4 light_space_matrix;
    alignas(16) glm::vec3 camera_position;
    alignas(16) glm::vec3 directional_light_direction;
    alignas(16) glm::vec3 directional_light_color;
    alignas(16) glm::vec3 ambient_light;
    uint32_t point_light_count;
    uint32_t spot_light_count;
};

struct alignas(256) ModelUniform {
    glm::mat4 model;
    alignas(16) glm::vec3 albedo;
    alignas(16) glm::vec3 specular;
    float alpha;
};

struct PushConstants {
    float time;
    uint32_t nontrivial_sampling;
};

struct ShadowPushConstants {
    glm::mat4 light_space_matrix;
    glm::mat4 model;
};

struct PointLight {
    alignas(16) glm::vec3 position;
    alignas(16) glm::vec3 color;
};

struct SpotLight {
    alignas(16) glm::vec3 position;
    alignas(16) glm::vec3 color;
    alignas(16) glm::vec3 direction;
    float inner_angle;
    float outer_angle;
};

struct PointLightUI {
    glm::vec3 position = glm::vec3(0.0f, 1.5f, 2.0f);
    float color[3] = { 1.0f, 0.8f, 0.3f };
    float intensity = 3.0f;
};

struct SpotLightUI {
    glm::vec3 position = glm::vec3(0.0f, 3.0f, 1.0f);
    glm::vec3 direction = glm::vec3(0.0f, -1.0f, -0.3f);
    float color[3] = { 0.3f, 0.7f, 1.0f };
    float intensity = 6.0f;
    float inner_angle_deg = 15.0f;
    float outer_angle_deg = 25.0f;
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    void* mapped = nullptr;
};

struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkImageView view = VK_NULL_HANDLE;
};

struct Material {
    const char* name = "";
    Texture albedo;
    Texture specular;
    Texture emissive;
    bool owns_specular = false;
    bool owns_emissive = false;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};

struct SceneObject {
    glm::vec3 position = glm::vec3(0.0f);
    glm::vec3 rotation_deg = glm::vec3(0.0f);
    glm::vec3 scale = glm::vec3(1.0f);
    float albedo[3] = { 1.0f, 1.0f, 1.0f };
    float specular[3] = { 1.0f, 1.0f, 1.0f };
    float alpha = 64.0f;
    int material_index = 0;
    bool nontrivial_sampling = false;

    ModelUniform uniform = {};
};

VkCommandPool upload_cmd_pool = VK_NULL_HANDLE;
VkSampler texture_sampler = VK_NULL_HANDLE;
Texture black_pixel_texture; 
std::array<Material, kMaterialCount> materials;

Texture shadow_map_texture;
VkSampler shadow_sampler = VK_NULL_HANDLE;
VkPipelineLayout shadow_pipeline_layout = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;
PFN_vkCmdBeginRendering pfn_vkCmdBeginRendering = nullptr;
PFN_vkCmdEndRendering pfn_vkCmdEndRendering = nullptr;

float shadow_ortho_size = 10.0f;
float shadow_depth_bias_constant = 1.5f;
float shadow_depth_bias_slope = 2.0f;

VkDescriptorSetLayout scene_set_layout = VK_NULL_HANDLE; 
VkDescriptorSetLayout model_set_layout = VK_NULL_HANDLE; 
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkPipeline line_pipeline = VK_NULL_HANDLE;

Buffer vertex_buffer;
Buffer index_buffer;
uint32_t index_count = 0;

Buffer cube_vertex_buffer;
Buffer cube_index_buffer;
uint32_t cube_index_count = 0;

Buffer line_cone_vertex_buffer;
Buffer line_cone_index_buffer;
uint32_t line_cone_index_count = 0;

Buffer plane_vertex_buffer;
Buffer plane_index_buffer;
uint32_t plane_index_count = 0;

Buffer scene_uniform_buffer;
Buffer point_lights_buffer;
Buffer spot_lights_buffer;
Buffer model_uniform_buffer; 
VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;
SceneUniforms scene_uniforms = {};

std::array<SceneObject, kObjectCount> objects;
std::array<SceneObject, kMaxVisualizers> visualizers;
std::array<bool, kMaxVisualizers> visualizer_is_line = {};
uint32_t active_visualizers = 0;

bool perspective = true;
glm::vec3 camera_position = glm::vec3(0.0f, 2.5f, 8.0f);
glm::vec3 camera_rotation_deg = glm::vec3(-12.0f, 0.0f, 0.0f);
float camera_fov = 60.0f;

glm::vec3 dir_light_dir = glm::vec3(-0.5f, -1.0f, -0.4f);
float dir_light_color[3] = { 1.0f, 1.0f, 1.0f };
float dir_light_intensity = 0.8f;

float ambient_color[3] = { 1.0f, 1.0f, 1.0f };
float ambient_intensity = 0.15f;

std::vector<PointLightUI> point_lights;
std::vector<SpotLightUI> spot_lights;
bool show_lights = true;

bool anim_playing = true;
float anim_speed = 1.0f;
float anim_time = 0.0f;
float traj_radius = 1.0f;
float traj_height = 1.0f;
double last_time = -1.0;

void logError(const std::string& msg) {
    std::cerr << msg << std::endl;
    std::ofstream f("error_log.txt", std::ios::app);
    if (f.is_open()) {
        f << msg << std::endl;
    }
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out) {
    const VkBufferCreateInfo buffer_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };

    const VmaAllocationCreateInfo allocation_info = {
        .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                 VMA_ALLOCATION_CREATE_MAPPED_BIT,
        .usage = VMA_MEMORY_USAGE_AUTO,
    };

    VmaAllocationInfo info = {};
    if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
                        &out.buffer, &out.allocation, &info) != VK_SUCCESS) {
        logError("Failed to create buffer");
        return false;
    }

    out.mapped = info.pMappedData;
    return true;
}

void destroyBuffer(Buffer& b) {
    if (b.buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(context.allocator, b.buffer, b.allocation);
        b = Buffer{};
    }
}

void uploadToBuffer(const Buffer& b, const void* data, size_t size) {
    if (size == 0) return;
    std::memcpy(b.mapped, data, size);
    vmaFlushAllocation(context.allocator, b.allocation, 0, VK_WHOLE_SIZE);
}

VkCommandBuffer beginSingleTimeCommands() {
    const VkCommandBufferAllocateInfo alloc_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = upload_cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(context.device, &alloc_info, &cmd);

    const VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cmd, &begin_info);
    return cmd;
}

void endSingleTimeCommands(VkCommandBuffer cmd) {
    vkEndCommandBuffer(cmd);
    const VkSubmitInfo submit_info = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    vkQueueSubmit(context.graphics_queue, 1, &submit_info, VK_NULL_HANDLE);
    vkQueueWaitIdle(context.graphics_queue);
    vkFreeCommandBuffers(context.device, upload_cmd_pool, 1, &cmd);
}

bool createVRAMBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out) {
    Buffer staging;
    if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging)) {
        return false;
    }
    uploadToBuffer(staging, data, size);

    const VkBufferCreateInfo buffer_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };

    const VmaAllocationCreateInfo alloc_info = {
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };

    if (vmaCreateBuffer(context.allocator, &buffer_info, &alloc_info,
                        &out.buffer, &out.allocation, nullptr) != VK_SUCCESS) {
        logError("Failed to create VRAM buffer");
        destroyBuffer(staging);
        return false;
    }

    VkCommandBuffer cmd = beginSingleTimeCommands();
    const VkBufferCopy copy_region = { .srcOffset = 0, .dstOffset = 0, .size = size };
    vkCmdCopyBuffer(cmd, staging.buffer, out.buffer, 1, &copy_region);
    endSingleTimeCommands(cmd);

    destroyBuffer(staging);
    return true;
}

bool createTextureFromPixels(const uint8_t* pixels, uint32_t width, uint32_t height, Texture& out) {
    const VkDeviceSize image_size = VkDeviceSize(width) * height * 4;

    Buffer staging;
    if (!createBuffer(image_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging)) {
        return false;
    }
    uploadToBuffer(staging, pixels, image_size);

    const VkImageCreateInfo image_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = { width, height, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };

    const VmaAllocationCreateInfo alloc_info = {
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };

    if (vmaCreateImage(context.allocator, &image_info, &alloc_info,
                       &out.image, &out.allocation, nullptr) != VK_SUCCESS) {
        logError("Failed to create VkImage");
        destroyBuffer(staging);
        return false;
    }

    VkCommandBuffer cmd = beginSingleTimeCommands();

    VkImageMemoryBarrier to_transfer = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = out.image,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &to_transfer);

    const VkBufferImageCopy region = {
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageOffset = { 0, 0, 0 },
        .imageExtent = { width, height, 1 },
    };
    vkCmdCopyBufferToImage(cmd, staging.buffer, out.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    VkImageMemoryBarrier to_shader_read = to_transfer;
    to_shader_read.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_shader_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    to_shader_read.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_shader_read.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &to_shader_read);

    endSingleTimeCommands(cmd);
    destroyBuffer(staging);

    const VkImageViewCreateInfo view_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };

    if (vkCreateImageView(context.device, &view_info, nullptr, &out.view) != VK_SUCCESS) {
        logError("Failed to create VkImageView");
        return false;
    }
    return true;
}

void destroyTexture(Texture& t) {
    if (t.view != VK_NULL_HANDLE) {
        vkDestroyImageView(context.device, t.view, nullptr);
    }
    if (t.image != VK_NULL_HANDLE) {
        vmaDestroyImage(context.allocator, t.image, t.allocation);
    }
    t = Texture{};
}

bool loadTextureFromFile(const std::string& file_name, Texture& out) {
    std::string paths[] = {
        std::string(TEXTURE_DIR) + file_name,
        std::string("textures/") + file_name,
        std::string("lab4/textures/") + file_name,
    };
    int w = 0, h = 0, channels = 0;
    stbi_uc* pixels = nullptr;
    for (const auto& p : paths) {
        pixels = stbi_load(p.c_str(), &w, &h, &channels, STBI_rgb_alpha);
        if (pixels) break;
    }
    if (!pixels) {
        logError("Failed to load texture from file: " + file_name);
        return false;
    }
    const bool ok = createTextureFromPixels(pixels, uint32_t(w), uint32_t(h), out);
    stbi_image_free(pixels);
    return ok;
}

void writeBmpIfMissing(const std::string& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& rgb) {
    if (std::filesystem::exists(path)) return;
    std::ofstream f(path, std::ios::binary);
    const uint32_t file_size = 54 + w * h * 3;
    const uint8_t header[54] = {
        'B','M', uint8_t(file_size), uint8_t(file_size >> 8), uint8_t(file_size >> 16), uint8_t(file_size >> 24),
        0,0, 0,0, 54,0,0,0, 40,0,0,0,
        uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24),
        uint8_t(h), uint8_t(h >> 8), uint8_t(h >> 16), uint8_t(h >> 24),
        1,0, 24,0, 0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0
    };
    f.write(reinterpret_cast<const char*>(header), 54);
    for (uint32_t i = 0; i < w * h; ++i) {
        const uint8_t bgr[3] = { rgb[i * 3 + 2], rgb[i * 3 + 1], rgb[i * 3 + 0] };
        f.write(reinterpret_cast<const char*>(bgr), 3);
    }
}

float perlinNoise2D(float x, float y) {
    auto hashGradient = [](int ix, int iy) {
        const float a = std::sin(float(ix) * 127.1f + float(iy) * 311.7f) * 43758.5453f;
        const float angle = (a - std::floor(a)) * glm::two_pi<float>();
        return glm::vec2(std::cos(angle), std::sin(angle));
    };
    const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
    const int x1 = x0 + 1, y1 = y0 + 1;
    const float sx = x - float(x0), sy = y - float(y0);
    const float u = sx * sx * sx * (sx * (sx * 6.0f - 15.0f) + 10.0f);
    const float v = sy * sy * sy * (sy * (sy * 6.0f - 15.0f) + 10.0f);

    const float n00 = glm::dot(hashGradient(x0, y0), glm::vec2(sx, sy));
    const float n10 = glm::dot(hashGradient(x1, y0), glm::vec2(sx - 1.0f, sy));
    const float n01 = glm::dot(hashGradient(x0, y1), glm::vec2(sx, sy - 1.0f));
    const float n11 = glm::dot(hashGradient(x1, y1), glm::vec2(sx - 1.0f, sy - 1.0f));
    return glm::mix(glm::mix(n00, n10, u), glm::mix(n01, n11, u), v) * 0.5f + 0.5f;
}

void ensureTextureFilesOnDisk() {
    std::filesystem::create_directories(TEXTURE_DIR);
    constexpr uint32_t W = 256, H = 256;
    std::vector<uint8_t> albedo1(W * H * 3), spec1(W * H * 3), emis1(W * H * 3);
    std::vector<uint8_t> albedo2(W * H * 3), spec2(W * H * 3), albedo3(W * H * 3);

    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const size_t idx = (y * W + x) * 3;
            const float u = float(x) / float(W), v = float(y) / float(H);

            const float p = 0.6f * perlinNoise2D(u * 8.0f, v * 8.0f) +
                            0.4f * perlinNoise2D(u * 16.0f, v * 16.0f);
            albedo1[idx + 0] = uint8_t(glm::clamp(50.0f + 160.0f * p, 0.0f, 255.0f));
            albedo1[idx + 1] = uint8_t(glm::clamp(60.0f + 120.0f * p, 0.0f, 255.0f));
            albedo1[idx + 2] = uint8_t(glm::clamp(90.0f + 150.0f * p, 0.0f, 255.0f));

            const uint8_t s_val = (p > 0.52f) ? 255 : 25;
            spec1[idx + 0] = spec1[idx + 1] = spec1[idx + 2] = s_val;

            const float glow = glm::smoothstep(0.58f, 0.78f, p);
            emis1[idx + 0] = uint8_t(255.0f * glow);
            emis1[idx + 1] = uint8_t(110.0f * glow);
            emis1[idx + 2] = uint8_t(20.0f * glow);

            const bool border = (x % 32 < 4) || (y % 32 < 4);
            albedo2[idx + 0] = border ? 40 : 70;
            albedo2[idx + 1] = border ? 45 : 170;
            albedo2[idx + 2] = border ? 50 : 210;
            spec2[idx + 0] = spec2[idx + 1] = spec2[idx + 2] = border ? 10 : 240;

            const bool checker = ((x / 32) + (y / 32)) % 2 == 0;
            albedo3[idx + 0] = checker ? 230 : 50;
            albedo3[idx + 1] = checker ? 180 : 45;
            albedo3[idx + 2] = checker ? 70  : 85;
        }
    }

    writeBmpIfMissing(std::string(TEXTURE_DIR) + "albedo_perlin.bmp", W, H, albedo1);
    writeBmpIfMissing(std::string(TEXTURE_DIR) + "specular_perlin.bmp", W, H, spec1);
    writeBmpIfMissing(std::string(TEXTURE_DIR) + "emissive_perlin.bmp", W, H, emis1);
    writeBmpIfMissing(std::string(TEXTURE_DIR) + "albedo_tiles.bmp", W, H, albedo2);
    writeBmpIfMissing(std::string(TEXTURE_DIR) + "specular_tiles.bmp", W, H, spec2);
    writeBmpIfMissing(std::string(TEXTURE_DIR) + "albedo_checker.bmp", W, H, albedo3);
}

void buildConeMesh(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    const float half_height = kHeight * 0.5f;

    for (uint32_t i = 0; i < kSegments; ++i) {
        const float angle = glm::two_pi<float>() * float(i) / float(kSegments);
        const glm::vec3 p(kRadius * std::cos(angle), -half_height, kRadius * std::sin(angle));
        const glm::vec3 n = glm::normalize(glm::vec3(std::cos(angle), kRadius / kHeight, std::sin(angle)));
        const glm::vec2 uv(0.5f + 0.5f * std::cos(angle), 0.5f + 0.5f * std::sin(angle));
        vertices.push_back({ p, n, uv });
    }

    const uint32_t apex = uint32_t(vertices.size());
    const glm::vec3 apex_pos(0.0f, half_height, 0.0f);
    vertices.push_back({ apex_pos, glm::vec3(0.0f, 1.0f, 0.0f), glm::vec2(0.5f, 0.5f) });

    const uint32_t center = uint32_t(vertices.size());
    const glm::vec3 center_pos(0.0f, -half_height, 0.0f);
    vertices.push_back({ center_pos, glm::vec3(0.0f, -1.0f, 0.0f), glm::vec2(0.5f, 0.5f) });

    for (uint32_t i = 0; i < kSegments; ++i) {
        const uint32_t next = (i + 1) % kSegments;
        indices.insert(indices.end(), { apex, next, i });
        indices.insert(indices.end(), { center, i, next });
    }
}

void buildCubeMesh(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    const glm::vec3 pos[8] = {
        {-0.5f, -0.5f, -0.5f}, { 0.5f, -0.5f, -0.5f}, { 0.5f,  0.5f, -0.5f}, {-0.5f,  0.5f, -0.5f},
        {-0.5f, -0.5f,  0.5f}, { 0.5f, -0.5f,  0.5f}, { 0.5f,  0.5f,  0.5f}, {-0.5f,  0.5f,  0.5f},
    };
    for (const auto& p : pos) {
        vertices.push_back({ p, glm::normalize(p), glm::vec2(0.0f) });
    }
    const uint32_t idx[] = {
        4,5,6, 4,6,7,  1,0,3, 1,3,2,  0,4,7, 0,7,3,
        5,1,2, 5,2,6,  7,6,2, 7,2,3,  0,1,5, 0,5,4
    };
    indices.insert(indices.end(), std::begin(idx), std::end(idx));
}

void buildLineConeMesh(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    vertices.push_back({ glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f), glm::vec2(0.0f) });
    for (uint32_t i = 0; i < kSegments; ++i) {
        const float a = glm::two_pi<float>() * float(i) / float(kSegments);
        vertices.push_back({ glm::vec3(std::cos(a), std::sin(a), 1.0f), glm::vec3(0.0f, 1.0f, 0.0f), glm::vec2(0.0f) });
    }
    for (uint32_t i = 0; i < kSegments; ++i) {
        const uint32_t curr = 1 + i;
        const uint32_t next = 1 + (i + 1) % kSegments;
        indices.insert(indices.end(), { curr, next });
        if (i % 4 == 0) {
            indices.insert(indices.end(), { 0, curr });
        }
    }
}

void buildPlaneMesh(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    const float s = 12.0f;
    const float y = -1.0f;
    const glm::vec3 n(0.0f, 1.0f, 0.0f);

    vertices.push_back({ glm::vec3(-s, y, -s), n, glm::vec2(0.0f, 0.0f) });
    vertices.push_back({ glm::vec3( s, y, -s), n, glm::vec2(6.0f, 0.0f) });
    vertices.push_back({ glm::vec3( s, y,  s), n, glm::vec2(6.0f, 6.0f) });
    vertices.push_back({ glm::vec3(-s, y,  s), n, glm::vec2(0.0f, 6.0f) });

    indices.insert(indices.end(), { 0, 1, 2, 0, 2, 3 });
}

VkShaderModule loadShaderModule(const char* file_name) {
    std::string candidate_paths[] = {
        std::string(SHADER_DIR) + file_name,
        std::string("shaders/") + file_name,
        std::string("lab4/shaders/") + file_name,
        std::string("../lab4/shaders/") + file_name,
    };

    std::ifstream file;
    std::string final_path;
    for (const auto& path : candidate_paths) {
        file.open(path, std::ios::binary | std::ios::ate);
        if (file.is_open()) {
            final_path = path;
            break;
        }
    }

    if (!file.is_open()) {
        logError("Failed to open shader: " + std::string(file_name) + " (is it compiled by glslc?)");
        return VK_NULL_HANDLE;
    }

    const size_t size = size_t(file.tellg());
    std::vector<uint32_t> code(size / 4);
    file.seekg(0, std::ios::beg);
    file.read(reinterpret_cast<char*>(code.data()), std::streamsize(size));

    const VkShaderModuleCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = size,
        .pCode = code.data(),
    };

    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(context.device, &info, nullptr, &module) != VK_SUCCESS) {
        logError("Failed to create shader module: " + std::string(file_name));
    }
    return module;
}

bool createShadowResources() {
    pfn_vkCmdBeginRendering = (PFN_vkCmdBeginRendering)vkGetDeviceProcAddr(context.device, "vkCmdBeginRendering");
    if (!pfn_vkCmdBeginRendering) {
        pfn_vkCmdBeginRendering = (PFN_vkCmdBeginRendering)vkGetDeviceProcAddr(context.device, "vkCmdBeginRenderingKHR");
    }

    pfn_vkCmdEndRendering = (PFN_vkCmdEndRendering)vkGetDeviceProcAddr(context.device, "vkCmdEndRendering");
    if (!pfn_vkCmdEndRendering) {
        pfn_vkCmdEndRendering = (PFN_vkCmdEndRendering)vkGetDeviceProcAddr(context.device, "vkCmdEndRenderingKHR");
    }

    if (!pfn_vkCmdBeginRendering || !pfn_vkCmdEndRendering) {
        logError("Dynamic Rendering function pointers could not be loaded!");
        return false;
    }


    const VkImageCreateInfo image_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = kShadowMapFormat,
        .extent = { kShadowMapResolution, kShadowMapResolution, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };

    const VmaAllocationCreateInfo alloc_info = {
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
    };

    if (vmaCreateImage(context.allocator, &image_info, &alloc_info,
                       &shadow_map_texture.image, &shadow_map_texture.allocation, nullptr) != VK_SUCCESS) {
        logError("Failed to create shadow map image");
        return false;
    }

    const VkImageViewCreateInfo view_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = shadow_map_texture.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = kShadowMapFormat,
        .subresourceRange = {
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };

    if (vkCreateImageView(context.device, &view_info, nullptr, &shadow_map_texture.view) != VK_SUCCESS) {
        logError("Failed to create shadow map image view");
        return false;
    }

    const VkSamplerCreateInfo sampler_info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .mipLodBias = 0.0f,
        .anisotropyEnable = VK_FALSE,
        .compareEnable = VK_TRUE,
        .compareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
        .minLod = 0.0f,
        .maxLod = 1.0f,
        .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
    };

    if (vkCreateSampler(context.device, &sampler_info, nullptr, &shadow_sampler) != VK_SUCCESS) {
        logError("Failed to create shadow sampler");
        return false;
    }

    VkCommandBuffer cmd = beginSingleTimeCommands();
    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = shadow_map_texture.image,
        .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
    endSingleTimeCommands(cmd);

    return true;
}

bool createShadowPipeline() {
    const VkPushConstantRange push_constant_range = {
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
        .offset = 0,
        .size = sizeof(ShadowPushConstants),
    };

    const VkPipelineLayoutCreateInfo layout_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 0,
        .pSetLayouts = nullptr,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push_constant_range,
    };

    if (vkCreatePipelineLayout(context.device, &layout_info, nullptr, &shadow_pipeline_layout) != VK_SUCCESS) {
        logError("Failed to create shadow pipeline layout");
        return false;
    }

    VkShaderModule vert = loadShaderModule("shadow.vert.spv");
    if (vert == VK_NULL_HANDLE) {
        return false;
    }

    const VkPipelineShaderStageCreateInfo stage = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT,
        .module = vert,
        .pName = "main",
    };

    const VkVertexInputBindingDescription vertex_binding = {
        .binding = 0,
        .stride = sizeof(Vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };

    const VkVertexInputAttributeDescription vertex_attributes[] = {
        { .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
          .offset = uint32_t(offsetof(Vertex, position)) },
        { .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
          .offset = uint32_t(offsetof(Vertex, normal)) },
        { .location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,
          .offset = uint32_t(offsetof(Vertex, uv)) },
    };

    const VkPipelineVertexInputStateCreateInfo vertex_input = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vertex_binding,
        .vertexAttributeDescriptionCount = 3,
        .pVertexAttributeDescriptions = vertex_attributes,
    };

    VkPipelineInputAssemblyStateCreateInfo input_assembly = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };

    const VkPipelineViewportStateCreateInfo viewport_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };

    VkPipelineRasterizationStateCreateInfo rasterization = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_BACK_BIT,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .depthBiasEnable = VK_TRUE,
        .lineWidth = 1.0f,
    };

    const VkPipelineMultisampleStateCreateInfo multisample = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };

    const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };

    // ОБЯЗАТЕЛЬНО ДЛЯ СТАНДАРТА VULKAN:
    const VkPipelineColorBlendStateCreateInfo color_blend = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 0,
        .pAttachments = nullptr,
    };

    const VkDynamicState dynamic_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_BIAS,
    };

    const VkPipelineDynamicStateCreateInfo dynamic_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 3,
        .pDynamicStates = dynamic_states,
    };

    const VkPipelineRenderingCreateInfo rendering_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .depthAttachmentFormat = kShadowMapFormat,
    };

    const VkGraphicsPipelineCreateInfo pipeline_info = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &rendering_info,
        .stageCount = 1,
        .pStages = &stage,
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_assembly,
        .pViewportState = &viewport_state,
        .pRasterizationState = &rasterization,
        .pMultisampleState = &multisample,
        .pDepthStencilState = &depth_stencil,
        .pColorBlendState = &color_blend, // <-- ИСПРАВЛЕНО
        .pDynamicState = &dynamic_state,
        .layout = shadow_pipeline_layout,
        .renderPass = VK_NULL_HANDLE,
        .subpass = 0,
    };

    const VkResult res = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
                                                   &pipeline_info, nullptr, &shadow_pipeline);
    vkDestroyShaderModule(context.device, vert, nullptr);
    if (res != VK_SUCCESS) {
        logError("Failed to create shadow pipeline! VkResult = " + std::to_string(res));
        return false;
    }
    return true;
}

bool createMeshAndTextures() {
    const VkCommandPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = 0,
    };
    if (vkCreateCommandPool(context.device, &pool_info, nullptr, &upload_cmd_pool) != VK_SUCCESS) {
        logError("Failed to create upload command pool");
        return false;
    }

    auto uploadMeshToVRAM = [](const std::vector<Vertex>& v, const std::vector<uint32_t>& ind,
                               Buffer& vb, Buffer& ib, uint32_t& count) {
        count = uint32_t(ind.size());
        const size_t vs = sizeof(Vertex) * v.size();
        const size_t is = sizeof(uint32_t) * ind.size();
        return createVRAMBuffer(v.data(), vs, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vb) &&
               createVRAMBuffer(ind.data(), is, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, ib);
    };

    std::vector<Vertex> v;
    std::vector<uint32_t> ind;

    buildConeMesh(v, ind);
    if (!uploadMeshToVRAM(v, ind, vertex_buffer, index_buffer, index_count)) return false;

    v.clear(); ind.clear();
    buildCubeMesh(v, ind);
    if (!uploadMeshToVRAM(v, ind, cube_vertex_buffer, cube_index_buffer, cube_index_count)) return false;

    v.clear(); ind.clear();
    buildLineConeMesh(v, ind);
    if (!uploadMeshToVRAM(v, ind, line_cone_vertex_buffer, line_cone_index_buffer, line_cone_index_count)) return false;

    v.clear(); ind.clear();
    buildPlaneMesh(v, ind);
    if (!uploadMeshToVRAM(v, ind, plane_vertex_buffer, plane_index_buffer, plane_index_count)) return false;

    const VkSamplerCreateInfo sampler_info = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR,
        .minFilter = VK_FILTER_LINEAR,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
        .maxLod = 1.0f,
    };
    if (vkCreateSampler(context.device, &sampler_info, nullptr, &texture_sampler) != VK_SUCCESS) {
        logError("Failed to create sampler");
        return false;
    }

    const uint8_t black_pixel[4] = { 0, 0, 0, 255 };
    if (!createTextureFromPixels(black_pixel, 1, 1, black_pixel_texture)) {
        return false;
    }

    ensureTextureFilesOnDisk();

    materials[0].name = "1. Perlin Lava (Albedo + Spec + Emissive)";
    materials[0].owns_specular = true;
    materials[0].owns_emissive = true;
    if (!loadTextureFromFile("albedo_perlin.bmp", materials[0].albedo) ||
        !loadTextureFromFile("specular_perlin.bmp", materials[0].specular) ||
        !loadTextureFromFile("emissive_perlin.bmp", materials[0].emissive)) {
        return false;
    }

    materials[1].name = "2. Tiles (Albedo + Spec, Black Emissive)";
    materials[1].owns_specular = true;
    materials[1].owns_emissive = false;
    if (!loadTextureFromFile("albedo_tiles.bmp", materials[1].albedo) ||
        !loadTextureFromFile("specular_tiles.bmp", materials[1].specular)) {
        return false;
    }
    materials[1].emissive = black_pixel_texture;

    materials[2].name = "3. Checker (Albedo only, Black Spec & Emis)";
    materials[2].owns_specular = false;
    materials[2].owns_emissive = false;
    if (!loadTextureFromFile("albedo_checker.bmp", materials[2].albedo)) {
        return false;
    }
    materials[2].specular = black_pixel_texture;
    materials[2].emissive = black_pixel_texture;

    return createShadowResources();
}

bool createDescriptors() {
    const VkDescriptorSetLayoutBinding scene_bindings[] = {
        {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 2,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 3,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
    };

    const VkDescriptorSetLayoutCreateInfo scene_layout_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 4,
        .pBindings = scene_bindings,
    };

    if (vkCreateDescriptorSetLayout(context.device, &scene_layout_info, nullptr,
                                    &scene_set_layout) != VK_SUCCESS) {
        logError("Failed to create scene set layout");
        return false;
    }

    const VkDescriptorSetLayoutBinding model_bindings[] = {
        {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 2,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
        {
            .binding = 3,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        },
    };

    const VkDescriptorSetLayoutCreateInfo model_layout_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 4,
        .pBindings = model_bindings,
    };

    if (vkCreateDescriptorSetLayout(context.device, &model_layout_info, nullptr,
                                    &model_set_layout) != VK_SUCCESS) {
        logError("Failed to create model set layout");
        return false;
    }

    const VkDescriptorPoolSize pool_sizes[] = {
        { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1 },
        { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 },
        { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = kMaterialCount },
        { .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = kMaterialCount * 3 + 1 },
    };

    const VkDescriptorPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1 + kMaterialCount,
        .poolSizeCount = 4,
        .pPoolSizes = pool_sizes,
    };

    if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
        logError("Failed to create descriptor pool");
        return false;
    }

    const VkDescriptorSetAllocateInfo scene_alloc_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &scene_set_layout,
    };

    if (vkAllocateDescriptorSets(context.device, &scene_alloc_info, &scene_descriptor_set) != VK_SUCCESS) {
        logError("Failed to allocate scene descriptor set");
        return false;
    }

    if (!createBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, scene_uniform_buffer) ||
        !createBuffer(sizeof(PointLight) * kMaxLights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, point_lights_buffer) ||
        !createBuffer(sizeof(SpotLight) * kMaxLights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, spot_lights_buffer) ||
        !createBuffer(sizeof(ModelUniform) * kTotalModelSlots, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, model_uniform_buffer)) {
        return false;
    }

    const VkDescriptorBufferInfo scene_ubo_info = { scene_uniform_buffer.buffer, 0, sizeof(SceneUniforms) };
    const VkDescriptorBufferInfo point_ssbo_info = { point_lights_buffer.buffer, 0, sizeof(PointLight) * kMaxLights };
    const VkDescriptorBufferInfo spot_ssbo_info = { spot_lights_buffer.buffer, 0, sizeof(SpotLight) * kMaxLights };
    const VkDescriptorImageInfo shadow_info = {
        shadow_sampler, shadow_map_texture.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
    };

    const VkWriteDescriptorSet scene_writes[] = {
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = scene_descriptor_set,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .pBufferInfo = &scene_ubo_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = scene_descriptor_set,
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &point_ssbo_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = scene_descriptor_set,
            .dstBinding = 2,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &spot_ssbo_info,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = scene_descriptor_set,
            .dstBinding = 3,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &shadow_info,
        },
    };
    vkUpdateDescriptorSets(context.device, 4, scene_writes, 0, nullptr);

    std::array<VkDescriptorSetLayout, kMaterialCount> mat_layouts;
    mat_layouts.fill(model_set_layout);

    const VkDescriptorSetAllocateInfo mat_alloc_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = kMaterialCount,
        .pSetLayouts = mat_layouts.data(),
    };

    std::array<VkDescriptorSet, kMaterialCount> mat_sets;
    if (vkAllocateDescriptorSets(context.device, &mat_alloc_info, mat_sets.data()) != VK_SUCCESS) {
        logError("Failed to allocate material descriptor sets");
        return false;
    }

    const VkDescriptorBufferInfo dyn_ubo_info = {
        .buffer = model_uniform_buffer.buffer,
        .offset = 0,
        .range = sizeof(ModelUniform),
    };

    for (uint32_t i = 0; i < kMaterialCount; ++i) {
        materials[i].descriptor_set = mat_sets[i];

        const VkDescriptorImageInfo albedo_info = {
            texture_sampler, materials[i].albedo.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        const VkDescriptorImageInfo spec_info = {
            texture_sampler, materials[i].specular.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };
        const VkDescriptorImageInfo emis_info = {
            texture_sampler, materials[i].emissive.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        };

        const VkWriteDescriptorSet mat_writes[] = {
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = mat_sets[i],
                .dstBinding = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                .pBufferInfo = &dyn_ubo_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = mat_sets[i],
                .dstBinding = 1,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .pImageInfo = &albedo_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = mat_sets[i],
                .dstBinding = 2,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .pImageInfo = &spec_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = mat_sets[i],
                .dstBinding = 3,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .pImageInfo = &emis_info,
            },
        };
        vkUpdateDescriptorSets(context.device, 4, mat_writes, 0, nullptr);
    }

    return true;
}

bool createPipeline() {
    const VkDescriptorSetLayout set_layouts[] = { scene_set_layout, model_set_layout };

    const VkPushConstantRange push_constant_range = {
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(PushConstants),
    };

    const VkPipelineLayoutCreateInfo layout_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 2,
        .pSetLayouts = set_layouts,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push_constant_range,
    };

    if (vkCreatePipelineLayout(context.device, &layout_info, nullptr, &pipeline_layout) != VK_SUCCESS) {
        logError("Failed to create pipeline layout");
        return false;
    }

    VkShaderModule vert = loadShaderModule("cone.vert.spv");
    VkShaderModule frag = loadShaderModule("cone.frag.spv");
    if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE) {
        vkDestroyShaderModule(context.device, vert, nullptr);
        vkDestroyShaderModule(context.device, frag, nullptr);
        return false;
    }

    const VkPipelineShaderStageCreateInfo stages[] = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vert,
            .pName = "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = frag,
            .pName = "main",
        },
    };

    const VkVertexInputBindingDescription vertex_binding = {
        .binding = 0,
        .stride = sizeof(Vertex),
        .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
    };

    const VkVertexInputAttributeDescription vertex_attributes[] = {
        { .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
          .offset = uint32_t(offsetof(Vertex, position)) },
        { .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
          .offset = uint32_t(offsetof(Vertex, normal)) },
        { .location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,
          .offset = uint32_t(offsetof(Vertex, uv)) },
    };

    const VkPipelineVertexInputStateCreateInfo vertex_input = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vertex_binding,
        .vertexAttributeDescriptionCount = 3,
        .pVertexAttributeDescriptions = vertex_attributes,
    };

    VkPipelineInputAssemblyStateCreateInfo input_assembly = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };

    const VkPipelineViewportStateCreateInfo viewport_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };

    VkPipelineRasterizationStateCreateInfo rasterization = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_BACK_BIT,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };

    const VkPipelineMultisampleStateCreateInfo multisample = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };

    const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };

    const VkPipelineColorBlendAttachmentState blend_attachment = {
        .blendEnable = VK_FALSE,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };

    const VkPipelineColorBlendStateCreateInfo color_blend = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &blend_attachment,
    };

    const VkDynamicState dynamic_states[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };

    const VkPipelineDynamicStateCreateInfo dynamic_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2,
        .pDynamicStates = dynamic_states,
    };

    const VkGraphicsPipelineCreateInfo pipeline_info = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_assembly,
        .pViewportState = &viewport_state,
        .pRasterizationState = &rasterization,
        .pMultisampleState = &multisample,
        .pDepthStencilState = &depth_stencil,
        .pColorBlendState = &color_blend,
        .pDynamicState = &dynamic_state,
        .layout = pipeline_layout,
        .renderPass = context.render_pass,
        .subpass = 0,
    };

    const VkResult res1 = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
                                                    &pipeline_info, nullptr, &pipeline);

    input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    rasterization.cullMode = VK_CULL_MODE_NONE;
    const VkResult res2 = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
                                                    &pipeline_info, nullptr, &line_pipeline);

    vkDestroyShaderModule(context.device, vert, nullptr);
    vkDestroyShaderModule(context.device, frag, nullptr);

    if (res1 != VK_SUCCESS || res2 != VK_SUCCESS || !createShadowPipeline()) {
        logError("Failed to create graphics pipeline");
        return false;
    }
    return true;
}

void drawInterface() {
    ImGui::Begin("Shadow Mapping Lab");

    ImGui::SeparatorText("Camera");
    int type = perspective ? 0 : 1;
    ImGui::RadioButton("Perspective", &type, 0);
    ImGui::SameLine();
    ImGui::RadioButton("Orthographic", &type, 1);
    perspective = (type == 0);

    ImGui::DragFloat3("Camera Pos", &camera_position.x, 0.05f, -20.0f, 20.0f);
    ImGui::SliderFloat3("Camera Rot", &camera_rotation_deg.x, -89.0f, 89.0f);
    ImGui::SliderFloat("FOV", &camera_fov, 20.0f, 120.0f);

    ImGui::SeparatorText("Shadow Mapping Parameters");
    ImGui::SliderFloat("Shadow Ortho Size", &shadow_ortho_size, 3.0f, 25.0f);
    ImGui::SliderFloat("Depth Bias Constant", &shadow_depth_bias_constant, 0.0f, 10.0f);
    ImGui::SliderFloat("Depth Bias Slope", &shadow_depth_bias_slope, 0.0f, 10.0f);

    ImGui::SeparatorText("Directional & Ambient Light");
    ImGui::ColorEdit3("Ambient Color", ambient_color);
    ImGui::SliderFloat("Ambient Intensity", &ambient_intensity, 0.0f, 1.0f);
    ImGui::DragFloat3("Dir Light Dir (Sun)", &dir_light_dir.x, 0.02f, -1.0f, 1.0f);
    ImGui::ColorEdit3("Dir Light Color", dir_light_color);
    ImGui::SliderFloat("Dir Light Intensity", &dir_light_intensity, 0.0f, 5.0f);

    ImGui::Checkbox("Show light sources", &show_lights);

    ImGui::SeparatorText("Point Lights");
    if (ImGui::Button("Add Point Light") && point_lights.size() < kMaxLights) {
        point_lights.push_back({});
    }
    for (size_t i = 0; i < point_lights.size(); ++i) {
        ImGui::PushID(int(i));
        ImGui::Text("Point Light %zu", i + 1);
        ImGui::DragFloat3("Pos", &point_lights[i].position.x, 0.05f, -10.0f, 10.0f);
        ImGui::ColorEdit3("Color", point_lights[i].color);
        ImGui::SliderFloat("Intensity", &point_lights[i].intensity, 0.0f, 20.0f);
        if (ImGui::Button("Remove")) {
            point_lights.erase(point_lights.begin() + int(i));
            ImGui::PopID();
            break;
        }
        ImGui::PopID();
    }

    ImGui::SeparatorText("Spot Lights");
    if (ImGui::Button("Add Spot Light") && spot_lights.size() < kMaxLights) {
        spot_lights.push_back({});
    }
    for (size_t i = 0; i < spot_lights.size(); ++i) {
        ImGui::PushID(100 + int(i));
        ImGui::Text("Spot Light %zu", i + 1);
        ImGui::DragFloat3("Pos", &spot_lights[i].position.x, 0.05f, -10.0f, 10.0f);
        ImGui::DragFloat3("Dir", &spot_lights[i].direction.x, 0.02f, -1.0f, 1.0f);
        ImGui::ColorEdit3("Color", spot_lights[i].color);
        ImGui::SliderFloat("Intensity", &spot_lights[i].intensity, 0.0f, 20.0f);
        ImGui::SliderFloat("Inner Angle", &spot_lights[i].inner_angle_deg, 1.0f, 80.0f);
        ImGui::SliderFloat("Outer Angle", &spot_lights[i].outer_angle_deg, 1.0f, 85.0f);
        if (spot_lights[i].outer_angle_deg < spot_lights[i].inner_angle_deg) {
            spot_lights[i].outer_angle_deg = spot_lights[i].inner_angle_deg;
        }
        if (ImGui::Button("Remove")) {
            spot_lights.erase(spot_lights.begin() + int(i));
            ImGui::PopID();
            break;
        }
        ImGui::PopID();
    }

    ImGui::SeparatorText("Animation");
    if (ImGui::Button(anim_playing ? "Pause" : "Play")) {
        anim_playing = !anim_playing;
    }
    ImGui::SliderFloat("Speed", &anim_speed, 0.0f, 5.0f);
    ImGui::SliderFloat("Trajectory radius", &traj_radius, 0.0f, 3.0f);
    ImGui::SliderFloat("Vertical amplitude", &traj_height, 0.0f, 3.0f);

    const char* mat_names[kMaterialCount] = {
        materials[0].name,
        materials[1].name,
        materials[2].name,
    };

    const char* names[kObjectCount] = { "Cone 1", "Cone 2", "Floor Plane" };
    for (uint32_t i = 0; i < kObjectCount; ++i) {
        SceneObject& obj = objects[i];

        ImGui::PushID(200 + int(i));
        ImGui::SeparatorText(names[i]);
        ImGui::Combo("Texture / Material", &obj.material_index, mat_names, kMaterialCount);
        ImGui::Checkbox("Non-trivial sampling (Push Const)", &obj.nontrivial_sampling);
        ImGui::DragFloat3("Position", &obj.position.x, 0.05f, -10.0f, 10.0f);
        ImGui::SliderFloat3("Rotation (deg)", &obj.rotation_deg.x, -180.0f, 180.0f);
        ImGui::SliderFloat3("Scale", &obj.scale.x, 0.1f, 3.0f);
        ImGui::ColorEdit3("Albedo Tint", obj.albedo);
        ImGui::ColorEdit3("Specular Tint", obj.specular);
        ImGui::SliderFloat("Alpha (Shininess)", &obj.alpha, 1.0f, 256.0f);
        ImGui::PopID();
    }

    ImGui::End();
}

void updateUniforms() {
    const float aspect = float(context.swapchain_extent.width) /
                         float(context.swapchain_extent.height);
    const glm::mat4 identity(1.0f);

    const glm::mat4 cam_rot =
        glm::rotate(identity, glm::radians(camera_rotation_deg.y), glm::vec3(0.0f, 1.0f, 0.0f)) *
        glm::rotate(identity, glm::radians(camera_rotation_deg.x), glm::vec3(1.0f, 0.0f, 0.0f)) *
        glm::rotate(identity, glm::radians(camera_rotation_deg.z), glm::vec3(0.0f, 0.0f, 1.0f));
    const glm::mat4 view = glm::transpose(cam_rot) * glm::translate(identity, -camera_position);

    glm::mat4 projection(1.0f);
    if (perspective) {
        projection = glm::perspective(glm::radians(camera_fov), aspect, 0.1f, 100.0f);
    } else {
        const float half_height = 4.0f;
        const float half_width = half_height * aspect;
        projection = glm::ortho(-half_width, half_width, -half_height, half_height, 0.1f, 100.0f);
    }
    projection[1][1] *= -1.0f;

    glm::vec3 sun_dir = glm::normalize(dir_light_dir);
    glm::vec3 light_pos = -sun_dir * 12.0f;
    glm::mat4 light_view = glm::lookAt(light_pos, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
    const float s = shadow_ortho_size;
    glm::mat4 light_proj = glm::ortho(-s, s, -s, s, 0.1f, 30.0f);
    light_proj[1][1] *= -1.0f; 

    scene_uniforms.light_space_matrix = light_proj * light_view;
    scene_uniforms.view_projection = projection * view;
    scene_uniforms.camera_position = camera_position;
    scene_uniforms.directional_light_direction = sun_dir;
    scene_uniforms.directional_light_color =
        glm::vec3(dir_light_color[0], dir_light_color[1], dir_light_color[2]) * dir_light_intensity;
    scene_uniforms.ambient_light =
        glm::vec3(ambient_color[0], ambient_color[1], ambient_color[2]) * ambient_intensity;
    scene_uniforms.point_light_count = uint32_t(point_lights.size());
    scene_uniforms.spot_light_count = uint32_t(spot_lights.size());

    const glm::vec3 spin_axis = glm::normalize(glm::vec3(0.3f, 1.0f, 0.2f));

    for (uint32_t i = 0; i < kObjectCount; ++i) {
        SceneObject& obj = objects[i];
        glm::mat4 animation_rotation = identity;
        glm::vec3 anim_offset(0.0f);

        if (i < 2) {
            const float t = anim_time + float(i) * 1.5f;
            anim_offset = glm::vec3(traj_radius * std::sin(t),
                                    traj_height * std::sin(2.0f * t),
                                    traj_radius * std::cos(t));
            animation_rotation = glm::rotate(identity, 1.5f * t, spin_axis);
        }

        const glm::mat4 rotation =
            glm::rotate(identity, glm::radians(obj.rotation_deg.z), glm::vec3(0.0f, 0.0f, 1.0f)) *
            glm::rotate(identity, glm::radians(obj.rotation_deg.y), glm::vec3(0.0f, 1.0f, 0.0f)) *
            glm::rotate(identity, glm::radians(obj.rotation_deg.x), glm::vec3(1.0f, 0.0f, 0.0f));

        obj.uniform.model = glm::translate(identity, obj.position + anim_offset) *
                            animation_rotation * rotation * glm::scale(identity, obj.scale);
        obj.uniform.albedo = glm::vec3(obj.albedo[0], obj.albedo[1], obj.albedo[2]);
        obj.uniform.specular = glm::vec3(obj.specular[0], obj.specular[1], obj.specular[2]);
        obj.uniform.alpha = obj.alpha;
    }

    active_visualizers = 0;
    if (show_lights) {
        for (const auto& pl : point_lights) {
            if (active_visualizers >= kMaxVisualizers) break;
            visualizer_is_line[active_visualizers] = false;
            SceneObject& v = visualizers[active_visualizers++];
            v.uniform.model = glm::translate(identity, pl.position) * glm::scale(identity, glm::vec3(0.2f));
            v.uniform.albedo = glm::vec3(pl.color[0], pl.color[1], pl.color[2]);
            v.uniform.alpha = -1.0f;
        }

        for (const auto& sl : spot_lights) {
            if (active_visualizers + 1 >= kMaxVisualizers) break;

            visualizer_is_line[active_visualizers] = false;
            SceneObject& cube = visualizers[active_visualizers++];
            cube.uniform.model = glm::translate(identity, sl.position) * glm::scale(identity, glm::vec3(0.2f));
            cube.uniform.albedo = glm::vec3(sl.color[0], sl.color[1], sl.color[2]);
            cube.uniform.alpha = -1.0f;

            visualizer_is_line[active_visualizers] = true;
            SceneObject& cone = visualizers[active_visualizers++];
            const glm::vec3 f = glm::normalize(sl.direction);
            const glm::vec3 up_ref = (std::abs(f.y) < 0.99f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
            const glm::vec3 r = glm::normalize(glm::cross(up_ref, f));
            const glm::vec3 u = glm::cross(f, r);
            const glm::mat4 orient(glm::vec4(r, 0.0f), glm::vec4(u, 0.0f), glm::vec4(f, 0.0f), glm::vec4(0, 0, 0, 1));

            const float len = 1.5f;
            const float rad = len * std::tan(glm::radians(sl.outer_angle_deg));
            cone.uniform.model = glm::translate(identity, sl.position) * orient * glm::scale(identity, glm::vec3(rad, rad, len));
            cone.uniform.albedo = glm::vec3(1.0f, 1.0f, 1.0f);
            cone.uniform.alpha = -1.0f;
        }
    }
}

} // namespace

bool initialize() {
    objects[0].position = glm::vec3(-2.0f, 0.5f, 0.0f);
    objects[0].material_index = 0;
    objects[0].nontrivial_sampling = false;

    objects[1].position = glm::vec3(2.0f, 0.5f, 0.0f);
    objects[1].material_index = 1; 
    objects[1].nontrivial_sampling = true;

    objects[2].position = glm::vec3(0.0f, -0.2f, 0.0f);
    objects[2].material_index = 2;
    objects[2].scale = glm::vec3(1.0f);
    objects[2].alpha = 16.0f;

    point_lights.push_back({});
    spot_lights.push_back({});

    if (!createMeshAndTextures() || !createDescriptors() || !createPipeline()) {
        logError("application::initialize failed!");
        shutdown();
        return false;
    }
    return true;
}

void shutdown() {
    vkQueueWaitIdle(context.graphics_queue);

    vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
    vkDestroyPipelineLayout(context.device, shadow_pipeline_layout, nullptr);
    vkDestroySampler(context.device, shadow_sampler, nullptr);
    destroyTexture(shadow_map_texture);

    vkDestroyPipeline(context.device, line_pipeline, nullptr);
    vkDestroyPipeline(context.device, pipeline, nullptr);
    vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
    vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(context.device, model_set_layout, nullptr);
    vkDestroyDescriptorSetLayout(context.device, scene_set_layout, nullptr);

    for (Material& m : materials) {
        destroyTexture(m.albedo);
        if (m.owns_specular) destroyTexture(m.specular);
        if (m.owns_emissive) destroyTexture(m.emissive);
    }
    destroyTexture(black_pixel_texture);
    vkDestroySampler(context.device, texture_sampler, nullptr);

    destroyBuffer(model_uniform_buffer);
    destroyBuffer(scene_uniform_buffer);
    destroyBuffer(point_lights_buffer);
    destroyBuffer(spot_lights_buffer);

    destroyBuffer(plane_index_buffer);
    destroyBuffer(plane_vertex_buffer);
    destroyBuffer(line_cone_index_buffer);
    destroyBuffer(line_cone_vertex_buffer);
    destroyBuffer(cube_index_buffer);
    destroyBuffer(cube_vertex_buffer);
    destroyBuffer(index_buffer);
    destroyBuffer(vertex_buffer);

    if (upload_cmd_pool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(context.device, upload_cmd_pool, nullptr);
        upload_cmd_pool = VK_NULL_HANDLE;
    }
}

void update(double time) {
    if (last_time < 0.0) {
        last_time = time;
    }
    const float dt = float(time - last_time);
    last_time = time;

    if (anim_playing) {
        anim_time += dt * anim_speed;
    }

    drawInterface();
    updateUniforms();
}

void render(const graphics::internal::FrameData& fd) {
    VkCommandBuffer cmd = fd.command_buffer;

    uploadToBuffer(scene_uniform_buffer, &scene_uniforms, sizeof(SceneUniforms));

    std::vector<PointLight> gpu_point(point_lights.size());
    for (size_t i = 0; i < point_lights.size(); ++i) {
        gpu_point[i].position = point_lights[i].position;
        gpu_point[i].color = glm::vec3(point_lights[i].color[0], point_lights[i].color[1], point_lights[i].color[2]) *
                             point_lights[i].intensity;
    }
    uploadToBuffer(point_lights_buffer, gpu_point.data(), sizeof(PointLight) * gpu_point.size());

    std::vector<SpotLight> gpu_spot(spot_lights.size());
    for (size_t i = 0; i < spot_lights.size(); ++i) {
        gpu_spot[i].position = spot_lights[i].position;
        gpu_spot[i].color = glm::vec3(spot_lights[i].color[0], spot_lights[i].color[1], spot_lights[i].color[2]) *
                            spot_lights[i].intensity;
        gpu_spot[i].direction = glm::normalize(spot_lights[i].direction);
        gpu_spot[i].inner_angle = std::cos(glm::radians(spot_lights[i].inner_angle_deg));
        gpu_spot[i].outer_angle = std::cos(glm::radians(spot_lights[i].outer_angle_deg));
    }
    uploadToBuffer(spot_lights_buffer, gpu_spot.data(), sizeof(SpotLight) * gpu_spot.size());

    auto* mapped_models = static_cast<ModelUniform*>(model_uniform_buffer.mapped);
    for (uint32_t i = 0; i < kObjectCount; ++i) {
        mapped_models[i] = objects[i].uniform;
    }
    for (uint32_t i = 0; i < active_visualizers; ++i) {
        mapped_models[kObjectCount + i] = visualizers[i].uniform;
    }
    vmaFlushAllocation(context.allocator, model_uniform_buffer.allocation, 0, VK_WHOLE_SIZE);

    vkResetCommandBuffer(cmd, 0);

    const VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cmd, &begin_info);

    // 1. SHADOW PASS
    {
        VkImageMemoryBarrier to_depth_write = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = shadow_map_texture.image,
            .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
        };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &to_depth_write);

        VkRenderingAttachmentInfo depth_attachment = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = shadow_map_texture.view,
            .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .clearValue = { .depthStencil = { 1.0f, 0 } },
        };

        VkRenderingInfo rendering_info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
            .renderArea = { .offset = {0, 0}, .extent = {kShadowMapResolution, kShadowMapResolution} },
            .layerCount = 1,
            .colorAttachmentCount = 0,
            .pColorAttachments = nullptr,
            .pDepthAttachment = &depth_attachment,
            .pStencilAttachment = nullptr,
        };

        pfn_vkCmdBeginRendering(cmd, &rendering_info);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);

        const VkViewport shadow_viewport = {
            .x = 0.0f,
            .y = 0.0f,
            .width = float(kShadowMapResolution),
            .height = float(kShadowMapResolution),
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        vkCmdSetViewport(cmd, 0, 1, &shadow_viewport);

        const VkRect2D shadow_scissor = {
            .offset = {0, 0},
            .extent = {kShadowMapResolution, kShadowMapResolution}
        };
        vkCmdSetScissor(cmd, 0, 1, &shadow_scissor);

        vkCmdSetDepthBias(cmd, shadow_depth_bias_constant, 0.0f, shadow_depth_bias_slope);

        const VkDeviceSize vertex_offset = 0;

        vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer.buffer, &vertex_offset);
        vkCmdBindIndexBuffer(cmd, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);

        for (uint32_t i = 0; i < 2; ++i) {
            ShadowPushConstants spc = {
                .light_space_matrix = scene_uniforms.light_space_matrix,
                .model = objects[i].uniform.model,
            };
            vkCmdPushConstants(cmd, shadow_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(ShadowPushConstants), &spc);
            vkCmdDrawIndexed(cmd, index_count, 1, 0, 0, 0);
        }

        pfn_vkCmdEndRendering(cmd);

        VkImageMemoryBarrier to_shader_read = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = shadow_map_texture.image,
            .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
        };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &to_shader_read);
    }

    // 2. MAIN PASS
    VkClearValue clear_values[2] = {};
    clear_values[0].color = { { 0.08f, 0.09f, 0.11f, 1.0f } };
    clear_values[1].depthStencil = { 1.0f, 0 };

    const VkRenderPassBeginInfo render_pass_begin = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = context.render_pass,
        .framebuffer = fd.framebuffer,
        .renderArea = { .extent = context.swapchain_extent },
        .clearValueCount = 2,
        .pClearValues = clear_values,
    };
    vkCmdBeginRenderPass(cmd, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

    const VkViewport viewport = {
        .x = 0.0f,
        .y = 0.0f,
        .width = float(context.swapchain_extent.width),
        .height = float(context.swapchain_extent.height),
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };
    vkCmdSetViewport(cmd, 0, 1, &viewport);

    const VkRect2D scissor = { .offset = { 0, 0 }, .extent = context.swapchain_extent };
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1,
                            &scene_descriptor_set, 0, nullptr);

    const VkDeviceSize vertex_offset = 0;

    vkCmdBindVertexBuffers(cmd, 0, 1, &vertex_buffer.buffer, &vertex_offset);
    vkCmdBindIndexBuffer(cmd, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);

    for (uint32_t i = 0; i < 2; ++i) {
        const SceneObject& obj = objects[i];
        const uint32_t dynamic_offset = i * uint32_t(sizeof(ModelUniform));
        const VkDescriptorSet mat_set = materials[obj.material_index].descriptor_set;

        const PushConstants pc = {
            .time = anim_time,
            .nontrivial_sampling = obj.nontrivial_sampling ? 1u : 0u,
        };
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &pc);

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1,
                                &mat_set, 1, &dynamic_offset);
        vkCmdDrawIndexed(cmd, index_count, 1, 0, 0, 0);
    }

    {
        const SceneObject& floor_obj = objects[2];
        const uint32_t dynamic_offset = 2 * uint32_t(sizeof(ModelUniform));
        const VkDescriptorSet mat_set = materials[floor_obj.material_index].descriptor_set;

        const PushConstants pc = { .time = anim_time, .nontrivial_sampling = 0u };
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &pc);

        vkCmdBindVertexBuffers(cmd, 0, 1, &plane_vertex_buffer.buffer, &vertex_offset);
        vkCmdBindIndexBuffer(cmd, plane_index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1,
                                &mat_set, 1, &dynamic_offset);
        vkCmdDrawIndexed(cmd, plane_index_count, 1, 0, 0, 0);
    }

    if (show_lights && active_visualizers > 0) {
        const PushConstants pc_off = { .time = anim_time, .nontrivial_sampling = 0u };
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &pc_off);

        vkCmdBindVertexBuffers(cmd, 0, 1, &cube_vertex_buffer.buffer, &vertex_offset);
        vkCmdBindIndexBuffer(cmd, cube_index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        for (uint32_t i = 0; i < active_visualizers; ++i) {
            if (!visualizer_is_line[i]) {
                const uint32_t dynamic_offset = (kObjectCount + i) * uint32_t(sizeof(ModelUniform));
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1,
                                        &materials[0].descriptor_set, 1, &dynamic_offset);
                vkCmdDrawIndexed(cmd, cube_index_count, 1, 0, 0, 0);
            }
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, line_pipeline);
        vkCmdBindVertexBuffers(cmd, 0, 1, &line_cone_vertex_buffer.buffer, &vertex_offset);
        vkCmdBindIndexBuffer(cmd, line_cone_index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        for (uint32_t i = 0; i < active_visualizers; ++i) {
            if (visualizer_is_line[i]) {
                const uint32_t dynamic_offset = (kObjectCount + i) * uint32_t(sizeof(ModelUniform));
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1,
                                        &materials[0].descriptor_set, 1, &dynamic_offset);
                vkCmdDrawIndexed(cmd, line_cone_index_count, 1, 0, 0, 0);
            }
        }
    }

    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);
}

} // namespace application