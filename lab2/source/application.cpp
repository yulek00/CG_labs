#include "application.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <imgui.h>

#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#ifndef SHADER_DIR
#define SHADER_DIR "shaders/"
#endif

namespace application {

namespace {

using graphics::internal::context;

constexpr uint32_t kSegments = 32;
constexpr float kRadius = 1.0f;
constexpr float kHeight = 2.0f;
constexpr uint32_t kObjectCount = 2;
constexpr uint32_t kMaxLights = 16;
constexpr uint32_t kMaxVisualizers = 48; 

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
};

struct SceneUniforms {
    glm::mat4 view_projection;
    alignas(16) glm::vec3 camera_position;
    alignas(16) glm::vec3 directional_light_direction;
    alignas(16) glm::vec3 directional_light_color;
    alignas(16) glm::vec3 ambient_light;
    uint32_t point_light_count;
    uint32_t spot_light_count;
};

struct ModelUniform {
    glm::mat4 model;
    alignas(16) glm::vec3 albedo;
    alignas(16) glm::vec3 specular;
    float alpha;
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

struct SceneObject {
    glm::vec3 position = glm::vec3(0.0f);
    glm::vec3 rotation_deg = glm::vec3(0.0f);
    glm::vec3 scale = glm::vec3(1.0f);
    float albedo[3] = { 1.0f, 1.0f, 1.0f };
    float specular[3] = { 1.0f, 1.0f, 1.0f };
    float alpha = 64.0f;

    Buffer uniform_buffer;
    VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
    ModelUniform uniform = {};
};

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

Buffer scene_uniform_buffer;
Buffer point_lights_buffer;
Buffer spot_lights_buffer;
VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;
SceneUniforms scene_uniforms = {};

std::array<SceneObject, kObjectCount> objects;
std::array<SceneObject, kMaxVisualizers> visualizers;
std::array<bool, kMaxVisualizers> visualizer_is_line = {};
uint32_t active_visualizers = 0;

bool perspective = true;
glm::vec3 camera_position = glm::vec3(0.0f, 2.0f, 7.0f);
glm::vec3 camera_rotation_deg = glm::vec3(-12.0f, 0.0f, 0.0f);
float camera_fov = 60.0f;

glm::vec3 dir_light_dir = glm::vec3(-0.5f, -1.0f, -0.4f);
float dir_light_color[3] = { 1.0f, 1.0f, 1.0f };
float dir_light_intensity = 0.6f;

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
        std::cerr << "Failed to create buffer\n";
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

void buildConeMesh(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    const float half_height = kHeight * 0.5f;

    for (uint32_t i = 0; i < kSegments; ++i) {
        const float angle = glm::two_pi<float>() * float(i) / float(kSegments);
        const glm::vec3 p(kRadius * std::cos(angle), -half_height, kRadius * std::sin(angle));
        const glm::vec3 n = glm::normalize(glm::vec3(std::cos(angle), kRadius / kHeight, std::sin(angle)));
        vertices.push_back({ p, n });
    }

    const uint32_t apex = uint32_t(vertices.size());
    const glm::vec3 apex_pos(0.0f, half_height, 0.0f);
    vertices.push_back({ apex_pos, glm::vec3(0.0f, 1.0f, 0.0f) });

    const uint32_t center = uint32_t(vertices.size());
    const glm::vec3 center_pos(0.0f, -half_height, 0.0f);
    vertices.push_back({ center_pos, glm::vec3(0.0f, -1.0f, 0.0f) });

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
        vertices.push_back({ p, glm::normalize(p) });
    }
    const uint32_t idx[] = {
        4,5,6, 4,6,7,  1,0,3, 1,3,2,  0,4,7, 0,7,3,
        5,1,2, 5,2,6,  7,6,2, 7,2,3,  0,1,5, 0,5,4
    };
    indices.insert(indices.end(), std::begin(idx), std::end(idx));
}

void buildLineConeMesh(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
    vertices.push_back({ glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f) });
    for (uint32_t i = 0; i < kSegments; ++i) {
        const float a = glm::two_pi<float>() * float(i) / float(kSegments);
        vertices.push_back({ glm::vec3(std::cos(a), std::sin(a), 1.0f), glm::vec3(0.0f, 1.0f, 0.0f) });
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

VkShaderModule loadShaderModule(const char* file_name) {
    const std::string path = std::string(SHADER_DIR) + file_name;

    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "Failed to open shader " << path << " (is it compiled by glslc?)\n";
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
        std::cerr << "Failed to create shader module " << file_name << '\n';
    }
    return module;
}

bool createMesh() {
    auto uploadMesh = [](const std::vector<Vertex>& v, const std::vector<uint32_t>& ind,
                         Buffer& vb, Buffer& ib, uint32_t& count) {
        count = uint32_t(ind.size());
        const size_t vs = sizeof(Vertex) * v.size();
        const size_t is = sizeof(uint32_t) * ind.size();
        if (!createBuffer(vs, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vb) ||
            !createBuffer(is, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, ib)) {
            return false;
        }
        uploadToBuffer(vb, v.data(), vs);
        uploadToBuffer(ib, ind.data(), is);
        return true;
    };

    std::vector<Vertex> v;
    std::vector<uint32_t> ind;

    buildConeMesh(v, ind);
    if (!uploadMesh(v, ind, vertex_buffer, index_buffer, index_count)) return false;

    v.clear(); ind.clear();
    buildCubeMesh(v, ind);
    if (!uploadMesh(v, ind, cube_vertex_buffer, cube_index_buffer, cube_index_count)) return false;

    v.clear(); ind.clear();
    buildLineConeMesh(v, ind);
    if (!uploadMesh(v, ind, line_cone_vertex_buffer, line_cone_index_buffer, line_cone_index_count)) return false;

    return true;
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
    };

    const VkDescriptorSetLayoutCreateInfo scene_layout_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = scene_bindings,
    };

    if (vkCreateDescriptorSetLayout(context.device, &scene_layout_info, nullptr,
                                    &scene_set_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create scene descriptor set layout\n";
        return false;
    }

    const VkDescriptorSetLayoutBinding model_binding = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
    };

    const VkDescriptorSetLayoutCreateInfo model_layout_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &model_binding,
    };

    if (vkCreateDescriptorSetLayout(context.device, &model_layout_info, nullptr,
                                    &model_set_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create model descriptor set layout\n";
        return false;
    }

    constexpr uint32_t kTotalModelSets = kObjectCount + kMaxVisualizers;

    const VkDescriptorPoolSize pool_sizes[] = {
        { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1 + kTotalModelSets },
        { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 },
    };

    const VkDescriptorPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1 + kTotalModelSets,
        .poolSizeCount = 2,
        .pPoolSizes = pool_sizes,
    };

    if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor pool\n";
        return false;
    }

    const VkDescriptorSetAllocateInfo scene_alloc_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &scene_set_layout,
    };

    if (vkAllocateDescriptorSets(context.device, &scene_alloc_info, &scene_descriptor_set) != VK_SUCCESS) {
        std::cerr << "Failed to allocate scene descriptor set\n";
        return false;
    }

    if (!createBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, scene_uniform_buffer) ||
        !createBuffer(sizeof(PointLight) * kMaxLights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, point_lights_buffer) ||
        !createBuffer(sizeof(SpotLight) * kMaxLights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, spot_lights_buffer)) {
        return false;
    }

    const VkDescriptorBufferInfo scene_ubo_info = { scene_uniform_buffer.buffer, 0, sizeof(SceneUniforms) };
    const VkDescriptorBufferInfo point_ssbo_info = { point_lights_buffer.buffer, 0, sizeof(PointLight) * kMaxLights };
    const VkDescriptorBufferInfo spot_ssbo_info = { spot_lights_buffer.buffer, 0, sizeof(SpotLight) * kMaxLights };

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
    };
    vkUpdateDescriptorSets(context.device, 3, scene_writes, 0, nullptr);

    std::array<VkDescriptorSetLayout, kTotalModelSets> layouts;
    layouts.fill(model_set_layout);

    const VkDescriptorSetAllocateInfo allocate_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = descriptor_pool,
        .descriptorSetCount = kTotalModelSets,
        .pSetLayouts = layouts.data(),
    };

    std::array<VkDescriptorSet, kTotalModelSets> sets;
    if (vkAllocateDescriptorSets(context.device, &allocate_info, sets.data()) != VK_SUCCESS) {
        std::cerr << "Failed to allocate model descriptor sets\n";
        return false;
    }

    std::array<VkDescriptorBufferInfo, kTotalModelSets> buffer_infos;
    std::array<VkWriteDescriptorSet, kTotalModelSets> writes;

    for (uint32_t i = 0; i < kTotalModelSets; ++i) {
        SceneObject& obj = (i < kObjectCount) ? objects[i] : visualizers[i - kObjectCount];
        if (!createBuffer(sizeof(ModelUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, obj.uniform_buffer)) {
            return false;
        }
        obj.descriptor_set = sets[i];

        buffer_infos[i] = VkDescriptorBufferInfo{
            obj.uniform_buffer.buffer, 0, sizeof(ModelUniform)
        };

        writes[i] = VkWriteDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = sets[i],
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .pBufferInfo = &buffer_infos[i],
        };
    }

    vkUpdateDescriptorSets(context.device, kTotalModelSets, writes.data(), 0, nullptr);
    return true;
}

bool createPipeline() {
    const VkDescriptorSetLayout set_layouts[] = { scene_set_layout, model_set_layout };

    const VkPipelineLayoutCreateInfo layout_info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 2,
        .pSetLayouts = set_layouts,
    };

    if (vkCreatePipelineLayout(context.device, &layout_info, nullptr, &pipeline_layout) != VK_SUCCESS) {
        std::cerr << "Failed to create pipeline layout\n";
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
    };

    const VkPipelineVertexInputStateCreateInfo vertex_input = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &vertex_binding,
        .vertexAttributeDescriptionCount = 2,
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
        .depthCompareOp = VK_COMPARE_OP_LESS,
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

    if (res1 != VK_SUCCESS || res2 != VK_SUCCESS) {
        std::cerr << "Failed to create graphics pipeline\n";
        return false;
    }
    return true;
}

void drawInterface() {
    ImGui::Begin("Cone");

    ImGui::SeparatorText("Camera");
    int type = perspective ? 0 : 1;
    ImGui::RadioButton("Perspective", &type, 0);
    ImGui::SameLine();
    ImGui::RadioButton("Orthographic", &type, 1);
    perspective = (type == 0);

    ImGui::DragFloat3("Camera Pos", &camera_position.x, 0.05f, -20.0f, 20.0f);
    ImGui::SliderFloat3("Camera Rot", &camera_rotation_deg.x, -89.0f, 89.0f);
    ImGui::SliderFloat("FOV", &camera_fov, 20.0f, 120.0f);

    ImGui::SeparatorText("Directional & Ambient Light");
    ImGui::ColorEdit3("Ambient Color", ambient_color);
    ImGui::SliderFloat("Ambient Intensity", &ambient_intensity, 0.0f, 1.0f);
    ImGui::DragFloat3("Dir Light Dir", &dir_light_dir.x, 0.02f, -1.0f, 1.0f);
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

    for (uint32_t i = 0; i < kObjectCount; ++i) {
        SceneObject& obj = objects[i];
        const char* names[kObjectCount] = { "Cone 1", "Cone 2" };

        ImGui::PushID(200 + int(i));
        ImGui::SeparatorText(names[i]);
        ImGui::DragFloat3("Position", &obj.position.x, 0.05f, -10.0f, 10.0f);
        ImGui::SliderFloat3("Rotation (deg)", &obj.rotation_deg.x, -180.0f, 180.0f);
        ImGui::SliderFloat3("Scale", &obj.scale.x, 0.1f, 3.0f);
        ImGui::ColorEdit3("Albedo", obj.albedo);
        ImGui::ColorEdit3("Specular", obj.specular);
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

    scene_uniforms.view_projection = projection * view;
    scene_uniforms.camera_position = camera_position;
    scene_uniforms.directional_light_direction = glm::normalize(dir_light_dir);
    scene_uniforms.directional_light_color =
        glm::vec3(dir_light_color[0], dir_light_color[1], dir_light_color[2]) * dir_light_intensity;
    scene_uniforms.ambient_light =
        glm::vec3(ambient_color[0], ambient_color[1], ambient_color[2]) * ambient_intensity;
    scene_uniforms.point_light_count = uint32_t(point_lights.size());
    scene_uniforms.spot_light_count = uint32_t(spot_lights.size());

    const glm::vec3 spin_axis = glm::normalize(glm::vec3(0.3f, 1.0f, 0.2f));

    for (SceneObject& obj : objects) {
        const float t = anim_time;
        const glm::vec3 position = obj.position + glm::vec3(traj_radius * std::sin(t),
                                                            traj_height * std::sin(2.0f * t),
                                                            traj_radius * std::cos(t));
        const glm::mat4 animation_rotation = glm::rotate(identity, 1.5f * t, spin_axis);

        const glm::mat4 rotation =
            glm::rotate(identity, glm::radians(obj.rotation_deg.z), glm::vec3(0.0f, 0.0f, 1.0f)) *
            glm::rotate(identity, glm::radians(obj.rotation_deg.y), glm::vec3(0.0f, 1.0f, 0.0f)) *
            glm::rotate(identity, glm::radians(obj.rotation_deg.x), glm::vec3(1.0f, 0.0f, 0.0f));

        obj.uniform.model = glm::translate(identity, position) * animation_rotation * rotation *
                            glm::scale(identity, obj.scale);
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
            cone.uniform.albedo = glm::vec3(1.0f, 1.0f, 1.0f); // белые линии
            cone.uniform.alpha = -1.0f;
        }
    }
}

} // namespace

bool initialize() {
    objects[0].position = glm::vec3(-2.0f, 0.0f, 0.0f);
    objects[1].position = glm::vec3(2.0f, 0.0f, 0.0f);
    objects[1].albedo[0] = 1.0f;
    objects[1].albedo[1] = 0.6f;
    objects[1].albedo[2] = 0.3f;

    point_lights.push_back({});
    spot_lights.push_back({});

    if (!createMesh() || !createDescriptors() || !createPipeline()) {
        shutdown();
        return false;
    }
    return true;
}

void shutdown() {
    vkQueueWaitIdle(context.graphics_queue);

    vkDestroyPipeline(context.device, line_pipeline, nullptr);
    vkDestroyPipeline(context.device, pipeline, nullptr);
    vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
    vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(context.device, model_set_layout, nullptr);
    vkDestroyDescriptorSetLayout(context.device, scene_set_layout, nullptr);

    destroyBuffer(scene_uniform_buffer);
    destroyBuffer(point_lights_buffer);
    destroyBuffer(spot_lights_buffer);

    for (SceneObject& obj : objects) {
        destroyBuffer(obj.uniform_buffer);
    }
    for (SceneObject& vis : visualizers) {
        destroyBuffer(vis.uniform_buffer);
    }
    destroyBuffer(line_cone_index_buffer);
    destroyBuffer(line_cone_vertex_buffer);
    destroyBuffer(cube_index_buffer);
    destroyBuffer(cube_vertex_buffer);
    destroyBuffer(index_buffer);
    destroyBuffer(vertex_buffer);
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

    for (SceneObject& obj : objects) {
        uploadToBuffer(obj.uniform_buffer, &obj.uniform, sizeof(ModelUniform));
    }
    for (uint32_t i = 0; i < active_visualizers; ++i) {
        uploadToBuffer(visualizers[i].uniform_buffer, &visualizers[i].uniform, sizeof(ModelUniform));
    }

    vkResetCommandBuffer(cmd, 0);

    const VkCommandBufferBeginInfo begin_info = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cmd, &begin_info);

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

    for (SceneObject& obj : objects) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1,
                                &obj.descriptor_set, 0, nullptr);
        vkCmdDrawIndexed(cmd, index_count, 1, 0, 0, 0);
    }

    if (show_lights && active_visualizers > 0) {
        vkCmdBindVertexBuffers(cmd, 0, 1, &cube_vertex_buffer.buffer, &vertex_offset);
        vkCmdBindIndexBuffer(cmd, cube_index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        for (uint32_t i = 0; i < active_visualizers; ++i) {
            if (!visualizer_is_line[i]) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1,
                                        &visualizers[i].descriptor_set, 0, nullptr);
                vkCmdDrawIndexed(cmd, cube_index_count, 1, 0, 0, 0);
            }
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, line_pipeline);
        vkCmdBindVertexBuffers(cmd, 0, 1, &line_cone_vertex_buffer.buffer, &vertex_offset);
        vkCmdBindIndexBuffer(cmd, line_cone_index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        for (uint32_t i = 0; i < active_visualizers; ++i) {
            if (visualizer_is_line[i]) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1,
                                        &visualizers[i].descriptor_set, 0, nullptr);
                vkCmdDrawIndexed(cmd, line_cone_index_count, 1, 0, 0, 0);
            }
        }
    }

    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);
}

} // namespace application