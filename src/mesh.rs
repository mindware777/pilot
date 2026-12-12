//! GPU side of 3D models: per-model vertex/index buffers (made on first draw, freed after the
//! model's last handle is dropped) and the lit, depth-tested mesh pipeline.

use std::collections::HashMap;
use std::sync::Weak;

use ash::vk;

use crate::Result;
use crate::draw::{DrawItem, DrawList, QuadPipeline, shader_module};
use crate::gpu::{Gpu, MappedBuffer};
use crate::math::Mat4;
use crate::model::{ModelData, Vertex};
use crate::textures::TextureCache;

const VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mesh.vert.spv"));
const FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mesh.frag.spv"));

#[repr(C)]
struct Push {
    model: Mat4,
    base_color: [f32; 4],
    /// rgb emissive; w = 1 when sampling the base color texture.
    emissive: [f32; 4],
}

struct GpuModel {
    vertices: MappedBuffer,
    indices: MappedBuffer,
    model: Weak<ModelData>,
    last_used: u64,
}

pub(crate) struct ModelCache {
    entries: HashMap<u64, GpuModel>,
    frames_in_flight: u64,
}

impl ModelCache {
    pub fn new(frames_in_flight: usize) -> Self {
        Self { entries: HashMap::new(), frames_in_flight: frames_in_flight as u64 }
    }

    /// Frees buffers of dropped models and uploads models new in `list`.
    pub fn prepare(&mut self, gpu: &Gpu, list: &DrawList, frame: u64) {
        let horizon = self.frames_in_flight;
        let dead: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, e)| e.model.strong_count() == 0 && e.last_used + horizon <= frame)
            .map(|(&id, _)| id)
            .collect();
        for id in dead {
            let e = self.entries.remove(&id).expect("entry");
            // SAFETY: frames that used these buffers have completed.
            unsafe {
                e.vertices.destroy(&gpu.device);
                e.indices.destroy(&gpu.device);
            }
        }
        for item in list.items() {
            let DrawItem::Mesh { model, .. } = item else { continue };
            if let Some(e) = self.entries.get_mut(&model.id()) {
                e.last_used = frame;
                continue;
            }
            match upload(gpu, model.data()) {
                Ok((vertices, indices)) => {
                    let entry = GpuModel { vertices, indices, model: std::sync::Arc::downgrade(model.data()), last_used: frame };
                    self.entries.insert(model.id(), entry);
                }
                Err(e) => warn!("failed to upload {model:?}: {e}"),
            }
        }
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        for (_, e) in self.entries.drain() {
            unsafe {
                e.vertices.destroy(&gpu.device);
                e.indices.destroy(&gpu.device);
            }
        }
    }
}

fn upload(gpu: &Gpu, m: &ModelData) -> Result<(MappedBuffer, MappedBuffer)> {
    let vbytes = (m.vertices.len().max(1) * size_of::<Vertex>()) as u64;
    let ibytes = (m.indices.len().max(1) * 4) as u64;
    let vertices = gpu.create_mapped_buffer(vbytes, vk::BufferUsageFlags::VERTEX_BUFFER)?;
    let indices = match gpu.create_mapped_buffer(ibytes, vk::BufferUsageFlags::INDEX_BUFFER) {
        Ok(b) => b,
        Err(e) => {
            unsafe { vertices.destroy(&gpu.device) };
            return Err(e);
        }
    };
    // SAFETY: fresh buffers of the right size, not yet used by the GPU.
    unsafe {
        let v = std::slice::from_raw_parts(m.vertices.as_ptr().cast::<u8>(), m.vertices.len() * size_of::<Vertex>());
        vertices.write_bytes(0, v);
        let i = std::slice::from_raw_parts(m.indices.as_ptr().cast::<u8>(), m.indices.len() * 4);
        indices.write_bytes(0, i);
    }
    Ok((vertices, indices))
}

pub(crate) struct MeshPipeline {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
}

impl MeshPipeline {
    pub fn new(gpu: &Gpu, render_pass: vk::RenderPass, quads: &QuadPipeline, textures: &TextureCache) -> Result<Self> {
        let device = &gpu.device;
        let set_layouts = [quads.set_layout, textures.set_layout];
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: size_of::<Push>() as u32,
        }];
        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&push),
                None,
            )
        }?;
        match create_pipeline(device, layout, render_pass) {
            Ok(pipeline) => Ok(Self { pipeline, layout }),
            Err(e) => {
                unsafe { device.destroy_pipeline_layout(layout, None) };
                Err(e)
            }
        }
    }

    /// Records every mesh in `list` (inside the render pass, before the flat items).
    /// `views` is this frame's set 0 from the quad pipeline.
    pub fn record(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        list: &DrawList,
        models: &ModelCache,
        views: vk::DescriptorSet,
        textures: &TextureCache,
    ) {
        let mut bound_pipeline = false;
        let mut bound_model = None;
        let mut bound_set = vk::DescriptorSet::null();
        for item in list.items() {
            let DrawItem::Mesh { transform, model, mesh, tint } = item else { continue };
            let Some(gpu) = models.entries.get(&model.id()) else { continue };
            unsafe {
                if !bound_pipeline {
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
                    bound_set = textures.default_set();
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.layout,
                        0,
                        &[views, bound_set],
                        &[],
                    );
                    bound_pipeline = true;
                }
                if bound_model != Some(model.id()) {
                    device.cmd_bind_vertex_buffers(cmd, 0, &[gpu.vertices.buffer], &[0]);
                    device.cmd_bind_index_buffer(cmd, gpu.indices.buffer, 0, vk::IndexType::UINT32);
                    bound_model = Some(model.id());
                }
                for prim in &model.meshes()[*mesh].primitives {
                    let material = prim.material.and_then(|m| model.materials().get(m)).cloned().unwrap_or_default();
                    let texture = material.base_color_texture.as_ref().and_then(|t| textures.set(t.id()));
                    let set = texture.unwrap_or(textures.default_set());
                    if set != bound_set {
                        device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 1, &[set], &[]);
                        bound_set = set;
                    }
                    let b = material.base_color;
                    let e = material.emissive;
                    let push = Push {
                        model: *transform,
                        base_color: [b[0] * tint[0], b[1] * tint[1], b[2] * tint[2], b[3] * tint[3]],
                        emissive: [e[0] * tint[0], e[1] * tint[1], e[2] * tint[2], if texture.is_some() { 1.0 } else { 0.0 }],
                    };
                    let bytes = std::slice::from_raw_parts((&push as *const Push).cast::<u8>(), size_of::<Push>());
                    device.cmd_push_constants(
                        cmd,
                        self.layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytes,
                    );
                    device.cmd_draw_indexed(cmd, prim.index_count, 1, prim.first_index, 0, 0);
                }
            }
        }
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        unsafe {
            gpu.device.destroy_pipeline(self.pipeline, None);
            gpu.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

fn create_pipeline(device: &ash::Device, layout: vk::PipelineLayout, render_pass: vk::RenderPass) -> Result<vk::Pipeline> {
    let vert = shader_module(device, VERT_SPV)?;
    let frag = match shader_module(device, FRAG_SPV) {
        Ok(f) => f,
        Err(e) => {
            unsafe { device.destroy_shader_module(vert, None) };
            return Err(e);
        }
    };
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vert).name(c"main"),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(frag).name(c"main"),
    ];
    let bindings = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: size_of::<Vertex>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let attr = |location, format, offset: usize| vk::VertexInputAttributeDescription {
        location,
        binding: 0,
        format,
        offset: offset as u32,
    };
    let attributes = [
        attr(0, vk::Format::R32G32B32_SFLOAT, std::mem::offset_of!(Vertex, position)),
        attr(1, vk::Format::R32G32B32_SFLOAT, std::mem::offset_of!(Vertex, normal)),
        attr(2, vk::Format::R32G32_SFLOAT, std::mem::offset_of!(Vertex, uv)),
        attr(3, vk::Format::R32G32B32A32_SFLOAT, std::mem::offset_of!(Vertex, color)),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    // No culling: low-poly props are often open or single-sided; the shader lights both sides.
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS);
    let blend_attachments = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0);
    let result = unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
    unsafe {
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
    }
    result.map(|p| p[0]).map_err(|(_, e)| e.into())
}
