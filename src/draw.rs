//! What the app wants drawn this frame.
//!
//! The app fills a [`DrawList`] each frame and hands it to
//! [`Engine::end_frame`](crate::Engine::end_frame). Primitives: flat/rounded quads, text
//! glyphs (sampled from the engine's glyph atlas), images and 3D meshes.
//!
//! Meshes are drawn first, depth-tested against each other; the flat items follow in list
//! order (later on top), depth-tested against the meshes so they hide behind solid objects.

use ash::vk;

use crate::Result;
use crate::gpu::{Gpu, MappedBuffer};
use crate::atlas::GlyphAtlas;
use crate::image::Image;
use crate::textures::TextureCache;
use crate::math::{Mat4, Vec2, Vec3};
use crate::model::Model;
use crate::text::GlyphKey;

/// A flat quad: the unit square (x, y in -0.5..0.5, z = 0, facing +Z) placed by `transform`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Quad {
    pub transform: Mat4,
    /// Linear RGBA. Alpha blends over what was drawn before.
    pub color: [f32; 4],
    /// `[half_width, half_height, corner_radius, 0]` in the quad's world units (meters).
    /// A zero radius draws sharp corners.
    pub shape: [f32; 4],
}

/// Push-constant block: a quad plus texture UVs. `shape[3]` is the mode
/// (0 = solid, 1 = glyph, 2 = image, 3 = soft particle).
#[repr(C)]
struct GpuQuad {
    quad: Quad,
    uv: [f32; 4],
}

/// One thing to draw.
#[derive(Clone, Debug)]
pub enum DrawItem {
    Quad(Quad),
    /// A glyph's coverage rectangle (from [`RasterRect`](crate::text::RasterRect)) placed by
    /// `transform`, tinted with `color`.
    Glyph { transform: Mat4, key: GlyphKey, color: [f32; 4] },
    /// `image` over the unit quad, multiplied by `color`. `uv` is the source rect
    /// (u0, v0, u1, v1; v down); `shape` as in [`Quad`].
    Image { transform: Mat4, image: Image, uv: [f32; 4], color: [f32; 4], shape: [f32; 4] },
    /// Mesh `mesh` of `model`, placed by `transform`, colors multiplied by `tint`.
    Mesh { transform: Mat4, model: Model, mesh: usize, tint: [f32; 4] },
}

/// One frame's worth of drawing, in order (flat items: later on top; meshes use the depth buffer).
#[derive(Clone, Debug)]
pub struct DrawList {
    /// Linear RGBA the eyes are cleared to.
    pub clear: [f32; 4],
    items: Vec<DrawItem>,
}

impl DrawList {
    pub fn new(clear: [f32; 4]) -> Self {
        Self { clear, items: Vec::new() }
    }

    pub fn quad(&mut self, transform: Mat4, color: [f32; 4]) {
        self.items.push(DrawItem::Quad(Quad { transform, color, shape: [0.0; 4] }));
    }

    /// A quad with rounded corners. `size` (meters) must match the scale baked into `transform`
    /// so corners stay circular.
    pub fn rounded_quad(&mut self, transform: Mat4, size: Vec2, radius: f32, color: [f32; 4]) {
        let r = radius.clamp(0.0, size.x.min(size.y) * 0.5);
        self.items.push(DrawItem::Quad(Quad { transform, color, shape: [size.x * 0.5, size.y * 0.5, r, 0.0] }));
    }

    /// A text glyph. The engine rasterizes and caches it on first use.
    pub fn glyph(&mut self, transform: Mat4, key: GlyphKey, color: [f32; 4]) {
        self.items.push(DrawItem::Glyph { transform, key, color });
    }

    /// An image with optional rounded corners; `size` (meters) must match `transform`'s scale.
    /// `tint` multiplies the image (white = unchanged).
    pub fn image(&mut self, transform: Mat4, size: Vec2, image: &Image, radius: f32, tint: [f32; 4]) {
        self.image_region(transform, size, image, [0.0, 0.0, 1.0, 1.0], radius, tint);
    }

    /// Like [`image`](Self::image), showing only `uv` (u0, v0, u1, v1 in 0..1, v down).
    pub fn image_region(&mut self, transform: Mat4, size: Vec2, image: &Image, uv: [f32; 4], radius: f32, tint: [f32; 4]) {
        let r = radius.clamp(0.0, size.x.min(size.y) * 0.5);
        self.items.push(DrawItem::Image {
            transform,
            image: image.clone(),
            uv,
            color: tint,
            shape: [size.x * 0.5, size.y * 0.5, r, 2.0],
        });
    }

    /// A soft round particle of diameter `size` (meters) at `center`, turned to face `eye`
    /// (usually the head position). Alpha fades smoothly to zero at the rim, so many
    /// overlapping sprites read as smoke, spray or glow. Sprites are not sorted: draw them
    /// before anything they should appear behind.
    pub fn sprite(&mut self, center: Vec3, eye: Vec3, size: f32, color: [f32; 4]) {
        let mut forward = (eye - center).normalize();
        if forward.length() < 0.5 {
            forward = Vec3::Z;
        }
        let up_hint = if forward.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let right = up_hint.cross(forward).normalize() * size;
        let up = forward.cross(right.normalize()) * size;
        let transform = Mat4 {
            cols: [
                [right.x, right.y, right.z, 0.0],
                [up.x, up.y, up.z, 0.0],
                [forward.x, forward.y, forward.z, 0.0],
                [center.x, center.y, center.z, 1.0],
            ],
        };
        let half = size * 0.5;
        self.items.push(DrawItem::Quad(Quad { transform, color, shape: [half, half, 0.0, 3.0] }));
    }

    /// Every mesh node of `model`, with the node transforms applied after `transform`.
    pub fn model(&mut self, transform: Mat4, model: &Model) {
        for node in model.nodes() {
            if let Some(mesh) = node.mesh {
                self.mesh(transform * node.transform, model, mesh, [1.0; 4]);
            }
        }
    }

    /// One mesh of `model` (index into [`Model::meshes`]) at `transform`, tinted.
    pub fn mesh(&mut self, transform: Mat4, model: &Model, mesh: usize, tint: [f32; 4]) {
        if mesh < model.meshes().len() {
            self.items.push(DrawItem::Mesh { transform, model: model.clone(), mesh, tint });
        }
    }

    pub fn items(&self) -> &[DrawItem] {
        &self.items
    }

    /// Just the quads, in order (handy for tests).
    pub fn quads(&self) -> impl Iterator<Item = &Quad> {
        self.items.iter().filter_map(|i| match i {
            DrawItem::Quad(q) => Some(q),
            _ => None,
        })
    }

    /// Empties the list (keeping its allocation) for reuse next frame.
    pub fn reset(&mut self, clear: [f32; 4]) {
        self.clear = clear;
        self.items.clear();
    }
}

const VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quad.vert.spv"));
const FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quad.frag.spv"));

/// Per-frame uniform data: view-projection and position of each eye.
#[repr(C)]
struct Views {
    view_proj: [Mat4; 2],
    eye: [[f32; 4]; 2],
}

/// GPU side of quad drawing: pipeline + one uniform buffer per frame in flight.
pub(crate) struct QuadPipeline {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    /// Set 0 (eye matrices + glyph atlas), shared with the mesh pipeline.
    pub set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    pub sets: Vec<vk::DescriptorSet>,
    uniforms: Vec<MappedBuffer>,
}

impl QuadPipeline {
    pub fn new(
        gpu: &Gpu,
        render_pass: vk::RenderPass,
        frames: usize,
        atlas: &GlyphAtlas,
        textures: &TextureCache,
    ) -> Result<Self> {
        let device = &gpu.device;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let set_layout = unsafe {
            device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
        }?;

        let push_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: size_of::<GpuQuad>() as u32,
        }];
        let set_layouts = [set_layout, textures.set_layout];
        let layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(&push_range),
                None,
            )
        }?;

        let pipeline = create_pipeline(device, layout, render_pass)?;

        let pool_sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: frames as u32 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: frames as u32 },
        ];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(frames as u32)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }?;
        let layouts = vec![set_layout; frames];
        let sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )
        }?;

        let mut uniforms = Vec::with_capacity(frames);
        for &set in &sets {
            let buffer = gpu.create_mapped_buffer(size_of::<Views>() as u64, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
            let info = [vk::DescriptorBufferInfo {
                buffer: buffer.buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            }];
            let image = [vk::DescriptorImageInfo {
                sampler: atlas.sampler,
                image_view: atlas.view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(&info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&image),
            ];
            unsafe { device.update_descriptor_sets(&writes, &[]) };
            uniforms.push(buffer);
        }

        Ok(Self { pipeline, layout, set_layout, pool, sets, uniforms })
    }

    /// Records draws for `list` into `cmd` (inside the render pass).
    pub fn record(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        frame: usize,
        list: &DrawList,
        atlas: &GlyphAtlas,
        textures: &TextureCache,
    ) {
        if list.items.is_empty() {
            return;
        }
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[self.sets[frame], textures.default_set()],
                &[],
            );
            let mut bound = textures.default_set();
            for item in &list.items {
                let gpu_quad = match item {
                    DrawItem::Mesh { .. } => continue,
                    DrawItem::Quad(quad) => GpuQuad { quad: *quad, uv: [0.0; 4] },
                    DrawItem::Image { transform, image, uv, color, shape } => {
                        let Some(set) = textures.set(image.id()) else { continue };
                        if set != bound {
                            device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 1, &[set], &[]);
                            bound = set;
                        }
                        GpuQuad { quad: Quad { transform: *transform, color: *color, shape: *shape }, uv: *uv }
                    }
                    DrawItem::Glyph { transform, key, color } => {
                        let Some(uv) = atlas.uv(key) else { continue };
                        GpuQuad { quad: Quad { transform: *transform, color: *color, shape: [0.0, 0.0, 0.0, 1.0] }, uv }
                    }
                };
                let bytes = std::slice::from_raw_parts((&gpu_quad as *const GpuQuad).cast::<u8>(), size_of::<GpuQuad>());
                device.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::VERTEX, 0, bytes);
                device.cmd_draw(cmd, 6, 1, 0, 0);
            }
        }
    }

    /// Writes this frame's eye matrices. The frame's previous GPU use must have completed.
    pub fn set_views(&self, frame: usize, view_proj: [Mat4; 2], eyes: [Vec3; 2]) {
        let views = Views { view_proj, eye: eyes.map(|e| [e.x, e.y, e.z, 1.0]) };
        // SAFETY: the buffer is host-coherent, mapped, sized for `Views`, and not in use by the GPU.
        unsafe { self.uniforms[frame].write(&views) };
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        let device = &gpu.device;
        unsafe {
            for buffer in self.uniforms.drain(..) {
                buffer.destroy(device);
            }
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

pub(crate) fn shader_module(device: &ash::Device, spv: &[u8]) -> Result<vk::ShaderModule> {
    // SPIR-V must be u32-aligned; copy into a Vec<u32> rather than trusting include_bytes! alignment.
    let words: Vec<u32> = spv.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
    Ok(unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }?)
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
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly =
        vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let multisample =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
    // Hidden behind meshes, but never occluding: flat items keep painter's order among themselves.
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&blend)
        .depth_stencil_state(&depth)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sprite_faces_the_eye() {
        let mut list = DrawList::new([0.0; 4]);
        let center = Vec3::new(1.0, 0.5, -2.0);
        let eye = Vec3::new(0.0, 1.6, 0.0);
        list.sprite(center, eye, 0.2, [1.0; 4]);
        let q = list.quads().next().unwrap();
        assert_eq!(q.shape, [0.1, 0.1, 0.0, 3.0]);
        let c = q.transform.transform_point(Vec3::ZERO);
        assert!((c - center).length() < 1e-5);
        // The quad's +Z (its facing side) points at the eye, and it is `size` wide.
        let normal = (q.transform.transform_point(Vec3::Z) - c).normalize();
        assert!(normal.dot((eye - center).normalize()) > 0.9999);
        let edge = q.transform.transform_point(Vec3::new(0.5, 0.0, 0.0)) - c;
        assert!((edge.length() - 0.1).abs() < 1e-5);
        assert!(edge.y.abs() < 1e-5, "right axis stays level");
        // Straight overhead still gives a valid frame.
        list.sprite(center, center + Vec3::Y, 0.2, [1.0; 4]);
        let q = list.quads().nth(1).unwrap();
        assert!(q.transform.cols.iter().flatten().all(|v| v.is_finite()));
    }
}
