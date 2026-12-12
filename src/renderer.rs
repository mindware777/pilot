//! OpenXR session + stereo swapchain + per-frame Vulkan command recording.
//!
//! Both eyes live in one 2-layer array swapchain and are rendered in a single
//! multiview render pass.

use std::time::Duration;

use ash::vk::{self, Handle};
use openxr as xr;

use crate::Result;
use crate::atlas::GlyphAtlas;
use crate::textures::TextureCache;
use crate::draw::{DrawList, QuadPipeline};
use crate::gpu::Gpu;
use crate::input::{Input, InputActions};
use crate::mesh::{MeshPipeline, ModelCache};
use crate::math::{Mat4, Pose};

const VIEW_TYPE: xr::ViewConfigurationType = xr::ViewConfigurationType::PRIMARY_STEREO;
const VIEW_COUNT: u32 = 2;
/// Frames the CPU may record ahead of the GPU.
const FRAMES_IN_FLIGHT: usize = 2;
const NEAR: f32 = 0.05;
const FAR: f32 = 100.0;

struct Swapchain {
    handle: xr::Swapchain<xr::Vulkan>,
    extent: vk::Extent2D,
    /// One per swapchain image.
    targets: Vec<Target>,
}

/// Color view of a swapchain image, its own depth buffer, and the framebuffer joining them.
struct Target {
    view: vk::ImageView,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,
    framebuffer: vk::Framebuffer,
}

/// Per-frame information handed to the app.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub input: Input,
    /// When this frame is predicted to be shown (runtime clock). Use differences for animation.
    pub display_time: Duration,
}

pub struct Renderer {
    // Field order is drop order: XR handles first (swapchain/space before the
    // session that owns them), the Vulkan device last.
    swapchain: Swapchain,
    input: InputActions,
    space: xr::Space,
    frame_stream: xr::FrameStream<xr::Vulkan>,
    frame_waiter: xr::FrameWaiter,
    session: xr::Session<xr::Vulkan>,
    blend_mode: xr::EnvironmentBlendMode,
    session_running: bool,
    exit_requested: bool,
    /// Set once the app should quit; `poll_events` then returns `false`.
    exited: bool,
    /// Frame begun by `begin_frame`, awaiting `end_frame`.
    pending: Option<xr::FrameState>,

    render_pass: vk::RenderPass,
    quads: QuadPipeline,
    meshes: MeshPipeline,
    models: ModelCache,
    atlas: GlyphAtlas,
    textures: TextureCache,
    command_pool: vk::CommandPool,
    command_buffers: Vec<vk::CommandBuffer>,
    fences: Vec<vk::Fence>,
    frame_index: usize,
    /// Frames submitted so far.
    frame_count: u64,

    gpu: Gpu,
}

impl Renderer {
    pub fn new(instance: &xr::Instance, system: xr::SystemId) -> Result<Self> {
        let gpu = Gpu::new(instance, system)?;
        let device = &gpu.device;

        let (session, frame_waiter, frame_stream) = unsafe {
            instance.create_session::<xr::Vulkan>(
                system,
                &xr::vulkan::SessionCreateInfo {
                    instance: gpu.instance.handle().as_raw() as _,
                    physical_device: gpu.physical_device.as_raw() as _,
                    device: device.handle().as_raw() as _,
                    queue_family_index: gpu.queue_family,
                    queue_index: 0,
                },
            )
        }?;

        let blend_mode = instance.enumerate_environment_blend_modes(system, VIEW_TYPE)?[0];
        let space = session.create_reference_space(xr::ReferenceSpaceType::LOCAL, xr::Posef::IDENTITY)?;
        let input = InputActions::new(instance, &session)?;

        let format = pick_format(&session.enumerate_swapchain_formats()?);
        let depth_format = pick_depth_format(&gpu)?;
        let render_pass = create_render_pass(device, format, depth_format)?;
        let atlas = GlyphAtlas::new(&gpu, FRAMES_IN_FLIGHT)?;
        let textures = TextureCache::new(&gpu, FRAMES_IN_FLIGHT)?;
        let quads = QuadPipeline::new(&gpu, render_pass, FRAMES_IN_FLIGHT, &atlas, &textures)?;
        let meshes = MeshPipeline::new(&gpu, render_pass, &quads, &textures)?;

        let views = instance.enumerate_view_configuration_views(system, VIEW_TYPE)?;
        let extent = vk::Extent2D {
            width: views[0].recommended_image_rect_width,
            height: views[0].recommended_image_rect_height,
        };
        info!("swapchain: {}x{} x{VIEW_COUNT} views, {format:?}, depth {depth_format:?}", extent.width, extent.height);
        let swapchain = create_swapchain(&session, &gpu, render_pass, format, depth_format, extent)?;

        let command_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.queue_family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }?;
        let command_buffers = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(command_pool)
                    .command_buffer_count(FRAMES_IN_FLIGHT as u32),
            )
        }?;
        let fences = (0..FRAMES_IN_FLIGHT)
            .map(|_| unsafe {
                device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(Self {
            swapchain,
            input,
            space,
            frame_stream,
            frame_waiter,
            session,
            blend_mode,
            session_running: false,
            exit_requested: false,
            exited: false,
            pending: None,
            render_pass,
            quads,
            meshes,
            models: ModelCache::new(FRAMES_IN_FLIGHT),
            atlas,
            textures,
            command_pool,
            command_buffers,
            fences,
            frame_index: 0,
            frame_count: 0,
            gpu,
        })
    }

    /// Asks the runtime to end the session; [`poll_events`](Self::poll_events) returns
    /// `false` once it has (immediately if the session never started).
    pub fn request_exit(&mut self) -> Result<()> {
        if self.exit_requested {
            return Ok(());
        }
        self.exit_requested = true;
        match self.session.request_exit() {
            Ok(()) => Ok(()),
            Err(xr::sys::Result::ERROR_SESSION_NOT_RUNNING) => {
                self.exited = true;
                Ok(())
            }
            Err(e) => Err(e.into()),
        }
    }

    /// Drains OpenXR events and drives the session lifecycle. Returns `false` when the app should quit.
    pub fn poll_events(&mut self, instance: &xr::Instance, buffer: &mut xr::EventDataBuffer) -> Result<bool> {
        while !self.exited {
            let Some(event) = instance.poll_event(buffer)? else { break };
            match event {
                xr::Event::SessionStateChanged(e) => {
                    info!("session state: {:?}", e.state());
                    match e.state() {
                        xr::SessionState::READY => {
                            self.session.begin(VIEW_TYPE)?;
                            self.session_running = true;
                        }
                        xr::SessionState::STOPPING => {
                            self.session.end()?;
                            self.session_running = false;
                        }
                        xr::SessionState::EXITING | xr::SessionState::LOSS_PENDING => self.exited = true,
                        _ => {}
                    }
                }
                xr::Event::InstanceLossPending(_) => self.exited = true,
                xr::Event::EventsLost(e) => warn!("lost {} OpenXR events", e.lost_event_count()),
                _ => {}
            }
        }
        Ok(!self.exited)
    }

    /// Waits for the runtime's next frame slot and samples input for it.
    ///
    /// Returns `None` when there is nothing to draw (session idle, or the runtime
    /// skipped this frame); otherwise [`end_frame`](Self::end_frame) must follow.
    pub fn begin_frame(&mut self) -> Result<Option<Frame>> {
        if !self.session_running {
            std::thread::sleep(Duration::from_millis(100));
            return Ok(None);
        }
        if self.pending.is_some() {
            return Err(crate::Error::Usage("begin_frame called twice without end_frame"));
        }

        let frame_state = self.frame_waiter.wait()?;
        self.frame_stream.begin()?;
        if !frame_state.should_render {
            self.frame_stream.end(frame_state.predicted_display_time, self.blend_mode, &[])?;
            return Ok(None);
        }
        self.pending = Some(frame_state);

        let time = frame_state.predicted_display_time;
        let input = self.input.update(&self.session, &self.space, time)?;
        Ok(Some(Frame {
            input,
            display_time: Duration::from_nanos(time.as_nanos().max(0) as u64),
        }))
    }

    /// Renders `list` to both eyes for the frame started by [`begin_frame`](Self::begin_frame).
    pub fn end_frame(&mut self, list: &DrawList) -> Result<()> {
        let Some(frame_state) = self.pending.take() else {
            return Err(crate::Error::Usage("end_frame called without a successful begin_frame"));
        };

        self.atlas.prepare(list);
        let device = &self.gpu.device;
        let image = self.swapchain.handle.acquire_image()? as usize;
        let fence = self.fences[self.frame_index];
        let cmd = self.command_buffers[self.frame_index];
        unsafe {
            device.wait_for_fences(&[fence], true, u64::MAX)?;
            device.reset_fences(&[fence])?;
            // Frames up to frame_count - FRAMES_IN_FLIGHT are complete now.
            self.textures.prepare(&self.gpu, list, self.frame_count);
            self.models.prepare(&self.gpu, list, self.frame_count);

            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            self.atlas.record_uploads(&self.gpu, cmd, self.frame_index)?;
            self.textures.record_uploads(&self.gpu, cmd, self.frame_index)?;
            device.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(self.render_pass)
                    .framebuffer(self.swapchain.targets[image].framebuffer)
                    .render_area(self.swapchain.extent.into())
                    .clear_values(&[
                        vk::ClearValue { color: vk::ClearColorValue { float32: list.clear } },
                        vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
                    ]),
                vk::SubpassContents::INLINE,
            );
            let extent = self.swapchain.extent;
            device.cmd_set_viewport(
                cmd,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: extent.width as f32,
                    height: extent.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            device.cmd_set_scissor(cmd, 0, &[extent.into()]);
            let views = self.quads.sets[self.frame_index];
            self.meshes.record(device, cmd, list, &self.models, views, &self.textures);
            self.quads.record(device, cmd, self.frame_index, list, &self.atlas, &self.textures);
            device.cmd_end_render_pass(cmd);
            device.end_command_buffer(cmd)?;
        }

        // Locate views as late as possible to minimise latency.
        let (_, views) = self
            .session
            .locate_views(VIEW_TYPE, frame_state.predicted_display_time, &self.space)?;
        let view_proj = |v: &xr::View| Mat4::perspective_xr(v.fov, NEAR, FAR) * Pose::from(v.pose).inverse().to_mat4();
        // The fence wait above guarantees the GPU is done with this frame's uniforms.
        let eye = |v: &xr::View| Pose::from(v.pose).position;
        self.quads.set_views(self.frame_index, [view_proj(&views[0]), view_proj(&views[1])], [eye(&views[0]), eye(&views[1])]);

        self.swapchain.handle.wait_image(xr::Duration::INFINITE)?;
        unsafe {
            device.queue_submit(
                self.gpu.queue,
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                fence,
            )?;
        }
        self.swapchain.handle.release_image()?;

        let rect = xr::Rect2Di {
            offset: xr::Offset2Di { x: 0, y: 0 },
            extent: xr::Extent2Di {
                width: self.swapchain.extent.width as i32,
                height: self.swapchain.extent.height as i32,
            },
        };
        let projection_views: Vec<_> = views
            .iter()
            .enumerate()
            .map(|(i, view)| {
                xr::CompositionLayerProjectionView::new()
                    .pose(view.pose)
                    .fov(view.fov)
                    .sub_image(
                        xr::SwapchainSubImage::new()
                            .swapchain(&self.swapchain.handle)
                            .image_array_index(i as u32)
                            .image_rect(rect),
                    )
            })
            .collect();
        self.frame_stream.end(
            frame_state.predicted_display_time,
            self.blend_mode,
            &[&xr::CompositionLayerProjection::new()
                .space(&self.space)
                .views(&projection_views)],
        )?;

        self.frame_index = (self.frame_index + 1) % FRAMES_IN_FLIGHT;
        self.frame_count += 1;
        Ok(())
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        let device = &self.gpu.device;
        unsafe {
            let _ = device.device_wait_idle();
            for &fence in &self.fences {
                device.destroy_fence(fence, None);
            }
            device.destroy_command_pool(self.command_pool, None);
            self.meshes.destroy(&self.gpu);
            self.models.destroy(&self.gpu);
            self.quads.destroy(&self.gpu);
            self.atlas.destroy(&self.gpu);
            self.textures.destroy(&self.gpu);
            for t in &self.swapchain.targets {
                destroy_target(device, t);
            }
            device.destroy_render_pass(self.render_pass, None);
        }
        // Fields drop next: XR handles, then `gpu` destroys the device and instance.
    }
}

/// Prefer an sRGB 8-bit format so the compositor gets correct gamma; fall back to the runtime's first choice.
fn pick_format(available: &[u32]) -> vk::Format {
    const PREFERRED: [vk::Format; 2] = [vk::Format::R8G8B8A8_SRGB, vk::Format::B8G8R8A8_SRGB];
    PREFERRED
        .into_iter()
        .find(|f| available.contains(&(f.as_raw() as u32)))
        .unwrap_or_else(|| vk::Format::from_raw(available[0] as i32))
}

/// First depth format the GPU can render to.
fn pick_depth_format(gpu: &Gpu) -> Result<vk::Format> {
    [vk::Format::D32_SFLOAT, vk::Format::D24_UNORM_S8_UINT, vk::Format::D16_UNORM]
        .into_iter()
        .find(|&f| {
            let props = unsafe { gpu.instance.get_physical_device_format_properties(gpu.physical_device, f) };
            props.optimal_tiling_features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        })
        .ok_or_else(|| crate::Error::Unsupported("no depth attachment format".into()))
}

fn create_render_pass(device: &ash::Device, format: vk::Format, depth_format: vk::Format) -> Result<vk::RenderPass> {
    let view_mask = (1u32 << VIEW_COUNT) - 1;
    let attachments = [
        vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        vk::AttachmentDescription::default()
            .format(depth_format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
    ];
    let color_ref = [vk::AttachmentReference { attachment: 0, layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL }];
    let depth_ref = vk::AttachmentReference { attachment: 1, layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    let subpasses = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&color_ref)
        .depth_stencil_attachment(&depth_ref)];
    let stages = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
    let dependencies = [vk::SubpassDependency {
        src_subpass: vk::SUBPASS_EXTERNAL,
        dst_subpass: 0,
        src_stage_mask: stages,
        dst_stage_mask: stages,
        src_access_mask: vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        dst_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_WRITE
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
        ..Default::default()
    }];
    let view_masks = [view_mask];
    let mut multiview = vk::RenderPassMultiviewCreateInfo::default()
        .view_masks(&view_masks)
        .correlation_masks(&view_masks);
    let info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses)
        .dependencies(&dependencies)
        .push_next(&mut multiview);
    Ok(unsafe { device.create_render_pass(&info, None) }?)
}

unsafe fn destroy_target(device: &ash::Device, t: &Target) {
    unsafe {
        device.destroy_framebuffer(t.framebuffer, None);
        device.destroy_image_view(t.depth_view, None);
        device.destroy_image(t.depth_image, None);
        device.free_memory(t.depth_memory, None);
        device.destroy_image_view(t.view, None);
    }
}

fn create_swapchain(
    session: &xr::Session<xr::Vulkan>,
    gpu: &Gpu,
    render_pass: vk::RenderPass,
    format: vk::Format,
    depth_format: vk::Format,
    extent: vk::Extent2D,
) -> Result<Swapchain> {
    let device = &gpu.device;
    let handle = session.create_swapchain(&xr::SwapchainCreateInfo {
        create_flags: xr::SwapchainCreateFlags::EMPTY,
        usage_flags: xr::SwapchainUsageFlags::COLOR_ATTACHMENT | xr::SwapchainUsageFlags::SAMPLED,
        format: format.as_raw() as u32,
        sample_count: 1,
        width: extent.width,
        height: extent.height,
        face_count: 1,
        array_size: VIEW_COUNT,
        mip_count: 1,
    })?;

    let mut targets = Vec::new();
    for raw in handle.enumerate_images()? {
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(vk::Image::from_raw(raw))
                    .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: VIEW_COUNT,
                    }),
                None,
            )
        }?;
        let mut t = Target {
            view,
            depth_image: vk::Image::null(),
            depth_memory: vk::DeviceMemory::null(),
            depth_view: vk::ImageView::null(),
            framebuffer: vk::Framebuffer::null(),
        };
        let built = (|| -> Result<()> {
            t.depth_image = unsafe {
                device.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(depth_format)
                        .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
                        .mip_levels(1)
                        .array_layers(VIEW_COUNT)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )
            }?;
            t.depth_memory = gpu.bind_image_memory(t.depth_image)?;
            t.depth_view = unsafe {
                device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(t.depth_image)
                        .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                        .format(depth_format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::DEPTH,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: VIEW_COUNT,
                        }),
                    None,
                )
            }?;
            let attachments = [t.view, t.depth_view];
            t.framebuffer = unsafe {
                device.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(render_pass)
                        .attachments(&attachments)
                        .width(extent.width)
                        .height(extent.height)
                        .layers(1), // multiview addresses the array layers
                    None,
                )
            }?;
            Ok(())
        })();
        if let Err(e) = built {
            unsafe {
                destroy_target(device, &t);
                for t in &targets {
                    destroy_target(device, t);
                }
            }
            return Err(e);
        }
        targets.push(t);
    }
    Ok(Swapchain { handle, extent, targets })
}
