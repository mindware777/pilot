//! Vulkan instance/device creation, routed through XR_KHR_vulkan_enable2 so the
//! runtime can add the extensions it needs and pick the GPU driving the headset.

use std::ffi::{CStr, c_char};

use ash::vk::{self, Handle};
use openxr as xr;

use crate::{Error, Result};

/// Vulkan 1.1: guarantees multiview (one draw renders both eyes).
const VK_API_VERSION: u32 = vk::make_api_version(0, 1, 1, 0);
const VALIDATION_LAYER: &CStr = c"VK_LAYER_KHRONOS_validation";

pub struct Gpu {
    // Kept alive: `instance` and `device` call through function pointers loaded from it.
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
}

impl Gpu {
    pub fn new(xr_instance: &xr::Instance, system: xr::SystemId) -> Result<Self> {
        let reqs = xr_instance.graphics_requirements::<xr::Vulkan>(system)?;
        let wanted = xr::Version::new(1, 1, 0);
        if wanted < reqs.min_api_version_supported || wanted.major() > reqs.max_api_version_supported.major() {
            return Err(Error::Unsupported(format!(
                "runtime needs Vulkan {}..{}.x",
                reqs.min_api_version_supported,
                reqs.max_api_version_supported.major()
            )));
        }

        // SAFETY: the system Vulkan loader is assumed to be spec-conforming.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| Error::Load(format!("Vulkan: {e}")))?;
        #[allow(clippy::missing_transmute_annotations)]
        let get_instance_proc_addr = unsafe { std::mem::transmute(entry.static_fn().get_instance_proc_addr) };

        // --- instance ---
        let layers: Vec<*const c_char> = if cfg!(debug_assertions) && has_layer(&entry, VALIDATION_LAYER) {
            info!("Vulkan validation layer enabled");
            vec![VALIDATION_LAYER.as_ptr()]
        } else {
            Vec::new()
        };
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"pilot")
            .engine_name(c"pilot")
            .api_version(VK_API_VERSION);
        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layers);
        let raw_instance = unsafe {
            xr_instance.create_vulkan_instance(
                system,
                get_instance_proc_addr,
                &instance_info as *const _ as *const _,
            )
        }?
        .map_err(vk::Result::from_raw)?;
        let instance = unsafe { ash::Instance::load(entry.static_fn(), vk::Instance::from_raw(raw_instance as _)) };

        // From here on, destroy the instance if anything fails.
        let finish = || -> Result<_> {
            // SAFETY: `instance` was created through this XR instance and system.
            let physical_device = vk::PhysicalDevice::from_raw(
                unsafe { xr_instance.vulkan_graphics_device(system, instance.handle().as_raw() as _) }? as _,
            );
            let props = unsafe { instance.get_physical_device_properties(physical_device) };
            let name = props.device_name_as_c_str().unwrap_or(c"?").to_string_lossy();
            info!(
                "GPU: {name} (Vulkan {}.{})",
                vk::api_version_major(props.api_version),
                vk::api_version_minor(props.api_version)
            );
            if props.api_version < VK_API_VERSION {
                return Err(Error::Unsupported(format!("{name} lacks Vulkan 1.1")));
            }

            let queue_family = unsafe { instance.get_physical_device_queue_family_properties(physical_device) }
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or_else(|| Error::Unsupported("no graphics queue".into()))? as u32;

            // --- device ---
            let queue_info = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&[1.0])];
            let mut multiview = vk::PhysicalDeviceMultiviewFeatures::default().multiview(true);
            let device_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_info)
                .push_next(&mut multiview);
            let raw_device = unsafe {
                xr_instance.create_vulkan_device(
                    system,
                    get_instance_proc_addr,
                    physical_device.as_raw() as _,
                    &device_info as *const _ as *const _,
                )
            }?
            .map_err(vk::Result::from_raw)?;
            let device = unsafe { ash::Device::load(instance.fp_v1_0(), vk::Device::from_raw(raw_device as _)) };
            let queue = unsafe { device.get_device_queue(queue_family, 0) };
            Ok((physical_device, device, queue, queue_family))
        };

        match finish() {
            Ok((physical_device, device, queue, queue_family)) => Ok(Self {
                _entry: entry,
                instance,
                physical_device,
                device,
                queue,
                queue_family,
            }),
            Err(e) => {
                unsafe { instance.destroy_instance(None) };
                Err(e)
            }
        }
    }
}

/// A host-visible, host-coherent buffer that stays mapped for its whole life.
pub struct MappedBuffer {
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    size: u64,
}

// SAFETY: the mapping is plain memory owned by this buffer; access is synchronised by the renderer.
unsafe impl Send for MappedBuffer {}

impl MappedBuffer {
    /// # Safety
    /// The GPU must not be reading the buffer, and `T` must fit.
    pub unsafe fn write<T>(&self, value: &T) {
        assert!(size_of::<T>() as u64 <= self.size);
        unsafe { std::ptr::copy_nonoverlapping((value as *const T).cast::<u8>(), self.ptr, size_of::<T>()) };
    }

    /// # Safety
    /// The GPU must not be using `offset..offset + bytes.len()`.
    pub unsafe fn write_bytes(&self, offset: u64, bytes: &[u8]) {
        assert!(offset + bytes.len() as u64 <= self.size);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(offset as usize), bytes.len()) };
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// # Safety
    /// The GPU must be done with the buffer.
    pub unsafe fn destroy(self, device: &ash::Device) {
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None); // implicitly unmaps
        }
    }
}

impl Gpu {
    pub fn create_mapped_buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<MappedBuffer> {
        let device = &self.device;
        let buffer = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }?;
        let reqs = unsafe { device.get_buffer_memory_requirements(buffer) };
        let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(type_index) = self.memory_type(reqs.memory_type_bits, wanted) else {
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(Error::Unsupported("no host-visible coherent memory".into()));
        };
        let alloc = || -> Result<_> {
            let memory = unsafe {
                device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(reqs.size)
                        .memory_type_index(type_index),
                    None,
                )
            }?;
            let bound = unsafe { device.bind_buffer_memory(buffer, memory, 0) }
                .and_then(|()| unsafe { device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) });
            match bound {
                Ok(ptr) => Ok((memory, ptr.cast::<u8>())),
                Err(e) => {
                    unsafe { device.free_memory(memory, None) };
                    Err(e.into())
                }
            }
        };
        match alloc() {
            Ok((memory, ptr)) => Ok(MappedBuffer { buffer, memory, ptr, size }),
            Err(e) => {
                unsafe { device.destroy_buffer(buffer, None) };
                Err(e)
            }
        }
    }

    /// Allocates device-local memory for `image` and binds it.
    pub fn bind_image_memory(&self, image: vk::Image) -> Result<vk::DeviceMemory> {
        let device = &self.device;
        let reqs = unsafe { device.get_image_memory_requirements(image) };
        let type_index = self
            .memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|| self.memory_type(reqs.memory_type_bits, vk::MemoryPropertyFlags::empty()))
            .ok_or_else(|| Error::Unsupported("no memory type for image".into()))?;
        let memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(type_index),
                None,
            )
        }?;
        if let Err(e) = unsafe { device.bind_image_memory(image, memory, 0) } {
            unsafe { device.free_memory(memory, None) };
            return Err(e.into());
        }
        Ok(memory)
    }

    /// Records commands with `record`, submits them, and waits until they finish. For setup only.
    pub fn one_shot(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        let device = &self.device;
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(self.queue_family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }?;
        let run = || -> Result<()> {
            let cmd = unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
                )
            }?[0];
            unsafe {
                device.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
            }
            record(cmd);
            unsafe {
                device.end_command_buffer(cmd)?;
                device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], vk::Fence::null())?;
                device.queue_wait_idle(self.queue)?;
            }
            Ok(())
        };
        let result = run();
        unsafe { device.destroy_command_pool(pool, None) };
        result
    }

    fn memory_type(&self, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        let props = unsafe { self.instance.get_physical_device_memory_properties(self.physical_device) };
        (0..props.memory_type_count).find(|&i| {
            type_bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(flags)
        })
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn has_layer(entry: &ash::Entry, name: &CStr) -> bool {
    unsafe { entry.enumerate_instance_layer_properties() }
        .unwrap_or_default()
        .iter()
        .any(|l| l.layer_name_as_c_str() == Ok(name))
}

pub(crate) fn range(base_mip: u32, count: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: base_mip,
        level_count: count,
        base_array_layer: 0,
        layer_count: 1,
    }
}

pub(crate) fn layers(mip: u32) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: mip, base_array_layer: 0, layer_count: 1 }
}

/// Layout transition for sampled images that get written by transfers.
///
/// # Safety
/// `cmd` must be recording, outside a render pass.
pub(crate) unsafe fn barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) {
    let access_stage = |layout| match layout {
        vk::ImageLayout::TRANSFER_DST_OPTIMAL => (vk::AccessFlags::TRANSFER_WRITE, vk::PipelineStageFlags::TRANSFER),
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (vk::AccessFlags::TRANSFER_READ, vk::PipelineStageFlags::TRANSFER),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (vk::AccessFlags::SHADER_READ, vk::PipelineStageFlags::FRAGMENT_SHADER),
        _ => (vk::AccessFlags::empty(), vk::PipelineStageFlags::TOP_OF_PIPE),
    };
    let (src_access, src_stage) = access_stage(old);
    let (dst_access, dst_stage) = access_stage(new);
    let b = vk::ImageMemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .old_layout(old)
        .new_layout(new)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range);
    unsafe { device.cmd_pipeline_barrier(cmd, src_stage, dst_stage, vk::DependencyFlags::empty(), &[], &[], &[b]) };
}

/// With every level in TRANSFER_DST and level 0 freshly written: rebuilds levels 1.. by
/// blitting, and leaves all levels in SHADER_READ_ONLY.
///
/// # Safety
/// `cmd` must be recording, outside a render pass.
pub(crate) unsafe fn generate_mips(device: &ash::Device, cmd: vk::CommandBuffer, image: vk::Image, size: (u32, u32), mips: u32) {
    let dim = |l: u32| vk::Offset3D { x: (size.0 >> l).max(1) as i32, y: (size.1 >> l).max(1) as i32, z: 1 };
    unsafe {
        for level in 1..mips {
            barrier(
                device,
                cmd,
                image,
                range(level - 1, 1),
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            let blit = vk::ImageBlit::default()
                .src_subresource(layers(level - 1))
                .src_offsets([vk::Offset3D::default(), dim(level - 1)])
                .dst_subresource(layers(level))
                .dst_offsets([vk::Offset3D::default(), dim(level)]);
            device.cmd_blit_image(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[blit],
                vk::Filter::LINEAR,
            );
        }
        if mips > 1 {
            barrier(
                device,
                cmd,
                image,
                range(0, mips - 1),
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        }
        barrier(
            device,
            cmd,
            image,
            range(mips - 1, 1),
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
    }
}

impl Gpu {
    /// Whether `format` supports blit + linear filtering (needed to build mipmaps on the GPU).
    pub fn can_blit_linear(&self, format: vk::Format) -> bool {
        let features =
            unsafe { self.instance.get_physical_device_format_properties(self.physical_device, format) }.optimal_tiling_features;
        features.contains(
            vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
        )
    }
}
