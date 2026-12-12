//! GPU copies of [`Image`]s drawn by the app. Uploaded (with mipmaps) the first frame an image
//! appears in a draw list; freed once every `Image` handle is gone and in-flight frames are
//! done with it. Each texture has its own descriptor set (set 1 of the quad pipeline).

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use ash::vk;

use crate::Result;
use crate::draw::{DrawItem, DrawList};
use crate::gpu::{Gpu, MappedBuffer, barrier, generate_mips, layers, range};
use crate::image::ImageData;

const FORMAT: vk::Format = vk::Format::R8G8B8A8_SRGB;
const MAX_TEXTURES: u32 = 1024;

struct GpuTexture {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    set: vk::DescriptorSet,
}

struct Entry {
    texture: GpuTexture,
    image: Weak<ImageData>,
    last_used: u64,
    /// Image generation and size the texture was created/uploaded for.
    generation: u64,
    size: (u32, u32),
}

struct Upload {
    image: vk::Image,
    data: Arc<ImageData>,
    size: (u32, u32),
    mips: u32,
    /// UNDEFINED for new textures; SHADER_READ_ONLY to overwrite one earlier frames may sample.
    from: vk::ImageLayout,
}

pub(crate) struct TextureCache {
    pub set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    sampler: vk::Sampler,
    mipmaps: bool,
    /// 1x1 white, bound for draws that don't sample an image.
    default: GpuTexture,
    entries: HashMap<u64, Entry>,
    /// Created or changed this frame, waiting for their pixels to be copied.
    pending: Vec<Upload>,
    /// Replaced textures, destroyed once frames using them have completed: (last frame, texture).
    retired: Vec<(u64, GpuTexture)>,
    staging: Vec<Option<MappedBuffer>>,
    frames_in_flight: u64,
    full_warned: bool,
}

impl TextureCache {
    pub fn new(gpu: &Gpu, frames_in_flight: usize) -> Result<Self> {
        let device = &gpu.device;
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let set_layout = unsafe {
            device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
        }?;
        let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: MAX_TEXTURES + 1 }];
        let pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                    .max_sets(MAX_TEXTURES + 1)
                    .pool_sizes(&sizes),
                None,
            )
        }?;
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(vk::LOD_CLAMP_NONE),
                None,
            )
        }?;
        let mut cache = Self {
            set_layout,
            pool,
            sampler,
            mipmaps: gpu.can_blit_linear(FORMAT),
            default: GpuTexture {
                image: vk::Image::null(),
                memory: vk::DeviceMemory::null(),
                view: vk::ImageView::null(),
                set: vk::DescriptorSet::null(),
            },
            entries: HashMap::new(),
            pending: Vec::new(),
            retired: Vec::new(),
            staging: (0..frames_in_flight).map(|_| None).collect(),
            frames_in_flight: frames_in_flight as u64,
            full_warned: false,
        };
        let white = crate::image::Image::from_rgba(1, 1, vec![255; 4])?;
        let (default, _) = cache.create(gpu, white.data())?;
        cache.default = default;
        let pending = std::mem::take(&mut cache.pending);
        gpu.one_shot(|cmd| {
            // Staging for the 1x1 default isn't worth a buffer: clear it to white instead.
            for Upload { image, mips, .. } in &pending {
                unsafe {
                    barrier(
                        device,
                        cmd,
                        *image,
                        range(0, *mips),
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    );
                    device.cmd_clear_color_image(
                        cmd,
                        *image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearColorValue { float32: [1.0; 4] },
                        &[range(0, *mips)],
                    );
                    barrier(
                        device,
                        cmd,
                        *image,
                        range(0, *mips),
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    );
                }
            }
        })?;
        Ok(cache)
    }

    /// Creates the image, view and descriptor set, and records the image for upload.
    /// The image is left in TRANSFER_DST once the upload barrier runs.
    fn create(&mut self, gpu: &Gpu, data: &Arc<ImageData>) -> Result<(GpuTexture, (u32, u32))> {
        let device = &gpu.device;
        let (width, height) = {
            let p = data.pixels();
            (p.width, p.height)
        };
        let mips = if self.mipmaps { 32 - width.max(height).leading_zeros() } else { 1 };
        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(FORMAT)
                    .extent(vk::Extent3D { width, height, depth: 1 })
                    .mip_levels(mips)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }?;
        let mut texture =
            GpuTexture { image, memory: vk::DeviceMemory::null(), view: vk::ImageView::null(), set: vk::DescriptorSet::null() };
        let built = (|| -> Result<()> {
            texture.memory = gpu.bind_image_memory(image)?;
            texture.view = unsafe {
                device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(FORMAT)
                        .subresource_range(range(0, mips)),
                    None,
                )
            }?;
            let layouts = [self.set_layout];
            texture.set = unsafe {
                device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pool).set_layouts(&layouts),
                )
            }?[0];
            let info = [vk::DescriptorImageInfo {
                sampler: self.sampler,
                image_view: texture.view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(texture.set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&info);
            unsafe { device.update_descriptor_sets(&[write], &[]) };
            Ok(())
        })();
        if let Err(e) = built {
            unsafe { self.destroy_texture(device, &texture) };
            return Err(e);
        }
        self.pending.push(Upload {
            image,
            data: data.clone(),
            size: (width, height),
            mips,
            from: vk::ImageLayout::UNDEFINED,
        });
        Ok((texture, (width, height)))
    }

    unsafe fn destroy_texture(&self, device: &ash::Device, t: &GpuTexture) {
        unsafe { destroy_texture(device, self.pool, t) }
    }


    /// Frees textures whose images are gone, and creates textures for new images in `list`.
    /// `frame` counts frames; frames before `frame - frames_in_flight + 1` must have completed.
    pub fn prepare(&mut self, gpu: &Gpu, list: &DrawList, frame: u64) {
        let device = &gpu.device;
        let horizon = self.frames_in_flight;
        let dead: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, e)| e.image.strong_count() == 0 && e.last_used + horizon <= frame)
            .map(|(&id, _)| id)
            .collect();
        for id in dead {
            let entry = self.entries.remove(&id).expect("entry");
            unsafe { self.destroy_texture(device, &entry.texture) };
        }
        let (done, keep): (Vec<_>, Vec<_>) =
            std::mem::take(&mut self.retired).into_iter().partition(|(last, _)| last + horizon <= frame);
        self.retired = keep;
        for (_, texture) in done {
            unsafe { self.destroy_texture(device, &texture) };
        }

        // Images drawn directly, and base color textures of drawn meshes.
        let mut images: Vec<&crate::image::Image> = Vec::new();
        for item in list.items() {
            match item {
                DrawItem::Image { image, .. } => images.push(image),
                DrawItem::Mesh { model, mesh, .. } => {
                    for prim in &model.meshes()[*mesh].primitives {
                        let material = prim.material.and_then(|m| model.materials().get(m));
                        images.extend(material.and_then(|m| m.base_color_texture.as_ref()));
                    }
                }
                _ => {}
            }
        }
        for image in images {
            let data = image.data();
            if let Some(entry) = self.entries.get_mut(&image.id()) {
                let generation = data.generation();
                if entry.generation != generation {
                    let size = image.size();
                    if size == entry.size {
                        // Same size: overwrite in place (after earlier frames finish sampling).
                        let mips = if self.mipmaps { 32 - size.0.max(size.1).leading_zeros() } else { 1 };
                        self.pending.push(Upload {
                            image: entry.texture.image,
                            data: data.clone(),
                            size,
                            mips,
                            from: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        });
                        entry.generation = generation;
                    } else {
                        // New size: new texture; the old one retires once in-flight frames are done.
                        let old = self.entries.remove(&image.id()).expect("entry");
                        self.retired.push((old.last_used, old.texture));
                        self.insert(gpu, image, frame);
                        continue;
                    }
                }
                if let Some(entry) = self.entries.get_mut(&image.id()) {
                    entry.last_used = frame;
                }
                continue;
            }
            if self.entries.len() as u32 >= MAX_TEXTURES {
                if !self.full_warned {
                    warn!("more than {MAX_TEXTURES} live images; extra images are not drawn");
                    self.full_warned = true;
                }
                continue;
            }
            self.insert(gpu, image, frame);
        }
    }

    fn insert(&mut self, gpu: &Gpu, image: &crate::image::Image, frame: u64) {
        let generation = image.data().generation();
        match self.create(gpu, image.data()) {
            Ok((texture, size)) => {
                self.entries.insert(
                    image.id(),
                    Entry { texture, image: image.downgrade(), last_used: frame, generation, size },
                );
            }
            Err(e) => warn!("failed to create texture for {image:?}: {e}"),
        }
    }

    /// Records copies of this frame's new images into `cmd` (outside a render pass).
    pub fn record_uploads(&mut self, gpu: &Gpu, cmd: vk::CommandBuffer, slot: usize) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let device = &gpu.device;
        let bytes = |u: &Upload| (u64::from(u.size.0) * u64::from(u.size.1) * 4 + 15) & !15;
        let total: u64 = self.pending.iter().map(bytes).sum();
        let staging = &mut self.staging[slot];
        if staging.as_ref().is_none_or(|b| b.size() < total) {
            if let Some(old) = staging.take() {
                unsafe { old.destroy(device) };
            }
            *staging = Some(gpu.create_mapped_buffer(total, vk::BufferUsageFlags::TRANSFER_SRC)?);
        }
        let staging = staging.as_ref().expect("staging buffer");
        let mut offset = 0u64;
        for upload in std::mem::take(&mut self.pending) {
            let Upload { image, data, size, mips, from } = upload;
            let pixels = data.pixels();
            if (pixels.width, pixels.height) != size {
                // Resized since prepare (another thread): skip; next frame recreates it.
                if from == vk::ImageLayout::UNDEFINED {
                    // A new image must still leave TRANSFER_DST for sampling.
                    unsafe {
                        barrier(device, cmd, image, range(0, mips), from, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                        generate_mips(device, cmd, image, size, mips);
                    }
                }
                continue;
            }
            // SAFETY: sized above; this slot's previous GPU work has completed.
            unsafe {
                staging.write_bytes(offset, &pixels.rgba);
                barrier(device, cmd, image, range(0, mips), from, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(offset)
                    .image_subresource(layers(0))
                    .image_extent(vk::Extent3D { width: size.0, height: size.1, depth: 1 });
                device.cmd_copy_buffer_to_image(cmd, staging.buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
                generate_mips(device, cmd, image, size, mips);
            }
            offset += (u64::from(size.0) * u64::from(size.1) * 4 + 15) & !15;
        }
        Ok(())
    }

    /// Descriptor set for `image_id`, or the white default if it isn't resident.
    pub fn set(&self, image_id: u64) -> Option<vk::DescriptorSet> {
        self.entries.get(&image_id).map(|e| e.texture.set)
    }

    pub fn default_set(&self) -> vk::DescriptorSet {
        self.default.set
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        let device = &gpu.device;
        unsafe {
            for (_, entry) in self.entries.drain() {
                destroy_texture(device, self.pool, &entry.texture);
            }
            for (_, texture) in self.retired.drain(..) {
                destroy_texture(device, self.pool, &texture);
            }
            self.destroy_texture(device, &self.default);
            for buffer in self.staging.iter_mut().filter_map(Option::take) {
                buffer.destroy(device);
            }
            device.destroy_sampler(self.sampler, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

unsafe fn destroy_texture(device: &ash::Device, pool: vk::DescriptorPool, t: &GpuTexture) {
    unsafe {
        if t.set != vk::DescriptorSet::null() {
            let _ = device.free_descriptor_sets(pool, &[t.set]);
        }
        device.destroy_image_view(t.view, None);
        device.destroy_image(t.image, None);
        device.free_memory(t.memory, None);
    }
}
