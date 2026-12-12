//! Glyph atlas: one 8-bit coverage texture with mipmaps. Glyphs are rasterized on first use,
//! packed on shelves, uploaded through a per-frame staging buffer, and the mip chain is
//! regenerated after each upload so text stays smooth at any viewing distance.

use std::collections::HashMap;

use ash::vk;

use crate::Result;
use crate::draw::{DrawItem, DrawList};
use crate::gpu::{Gpu, MappedBuffer, barrier, generate_mips, layers, range};
use crate::text::{GlyphKey, RasterRect};

const SIZE: u32 = 2048;
const FORMAT: vk::Format = vk::Format::R8_UNORM;
/// Gap around each glyph so mip levels don't bleed into neighbours (8 px ⇒ clean to level 3).
const PAD: u32 = 8;
const MAX_MIPS: u32 = 4;

pub(crate) struct GlyphAtlas {
    image: vk::Image,
    memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub sampler: vk::Sampler,
    mips: u32,
    /// UV rect per glyph; `None` for blank glyphs or when the atlas is full.
    entries: HashMap<(u32, u16, u32), Option<[f32; 4]>>,
    cursor: (u32, u32),
    row_height: u32,
    full_warned: bool,
    pending: Vec<(vk::Offset3D, vk::Extent3D, Vec<u8>)>,
    staging: Vec<Option<MappedBuffer>>,
}

impl GlyphAtlas {
    pub fn new(gpu: &Gpu, frames: usize) -> Result<Self> {
        let device = &gpu.device;
        let mips = if gpu.can_blit_linear(FORMAT) { MAX_MIPS } else { 1 };

        let image = unsafe {
            device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(FORMAT)
                    .extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 })
                    .mip_levels(mips)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }?;
        let memory = gpu.bind_image_memory(image)?;
        let view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(FORMAT)
                    .subresource_range(range(0, mips)),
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
                    .max_lod(mips as f32),
                None,
            )
        }?;

        // Start fully transparent and ready for sampling.
        gpu.one_shot(|cmd| unsafe {
            barrier(device, cmd, image, range(0, mips), vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            device.cmd_clear_color_image(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk::ClearColorValue { float32: [0.0; 4] },
                &[range(0, mips)],
            );
            barrier(
                device,
                cmd,
                image,
                range(0, mips),
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        })?;
        info!("glyph atlas: {SIZE}x{SIZE}, {mips} mip levels");

        Ok(Self {
            image,
            memory,
            view,
            sampler,
            mips,
            entries: HashMap::new(),
            cursor: (PAD, PAD),
            row_height: 0,
            full_warned: false,
            pending: Vec::new(),
            staging: (0..frames).map(|_| None).collect(),
        })
    }

    pub fn uv(&self, key: &GlyphKey) -> Option<[f32; 4]> {
        self.entries.get(&key.hash_key()).copied().flatten()
    }

    /// Rasterizes glyphs in `list` that aren't in the atlas yet.
    pub fn prepare(&mut self, list: &DrawList) {
        for item in list.items() {
            let DrawItem::Glyph { key, .. } = item else { continue };
            let k = key.hash_key();
            if self.entries.contains_key(&k) {
                continue;
            }
            let entry = self.add(key);
            self.entries.insert(k, entry);
        }
    }

    fn add(&mut self, key: &GlyphKey) -> Option<[f32; 4]> {
        let font = key.font.font();
        let rect = RasterRect::of(font.bounds(key.glyph)?, key.px);
        let (w, h) = (rect.w, rect.h);
        if self.cursor.0 + w + PAD > SIZE {
            self.cursor = (PAD, self.cursor.1 + self.row_height + PAD);
            self.row_height = 0;
        }
        if self.cursor.1 + h + PAD > SIZE {
            if !self.full_warned {
                warn!("glyph atlas full; some text will not render");
                self.full_warned = true;
            }
            return None;
        }
        let (x, y) = self.cursor;
        self.cursor.0 += w + PAD;
        self.row_height = self.row_height.max(h);

        let pixels = font.rasterize(key.glyph, key.px, rect);
        self.pending.push((
            vk::Offset3D { x: x as i32, y: y as i32, z: 0 },
            vk::Extent3D { width: w, height: h, depth: 1 },
            pixels,
        ));
        let s = SIZE as f32;
        Some([x as f32 / s, y as f32 / s, (x + w) as f32 / s, (y + h) as f32 / s])
    }

    /// Records uploads of pending glyphs (and mip regeneration) into `cmd`, outside any
    /// render pass. `frame`'s previous submission must have completed.
    pub fn record_uploads(&mut self, gpu: &Gpu, cmd: vk::CommandBuffer, frame: usize) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let device = &gpu.device;
        let total: u64 = self.pending.iter().map(|(_, _, p)| (p.len() as u64 + 3) & !3).sum();
        let staging = &mut self.staging[frame];
        if staging.as_ref().is_none_or(|b| b.size() < total) {
            if let Some(old) = staging.take() {
                unsafe { old.destroy(device) };
            }
            *staging = Some(gpu.create_mapped_buffer(total.max(1 << 20), vk::BufferUsageFlags::TRANSFER_SRC)?);
        }
        let staging = staging.as_ref().expect("staging buffer");

        let mut regions = Vec::with_capacity(self.pending.len());
        let mut offset = 0u64;
        for (origin, extent, pixels) in self.pending.drain(..) {
            // SAFETY: the buffer is big enough and this frame's GPU work has finished.
            unsafe { staging.write_bytes(offset, &pixels) };
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(offset)
                    .image_subresource(layers(0))
                    .image_offset(origin)
                    .image_extent(extent),
            );
            offset += (pixels.len() as u64 + 3) & !3;
        }

        let image = self.image;
        let mips = self.mips;
        unsafe {
            barrier(
                device,
                cmd,
                image,
                range(0, mips),
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            device.cmd_copy_buffer_to_image(cmd, staging.buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions);
            generate_mips(device, cmd, image, (SIZE, SIZE), mips);
        }
        Ok(())
    }

    pub fn destroy(&mut self, gpu: &Gpu) {
        let device = &gpu.device;
        unsafe {
            for buffer in self.staging.iter_mut().filter_map(Option::take) {
                buffer.destroy(device);
            }
            device.destroy_sampler(self.sampler, None);
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}
