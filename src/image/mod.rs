//! Images: decoded 8-bit RGBA pixels behind a cheap, shareable handle.
//!
//! Draw an [`Image`] with [`DrawList::image`](crate::DrawList::image) or the UI's `img(..)`;
//! the renderer uploads it on first use and frees the GPU copy once every handle is dropped.
//!
//! Decoding is a slot: [`decode`] handles PNG; apps needing other formats decode themselves
//! (or plug a decoder into the UI) and build the result with [`Image::from_rgba`].

mod inflate;
mod png;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use crate::{Error, Result};

/// Shared RGBA image (sRGB, straight alpha). Cloning is cheap; clones share the pixels.
///
/// The pixels can be replaced with [`update`](Self::update) (e.g. video frames): the renderer
/// re-uploads into the same texture instead of creating a new one.
#[derive(Clone)]
pub struct Image(Arc<ImageData>);

pub(crate) struct ImageData {
    pub id: u64,
    pixels: Mutex<Pixels>,
    generation: AtomicU64,
}

pub(crate) struct Pixels {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl ImageData {
    pub fn pixels(&self) -> MutexGuard<'_, Pixels> {
        self.pixels.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Bumped on every [`Image::update`].
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
}

fn check(width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    if width == 0 || height == 0 || rgba.len() as u64 != u64::from(width) * u64::from(height) * 4 {
        return Err(Error::Image(format!(
            "{width}x{height} RGBA needs {} bytes, got {}",
            u64::from(width) * u64::from(height) * 4,
            rgba.len()
        )));
    }
    Ok(())
}

impl Image {
    /// `rgba` holds `width * height` pixels, row-major, top row first.
    pub fn from_rgba(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self> {
        check(width, height, &rgba)?;
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Ok(Self(Arc::new(ImageData {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            pixels: Mutex::new(Pixels { width, height, rgba }),
            generation: AtomicU64::new(0),
        })))
    }

    /// Replaces the pixels (the size may change). Every clone sees the new pixels.
    pub fn update(&self, width: u32, height: u32, rgba: Vec<u8>) -> Result<()> {
        check(width, height, &rgba)?;
        *self.0.pixels() = Pixels { width, height, rgba };
        self.0.generation.fetch_add(1, Ordering::Release);
        Ok(())
    }

    pub fn width(&self) -> u32 {
        self.0.pixels().width
    }

    pub fn height(&self) -> u32 {
        self.0.pixels().height
    }

    pub fn size(&self) -> (u32, u32) {
        let p = self.0.pixels();
        (p.width, p.height)
    }

    /// Runs `f` on the current RGBA pixels.
    pub fn with_pixels<R>(&self, f: impl FnOnce(&[u8]) -> R) -> R {
        f(&self.0.pixels().rgba)
    }

    /// Process-unique id (GPU cache key).
    pub fn id(&self) -> u64 {
        self.0.id
    }

    pub(crate) fn data(&self) -> &Arc<ImageData> {
        &self.0
    }

    pub(crate) fn downgrade(&self) -> Weak<ImageData> {
        Arc::downgrade(&self.0)
    }
}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (w, h) = self.size();
        write!(f, "Image(#{} {w}x{h})", self.0.id)
    }
}

impl PartialEq for Image {
    fn eq(&self, o: &Self) -> bool {
        self.0.id == o.0.id
    }
}

/// Decodes an encoded image. Built in: PNG.
pub fn decode(bytes: &[u8]) -> Result<Image> {
    if png::is_png(bytes) {
        let (w, h, rgba) = png::decode(bytes).map_err(|e| Error::Image(format!("PNG: {e}")))?;
        return Image::from_rgba(w, h, rgba);
    }
    let kind = if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        "JPEG"
    } else if bytes.starts_with(b"GIF8") {
        "GIF"
    } else if bytes.get(8..12) == Some(b"WEBP") {
        "WebP"
    } else {
        "unknown"
    };
    Err(Error::Image(format!("{kind} format not supported (built in: PNG)")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2x2 RGBA PNG made with Python's zlib: red, green / blue, transparent white.
    fn tiny_png() -> Vec<u8> {
        let rows: &[u8] = &[0, 255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 0, 255, 255, 255, 255, 255, 0];
        let idat = deflate_stored(rows);
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let chunk = |png: &mut Vec<u8>, kind: &[u8], body: &[u8]| {
            png.extend((body.len() as u32).to_be_bytes());
            png.extend(kind);
            png.extend(body);
            png.extend([0; 4]); // CRC unchecked
        };
        chunk(&mut png, b"IHDR", &[0, 0, 0, 2, 0, 0, 0, 2, 8, 6, 0, 0, 0]);
        chunk(&mut png, b"IDAT", &idat);
        chunk(&mut png, b"IEND", &[]);
        png
    }

    fn deflate_stored(data: &[u8]) -> Vec<u8> {
        let mut z = vec![0x78, 0x01, 0x01];
        z.extend((data.len() as u16).to_le_bytes());
        z.extend((!(data.len() as u16)).to_le_bytes());
        z.extend(data);
        let (mut a, mut b) = (1u32, 0u32);
        for &x in data {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        z.extend((b << 16 | a).to_be_bytes());
        z
    }

    #[test]
    fn decodes_tiny_png() {
        let img = decode(&tiny_png()).unwrap();
        assert_eq!((img.width(), img.height()), (2, 2));
        img.with_pixels(|p| assert_eq!(p, &[255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 0]));
    }

    #[test]
    fn rejects_unsupported() {
        assert!(decode(&[0xff, 0xd8, 0xff, 0xe0]).unwrap_err().to_string().contains("JPEG"));
    }

    /// Compares every `x.png` in `$PILOT_TEST_PNG_DIR` against a reference `x.rgba`.
    #[test]
    fn matches_reference_decoder() {
        let Ok(dir) = std::env::var("PILOT_TEST_PNG_DIR") else { return };
        let mut checked = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "png") {
                continue;
            }
            let Ok(reference) = std::fs::read(path.with_extension("rgba")) else { continue };
            let img = decode(&std::fs::read(&path).unwrap()).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert!(img.with_pixels(|p| p == reference), "{}: pixels differ", path.display());
            checked += 1;
        }
        assert!(checked > 0);
    }
}
