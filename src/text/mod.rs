//! Text, structured like GPUI's text system: a [`Font`] trait is the slot (pilot ships a
//! TrueType implementation, apps may plug their own), [`Fonts`] is a fallback chain the app
//! assembles from its own font files, and lines are shaped into positioned glyphs that the
//! renderer rasterizes into a glyph atlas on demand.
//!
//! Shaping is deliberately simple (character → glyph + advance), which covers Latin, Hangul
//! and CJK. Scripts that need contextual shaping can supply their own layout later.

mod raster;
mod ttf;

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

pub use ttf::TtfFont;

use crate::Result;

/// Vertical metrics as fractions of the em size (multiply by the font size in pixels).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FontMetrics {
    pub ascent: f32,
    /// Negative: below the baseline.
    pub descent: f32,
    pub line_gap: f32,
}

/// Glyph bounding box in em units, y up from the baseline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlyphBounds {
    pub x_min: f32,
    pub y_min: f32,
    pub x_max: f32,
    pub y_max: f32,
}

/// Pixel rectangle a glyph is rasterized into, relative to the pen position on the baseline:
/// columns `x..x+w`, rows from `top` (pixels above the baseline) downward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasterRect {
    pub x: i32,
    pub top: i32,
    pub w: u32,
    pub h: u32,
}

impl RasterRect {
    /// The rect a glyph with `bounds` occupies at `px`, with a 1 px antialiasing margin.
    /// Layout and rasterization both use this so they always agree.
    pub fn of(bounds: GlyphBounds, px: f32) -> Self {
        let x0 = (bounds.x_min * px).floor() as i32 - 1;
        let x1 = (bounds.x_max * px).ceil() as i32 + 1;
        let top = (bounds.y_max * px).ceil() as i32 + 1;
        let bottom = (bounds.y_min * px).floor() as i32 - 1;
        Self { x: x0, top, w: (x1 - x0).max(1) as u32, h: (top - bottom).max(1) as u32 }
    }
}

/// The font slot. Implement it to use another font format or rasterizer.
pub trait Font: Send + Sync + 'static {
    fn metrics(&self) -> FontMetrics;
    /// Glyph for `ch`, or `None` if this font lacks it (so a fallback can be tried).
    fn glyph_index(&self, ch: char) -> Option<u16>;
    /// Horizontal advance in em units.
    fn advance(&self, glyph: u16) -> f32;
    /// Ink bounds in em units; `None` for blank glyphs (e.g. space).
    fn bounds(&self, glyph: u16) -> Option<GlyphBounds>;
    /// 8-bit coverage, `rect.w * rect.h` bytes, row-major, top row first.
    fn rasterize(&self, glyph: u16, px: f32, rect: RasterRect) -> Vec<u8>;
}

/// A shared font with a process-unique id (used as the glyph-cache key).
#[derive(Clone)]
pub struct FontHandle {
    id: u32,
    font: Arc<dyn Font>,
}

impl FontHandle {
    pub fn new(font: impl Font) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(1);
        Self { id: NEXT.fetch_add(1, Ordering::Relaxed), font: Arc::new(font) }
    }

    /// Parses a TrueType file with pilot's built-in reader.
    pub fn ttf(bytes: Vec<u8>) -> Result<Self> {
        Ok(Self::new(TtfFont::from_bytes(bytes)?))
    }

    pub fn id(&self) -> u32 {
        self.id
    }

    pub fn font(&self) -> &dyn Font {
        &*self.font
    }
}

impl std::fmt::Debug for FontHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FontHandle({})", self.id)
    }
}

impl PartialEq for FontHandle {
    fn eq(&self, o: &Self) -> bool {
        self.id == o.id
    }
}

/// Fallback chain: each character uses the first font that has it.
/// The first font also provides line metrics and the missing-glyph box.
#[derive(Clone, Debug, Default)]
pub struct Fonts {
    chain: Vec<FontHandle>,
}

impl Fonts {
    pub fn new(chain: Vec<FontHandle>) -> Self {
        Self { chain }
    }

    pub fn is_empty(&self) -> bool {
        self.chain.is_empty()
    }

    fn resolve(&self, ch: char) -> Option<(&FontHandle, u16)> {
        self.chain
            .iter()
            .find_map(|f| f.font.glyph_index(ch).map(|g| (f, g)))
            .or_else(|| self.chain.first().map(|f| (f, 0)))
    }

    /// Lays out one line of text at `px` pixels per em.
    pub fn shape(&self, text: &str, px: f32) -> ShapedLine {
        let metrics = self.chain.first().map(|f| f.font.metrics()).unwrap_or_default();
        let mut glyphs = Vec::new();
        let mut x = 0.0;
        for ch in text.chars() {
            if ch.is_control() {
                continue;
            }
            let Some((font, glyph)) = self.resolve(ch) else { break };
            glyphs.push(ShapedGlyph { font: font.clone(), glyph, x });
            x += font.font.advance(glyph) * px;
        }
        ShapedLine {
            glyphs,
            width: x,
            ascent: metrics.ascent * px,
            descent: -metrics.descent * px,
            line_gap: metrics.line_gap * px,
            px,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ShapedGlyph {
    pub font: FontHandle,
    pub glyph: u16,
    /// Pen x position from the line start, in pixels.
    pub x: f32,
}

/// A laid-out line. All lengths in pixels.
#[derive(Clone, Debug)]
pub struct ShapedLine {
    pub glyphs: Vec<ShapedGlyph>,
    pub width: f32,
    /// Above the baseline.
    pub ascent: f32,
    /// Below the baseline (positive).
    pub descent: f32,
    pub line_gap: f32,
    pub px: f32,
}

impl ShapedLine {
    pub fn height(&self) -> f32 {
        self.ascent + self.descent + self.line_gap
    }
}

/// Identifies one rasterized glyph image.
#[derive(Clone, Debug, PartialEq)]
pub struct GlyphKey {
    pub font: FontHandle,
    pub glyph: u16,
    /// Raster size in pixels per em.
    pub px: f32,
}

impl GlyphKey {
    pub(crate) fn hash_key(&self) -> (u32, u16, u32) {
        (self.font.id, self.glyph, self.px.to_bits())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Uses a real font if `PILOT_TEST_FONT` points at a static TTF; skipped otherwise.
    fn test_font() -> Option<FontHandle> {
        let path = std::env::var("PILOT_TEST_FONT").ok()?;
        Some(FontHandle::ttf(std::fs::read(path).ok()?).expect("parse test font"))
    }

    fn render_ascii(font: &FontHandle, ch: char, px: f32) -> (RasterRect, Vec<u8>) {
        let f = font.font();
        let g = f.glyph_index(ch).unwrap_or_else(|| panic!("glyph for {ch}"));
        let rect = RasterRect::of(f.bounds(g).unwrap(), px);
        (rect, f.rasterize(g, px, rect))
    }

    #[test]
    fn rasterizes_latin_and_hangul() {
        let Some(font) = test_font() else { return };
        for ch in ['A', 'g', '가', '힣', '中'] {
            let (rect, cov) = render_ascii(&font, ch, 32.0);
            assert_eq!(cov.len(), (rect.w * rect.h) as usize);
            let ink = cov.iter().filter(|&&c| c > 128).count();
            assert!(ink > 20, "{ch}: too little ink ({ink})");
            // Margin columns must be empty: the outline fits its RasterRect.
            for row in 0..rect.h as usize {
                assert!(cov[row * rect.w as usize] < 8, "{ch}: ink in left margin");
            }
            if std::env::var("PILOT_TEST_DUMP").is_ok() {
                println!("{ch} {rect:?}");
                for row in cov.chunks(rect.w as usize) {
                    let line: String = row.iter().map(|&c| if c > 170 { '#' } else if c > 60 { '+' } else { '.' }).collect();
                    println!("{line}");
                }
            }
        }
        let line = Fonts::new(vec![font]).shape("Hi 가나", 32.0);
        assert_eq!(line.glyphs.len(), 5);
        assert!(line.width > 60.0 && line.ascent > 20.0 && line.descent > 0.0);
    }
}
