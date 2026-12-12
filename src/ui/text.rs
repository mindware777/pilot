//! Text in UI, after GPUI: strings are elements (`div().child("설정")`), size and color are
//! inherited from ancestors (`.text_size(..)`, `.text_color(..)`), and shaped lines are cached
//! across frames (entries unused for a frame are dropped).

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use super::ElementCx;
use super::element::{Element, IntoElement, Primitive, Rect, Size};
use super::style::Color;
use crate::text::{Fonts, GlyphKey, RasterRect, ShapedLine};

/// Glyphs are rasterized at this multiple of their layout size, so they stay crisp when the
/// panel is viewed up close; the atlas mipmaps handle viewing from afar.
const OVERSAMPLE: f32 = 2.0;

/// Inherited text properties.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextStyle {
    /// Font size: pixels per em.
    pub size: f32,
    pub color: Color,
}

impl Default for TextStyle {
    fn default() -> Self {
        Self { size: 16.0, color: Color { r: 1.0, g: 1.0, b: 1.0, a: 1.0 } }
    }
}

/// Fonts plus the shaped-line cache, owned by [`UiState`](super::UiState).
#[derive(Default)]
pub(crate) struct TextSystem {
    pub fonts: Fonts,
    current: HashMap<(Cow<'static, str>, u32), Arc<ShapedLine>>,
    previous: HashMap<(Cow<'static, str>, u32), Arc<ShapedLine>>,
}

impl TextSystem {
    pub fn set_fonts(&mut self, fonts: Fonts) {
        self.fonts = fonts;
        self.current.clear();
        self.previous.clear();
    }

    // Takes the Cow so borrowed (static) strings are keyed without allocating.
    #[allow(clippy::ptr_arg)]
    pub fn shape(&mut self, text: &Cow<'static, str>, size: f32) -> Arc<ShapedLine> {
        let key = (text.clone(), size.to_bits());
        if let Some(line) = self.current.get(&key) {
            return line.clone();
        }
        let line = self.previous.remove(&key).unwrap_or_else(|| Arc::new(self.fonts.shape(text, size)));
        self.current.insert(key, line.clone());
        line
    }

    /// Ends a frame: lines not used this frame are forgotten after the next.
    pub fn finish_frame(&mut self) {
        self.previous = std::mem::take(&mut self.current);
    }
}

/// A single line of text. Created from `&'static str` / `String` children.
pub struct Text {
    text: Cow<'static, str>,
    line: Option<Arc<ShapedLine>>,
}

pub fn text(text: impl Into<Cow<'static, str>>) -> Text {
    Text { text: text.into(), line: None }
}

impl<V: 'static> IntoElement<V> for Text {
    type Element = Self;
    fn into_element(self) -> Self {
        self
    }
}

impl<V: 'static> IntoElement<V> for &'static str {
    type Element = Text;
    fn into_element(self) -> Text {
        text(self)
    }
}

impl<V: 'static> IntoElement<V> for String {
    type Element = Text;
    fn into_element(self) -> Text {
        text(self)
    }
}

impl<V: 'static> Element<V> for Text {
    fn measure(&mut self, _available: Size, cx: &mut ElementCx<V>) -> Size {
        let size = cx.text_style().size;
        let line = cx.text.shape(&self.text, size);
        let measured = Size { w: line.width, h: line.height() };
        self.line = Some(line);
        measured
    }

    fn prepaint(&mut self, _bounds: Rect, _cx: &mut ElementCx<V>) {}

    fn paint(&mut self, bounds: Rect, cx: &mut ElementCx<V>) {
        let Some(line) = &self.line else { return };
        let color = cx.text_style().color;
        let raster_px = line.px * OVERSAMPLE;
        let baseline = bounds.y + line.line_gap * 0.5 + line.ascent;
        for g in &line.glyphs {
            let Some(b) = g.font.font().bounds(g.glyph) else { continue };
            let r = RasterRect::of(b, raster_px);
            let rect = Rect {
                x: bounds.x + g.x + r.x as f32 / OVERSAMPLE,
                y: baseline - r.top as f32 / OVERSAMPLE,
                w: r.w as f32 / OVERSAMPLE,
                h: r.h as f32 / OVERSAMPLE,
            };
            let key = GlyphKey { font: g.font.clone(), glyph: g.glyph, px: raster_px };
            cx.scene.push(Primitive::Glyph { rect, key, color });
        }
    }
}
