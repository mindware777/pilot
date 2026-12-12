//! Styling: a small flexbox subset plus visuals, set through Tailwind-like builder methods
//! (borrowed from GPUI's `Styled`). Units are panel logical pixels.

/// Linear RGBA color (what the renderer expects).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Color {
    pub const TRANSPARENT: Self = Self::linear(0.0, 0.0, 0.0, 0.0);
    pub const WHITE: Self = Self::linear(1.0, 1.0, 1.0, 1.0);
    pub const BLACK: Self = Self::linear(0.0, 0.0, 0.0, 1.0);

    pub const fn linear(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    pub fn alpha(self, a: f32) -> Self {
        Self { a, ..self }
    }

    pub fn to_array(self) -> [f32; 4] {
        [self.r, self.g, self.b, self.a]
    }
}

fn srgb_to_linear(c: u32) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// Color from an sRGB hex value as written in design tools, e.g. `rgb(0x1e1e2e)`.
pub fn rgb(hex: u32) -> Color {
    rgba((hex << 8) | 0xff)
}

/// Color from an sRGB hex value with alpha, e.g. `rgba(0x1e1e2e80)`.
pub fn rgba(hex: u32) -> Color {
    Color {
        r: srgb_to_linear((hex >> 24) & 0xff),
        g: srgb_to_linear((hex >> 16) & 0xff),
        b: srgb_to_linear((hex >> 8) & 0xff),
        a: (hex & 0xff) as f32 / 255.0,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Length {
    /// Size to content.
    #[default]
    Auto,
    Px(f32),
    /// The parent's full inner size along that axis.
    Full,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Direction {
    #[default]
    Row,
    Column,
}

/// Cross-axis alignment of children (`align-items`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Align {
    Start,
    Center,
    End,
    #[default]
    Stretch,
}

/// Main-axis distribution of children (`justify-content`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Justify {
    #[default]
    Start,
    Center,
    End,
    Between,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Edges {
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub left: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Style {
    pub direction: Direction,
    pub gap: f32,
    pub padding: Edges,
    pub width: Length,
    pub height: Length,
    /// Share of leftover main-axis space this element takes (`flex-grow`).
    pub grow: f32,
    pub align_items: Align,
    pub justify: Justify,
    pub background: Option<Color>,
    pub corner_radius: f32,
    /// Inherited by descendants when set.
    pub text_size: Option<f32>,
    /// Inherited by descendants when set.
    pub text_color: Option<Color>,
}

/// Visual overrides applied while hovered / pressed (GPUI's `.hover(|s| ..)`).
#[derive(Clone, Debug, Default)]
pub struct StyleRefinement {
    pub background: Option<Color>,
    pub corner_radius: Option<f32>,
}

impl StyleRefinement {
    pub fn bg(mut self, color: Color) -> Self {
        self.background = Some(color);
        self
    }

    pub fn rounded(mut self, radius: f32) -> Self {
        self.corner_radius = Some(radius);
        self
    }
}

/// Builder methods shared by every styleable element.
pub trait Styled: Sized {
    fn style(&mut self) -> &mut Style;

    // --- layout ---
    fn flex_row(mut self) -> Self {
        self.style().direction = Direction::Row;
        self
    }
    fn flex_col(mut self) -> Self {
        self.style().direction = Direction::Column;
        self
    }
    fn gap(mut self, gap: f32) -> Self {
        self.style().gap = gap;
        self
    }
    fn p(mut self, v: f32) -> Self {
        self.style().padding = Edges { top: v, right: v, bottom: v, left: v };
        self
    }
    fn px(mut self, v: f32) -> Self {
        let p = &mut self.style().padding;
        p.left = v;
        p.right = v;
        self
    }
    fn py(mut self, v: f32) -> Self {
        let p = &mut self.style().padding;
        p.top = v;
        p.bottom = v;
        self
    }
    fn w(mut self, v: f32) -> Self {
        self.style().width = Length::Px(v);
        self
    }
    fn h(mut self, v: f32) -> Self {
        self.style().height = Length::Px(v);
        self
    }
    fn size(self, w: f32, h: f32) -> Self {
        self.w(w).h(h)
    }
    fn w_full(mut self) -> Self {
        self.style().width = Length::Full;
        self
    }
    fn h_full(mut self) -> Self {
        self.style().height = Length::Full;
        self
    }
    fn size_full(self) -> Self {
        self.w_full().h_full()
    }
    /// Take leftover main-axis space (`flex: 1`).
    fn flex_1(self) -> Self {
        self.grow(1.0)
    }
    fn grow(mut self, factor: f32) -> Self {
        self.style().grow = factor;
        self
    }
    fn items_start(mut self) -> Self {
        self.style().align_items = Align::Start;
        self
    }
    fn items_center(mut self) -> Self {
        self.style().align_items = Align::Center;
        self
    }
    fn items_end(mut self) -> Self {
        self.style().align_items = Align::End;
        self
    }
    fn justify_start(mut self) -> Self {
        self.style().justify = Justify::Start;
        self
    }
    fn justify_center(mut self) -> Self {
        self.style().justify = Justify::Center;
        self
    }
    fn justify_end(mut self) -> Self {
        self.style().justify = Justify::End;
        self
    }
    fn justify_between(mut self) -> Self {
        self.style().justify = Justify::Between;
        self
    }

    // --- visuals ---
    fn bg(mut self, color: Color) -> Self {
        self.style().background = Some(color);
        self
    }
    fn rounded(mut self, radius: f32) -> Self {
        self.style().corner_radius = radius;
        self
    }

    // --- text (inherited) ---
    fn text_size(mut self, px: f32) -> Self {
        self.style().text_size = Some(px);
        self
    }
    fn text_color(mut self, color: Color) -> Self {
        self.style().text_color = Some(color);
        self
    }
}
