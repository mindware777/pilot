//! `div`: the general-purpose container. A flexbox box with background, rounded corners,
//! hover/active styles and a click handler. Components are plain functions returning a `Div`.

use super::ElementCx;
use super::element::{AnyElement, ClickHandler, Element, ElementId, GlobalId, IntoElement, ParentElement, Rect, Size};
use super::style::{Align, Direction, Justify, Length, Style, StyleRefinement, Styled};
use crate::ui::ClickEvent;

pub fn div<V: 'static>() -> Div<V> {
    Div {
        id: None,
        style: Style::default(),
        hover: None,
        active: None,
        on_click: None,
        children: Vec::new(),
        child_sizes: Vec::new(),
        child_bounds: Vec::new(),
        gid: GlobalId::default(),
    }
}

pub struct Div<V> {
    id: Option<ElementId>,
    style: Style,
    hover: Option<StyleRefinement>,
    active: Option<StyleRefinement>,
    on_click: Option<ClickHandler<V>>,
    children: Vec<AnyElement<V>>,
    // Per-frame layout results.
    child_sizes: Vec<Size>,
    child_bounds: Vec<Rect>,
    gid: GlobalId,
}

impl<V: 'static> Div<V> {
    /// Stable identity across frames. Optional: without it the position in the tree is used,
    /// which breaks if siblings are inserted or removed while the element is pressed.
    pub fn id(mut self, id: impl Into<ElementId>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Style overrides while a pointer is over this element.
    pub fn hover(mut self, f: impl FnOnce(StyleRefinement) -> StyleRefinement) -> Self {
        self.hover = Some(f(StyleRefinement::default()));
        self
    }

    /// Style overrides while this element is being pressed.
    pub fn active(mut self, f: impl FnOnce(StyleRefinement) -> StyleRefinement) -> Self {
        self.active = Some(f(StyleRefinement::default()));
        self
    }

    /// Called when select is pressed and released over this element (same hand).
    pub fn on_click(mut self, handler: impl FnMut(&mut V, &ClickEvent) + 'static) -> Self {
        self.on_click = Some(Box::new(handler));
        self
    }

    fn interactive(&self) -> bool {
        self.on_click.is_some() || self.hover.is_some() || self.active.is_some()
    }
}

impl<V: 'static> Styled for Div<V> {
    fn style(&mut self) -> &mut Style {
        &mut self.style
    }
}

impl<V: 'static> ParentElement<V> for Div<V> {
    fn extend(&mut self, children: impl IntoIterator<Item = AnyElement<V>>) {
        self.children.extend(children);
    }
}

impl<V: 'static> IntoElement<V> for Div<V> {
    type Element = Self;
    fn into_element(self) -> Self {
        self
    }
}

fn resolve(len: Length, available: f32) -> Option<f32> {
    match len {
        Length::Auto => None,
        Length::Px(v) => Some(v),
        Length::Full => Some(available),
    }
}

/// (main, cross) components of a size along `dir`.
fn axes(dir: Direction, s: Size) -> (f32, f32) {
    match dir {
        Direction::Row => (s.w, s.h),
        Direction::Column => (s.h, s.w),
    }
}

impl<V: 'static> Element<V> for Div<V> {
    fn id(&self) -> Option<ElementId> {
        self.id
    }

    fn layout_style(&self) -> Option<&Style> {
        Some(&self.style)
    }

    fn measure(&mut self, available: Size, cx: &mut ElementCx<V>) -> Size {
        let s = &self.style;
        let pad_w = s.padding.left + s.padding.right;
        let pad_h = s.padding.top + s.padding.bottom;
        let fixed_w = resolve(s.width, available.w);
        let fixed_h = resolve(s.height, available.h);
        let inner = Size {
            w: (fixed_w.unwrap_or(available.w) - pad_w).max(0.0),
            h: (fixed_h.unwrap_or(available.h) - pad_h).max(0.0),
        };

        self.child_sizes.clear();
        let (children, sizes) = (&mut self.children, &mut self.child_sizes);
        cx.with_text_style(&self.style, |cx| {
            for child in children.iter_mut() {
                sizes.push(child.measure(inner, cx));
            }
        });

        let dir = self.style.direction;
        let gaps = self.style.gap * self.children.len().saturating_sub(1) as f32;
        let main: f32 = self.child_sizes.iter().map(|&c| axes(dir, c).0).sum::<f32>() + gaps;
        let cross = self.child_sizes.iter().map(|&c| axes(dir, c).1).fold(0.0, f32::max);
        let (content_w, content_h) = match dir {
            Direction::Row => (main, cross),
            Direction::Column => (cross, main),
        };
        Size {
            w: fixed_w.unwrap_or(content_w + pad_w),
            h: fixed_h.unwrap_or(content_h + pad_h),
        }
    }

    fn prepaint(&mut self, bounds: Rect, cx: &mut ElementCx<V>) {
        self.gid = cx.id();
        if self.interactive() {
            // Registered before children so children end up on top.
            cx.insert_hitbox(bounds);
        }
        if let Some(handler) = self.on_click.take() {
            cx.on_click(handler);
        }

        let s = &self.style;
        let dir = s.direction;
        let inner = Rect {
            x: bounds.x + s.padding.left,
            y: bounds.y + s.padding.top,
            w: (bounds.w - s.padding.left - s.padding.right).max(0.0),
            h: (bounds.h - s.padding.top - s.padding.bottom).max(0.0),
        };
        let (main_len, cross_len) = axes(dir, Size { w: inner.w, h: inner.h });

        let n = self.children.len();
        let gaps = s.gap * n.saturating_sub(1) as f32;
        let grows: Vec<f32> = self.children.iter().map(|c| child_style(c).map_or(0.0, |s| s.grow)).collect();
        // Main sizes: `Full` resolves against the final inner size; growing children start
        // from zero (CSS `flex: 1` = basis 0) and share the free space below.
        let mut mains: Vec<f32> = self
            .children
            .iter()
            .zip(&self.child_sizes)
            .zip(&grows)
            .map(|((c, &size), &grow)| {
                let main_length = child_style(c).map(|cs| match dir {
                    Direction::Row => cs.width,
                    Direction::Column => cs.height,
                });
                match main_length {
                    Some(Length::Full) => main_len,
                    _ if grow > 0.0 => 0.0,
                    _ => axes(dir, size).0,
                }
            })
            .collect();
        let mut free = main_len - mains.iter().sum::<f32>() - gaps;

        let total_grow: f32 = grows.iter().sum();
        if total_grow > 0.0 && free > 0.0 {
            for (m, g) in mains.iter_mut().zip(&grows) {
                *m += free * g / total_grow;
            }
            free = 0.0;
        }

        let free = free.max(0.0);
        let (mut offset, between) = match s.justify {
            Justify::Start => (0.0, 0.0),
            Justify::Center => (free * 0.5, 0.0),
            Justify::End => (free, 0.0),
            Justify::Between if n > 1 => (0.0, free / (n - 1) as f32),
            Justify::Between => (0.0, 0.0),
        };

        self.child_bounds.clear();
        for (i, child) in self.children.iter().enumerate() {
            let measured_cross = axes(dir, self.child_sizes[i]).1;
            let cross_length = child_style(child).map(|cs| match dir {
                Direction::Row => cs.height,
                Direction::Column => cs.width,
            });
            let cross_is_auto = cross_length.is_none_or(|l| l == Length::Auto);
            let (cross, cross_offset) = match s.align_items {
                _ if cross_length == Some(Length::Full) => (cross_len, 0.0),
                Align::Stretch if cross_is_auto => (cross_len, 0.0),
                Align::Start | Align::Stretch => (measured_cross, 0.0),
                Align::Center => (measured_cross, (cross_len - measured_cross) * 0.5),
                Align::End => (measured_cross, cross_len - measured_cross),
            };
            let rect = match dir {
                Direction::Row => Rect { x: inner.x + offset, y: inner.y + cross_offset, w: mains[i], h: cross },
                Direction::Column => Rect { x: inner.x + cross_offset, y: inner.y + offset, w: cross, h: mains[i] },
            };
            self.child_bounds.push(rect);
            offset += mains[i] + s.gap + between;
        }

        let (children, bounds) = (&mut self.children, &self.child_bounds);
        cx.with_text_style(&self.style, |cx| {
            for (i, child) in children.iter_mut().enumerate() {
                let rect = bounds[i];
                let local = child.id().unwrap_or(ElementId::Index(i));
                cx.with_id(local, |cx| child.prepaint(rect, cx));
            }
        });
    }

    fn paint(&mut self, bounds: Rect, cx: &mut ElementCx<V>) {
        let mut background = self.style.background;
        let mut radius = self.style.corner_radius;
        let mut apply = |r: &StyleRefinement| {
            background = r.background.or(background);
            radius = r.corner_radius.unwrap_or(radius);
        };
        if let Some(h) = &self.hover
            && cx.is_hovered(self.gid)
        {
            apply(h);
        }
        if let Some(a) = &self.active
            && cx.is_active(self.gid)
        {
            apply(a);
        }
        if let Some(bg) = background {
            cx.paint_quad(bounds, bg, radius);
        }
        let (children, bounds) = (&mut self.children, &self.child_bounds);
        cx.with_text_style(&self.style, |cx| {
            for (child, &rect) in children.iter_mut().zip(bounds) {
                child.paint(rect, cx);
            }
        });
    }
}

fn child_style<V: 'static>(child: &AnyElement<V>) -> Option<&Style> {
    child.layout_style()
}
