//! The element model, after GPUI: a view's `render` builds a fresh element tree every
//! frame; the tree is processed in three phases and then dropped.
//!
//! 1. `measure`  — how big does the element want to be (GPUI: `request_layout`).
//! 2. `prepaint` — final bounds are known: position children, register hitboxes and
//!    click handlers.
//! 3. `paint`    — emit primitives; hover/press state is resolved by now.
//!
//! Most UI is built by composing [`div`](super::div) in plain functions; implement
//! [`Element`] only for custom layout or drawing.

use std::hash::{DefaultHasher, Hash, Hasher};

use super::style::{Color, Style};
use super::{ClickEvent, ElementCx};
use crate::math::Vec2;
use crate::image::Image;
use crate::text::GlyphKey;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Size {
    pub w: f32,
    pub h: f32,
}

/// Axis-aligned rectangle in panel pixels (origin top-left, y down).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub fn contains(&self, p: Vec2) -> bool {
        p.x >= self.x && p.x < self.x + self.w && p.y >= self.y && p.y < self.y + self.h
    }
}

/// Names an element so its state (hover, press) can be tracked across frames.
/// Elements without an explicit id get one from their position in the tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElementId {
    Name(&'static str),
    Index(usize),
}

impl From<&'static str> for ElementId {
    fn from(s: &'static str) -> Self {
        ElementId::Name(s)
    }
}

impl From<usize> for ElementId {
    fn from(i: usize) -> Self {
        ElementId::Index(i)
    }
}

/// An element's id combined with all its ancestors' ids: unique within a panel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GlobalId(pub(crate) u64);

impl GlobalId {
    pub(crate) fn child(self, id: ElementId) -> Self {
        let mut h = DefaultHasher::new();
        self.0.hash(&mut h);
        id.hash(&mut h);
        GlobalId(h.finish())
    }
}

pub trait Element<V: 'static>: 'static {
    /// Explicit id, if any (see [`ElementId`]).
    fn id(&self) -> Option<ElementId> {
        None
    }

    /// Flex properties the parent should honour (grow, auto cross size). `None` behaves as a
    /// fixed box of its measured size.
    fn layout_style(&self) -> Option<&Style> {
        None
    }

    /// Desired size given the space the parent offers.
    fn measure(&mut self, available: Size, cx: &mut ElementCx<V>) -> Size;

    /// Final bounds are known. `cx.id()` is this element's [`GlobalId`].
    fn prepaint(&mut self, bounds: Rect, cx: &mut ElementCx<V>);

    /// Emit primitives with `cx.paint_*`.
    fn paint(&mut self, bounds: Rect, cx: &mut ElementCx<V>);
}

/// A type-erased element.
pub struct AnyElement<V>(Box<dyn Element<V>>);

impl<V: 'static> Element<V> for AnyElement<V> {
    fn id(&self) -> Option<ElementId> {
        self.0.id()
    }
    fn layout_style(&self) -> Option<&Style> {
        self.0.layout_style()
    }
    fn measure(&mut self, available: Size, cx: &mut ElementCx<V>) -> Size {
        self.0.measure(available, cx)
    }
    fn prepaint(&mut self, bounds: Rect, cx: &mut ElementCx<V>) {
        self.0.prepaint(bounds, cx)
    }
    fn paint(&mut self, bounds: Rect, cx: &mut ElementCx<V>) {
        self.0.paint(bounds, cx)
    }
}

pub trait IntoElement<V: 'static>: Sized {
    type Element: Element<V>;

    fn into_element(self) -> Self::Element;

    fn into_any(self) -> AnyElement<V> {
        AnyElement(Box::new(self.into_element()))
    }
}

impl<V: 'static> IntoElement<V> for AnyElement<V> {
    type Element = Self;
    fn into_element(self) -> Self {
        self
    }
    fn into_any(self) -> AnyElement<V> {
        self
    }
}

pub trait ParentElement<V: 'static>: Sized {
    fn extend(&mut self, children: impl IntoIterator<Item = AnyElement<V>>);

    fn child(mut self, child: impl IntoElement<V>) -> Self {
        self.extend([child.into_any()]);
        self
    }

    fn children<E: IntoElement<V>>(mut self, children: impl IntoIterator<Item = E>) -> Self {
        self.extend(children.into_iter().map(IntoElement::into_any));
        self
    }
}

/// A stateful piece of UI shown on a panel. State lives in the implementing struct;
/// `render` describes the UI for the current state, every frame.
pub trait Render: 'static + Sized {
    fn render(&mut self) -> AnyElement<Self>;
}

/// Click handler: gets the view mutably, after the frame's UI has been laid out.
pub type ClickHandler<V> = Box<dyn FnMut(&mut V, &ClickEvent)>;

pub(crate) enum Primitive {
    Quad { rect: Rect, color: Color, corner_radius: f32 },
    Glyph { rect: Rect, key: GlyphKey, color: Color },
    Image { rect: Rect, image: Image, uv: [f32; 4], corner_radius: f32 },
}
