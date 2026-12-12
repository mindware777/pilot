//! Panel UI, with the element model borrowed from GPUI.
//!
//! - State lives in plain app structs implementing [`Render`]; `render` rebuilds the element
//!   tree every frame from that state.
//! - Layout is a small flexbox ([`Styled`] builder methods, Tailwind-like).
//! - Elements go through measure → prepaint (hitboxes) → paint (see [`element`]).
//! - Panels place the 2D UI in the 3D world; each hand's aim ray acts as a pointer.
//! - Components (buttons, toggles...) are app-side functions returning a [`Div`].
//!
//! ```no_run
//! use pilot::ui::*;
//!
//! struct Settings { on: bool }
//!
//! impl Render for Settings {
//!     fn render(&mut self) -> AnyElement<Self> {
//!         div().p(24.).bg(rgb(0x1e1e2e)).rounded(16.)
//!             .child(div().id("toggle").size(120., 60.).rounded(30.)
//!                 .bg(if self.on { rgb(0x40a02b) } else { rgb(0x585b70) })
//!                 .on_click(|this: &mut Self, _| this.on = !this.on))
//!             .into_any()
//!     }
//! }
//! ```
//!
//! Per frame: `let mut ui = ui_state.frame(&frame.input); ui.panel(&panel, &mut settings);
//! let hits = ui.finish(&mut draw_list);`

pub mod div;
pub mod element;
pub mod img;
pub mod style;
pub mod text;

use std::collections::HashMap;

pub use div::{Div, div};
pub use element::{AnyElement, Element, ElementId, GlobalId, IntoElement, ParentElement, Rect, Render, Size};
pub use style::{Color, Styled, rgb, rgba};
pub use img::{ImageDecoder, ImageSource, ImageState, Img, ObjectFit, img};
pub use text::{Text, TextStyle, text};

use crate::draw::DrawList;
use crate::input::Input;
use crate::math::{Mat4, Pose, Vec2, Vec3};
use crate::text::Fonts;
use element::{ClickHandler, Primitive};
use style::Style;
use img::ImageLoader;
use std::sync::Arc;
use text::TextSystem;

/// A flat UI surface in the world. Its UI is laid out in logical pixels
/// (origin top-left, y down) and shown at `size` meters, facing the pose's +Z.
#[derive(Clone, Debug)]
pub struct Panel {
    /// Stable name; keys the panel's state across frames.
    pub id: &'static str,
    pub pose: Pose,
    /// Physical size in meters.
    pub size: Vec2,
    /// UI resolution: logical pixels per meter.
    pub pixels_per_meter: f32,
}

impl Panel {
    pub fn new(id: &'static str, pose: Pose, size: Vec2, pixels_per_meter: f32) -> Self {
        Self { id, pose, size, pixels_per_meter }
    }

    pub fn pixel_size(&self) -> Size {
        Size { w: self.size.x * self.pixels_per_meter, h: self.size.y * self.pixels_per_meter }
    }

    /// Where a ray (pointing along `ray`'s -Z) hits the front of the panel, if it does.
    pub fn raycast(&self, ray: &Pose) -> Option<(f32, Vec2, Vec3)> {
        let dir = ray.orientation.rotate(-Vec3::Z);
        let normal = self.pose.orientation.rotate(Vec3::Z);
        let facing = dir.dot(normal);
        if facing >= -1e-6 {
            return None; // parallel, or hitting the back
        }
        let t = (self.pose.position - ray.position).dot(normal) / facing;
        if t < 0.0 {
            return None;
        }
        let point = ray.position + dir * t;
        let local = self.pose.inverse().transform_point(point);
        let (hw, hh) = (self.size.x * 0.5, self.size.y * 0.5);
        if local.x.abs() > hw || local.y.abs() > hh {
            return None;
        }
        let px = self.pixel_size();
        let uv = Vec2::new((local.x / self.size.x + 0.5) * px.w, (0.5 - local.y / self.size.y) * px.h);
        Some((t, uv, point))
    }

    fn rect_to_world(&self, r: Rect) -> (Mat4, Vec2) {
        let px = self.pixel_size();
        let (cx, cy) = (r.x + r.w * 0.5, r.y + r.h * 0.5);
        let local = Vec3::new((cx / px.w - 0.5) * self.size.x, (0.5 - cy / px.h) * self.size.y, 0.0);
        let size = Vec2::new(r.w / self.pixels_per_meter, r.h / self.pixels_per_meter);
        let m = self.pose.to_mat4() * Mat4::from_translation(local) * Mat4::from_scale(Vec3::new(size.x, size.y, 1.0));
        (m, size)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ClickEvent {
    /// [`crate::input::LEFT`] or [`crate::input::RIGHT`].
    pub hand: usize,
}

/// Where a hand's ray landed on UI this frame (use it to shorten the laser, draw a cursor...).
#[derive(Clone, Copy, Debug)]
pub struct PointerHit {
    pub panel: &'static str,
    pub distance: f32,
    pub point: Vec3,
}

/// UI state kept across frames (which element each hand is pressing, fonts, shaped-text
/// cache). Owned by the app.
#[derive(Default)]
pub struct UiState {
    panels: HashMap<&'static str, PanelState>,
    text: TextSystem,
    images: ImageLoader,
}

#[derive(Default)]
struct PanelState {
    active: [Option<GlobalId>; 2],
}

impl UiState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Fonts used for text, in fallback order. Without fonts, text takes no space and draws nothing.
    pub fn set_fonts(&mut self, fonts: Fonts) {
        self.text.set_fonts(fonts);
    }

    /// HTTP client for `img(url)` (e.g. [`Engine::http`](crate::Engine::http)). Without one,
    /// URL images fail.
    pub fn set_http(&mut self, http: Arc<dyn crate::net::Http>) {
        self.images.http = http;
    }

    /// Replaces the decoder for downloaded images (default: [`crate::image::decode`], PNG).
    pub fn set_image_decoder(&mut self, decoder: impl Fn(&[u8]) -> crate::Result<crate::image::Image> + Send + Sync + 'static) {
        self.images.decoder = Arc::new(decoder);
    }

    /// Where loading `url` stands (starts loading it if needed).
    pub fn image_state(&mut self, url: &str) -> ImageState {
        self.images.load(url)
    }

    /// Drops the cached result for `url` so the next `img(url)` fetches it again.
    pub fn forget_image(&mut self, url: &str) {
        self.images.forget(url);
    }

    /// Starts this frame's UI pass. Add panels, then call [`Ui::finish`].
    pub fn frame<'a>(&'a mut self, input: &'a Input) -> Ui<'a> {
        Ui { state: self, input, jobs: Vec::new() }
    }
}

/// One frame's UI pass.
pub struct Ui<'a> {
    state: &'a mut UiState,
    input: &'a Input,
    jobs: Vec<Box<dyn PanelJob + 'a>>,
}

impl<'a> Ui<'a> {
    /// Shows `view` on `panel` this frame.
    pub fn panel<V: Render>(&mut self, panel: &'a Panel, view: &'a mut V) {
        self.jobs.push(Box::new(Job { panel, view }));
    }

    /// Lays out every panel, routes each hand to the nearest panel it points at, runs click
    /// handlers and appends the UI to `list`. Returns each hand's hit, if any.
    pub fn finish(self, list: &mut DrawList) -> [Option<PointerHit>; 2] {
        let mut owner = [None; 2];
        let mut hits = [None; 2];
        for (h, hand) in self.input.hands.iter().enumerate() {
            let Some(aim) = hand.aim else { continue };
            for (i, job) in self.jobs.iter().enumerate() {
                let panel = job.panel();
                if let Some((distance, uv, point)) = panel.raycast(&aim)
                    && hits[h].is_none_or(|best: PointerHit| distance < best.distance)
                {
                    hits[h] = Some(PointerHit { panel: panel.id, distance, point });
                    owner[h] = Some((i, uv));
                }
            }
        }

        for (i, mut job) in self.jobs.into_iter().enumerate() {
            let pointers: [Pointer; 2] = std::array::from_fn(|h| {
                let hand = &self.input.hands[h];
                Pointer {
                    pos: owner[h].filter(|&(o, _)| o == i).map(|(_, uv)| uv),
                    held: hand.select,
                    pressed: hand.select_pressed,
                    released: hand.select_released,
                }
            });
            let state = self.state.panels.entry(job.panel().id).or_default();
            job.run(&pointers, state, &mut self.state.text, &mut self.state.images, list);
        }
        self.state.text.finish_frame();
        hits
    }
}

struct Pointer {
    /// Position on this panel, if this hand points at it.
    pos: Option<Vec2>,
    held: bool,
    pressed: bool,
    released: bool,
}

trait PanelJob {
    fn panel(&self) -> &Panel;
    fn run(
        &mut self,
        pointers: &[Pointer; 2],
        state: &mut PanelState,
        text: &mut TextSystem,
        images: &mut ImageLoader,
        list: &mut DrawList,
    );
}

struct Job<'a, V> {
    panel: &'a Panel,
    view: &'a mut V,
}

impl<V: Render> PanelJob for Job<'_, V> {
    fn panel(&self) -> &Panel {
        self.panel
    }

    fn run(
        &mut self,
        pointers: &[Pointer; 2],
        state: &mut PanelState,
        text: &mut TextSystem,
        images: &mut ImageLoader,
        list: &mut DrawList,
    ) {
        let size = self.panel.pixel_size();
        let bounds = Rect { x: 0.0, y: 0.0, w: size.w, h: size.h };
        let mut root = self.view.render();
        let mut cx = ElementCx::new(std::mem::take(text), std::mem::take(images));

        cx.with_id(ElementId::Name(self.panel.id), |cx| {
            root.measure(size, cx);
            root.prepaint(bounds, cx);
        });
        let clicks = cx.resolve_pointers(pointers, state);
        root.paint(bounds, &mut cx);
        drop(root);
        *text = std::mem::take(&mut cx.text);
        *images = std::mem::take(&mut cx.images);

        let ppm = self.panel.pixels_per_meter;
        for prim in cx.scene.drain(..) {
            match prim {
                Primitive::Quad { rect, color, corner_radius } => {
                    let (transform, size) = self.panel.rect_to_world(rect);
                    list.rounded_quad(transform, size, corner_radius / ppm, color.to_array());
                }
                Primitive::Glyph { rect, key, color } => {
                    let (transform, _) = self.panel.rect_to_world(rect);
                    list.glyph(transform, key, color.to_array());
                }
                Primitive::Image { rect, image, uv, corner_radius } => {
                    let (transform, size) = self.panel.rect_to_world(rect);
                    list.image_region(transform, size, &image, uv, corner_radius / ppm, [1.0; 4]);
                }
            }
        }
        for (target, hand) in clicks {
            for (id, handler) in &mut cx.listeners {
                if *id == target {
                    handler(self.view, &ClickEvent { hand });
                }
            }
        }
    }
}

/// Per-panel, per-frame context handed to elements.
pub struct ElementCx<V> {
    id: GlobalId,
    hitboxes: Vec<(Rect, GlobalId)>,
    listeners: Vec<(GlobalId, ClickHandler<V>)>,
    hovered: [Vec<GlobalId>; 2],
    active: [Option<GlobalId>; 2],
    pub(crate) scene: Vec<Primitive>,
    pub(crate) text: TextSystem,
    pub(crate) images: ImageLoader,
    text_style: TextStyle,
}

impl<V: 'static> ElementCx<V> {
    fn new(text: TextSystem, images: ImageLoader) -> Self {
        Self {
            text,
            images,
            text_style: TextStyle::default(),
            id: GlobalId::default(),
            hitboxes: Vec::new(),
            listeners: Vec::new(),
            hovered: [Vec::new(), Vec::new()],
            active: [None; 2],
            scene: Vec::new(),
        }
    }

    /// The current element's global id (valid in `prepaint`).
    pub fn id(&self) -> GlobalId {
        self.id
    }

    /// Runs `f` with `id` pushed below the current element.
    pub fn with_id<R>(&mut self, id: ElementId, f: impl FnOnce(&mut Self) -> R) -> R {
        let parent = self.id;
        self.id = parent.child(id);
        let r = f(self);
        self.id = parent;
        r
    }

    /// Makes `bounds` hoverable/clickable for the current element. Later hitboxes are on top.
    pub fn insert_hitbox(&mut self, bounds: Rect) {
        self.hitboxes.push((bounds, self.id));
    }

    pub fn on_click(&mut self, handler: ClickHandler<V>) {
        self.listeners.push((self.id, handler));
    }

    /// A pointer is over this element's hitbox (valid in `paint`).
    pub fn is_hovered(&self, id: GlobalId) -> bool {
        self.hovered.iter().any(|h| h.contains(&id))
    }

    /// This element is being pressed (valid in `paint`).
    pub fn is_active(&self, id: GlobalId) -> bool {
        self.active.contains(&Some(id))
    }

    pub fn paint_quad(&mut self, rect: Rect, color: Color, corner_radius: f32) {
        self.scene.push(Primitive::Quad { rect, color, corner_radius });
    }

    /// The inherited text style at the current element.
    pub fn text_style(&self) -> TextStyle {
        self.text_style
    }

    /// Runs `f` with `style`'s text properties layered over the inherited ones.
    pub fn with_text_style<R>(&mut self, style: &Style, f: impl FnOnce(&mut Self) -> R) -> R {
        let saved = self.text_style;
        if let Some(size) = style.text_size {
            self.text_style.size = size;
        }
        if let Some(color) = style.text_color {
            self.text_style.color = color;
        }
        let r = f(self);
        self.text_style = saved;
        r
    }

    /// Hover, press capture and click detection. Returns (clicked element, hand) pairs.
    fn resolve_pointers(&mut self, pointers: &[Pointer; 2], state: &mut PanelState) -> Vec<(GlobalId, usize)> {
        let mut clicks = Vec::new();
        for (h, p) in pointers.iter().enumerate() {
            self.hovered[h] = match p.pos {
                Some(pos) => self.hitboxes.iter().filter(|(r, _)| r.contains(pos)).map(|&(_, id)| id).collect(),
                None => Vec::new(),
            };
            // Press target: topmost hovered element that handles clicks.
            let target = self.hovered[h]
                .iter()
                .rev()
                .find(|id| self.listeners.iter().any(|(l, _)| l == *id))
                .copied();

            if p.pressed {
                state.active[h] = target;
            }
            if p.released {
                if let Some(a) = state.active[h].take()
                    && self.hovered[h].contains(&a)
                {
                    clicks.push((a, h));
                }
            } else if !p.held {
                state.active[h] = None;
            }
            self.active[h] = state.active[h];
        }
        clicks
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{Hand, RIGHT};

    struct View {
        on: bool,
        clicks: u32,
    }

    impl Render for View {
        fn render(&mut self) -> AnyElement<Self> {
            div()
                .size_full()
                .flex_col()
                .items_center()
                .justify_center()
                .child(
                    div().id("toggle").size(40., 20.).bg(rgb(0x00ff00)).on_click(|v: &mut Self, _| {
                        v.on = !v.on;
                        v.clicks += 1;
                    }),
                )
                .into_any()
        }
    }

    // 1 m x 1 m panel, 1 m ahead, 100 px/m -> 100x100 px; the button sits at (30..70, 40..60).
    fn panel() -> Panel {
        Panel::new("test", Pose::from_position(Vec3::new(0.0, 0.0, -1.0)), Vec2::new(1.0, 1.0), 100.0)
    }

    fn input(aim_x: f32, held: bool, pressed: bool, released: bool) -> Input {
        let mut input = Input::default();
        input.hands[RIGHT] = Hand {
            aim: Some(Pose::from_position(Vec3::new(aim_x, 0.0, 0.0))),
            select: held,
            select_pressed: pressed,
            select_released: released,
            ..Default::default()
        };
        input
    }

    fn frame(state: &mut UiState, view: &mut View, input: &Input) -> ([Option<PointerHit>; 2], DrawList) {
        let panel = panel();
        let mut list = DrawList::new([0.0; 4]);
        let mut ui = state.frame(input);
        ui.panel(&panel, view);
        (ui.finish(&mut list), list)
    }

    #[test]
    fn raycast_maps_to_panel_pixels() {
        let (dist, uv, _) = panel().raycast(&Pose::from_position(Vec3::new(0.25, 0.25, 0.0))).unwrap();
        assert!((dist - 1.0).abs() < 1e-5);
        assert!((uv.x - 75.0).abs() < 1e-3 && (uv.y - 25.0).abs() < 1e-3);
        assert!(panel().raycast(&Pose::from_position(Vec3::new(0.0, 0.0, -2.0))).is_none(), "behind the ray");
    }

    #[test]
    fn centered_child_is_laid_out_and_painted() {
        let mut state = UiState::new();
        let mut view = View { on: false, clicks: 0 };
        let (hits, list) = frame(&mut state, &mut view, &input(0.0, false, false, false));
        assert_eq!(hits[RIGHT].map(|h| h.panel), Some("test"));
        let quads: Vec<_> = list.quads().collect();
        assert_eq!(quads.len(), 1);
        // Button center maps back to the panel center in world space.
        let t = quads[0].transform.cols[3];
        assert!(t[0].abs() < 1e-5 && t[1].abs() < 1e-5 && (t[2] + 1.0).abs() < 1e-5);
    }

    #[test]
    fn press_and_release_over_button_clicks_once() {
        let mut state = UiState::new();
        let mut view = View { on: false, clicks: 0 };
        frame(&mut state, &mut view, &input(0.0, true, true, false));
        frame(&mut state, &mut view, &input(0.0, true, false, false));
        assert_eq!(view.clicks, 0, "no click while held");
        frame(&mut state, &mut view, &input(0.0, false, false, true));
        assert!(view.on && view.clicks == 1);
    }

    #[test]
    fn release_off_button_cancels() {
        let mut state = UiState::new();
        let mut view = View { on: false, clicks: 0 };
        frame(&mut state, &mut view, &input(0.0, true, true, false));
        // Ray moves off the button (x = 0.45 m -> 95 px) before releasing.
        frame(&mut state, &mut view, &input(0.45, false, false, true));
        assert_eq!(view.clicks, 0);
    }

    struct Label;

    impl Render for Label {
        fn render(&mut self) -> AnyElement<Self> {
            div().text_size(20.).child(div().text_color(rgb(0xff0000)).child("가 A")).into_any()
        }
    }

    /// Text inherits size/color from ancestors and emits one glyph per inked character.
    /// Needs `PILOT_TEST_FONT` (a static TTF with Hangul); skipped otherwise.
    #[test]
    fn text_inherits_style_and_emits_glyphs() {
        let Ok(path) = std::env::var("PILOT_TEST_FONT") else { return };
        let font = crate::text::FontHandle::ttf(std::fs::read(path).unwrap()).unwrap();
        let mut state = UiState::new();
        state.set_fonts(Fonts::new(vec![font]));
        let panel = panel();
        let mut list = DrawList::new([0.0; 4]);
        let input = Input::default();
        let mut label = Label;
        let mut ui = state.frame(&input);
        ui.panel(&panel, &mut label);
        ui.finish(&mut list);
        let glyphs: Vec<_> = list
            .items()
            .iter()
            .filter_map(|i| match i {
                crate::draw::DrawItem::Glyph { key, color, .. } => Some((key.px, *color)),
                _ => None,
            })
            .collect();
        assert_eq!(glyphs.len(), 2, "space has no ink");
        assert!(glyphs.iter().all(|&(px, c)| px == 40.0 && c == rgb(0xff0000).to_array()));
    }

    struct Split;

    impl Render for Split {
        fn render(&mut self) -> AnyElement<Self> {
            // 100 px wide row: a fixed 30 px column and a flex_1 pane whose child is size_full.
            div()
                .size_full()
                .flex_row()
                .child(div().w(30.).h(10.).bg(rgb(0xff0000)))
                .child(div().flex_1().child(div().size_full().bg(rgb(0x00ff00))))
                .into_any()
        }
    }

    /// `flex_1` takes only the leftover space and `size_full` fills the final (not measured) size.
    #[test]
    fn flex_1_and_full_use_final_sizes() {
        let panel = panel();
        let mut list = DrawList::new([0.0; 4]);
        let input = Input::default();
        let (mut state, mut view) = (UiState::new(), Split);
        let mut ui = state.frame(&input);
        ui.panel(&panel, &mut view);
        ui.finish(&mut list);
        let quads: Vec<_> = list.quads().collect();
        assert_eq!(quads.len(), 2);
        // Green pane: 70 px wide (0.7 m), centered at x = 30 + 35 = 65 px (0.15 m right of center).
        let green = quads[1];
        assert!((green.shape[0] * 2.0 - 0.7).abs() < 1e-4, "width {}", green.shape[0] * 2.0);
        assert!((green.transform.cols[3][0] - 0.15).abs() < 1e-4);
    }
}
