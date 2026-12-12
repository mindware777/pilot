//! `img(..)`: images in UI, after GPUI. A URL source is fetched and decoded in the background
//! by the [`UiState`](super::UiState)'s image loader (cached by URL); until then the element
//! shows its `with_loading` placeholder, or `with_fallback` if loading failed.
//!
//! ```no_run
//! # use pilot::ui::*;
//! # struct V;
//! # fn f() -> Img<V> {
//! img("https://example.com/cat.png")
//!     .size(400., 300.)
//!     .rounded(16.)
//!     .object_fit(ObjectFit::Cover)
//!     .with_loading(|| div().size_full().bg(rgb(0x313244)).into_any())
//!     .with_fallback(|err| div().child(format!("failed: {err}")).into_any())
//! # }
//! ```

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use super::ElementCx;
use super::element::{AnyElement, Element, ElementId, IntoElement, Primitive, Rect, Size};
use super::style::{Length, Style, Styled};
use crate::image::Image;
use crate::net::{Http, NoHttp, Request};
use crate::task::{self, Task};

/// Largest image download accepted, in bytes.
const MAX_DOWNLOAD: usize = 64 << 20;

pub enum ImageSource {
    /// `http://` or `https://` URL, loaded through the UI's HTTP client.
    Url(Cow<'static, str>),
    /// Pixels the app already has.
    Image(Image),
}

impl From<&'static str> for ImageSource {
    fn from(s: &'static str) -> Self {
        ImageSource::Url(s.into())
    }
}
impl From<String> for ImageSource {
    fn from(s: String) -> Self {
        ImageSource::Url(s.into())
    }
}
impl From<Image> for ImageSource {
    fn from(i: Image) -> Self {
        ImageSource::Image(i)
    }
}
impl From<&Image> for ImageSource {
    fn from(i: &Image) -> Self {
        ImageSource::Image(i.clone())
    }
}

/// How an image fills its element's bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ObjectFit {
    /// Stretch to the bounds.
    Fill,
    /// Whole image visible, aspect kept (letterboxed).
    #[default]
    Contain,
    /// Bounds fully covered, aspect kept (cropped).
    Cover,
}

/// Decodes downloaded bytes. The default is [`crate::image::decode`] (PNG).
pub type ImageDecoder = Arc<dyn Fn(&[u8]) -> crate::Result<Image> + Send + Sync>;

/// State of a URL in the loader.
#[derive(Clone, Debug)]
pub enum ImageState {
    Loading,
    Ready(Image),
    Failed(String),
}

enum Entry {
    Loading(Task<crate::Result<Image>>),
    Ready(Image),
    Failed(String),
}

/// Background loading + cache of URL images, owned by [`UiState`](super::UiState).
pub(crate) struct ImageLoader {
    pub http: Arc<dyn Http>,
    pub decoder: ImageDecoder,
    entries: HashMap<String, Entry>,
}

impl Default for ImageLoader {
    fn default() -> Self {
        Self { http: Arc::new(NoHttp), decoder: Arc::new(crate::image::decode), entries: HashMap::new() }
    }
}

impl ImageLoader {
    /// Current state of `url`, starting a download on first request.
    pub fn load(&mut self, url: &str) -> ImageState {
        let entry = self.entries.entry(url.to_string()).or_insert_with(|| {
            let (http, decoder, url) = (self.http.clone(), self.decoder.clone(), url.to_string());
            Entry::Loading(task::spawn(move || {
                let bytes = http.send(&Request::get(&url))?.bytes(MAX_DOWNLOAD)?;
                decoder(&bytes)
            }))
        });
        if let Entry::Loading(t) = entry {
            match t.poll() {
                Some(Ok(image)) => *entry = Entry::Ready(image),
                Some(Err(e)) => {
                    warn!("image {url}: {e}");
                    *entry = Entry::Failed(e.to_string());
                }
                None if t.is_finished() => *entry = Entry::Failed("loader panicked".into()),
                None => {}
            }
        }
        match entry {
            Entry::Loading(_) => ImageState::Loading,
            Entry::Ready(i) => ImageState::Ready(i.clone()),
            Entry::Failed(e) => ImageState::Failed(e.clone()),
        }
    }

    pub fn forget(&mut self, url: &str) {
        self.entries.remove(url);
    }
}

type Placeholder<V> = Box<dyn FnOnce() -> AnyElement<V>>;
type Fallback<V> = Box<dyn FnOnce(&str) -> AnyElement<V>>;

pub struct Img<V> {
    source: ImageSource,
    style: Style,
    fit: ObjectFit,
    loading: Option<Placeholder<V>>,
    fallback: Option<Fallback<V>>,
    // Per-frame state.
    image: Option<Image>,
    child: Option<AnyElement<V>>,
}

pub fn img<V: 'static>(source: impl Into<ImageSource>) -> Img<V> {
    Img {
        source: source.into(),
        style: Style::default(),
        fit: ObjectFit::default(),
        loading: None,
        fallback: None,
        image: None,
        child: None,
    }
}

impl<V: 'static> Img<V> {
    pub fn object_fit(mut self, fit: ObjectFit) -> Self {
        self.fit = fit;
        self
    }

    /// Shown (in the image's bounds) while a URL is loading.
    pub fn with_loading(mut self, f: impl FnOnce() -> AnyElement<V> + 'static) -> Self {
        self.loading = Some(Box::new(f));
        self
    }

    /// Shown if loading failed; gets the error message.
    pub fn with_fallback(mut self, f: impl FnOnce(&str) -> AnyElement<V> + 'static) -> Self {
        self.fallback = Some(Box::new(f));
        self
    }
}

impl<V: 'static> Styled for Img<V> {
    fn style(&mut self) -> &mut Style {
        &mut self.style
    }
}

impl<V: 'static> IntoElement<V> for Img<V> {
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

impl<V: 'static> Element<V> for Img<V> {
    fn layout_style(&self) -> Option<&Style> {
        Some(&self.style)
    }

    fn measure(&mut self, available: Size, cx: &mut ElementCx<V>) -> Size {
        let state = match &self.source {
            ImageSource::Image(i) => ImageState::Ready(i.clone()),
            ImageSource::Url(url) => cx.images.load(url),
        };
        let fixed_w = resolve(self.style.width, available.w);
        let fixed_h = resolve(self.style.height, available.h);
        self.image = None;
        self.child = None;
        match state {
            ImageState::Ready(image) => {
                let (w, h) = image.size();
                let (iw, ih) = (w as f32, h as f32);
                self.image = Some(image);
                match (fixed_w, fixed_h) {
                    (Some(w), Some(h)) => Size { w, h },
                    (Some(w), None) => Size { w, h: w * ih / iw },
                    (None, Some(h)) => Size { w: h * iw / ih, h },
                    (None, None) => Size { w: iw, h: ih },
                }
            }
            ImageState::Loading => {
                let child = self.loading.take().map(|f| f());
                self.measure_child(child, fixed_w, fixed_h, available, cx)
            }
            ImageState::Failed(e) => {
                let child = self.fallback.take().map(|f| f(&e));
                self.measure_child(child, fixed_w, fixed_h, available, cx)
            }
        }
    }

    fn prepaint(&mut self, bounds: Rect, cx: &mut ElementCx<V>) {
        if let Some(child) = &mut self.child {
            cx.with_id(ElementId::Index(0), |cx| child.prepaint(bounds, cx));
        }
    }

    fn paint(&mut self, bounds: Rect, cx: &mut ElementCx<V>) {
        if let Some(bg) = self.style.background {
            cx.paint_quad(bounds, bg, self.style.corner_radius);
        }
        if let Some(image) = &self.image {
            let (w, h) = image.size();
            let (rect, uv) = fit(self.fit, bounds, w as f32, h as f32);
            cx.scene.push(Primitive::Image { rect, image: image.clone(), uv, corner_radius: self.style.corner_radius });
        }
        if let Some(child) = &mut self.child {
            child.paint(bounds, cx);
        }
    }
}

impl<V: 'static> Img<V> {
    fn measure_child(
        &mut self,
        child: Option<AnyElement<V>>,
        fixed_w: Option<f32>,
        fixed_h: Option<f32>,
        available: Size,
        cx: &mut ElementCx<V>,
    ) -> Size {
        let inner = Size { w: fixed_w.unwrap_or(available.w), h: fixed_h.unwrap_or(available.h) };
        let measured = match child {
            Some(mut c) => {
                let s = c.measure(inner, cx);
                self.child = Some(c);
                s
            }
            None => Size::default(),
        };
        Size { w: fixed_w.unwrap_or(measured.w), h: fixed_h.unwrap_or(measured.h) }
    }
}

/// Destination rect and source UVs for `fit`.
fn fit(fit: ObjectFit, b: Rect, iw: f32, ih: f32) -> (Rect, [f32; 4]) {
    let full = [0.0, 0.0, 1.0, 1.0];
    if b.w <= 0.0 || b.h <= 0.0 {
        return (b, full);
    }
    match fit {
        ObjectFit::Fill => (b, full),
        ObjectFit::Contain => {
            let s = (b.w / iw).min(b.h / ih);
            let (w, h) = (iw * s, ih * s);
            (Rect { x: b.x + (b.w - w) * 0.5, y: b.y + (b.h - h) * 0.5, w, h }, full)
        }
        ObjectFit::Cover => {
            let s = (b.w / iw).max(b.h / ih);
            let (uw, uh) = (b.w / (iw * s), b.h / (ih * s));
            (b, [0.5 - uw * 0.5, 0.5 - uh * 0.5, 0.5 + uw * 0.5, 0.5 + uh * 0.5])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits() {
        let b = Rect { x: 0.0, y: 0.0, w: 200.0, h: 100.0 };
        let (r, uv) = fit(ObjectFit::Contain, b, 100.0, 100.0);
        assert_eq!((r, uv), (Rect { x: 50.0, y: 0.0, w: 100.0, h: 100.0 }, [0.0, 0.0, 1.0, 1.0]));
        let (r, uv) = fit(ObjectFit::Cover, b, 100.0, 100.0);
        assert_eq!((r, uv), (b, [0.0, 0.25, 1.0, 0.75]));
    }
}
