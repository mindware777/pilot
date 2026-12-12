//! Video, structured like GPUI's: the engine owns *showing* frames (an [`Image`] whose pixels
//! are replaced, drawn with `img(..)` or [`DrawList::image`](crate::DrawList::image)); fetching
//! and decoding are a slot ([`VideoDecoder`]) filled by the platform.
//!
//! - Linux: the system FFmpeg 7 libraries, loaded at runtime (network, demuxing, decoding).
//! - Android: not yet (planned: `MediaPlayer` → `AHardwareBuffer`, zero-copy).
//!
//! ```no_run
//! # fn f(engine: &pilot::Engine, frame: &pilot::Frame) {
//! let mut video = pilot::video::Video::open(engine.video(), "https://example.com/clip.webm", true);
//! // each frame:
//! video.update(frame.display_time);
//! if let Some(image) = video.image() { /* img(image) */ }
//! # }
//! ```
//!
//! No audio yet.

#[cfg(not(target_os = "android"))]
pub(crate) mod ffmpeg;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::image::Image;
use crate::{Error, Result};

/// One decoded frame.
pub struct VideoFrame {
    pub width: u32,
    pub height: u32,
    /// `width * height` RGBA pixels (sRGB).
    pub rgba: Vec<u8>,
    /// Presentation time from the start of the stream.
    pub pts: Duration,
}

/// The decoding slot: blocking, run on a thread the [`Video`] player owns.
pub trait VideoDecoder: Send + Sync + 'static {
    /// Opens `url` and passes decoded frames, in presentation order, to `sink` until the
    /// stream ends or `sink` returns `false`.
    fn decode(&self, url: &str, sink: &mut dyn FnMut(VideoFrame) -> bool) -> Result<()>;
}

/// Used where no decoder exists: always fails.
pub struct NoVideo;

impl VideoDecoder for NoVideo {
    fn decode(&self, _url: &str, _sink: &mut dyn FnMut(VideoFrame) -> bool) -> Result<()> {
        Err(Error::Unsupported("video decoding is not available on this platform yet".into()))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum VideoState {
    /// Opening or buffering the first frame.
    Loading,
    Playing,
    /// Reached the end (not looping).
    Ended,
    Failed(String),
}

/// Frames decoded ahead of display (backpressure on the decoder thread).
const QUEUE: usize = 4;

/// Plays a video into an [`Image`]. Call [`update`](Self::update) once per frame.
pub struct Video {
    frames: Receiver<VideoFrame>,
    status: Arc<Mutex<Option<std::result::Result<(), String>>>>,
    stop: Arc<AtomicBool>,
    image: Option<Image>,
    /// Next frame, received but not yet due.
    next: Option<VideoFrame>,
    /// display_time - pts of the stream position: the playback clock.
    clock: Option<Duration>,
    state: VideoState,
}

impl Video {
    /// Starts decoding `url` on a background thread. With `looping`, restarts at the end.
    pub fn open(decoder: Arc<dyn VideoDecoder>, url: impl Into<String>, looping: bool) -> Self {
        let (tx, frames) = mpsc::sync_channel(QUEUE);
        let status = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let (thread_status, thread_stop, url) = (status.clone(), stop.clone(), url.into());
        let spawned = std::thread::Builder::new().name("pilot-video".into()).spawn(move || {
            // Each loop continues the timeline where the previous one ended.
            let mut offset = Duration::ZERO;
            let result = loop {
                let mut last = Duration::ZERO;
                let mut step = Duration::from_millis(33);
                let mut count = 0usize;
                let r = decoder.decode(&url, &mut |mut f| {
                    if f.pts > last {
                        step = f.pts - last;
                    }
                    last = f.pts;
                    count += 1;
                    f.pts += offset;
                    !thread_stop.load(Ordering::Relaxed) && tx.send(f).is_ok()
                });
                let stopped = thread_stop.load(Ordering::Relaxed);
                if r.is_err() || !looping || stopped || count == 0 {
                    break r.map_err(|e| e.to_string());
                }
                offset += last + step;
            };
            *thread_status.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
        });
        if let Err(e) = spawned {
            *status.lock().unwrap_or_else(|e| e.into_inner()) = Some(Err(format!("spawn decoder thread: {e}")));
        }
        Self { frames, status, stop, image: None, next: None, clock: None, state: VideoState::Loading }
    }

    /// Shows the newest frame that is due at `now` (use [`Frame::display_time`](crate::Frame)).
    pub fn update(&mut self, now: Duration) {
        // If several frames are due (we fell behind), only the newest is shown.
        let mut due = None;
        loop {
            if self.next.is_none() {
                match self.frames.try_recv() {
                    Ok(f) => self.next = Some(f),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        self.finish();
                        break;
                    }
                }
            }
            let frame = self.next.as_ref().expect("next frame");
            // The first frame starts the clock; later frames wait for their time.
            let clock = *self.clock.get_or_insert(now.saturating_sub(frame.pts));
            if clock + frame.pts > now {
                break;
            }
            due = self.next.take();
        }
        if let Some(frame) = due {
            self.present(frame);
        }
    }

    fn present(&mut self, f: VideoFrame) {
        let result = match &self.image {
            Some(image) => image.update(f.width, f.height, f.rgba),
            None => Image::from_rgba(f.width, f.height, f.rgba).map(|i| self.image = Some(i)),
        };
        match result {
            Ok(()) => self.state = VideoState::Playing,
            Err(e) => self.state = VideoState::Failed(e.to_string()),
        }
    }

    fn finish(&mut self) {
        if matches!(self.state, VideoState::Failed(_) | VideoState::Ended) {
            return;
        }
        let status = self.status.lock().unwrap_or_else(|e| e.into_inner()).clone();
        self.state = match status {
            Some(Err(e)) => VideoState::Failed(e),
            _ => VideoState::Ended,
        };
    }

    /// The current frame, once the first one has arrived.
    pub fn image(&self) -> Option<&Image> {
        self.image.as_ref()
    }

    pub fn state(&self) -> &VideoState {
        &self.state
    }
}

impl Drop for Video {
    fn drop(&mut self) {
        // The decoder thread notices on its next frame (or when the channel closes) and exits.
        self.stop.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three frames, 100 ms apart, 1x1 pixels whose red channel is the frame number.
    struct Fake;
    impl VideoDecoder for Fake {
        fn decode(&self, _url: &str, sink: &mut dyn FnMut(VideoFrame) -> bool) -> Result<()> {
            for i in 0..3u8 {
                let frame = VideoFrame { width: 1, height: 1, rgba: vec![i, 0, 0, 255], pts: Duration::from_millis(100 * i as u64) };
                if !sink(frame) {
                    break;
                }
            }
            Ok(())
        }
    }

    fn red(v: &Video) -> u8 {
        v.image().unwrap().with_pixels(|p| p[0])
    }

    fn wait_for(v: &mut Video, now: Duration, want: impl Fn(&Video) -> bool) {
        for _ in 0..200 {
            v.update(now);
            if want(v) {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("timed out; state {:?}", v.state());
    }

    #[test]
    fn presents_frames_on_time_and_loops() {
        let base = Duration::from_secs(10);
        let mut v = Video::open(Arc::new(Fake), "x", true);
        wait_for(&mut v, base, |v| v.image().is_some());
        assert_eq!((red(&v), v.state()), (0, &VideoState::Playing));
        v.update(base + Duration::from_millis(50));
        assert_eq!(red(&v), 0, "frame 1 not due yet");
        wait_for(&mut v, base + Duration::from_millis(250), |v| red(v) == 2);
        // Looping continues the timeline: frame 0 again at 300 ms.
        wait_for(&mut v, base + Duration::from_millis(300), |v| red(v) == 0);
    }

    #[test]
    fn reports_end_and_failure() {
        let mut v = Video::open(Arc::new(Fake), "x", false);
        wait_for(&mut v, Duration::from_secs(100), |v| v.image().is_some());
        wait_for(&mut v, Duration::from_secs(101), |v| *v.state() == VideoState::Ended);
        assert_eq!(red(&v), 2);
        let mut v = Video::open(Arc::new(NoVideo), "x", true);
        wait_for(&mut v, Duration::ZERO, |v| matches!(v.state(), VideoState::Failed(_)));
    }
}
