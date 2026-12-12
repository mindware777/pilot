//! Linux video decoding through the system FFmpeg 7 libraries (libavformat 61, libavcodec 61,
//! libavutil 59, libswscale 8), loaded with `dlopen`. FFmpeg does the networking (http/https),
//! demuxing and decoding; libswscale converts to RGBA.
//!
//! Only a handful of struct fields are read, at offsets checked against the FFmpeg 7 headers;
//! the exact major versions are verified at load time so a different ABI is refused, not misread.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::OnceLock;
use std::time::Duration;

use super::{VideoDecoder, VideoFrame};
use crate::dl::Library;
use crate::{Error, Result};

type Ptr = *mut c_void;

// Field offsets (FFmpeg 7.x, 64-bit).
const FORMAT_STREAMS: usize = 48; // AVFormatContext.streams
const STREAM_CODECPAR: usize = 16; // AVStream.codecpar
const STREAM_TIME_BASE: usize = 32; // AVStream.time_base
const PACKET_STREAM_INDEX: usize = 36; // AVPacket.stream_index
const FRAME_LINESIZE: usize = 64; // AVFrame.linesize (data is at 0)
const FRAME_WIDTH: usize = 104;
const FRAME_HEIGHT: usize = 108;
const FRAME_FORMAT: usize = 116;
const FRAME_BEST_EFFORT_TIMESTAMP: usize = 320;

const VERSIONS: [(&str, u32); 4] = [("libavformat", 61), ("libavcodec", 61), ("libavutil", 59), ("libswscale", 8)];
const AVMEDIA_TYPE_VIDEO: c_int = 0;
const AV_PIX_FMT_RGBA: c_int = 26;
const SWS_BILINEAR: c_int = 2;
const AVERROR_EAGAIN: c_int = -11;
const AV_NOPTS_VALUE: i64 = i64::MIN;

struct Lib {
    open_input: unsafe extern "C" fn(*mut Ptr, *const c_char, Ptr, *mut Ptr) -> c_int,
    find_stream_info: unsafe extern "C" fn(Ptr, *mut Ptr) -> c_int,
    find_best_stream: unsafe extern "C" fn(Ptr, c_int, c_int, c_int, *mut Ptr, c_int) -> c_int,
    read_frame: unsafe extern "C" fn(Ptr, Ptr) -> c_int,
    close_input: unsafe extern "C" fn(*mut Ptr),
    alloc_context: unsafe extern "C" fn(Ptr) -> Ptr,
    parameters_to_context: unsafe extern "C" fn(Ptr, Ptr) -> c_int,
    open2: unsafe extern "C" fn(Ptr, Ptr, *mut Ptr) -> c_int,
    send_packet: unsafe extern "C" fn(Ptr, Ptr) -> c_int,
    receive_frame: unsafe extern "C" fn(Ptr, Ptr) -> c_int,
    free_context: unsafe extern "C" fn(*mut Ptr),
    packet_alloc: unsafe extern "C" fn() -> Ptr,
    packet_free: unsafe extern "C" fn(*mut Ptr),
    packet_unref: unsafe extern "C" fn(Ptr),
    frame_alloc: unsafe extern "C" fn() -> Ptr,
    frame_free: unsafe extern "C" fn(*mut Ptr),
    frame_unref: unsafe extern "C" fn(Ptr),
    dict_set: unsafe extern "C" fn(*mut Ptr, *const c_char, *const c_char, c_int) -> c_int,
    dict_free: unsafe extern "C" fn(*mut Ptr),
    strerror: unsafe extern "C" fn(c_int, *mut c_char, usize) -> c_int,
    sws_get: unsafe extern "C" fn(Ptr, c_int, c_int, c_int, c_int, c_int, c_int, c_int, Ptr, Ptr, Ptr) -> Ptr,
    sws_scale: unsafe extern "C" fn(Ptr, *const *const u8, *const c_int, c_int, c_int, *const *mut u8, *const c_int) -> c_int,
    sws_free: unsafe extern "C" fn(Ptr),
}

fn lib() -> Result<&'static Lib> {
    static LIB: OnceLock<std::result::Result<Lib, String>> = OnceLock::new();
    LIB.get_or_init(load).as_ref().map_err(|e| Error::Unsupported(format!("video (FFmpeg): {e}")))
}

fn load() -> std::result::Result<Lib, String> {
    let util = Library::open(&[c"libavutil.so.59"])?;
    let codec = Library::open(&[c"libavcodec.so.61"])?;
    let format = Library::open(&[c"libavformat.so.61"])?;
    let sws = Library::open(&[c"libswscale.so.8"])?;
    unsafe {
        let versions: [u32; 4] = [
            format.get::<unsafe extern "C" fn() -> u32>(c"avformat_version")?(),
            codec.get::<unsafe extern "C" fn() -> u32>(c"avcodec_version")?(),
            util.get::<unsafe extern "C" fn() -> u32>(c"avutil_version")?(),
            sws.get::<unsafe extern "C" fn() -> u32>(c"swscale_version")?(),
        ];
        for ((name, want), got) in VERSIONS.iter().zip(versions) {
            if got >> 16 != *want {
                return Err(format!("{name} {} found, {want} required (FFmpeg 7)", got >> 16));
            }
        }
        format.get::<unsafe extern "C" fn() -> c_int>(c"avformat_network_init")?();
        Ok(Lib {
            open_input: format.get(c"avformat_open_input")?,
            find_stream_info: format.get(c"avformat_find_stream_info")?,
            find_best_stream: format.get(c"av_find_best_stream")?,
            read_frame: format.get(c"av_read_frame")?,
            close_input: format.get(c"avformat_close_input")?,
            alloc_context: codec.get(c"avcodec_alloc_context3")?,
            parameters_to_context: codec.get(c"avcodec_parameters_to_context")?,
            open2: codec.get(c"avcodec_open2")?,
            send_packet: codec.get(c"avcodec_send_packet")?,
            receive_frame: codec.get(c"avcodec_receive_frame")?,
            free_context: codec.get(c"avcodec_free_context")?,
            packet_alloc: codec.get(c"av_packet_alloc")?,
            packet_free: codec.get(c"av_packet_free")?,
            packet_unref: codec.get(c"av_packet_unref")?,
            frame_alloc: util.get(c"av_frame_alloc")?,
            frame_free: util.get(c"av_frame_free")?,
            frame_unref: util.get(c"av_frame_unref")?,
            dict_set: util.get(c"av_dict_set")?,
            dict_free: util.get(c"av_dict_free")?,
            strerror: util.get(c"av_strerror")?,
            sws_get: sws.get(c"sws_getCachedContext")?,
            sws_scale: sws.get(c"sws_scale")?,
            sws_free: sws.get(c"sws_freeContext")?,
        })
    }
}

impl Lib {
    fn error(&self, what: &str, code: c_int) -> Error {
        let mut buf = [0 as c_char; 128];
        unsafe { (self.strerror)(code, buf.as_mut_ptr(), buf.len()) };
        let msg = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy();
        Error::Net(format!("{what}: {msg}"))
    }
}

unsafe fn field<T: Copy>(base: Ptr, offset: usize) -> T {
    unsafe { base.cast::<u8>().add(offset).cast::<T>().read_unaligned() }
}

/// Everything FFmpeg allocated for one decode; freed on drop.
struct Session {
    lib: &'static Lib,
    format: Ptr,
    codec: Ptr,
    packet: Ptr,
    frame: Ptr,
    sws: Ptr,
}

impl Drop for Session {
    fn drop(&mut self) {
        let l = self.lib;
        unsafe {
            if !self.sws.is_null() {
                (l.sws_free)(self.sws);
            }
            (l.frame_free)(&mut self.frame);
            (l.packet_free)(&mut self.packet);
            (l.free_context)(&mut self.codec);
            if !self.format.is_null() {
                (l.close_input)(&mut self.format);
            }
        }
    }
}

pub(crate) struct FfmpegDecoder;

impl VideoDecoder for FfmpegDecoder {
    fn decode(&self, url: &str, sink: &mut dyn FnMut(VideoFrame) -> bool) -> Result<()> {
        let l = lib()?;
        let c_url = CString::new(url).map_err(|_| Error::Net("URL contains NUL".into()))?;
        let mut s = Session { lib: l, format: ptr::null_mut(), codec: ptr::null_mut(), packet: ptr::null_mut(), frame: ptr::null_mut(), sws: ptr::null_mut() };
        unsafe {
            let mut options: Ptr = ptr::null_mut();
            let agent = CString::new(crate::net::USER_AGENT).expect("user agent");
            (l.dict_set)(&mut options, c"user_agent".as_ptr(), agent.as_ptr(), 0);
            let r = (l.open_input)(&mut s.format, c_url.as_ptr(), ptr::null_mut(), &mut options);
            (l.dict_free)(&mut options);
            if r < 0 {
                s.format = ptr::null_mut();
                return Err(l.error(&format!("open {url}"), r));
            }
            let r = (l.find_stream_info)(s.format, ptr::null_mut());
            if r < 0 {
                return Err(l.error("read stream info", r));
            }
            let mut decoder: Ptr = ptr::null_mut();
            let index = (l.find_best_stream)(s.format, AVMEDIA_TYPE_VIDEO, -1, -1, &mut decoder, 0);
            if index < 0 || decoder.is_null() {
                return Err(l.error("find video stream", index));
            }
            let streams: *const Ptr = field(s.format, FORMAT_STREAMS);
            let stream = *streams.add(index as usize);
            let params: Ptr = field(stream, STREAM_CODECPAR);
            let time_base: [c_int; 2] = field(stream, STREAM_TIME_BASE);

            s.codec = (l.alloc_context)(decoder);
            s.packet = (l.packet_alloc)();
            s.frame = (l.frame_alloc)();
            if s.codec.is_null() || s.packet.is_null() || s.frame.is_null() {
                return Err(Error::Unsupported("FFmpeg allocation failed".into()));
            }
            let r = (l.parameters_to_context)(s.codec, params);
            if r < 0 {
                return Err(l.error("codec parameters", r));
            }
            let r = (l.open2)(s.codec, decoder, ptr::null_mut());
            if r < 0 {
                return Err(l.error("open decoder", r));
            }

            let mut count = 0u64;
            let mut stopped = false;
            let mut drain = |s: &mut Session| -> Result<bool> {
                loop {
                    let r = (l.receive_frame)(s.codec, s.frame);
                    if r == AVERROR_EAGAIN || r < 0 {
                        // EAGAIN: needs input; EOF/other: nothing more from this packet.
                        return Ok(true);
                    }
                    let frame = convert(s, time_base, count);
                    (l.frame_unref)(s.frame);
                    count += 1;
                    if let Some(frame) = frame
                        && !sink(frame)
                    {
                        return Ok(false);
                    }
                }
            };
            loop {
                let r = (l.read_frame)(s.format, s.packet);
                if r < 0 {
                    // End of stream (or a read error): flush the decoder.
                    (l.send_packet)(s.codec, ptr::null_mut());
                    drain(&mut s)?;
                    break;
                }
                if field::<c_int>(s.packet, PACKET_STREAM_INDEX) == index {
                    (l.send_packet)(s.codec, s.packet);
                    stopped = !drain(&mut s)?;
                }
                (l.packet_unref)(s.packet);
                if stopped {
                    break;
                }
            }
        }
        Ok(())
    }
}

/// The current AVFrame as RGBA.
unsafe fn convert(s: &mut Session, time_base: [c_int; 2], index: u64) -> Option<VideoFrame> {
    let l = s.lib;
    unsafe {
        let width: c_int = field(s.frame, FRAME_WIDTH);
        let height: c_int = field(s.frame, FRAME_HEIGHT);
        let format: c_int = field(s.frame, FRAME_FORMAT);
        if width <= 0 || height <= 0 {
            return None;
        }
        s.sws = (l.sws_get)(
            s.sws,
            width,
            height,
            format,
            width,
            height,
            AV_PIX_FMT_RGBA,
            SWS_BILINEAR,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        if s.sws.is_null() {
            return None;
        }
        let mut rgba = vec![0u8; width as usize * height as usize * 4];
        let dst = [rgba.as_mut_ptr(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()];
        let dst_stride = [width * 4, 0, 0, 0];
        let src = s.frame.cast::<*const u8>(); // AVFrame.data is the first field
        let src_stride = s.frame.cast::<u8>().add(FRAME_LINESIZE).cast::<c_int>();
        (l.sws_scale)(s.sws, src, src_stride, 0, height, dst.as_ptr(), dst_stride.as_ptr());

        let ts: i64 = field(s.frame, FRAME_BEST_EFFORT_TIMESTAMP);
        let pts = if ts != AV_NOPTS_VALUE && time_base[1] > 0 && ts >= 0 {
            Duration::from_secs_f64(ts as f64 * f64::from(time_base[0]) / f64::from(time_base[1]))
        } else {
            Duration::from_millis(index * 33)
        };
        Some(VideoFrame { width: width as u32, height: height as u32, rgba, pts })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real network + FFmpeg: set `PILOT_TEST_NET=1`.
    #[test]
    fn decodes_first_frames() {
        if std::env::var_os("PILOT_TEST_NET").is_none() {
            return;
        }
        let url = "https://upload.wikimedia.org/wikipedia/commons/transcoded/e/e5/Mandelbrot_Set_Color_Cycling_Video_1080p.webm/Mandelbrot_Set_Color_Cycling_Video_1080p.webm.480p.vp9.webm";
        let mut frames = Vec::new();
        FfmpegDecoder
            .decode(url, &mut |f| {
                frames.push((f.width, f.height, f.pts, f.rgba.iter().map(|&b| b as u64).sum::<u64>()));
                frames.len() < 10
            })
            .unwrap();
        assert_eq!(frames.len(), 10);
        assert!(frames.iter().all(|f| (f.0, f.1) == (854, 480)));
        assert!(frames[9].2 > frames[0].2, "timestamps advance: {:?}", frames.iter().map(|f| f.2).collect::<Vec<_>>());
        assert!(frames[0].3 > 854 * 480 * 255, "not a blank frame");
    }
}
