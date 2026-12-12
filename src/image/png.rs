//! PNG decoder: every color type and bit depth, Adam7 interlacing, tRNS transparency.
//! Output is 8-bit RGBA (16-bit samples keep their high byte; gamma chunks are ignored).

use super::inflate;

type R<T> = Result<T, String>;

const SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const MAX_DIM: u32 = 16384;
const MAX_PIXELS: u64 = 64 << 20;
const ADAM7: [(usize, usize, usize, usize); 7] =
    [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];

pub fn is_png(data: &[u8]) -> bool {
    data.starts_with(SIGNATURE)
}

struct Header {
    width: usize,
    height: usize,
    depth: u8,
    color: u8,
    interlaced: bool,
}

impl Header {
    fn channels(&self) -> usize {
        match self.color {
            0 | 3 => 1,
            4 => 2,
            2 => 3,
            _ => 4,
        }
    }
    fn bits_per_pixel(&self) -> usize {
        self.channels() * self.depth as usize
    }
    fn stride(&self, width: usize) -> usize {
        (width * self.bits_per_pixel()).div_ceil(8)
    }
}

/// Returns (width, height, rgba).
pub fn decode(data: &[u8]) -> R<(u32, u32, Vec<u8>)> {
    if !is_png(data) {
        return Err("not a PNG".into());
    }
    let mut pos = 8;
    let mut header = None;
    let mut palette: Vec<[u8; 4]> = Vec::new();
    let mut trns: Option<Vec<u8>> = None;
    let mut idat = Vec::new();
    loop {
        let head = data.get(pos..pos + 8).ok_or("PNG truncated")?;
        let len = u32::from_be_bytes(head[..4].try_into().unwrap()) as usize;
        let kind = &head[4..8];
        let body = data.get(pos + 8..pos + 8 + len).ok_or("PNG chunk truncated")?;
        pos += 12 + len; // length + type + data + CRC (not verified)
        match kind {
            b"IHDR" => {
                if body.len() < 13 {
                    return Err("bad IHDR".into());
                }
                let w = u32::from_be_bytes(body[0..4].try_into().unwrap());
                let h = u32::from_be_bytes(body[4..8].try_into().unwrap());
                let (depth, color) = (body[8], body[9]);
                let valid = match color {
                    0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
                    3 => matches!(depth, 1 | 2 | 4 | 8),
                    2 | 4 | 6 => matches!(depth, 8 | 16),
                    _ => false,
                };
                if !valid || body[10] != 0 || body[11] != 0 || body[12] > 1 {
                    return Err(format!("unsupported PNG format (color {color}, depth {depth})"));
                }
                if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM || u64::from(w) * u64::from(h) > MAX_PIXELS {
                    return Err(format!("PNG size {w}x{h} out of range"));
                }
                header = Some(Header { width: w as usize, height: h as usize, depth, color, interlaced: body[12] == 1 });
            }
            b"PLTE" => palette = body.as_chunks::<3>().0.iter().map(|&[r, g, b]| [r, g, b, 255]).collect(),
            b"tRNS" => trns = Some(body.to_vec()),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
    }
    let h = header.ok_or("PNG without IHDR")?;
    if h.color == 3 {
        if palette.is_empty() {
            return Err("palette PNG without PLTE".into());
        }
        if let Some(t) = &trns {
            for (entry, &a) in palette.iter_mut().zip(t) {
                entry[3] = a;
            }
        }
    }

    let passes: Vec<(usize, usize, usize, usize)> = if h.interlaced { ADAM7.to_vec() } else { vec![(0, 0, 1, 1)] };
    let pass_size = |&(x0, y0, dx, dy): &(usize, usize, usize, usize)| {
        let pw = if h.width > x0 { (h.width - x0).div_ceil(dx) } else { 0 };
        let ph = if h.height > y0 { (h.height - y0).div_ceil(dy) } else { 0 };
        (pw, ph)
    };
    let expected: usize = passes
        .iter()
        .map(|p| match pass_size(p) {
            (0, _) | (_, 0) => 0,
            (pw, ph) => (h.stride(pw) + 1) * ph,
        })
        .sum();
    let raw = inflate::zlib(&idat, expected)?;
    if raw.len() < expected {
        return Err("PNG image data too short".into());
    }

    let mut rgba = vec![0u8; h.width * h.height * 4];
    let bpp = h.bits_per_pixel().div_ceil(8).max(1);
    let mut offset = 0;
    for pass in &passes {
        let (pw, ph) = pass_size(pass);
        if pw == 0 || ph == 0 {
            continue;
        }
        let stride = h.stride(pw);
        let mut prev = vec![0u8; stride];
        let mut row = vec![0u8; stride];
        for y in 0..ph {
            let filter = raw[offset];
            row.copy_from_slice(&raw[offset + 1..offset + 1 + stride]);
            offset += stride + 1;
            unfilter(filter, &mut row, &prev, bpp)?;
            let (x0, y0, dx, dy) = *pass;
            let out_y = y0 + y * dy;
            for x in 0..pw {
                let px = pixel(&h, &row, x, &palette, trns.as_deref());
                let i = (out_y * h.width + x0 + x * dx) * 4;
                rgba[i..i + 4].copy_from_slice(&px);
            }
            std::mem::swap(&mut prev, &mut row);
        }
    }
    Ok((h.width as u32, h.height as u32, rgba))
}

fn unfilter(filter: u8, row: &mut [u8], prev: &[u8], bpp: usize) -> R<()> {
    match filter {
        0 => {}
        1 => {
            for i in bpp..row.len() {
                row[i] = row[i].wrapping_add(row[i - bpp]);
            }
        }
        2 => {
            for (r, &p) in row.iter_mut().zip(prev) {
                *r = r.wrapping_add(p);
            }
        }
        3 => {
            for i in 0..row.len() {
                let left = if i >= bpp { u16::from(row[i - bpp]) } else { 0 };
                row[i] = row[i].wrapping_add(((left + u16::from(prev[i])) / 2) as u8);
            }
        }
        4 => {
            for i in 0..row.len() {
                let a = if i >= bpp { row[i - bpp] } else { 0 };
                let c = if i >= bpp { prev[i - bpp] } else { 0 };
                row[i] = row[i].wrapping_add(paeth(a, prev[i], c));
            }
        }
        _ => return Err(format!("bad PNG filter {filter}")),
    }
    Ok(())
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = i16::from(a) + i16::from(b) - i16::from(c);
    let (pa, pb, pc) = ((p - i16::from(a)).abs(), (p - i16::from(b)).abs(), (p - i16::from(c)).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Raw sample `idx` (pixel * channels + channel) at the image's bit depth.
fn raw_sample(h: &Header, row: &[u8], idx: usize) -> u16 {
    match h.depth {
        16 => u16::from_be_bytes([row[idx * 2], row[idx * 2 + 1]]),
        8 => u16::from(row[idx]),
        d => {
            let bit = idx * d as usize;
            let shift = 8 - d as usize - bit % 8;
            u16::from((row[bit / 8] >> shift) & ((1u8 << d) - 1))
        }
    }
}

fn to8(h: &Header, v: u16) -> u8 {
    match h.depth {
        16 => (v >> 8) as u8,
        8 => v as u8,
        d => (u32::from(v) * 255 / ((1u32 << d) - 1)) as u8,
    }
}

fn pixel(h: &Header, row: &[u8], x: usize, palette: &[[u8; 4]], trns: Option<&[u8]>) -> [u8; 4] {
    let ch = h.channels();
    let s = |c: usize| raw_sample(h, row, x * ch + c);
    let key = |i: usize| trns.and_then(|t| t.get(i * 2..i * 2 + 2)).map(|b| u16::from_be_bytes([b[0], b[1]]));
    match h.color {
        0 => {
            let v = s(0);
            let g = to8(h, v);
            [g, g, g, if key(0) == Some(v) { 0 } else { 255 }]
        }
        2 => {
            let (r, g, b) = (s(0), s(1), s(2));
            let transparent = key(0) == Some(r) && key(1) == Some(g) && key(2) == Some(b);
            [to8(h, r), to8(h, g), to8(h, b), if transparent { 0 } else { 255 }]
        }
        3 => palette.get(s(0) as usize).copied().unwrap_or([0, 0, 0, 255]),
        4 => {
            let g = to8(h, s(0));
            [g, g, g, to8(h, s(1))]
        }
        _ => [to8(h, s(0)), to8(h, s(1)), to8(h, s(2)), to8(h, s(3))],
    }
}
