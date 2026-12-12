//! Minimal TrueType reader: `cmap` (formats 4 and 12), `glyf`/`loca` outlines (simple and
//! composite), `hmtx` advances and `hhea` metrics. Static fonts only: variable-font deltas
//! (`gvar`) are ignored, so apps should ship instanced (static) files. CFF/OTF is not supported.

use super::raster::Raster;
use super::{Font, FontMetrics, GlyphBounds, RasterRect};
use crate::{Error, Result};

pub struct TtfFont {
    data: Vec<u8>,
    units_per_em: f32,
    num_glyphs: u16,
    long_loca: bool,
    loca: usize,
    glyf: usize,
    hmtx: usize,
    num_h_metrics: u16,
    cmap: Cmap,
    metrics: FontMetrics,
}

enum Cmap {
    Format4(usize),
    Format12(usize),
}

fn bad(msg: &str) -> Error {
    Error::Font(msg.to_string())
}

fn u16_at(d: &[u8], o: usize) -> Option<u16> {
    d.get(o..o + 2).map(|b| u16::from_be_bytes([b[0], b[1]]))
}

fn i16_at(d: &[u8], o: usize) -> Option<i16> {
    u16_at(d, o).map(|v| v as i16)
}

fn u32_at(d: &[u8], o: usize) -> Option<u32> {
    d.get(o..o + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

impl TtfFont {
    pub fn from_bytes(data: Vec<u8>) -> Result<Self> {
        let d = &data;
        let version = u32_at(d, 0).ok_or_else(|| bad("truncated header"))?;
        if version != 0x0001_0000 && version != u32::from_be_bytes(*b"true") {
            return Err(bad("not a TrueType (glyf) font; CFF/OTF and collections are unsupported"));
        }
        let num_tables = u16_at(d, 4).ok_or_else(|| bad("truncated header"))? as usize;
        let table = |tag: &[u8; 4]| -> Result<usize> {
            (0..num_tables)
                .map(|i| 12 + i * 16)
                .find(|&rec| d.get(rec..rec + 4) == Some(tag))
                .and_then(|rec| u32_at(d, rec + 8))
                .map(|o| o as usize)
                .ok_or_else(|| bad(&format!("missing table {}", String::from_utf8_lossy(tag))))
        };

        let head = table(b"head")?;
        let maxp = table(b"maxp")?;
        let hhea = table(b"hhea")?;
        let field = |o: usize| u16_at(d, o).ok_or_else(|| bad("truncated table"));
        let units_per_em = field(head + 18)? as f32;
        let long_loca = i16_at(d, head + 50).ok_or_else(|| bad("truncated head"))? != 0;
        let num_glyphs = field(maxp + 4)?;
        let em = |v: i16| v as f32 / units_per_em;
        let metrics = FontMetrics {
            ascent: em(field(hhea + 4)? as i16),
            descent: em(field(hhea + 6)? as i16),
            line_gap: em(field(hhea + 8)? as i16),
        };
        let num_h_metrics = field(hhea + 34)?;

        let cmap = Self::find_cmap(d, table(b"cmap")?).ok_or_else(|| bad("no Unicode cmap (format 4 or 12)"))?;
        Ok(Self {
            units_per_em,
            num_glyphs,
            long_loca,
            loca: table(b"loca")?,
            glyf: table(b"glyf")?,
            hmtx: table(b"hmtx")?,
            num_h_metrics,
            cmap,
            metrics,
            data,
        })
    }

    fn find_cmap(d: &[u8], cmap: usize) -> Option<Cmap> {
        let n = u16_at(d, cmap + 2)? as usize;
        let mut best: Option<Cmap> = None;
        for i in 0..n {
            let rec = cmap + 4 + i * 8;
            let (platform, encoding) = (u16_at(d, rec)?, u16_at(d, rec + 2)?);
            let sub = cmap + u32_at(d, rec + 4)? as usize;
            let unicode = platform == 0 || (platform == 3 && (encoding == 1 || encoding == 10));
            match (unicode, u16_at(d, sub)?) {
                (true, 12) => return Some(Cmap::Format12(sub)), // full Unicode: best choice
                (true, 4) if best.is_none() => best = Some(Cmap::Format4(sub)),
                _ => {}
            }
        }
        best
    }

    fn lookup(&self, c: u32) -> Option<u16> {
        let d = &self.data;
        match self.cmap {
            Cmap::Format12(sub) => {
                let groups = u32_at(d, sub + 12)? as usize;
                let (mut lo, mut hi) = (0, groups);
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    let g = sub + 16 + mid * 12;
                    let (start, end) = (u32_at(d, g)?, u32_at(d, g + 4)?);
                    if c < start {
                        hi = mid;
                    } else if c > end {
                        lo = mid + 1;
                    } else {
                        return Some((u32_at(d, g + 8)? + (c - start)) as u16);
                    }
                }
                None
            }
            Cmap::Format4(sub) => {
                if c > 0xffff {
                    return None;
                }
                let c = c as u16;
                let seg_x2 = u16_at(d, sub + 6)? as usize;
                let ends = sub + 14;
                let starts = ends + seg_x2 + 2;
                let deltas = starts + seg_x2;
                let ranges = deltas + seg_x2;
                for i in (0..seg_x2).step_by(2) {
                    if c > u16_at(d, ends + i)? {
                        continue;
                    }
                    let start = u16_at(d, starts + i)?;
                    if c < start {
                        return None;
                    }
                    let delta = u16_at(d, deltas + i)?;
                    let range = u16_at(d, ranges + i)? as usize;
                    if range == 0 {
                        return Some(c.wrapping_add(delta));
                    }
                    let at = ranges + i + range + 2 * (c - start) as usize;
                    let g = u16_at(d, at)?;
                    return (g != 0).then(|| g.wrapping_add(delta));
                }
                None
            }
        }
    }

    /// Byte range of a glyph's `glyf` record (empty for blank glyphs like space).
    fn glyph_range(&self, glyph: u16) -> Option<(usize, usize)> {
        if glyph >= self.num_glyphs {
            return None;
        }
        let d = &self.data;
        let i = glyph as usize;
        let (a, b) = if self.long_loca {
            (u32_at(d, self.loca + i * 4)? as usize, u32_at(d, self.loca + i * 4 + 4)? as usize)
        } else {
            (u16_at(d, self.loca + i * 2)? as usize * 2, u16_at(d, self.loca + i * 2 + 2)? as usize * 2)
        };
        Some((self.glyf + a, self.glyf + b))
    }

    /// Appends the glyph's contours (font units, transformed by `xf`) to `out`.
    fn outline(&self, glyph: u16, xf: [f32; 6], depth: u32, out: &mut Vec<Vec<(f32, f32, bool)>>) -> Option<()> {
        let (start, end) = self.glyph_range(glyph)?;
        if start == end || depth > 8 {
            return Some(());
        }
        let d = &self.data;
        let contours = i16_at(d, start)?;
        let apply = |x: f32, y: f32| (xf[0] * x + xf[2] * y + xf[4], xf[1] * x + xf[3] * y + xf[5]);

        if contours >= 0 {
            let n = contours as usize;
            let ends_at = start + 10;
            let mut ends = Vec::with_capacity(n);
            for i in 0..n {
                ends.push(u16_at(d, ends_at + i * 2)? as usize);
            }
            let num_points = ends.last().map_or(0, |e| e + 1);
            let instr_len = u16_at(d, ends_at + n * 2)? as usize;
            let mut p = ends_at + n * 2 + 2 + instr_len;

            let mut flags = Vec::with_capacity(num_points);
            while flags.len() < num_points {
                let f = *d.get(p)?;
                p += 1;
                flags.push(f);
                if f & 8 != 0 {
                    let repeat = *d.get(p)?;
                    p += 1;
                    for _ in 0..repeat {
                        flags.push(f);
                    }
                }
            }
            let mut coords = |short: u8, same: u8| -> Option<Vec<i32>> {
                let mut v = 0i32;
                let mut out = Vec::with_capacity(num_points);
                for &f in &flags[..num_points] {
                    if f & short != 0 {
                        let b = *d.get(p)? as i32;
                        p += 1;
                        v += if f & same != 0 { b } else { -b };
                    } else if f & same == 0 {
                        v += i16_at(d, p)? as i32;
                        p += 2;
                    }
                    out.push(v);
                }
                Some(out)
            };
            let xs = coords(0x02, 0x10)?;
            let ys = coords(0x04, 0x20)?;

            let mut first = 0;
            for &e in &ends {
                let contour = (first..=e)
                    .map(|i| {
                        let (x, y) = apply(xs[i] as f32, ys[i] as f32);
                        (x, y, flags[i] & 1 != 0)
                    })
                    .collect();
                out.push(contour);
                first = e + 1;
            }
        } else {
            // Composite glyph: components placed by offset and optional scale/matrix.
            let mut p = start + 10;
            loop {
                let flags = u16_at(d, p)?;
                let child = u16_at(d, p + 2)?;
                p += 4;
                let (dx, dy) = if flags & 0x0001 != 0 {
                    let v = (i16_at(d, p)? as f32, i16_at(d, p + 2)? as f32);
                    p += 4;
                    v
                } else {
                    let v = (*d.get(p)? as i8 as f32, *d.get(p + 1)? as i8 as f32);
                    p += 2;
                    v
                };
                let f2dot14 = |o: usize| i16_at(d, o).map(|v| v as f32 / 16384.0);
                let (mut a, mut b, mut c, mut e) = (1.0, 0.0, 0.0, 1.0);
                if flags & 0x0008 != 0 {
                    a = f2dot14(p)?;
                    e = a;
                    p += 2;
                } else if flags & 0x0040 != 0 {
                    a = f2dot14(p)?;
                    e = f2dot14(p + 2)?;
                    p += 4;
                } else if flags & 0x0080 != 0 {
                    a = f2dot14(p)?;
                    b = f2dot14(p + 2)?;
                    c = f2dot14(p + 4)?;
                    e = f2dot14(p + 6)?;
                    p += 8;
                }
                // Point-matching placement (ARGS_ARE_XY_VALUES unset) is rare; treat as no offset.
                let (dx, dy) = if flags & 0x0002 != 0 { (dx, dy) } else { (0.0, 0.0) };
                // child transform, then ours
                let m = [
                    xf[0] * a + xf[2] * b,
                    xf[1] * a + xf[3] * b,
                    xf[0] * c + xf[2] * e,
                    xf[1] * c + xf[3] * e,
                    xf[0] * dx + xf[2] * dy + xf[4],
                    xf[1] * dx + xf[3] * dy + xf[5],
                ];
                self.outline(child, m, depth + 1, out)?;
                if flags & 0x0020 == 0 {
                    break;
                }
            }
        }
        Some(())
    }
}

impl Font for TtfFont {
    fn metrics(&self) -> FontMetrics {
        self.metrics
    }

    fn glyph_index(&self, ch: char) -> Option<u16> {
        self.lookup(ch as u32).filter(|&g| g != 0)
    }

    fn advance(&self, glyph: u16) -> f32 {
        let i = glyph.min(self.num_h_metrics.saturating_sub(1)) as usize;
        u16_at(&self.data, self.hmtx + i * 4).unwrap_or(0) as f32 / self.units_per_em
    }

    fn bounds(&self, glyph: u16) -> Option<GlyphBounds> {
        let (start, end) = self.glyph_range(glyph)?;
        if start == end {
            return None;
        }
        let d = &self.data;
        let em = |o| i16_at(d, start + o).map(|v| v as f32 / self.units_per_em);
        Some(GlyphBounds { x_min: em(2)?, y_min: em(4)?, x_max: em(6)?, y_max: em(8)? })
    }

    fn rasterize(&self, glyph: u16, px: f32, rect: RasterRect) -> Vec<u8> {
        let mut contours = Vec::new();
        let s = px / self.units_per_em;
        // Font units -> bitmap pixels: scale, flip Y, move the rect's corner to the origin.
        let xf = [s, 0.0, 0.0, -s, -(rect.x as f32), rect.top as f32];
        let mut raster = Raster::new(rect.w as usize, rect.h as usize);
        if self.outline(glyph, xf, 0, &mut contours).is_some() {
            for c in &contours {
                raster.contour(c);
            }
        }
        raster.coverage()
    }
}
