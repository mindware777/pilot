//! DEFLATE (RFC 1951) and zlib (RFC 1950) decompression, in the style of zlib's `puff.c`.

const MAX_BITS: usize = 15;
const LEN_BASE: [u16; 29] =
    [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] =
    [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CODE_LENGTH_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

type R<T> = Result<T, String>;

/// Decompresses a zlib stream, checking the Adler-32 trailer.
pub fn zlib(data: &[u8], size_hint: usize) -> R<Vec<u8>> {
    if data.len() < 6 {
        return Err("zlib stream too short".into());
    }
    let (cmf, flg) = (data[0], data[1]);
    if cmf & 0x0f != 8 || (u16::from(cmf) << 8 | u16::from(flg)) % 31 != 0 || flg & 0x20 != 0 {
        return Err("bad zlib header".into());
    }
    let mut out = Vec::with_capacity(size_hint);
    let used = inflate(&data[2..], &mut out)?;
    let trailer = data.get(2 + used..2 + used + 4).ok_or("missing zlib checksum")?;
    if u32::from_be_bytes(trailer.try_into().unwrap()) != adler32(&out) {
        return Err("zlib checksum mismatch".into());
    }
    Ok(out)
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += u32::from(x);
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    b << 16 | a
}

/// Decompresses raw DEFLATE data into `out`; returns the number of input bytes consumed.
pub fn inflate(data: &[u8], out: &mut Vec<u8>) -> R<usize> {
    let mut s = Bits { data, pos: 0, buf: 0, count: 0 };
    loop {
        let last = s.bits(1)? == 1;
        match s.bits(2)? {
            0 => stored(&mut s, out)?,
            1 => {
                let (lit, dist) = fixed_tables();
                codes(&mut s, out, &lit, &dist)?
            }
            2 => {
                let (lit, dist) = dynamic_tables(&mut s)?;
                codes(&mut s, out, &lit, &dist)?
            }
            _ => return Err("invalid deflate block type".into()),
        }
        if last {
            return Ok(s.pos);
        }
    }
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    count: u32,
}

impl Bits<'_> {
    fn bits(&mut self, n: u32) -> R<u32> {
        while self.count < n {
            let byte = *self.data.get(self.pos).ok_or("deflate stream truncated")?;
            self.pos += 1;
            self.buf |= u32::from(byte) << self.count;
            self.count += 8;
        }
        let v = self.buf & ((1u32 << n) - 1);
        self.buf = if n == 32 { 0 } else { self.buf >> n };
        self.count -= n;
        Ok(v)
    }

    fn decode(&mut self, h: &Huffman) -> R<u16> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..=MAX_BITS {
            code |= self.bits(1)? as i32;
            let count = i32::from(h.count[len]);
            if code - count < first {
                return Ok(h.symbol[(index + code - first) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman code".into())
    }
}

struct Huffman {
    count: [u16; MAX_BITS + 1],
    symbol: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> R<Self> {
        let mut count = [0u16; MAX_BITS + 1];
        for &l in lengths {
            count[l as usize] += 1;
        }
        // Over-subscribed sets are invalid; incomplete ones are allowed (single-code distance trees).
        let mut left = 1i32;
        for &c in &count[1..] {
            left = (left << 1) - i32::from(c);
            if left < 0 {
                return Err("over-subscribed Huffman lengths".into());
            }
        }
        let mut offs = [0u16; MAX_BITS + 1];
        for len in 1..MAX_BITS {
            offs[len + 1] = offs[len] + count[len];
        }
        let mut symbol = vec![0u16; lengths.len()];
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbol[offs[l as usize] as usize] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        count[0] = 0;
        Ok(Self { count, symbol })
    }
}

fn stored(s: &mut Bits, out: &mut Vec<u8>) -> R<()> {
    s.buf = 0;
    s.count = 0;
    let head = s.data.get(s.pos..s.pos + 4).ok_or("stored block truncated")?;
    let len = u16::from_le_bytes([head[0], head[1]]);
    if len != !u16::from_le_bytes([head[2], head[3]]) {
        return Err("stored block length mismatch".into());
    }
    s.pos += 4;
    let bytes = s.data.get(s.pos..s.pos + len as usize).ok_or("stored block truncated")?;
    out.extend_from_slice(bytes);
    s.pos += len as usize;
    Ok(())
}

fn fixed_tables() -> (Huffman, Huffman) {
    let mut lit = [0u8; 288];
    lit[..144].fill(8);
    lit[144..256].fill(9);
    lit[256..280].fill(7);
    lit[280..].fill(8);
    (Huffman::new(&lit).unwrap(), Huffman::new(&[5; 30]).unwrap())
}

fn dynamic_tables(s: &mut Bits) -> R<(Huffman, Huffman)> {
    let nlen = s.bits(5)? as usize + 257;
    let ndist = s.bits(5)? as usize + 1;
    let ncode = s.bits(4)? as usize + 4;
    if nlen > 286 || ndist > 30 {
        return Err("bad dynamic block counts".into());
    }
    let mut code_lengths = [0u8; 19];
    for &i in &CODE_LENGTH_ORDER[..ncode] {
        code_lengths[i] = s.bits(3)? as u8;
    }
    let lencode = Huffman::new(&code_lengths)?;
    let mut lengths = vec![0u8; nlen + ndist];
    let mut i = 0;
    while i < nlen + ndist {
        let sym = s.decode(&lencode)?;
        let (value, repeat) = match sym {
            0..=15 => (sym as u8, 1),
            16 => (*lengths.get(i.wrapping_sub(1)).ok_or("repeat with no previous length")?, 3 + s.bits(2)? as usize),
            17 => (0, 3 + s.bits(3)? as usize),
            _ => (0, 11 + s.bits(7)? as usize),
        };
        if i + repeat > nlen + ndist {
            return Err("code lengths overflow".into());
        }
        lengths[i..i + repeat].fill(value);
        i += repeat;
    }
    if lengths[256] == 0 {
        return Err("no end-of-block code".into());
    }
    Ok((Huffman::new(&lengths[..nlen])?, Huffman::new(&lengths[nlen..])?))
}

fn codes(s: &mut Bits, out: &mut Vec<u8>, lit: &Huffman, dist: &Huffman) -> R<()> {
    loop {
        let sym = s.decode(lit)? as usize;
        match sym {
            0..=255 => out.push(sym as u8),
            256 => return Ok(()),
            _ => {
                let i = sym - 257;
                if i >= 29 {
                    return Err("bad length symbol".into());
                }
                let len = LEN_BASE[i] as usize + s.bits(u32::from(LEN_EXTRA[i]))? as usize;
                let d = s.decode(dist)? as usize;
                if d >= 30 {
                    return Err("bad distance symbol".into());
                }
                let back = DIST_BASE[d] as usize + s.bits(u32::from(DIST_EXTRA[d]))? as usize;
                if back > out.len() {
                    return Err("distance too far back".into());
                }
                let start = out.len() - back;
                for k in 0..len {
                    let b = out[start + k];
                    out.push(b);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inflates_known_streams() {
        // zlib.compress(b"hello hello hello hello") — fixed Huffman with a back-reference.
        let z = [
            0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x27, 0x01, 0x68, 0x03, 0x08, 0xb1,
        ];
        assert_eq!(zlib(&z, 0).unwrap(), b"hello hello hello hello");
        // Stored block: zlib.compress(b"abc", 0).
        let z = [0x78, 0x01, 0x01, 0x03, 0x00, 0xfc, 0xff, 0x61, 0x62, 0x63, 0x02, 0x4d, 0x01, 0x27];
        assert_eq!(zlib(&z, 0).unwrap(), b"abc");
    }
}
