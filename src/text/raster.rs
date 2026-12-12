//! Antialiased outline rasterizer using exact signed-area accumulation (the approach
//! popularised by font-rs): each line segment deposits coverage deltas, and a running
//! sum per row yields the final coverage.

pub struct Raster {
    w: usize,
    h: usize,
    acc: Vec<f32>,
}

impl Raster {
    pub fn new(w: usize, h: usize) -> Self {
        Self { w, h, acc: vec![0.0; w * h + 4] }
    }

    /// One TrueType contour: points with an on-curve flag; consecutive off-curve points
    /// imply an on-curve midpoint.
    pub fn contour(&mut self, pts: &[(f32, f32, bool)]) {
        if pts.len() < 2 {
            return;
        }
        let mid = |a: (f32, f32, bool), b: (f32, f32, bool)| ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5);
        // Start on an on-curve point (or the midpoint of two off-curve points).
        let start_idx = pts.iter().position(|p| p.2);
        let (start, order): ((f32, f32), Vec<_>) = match start_idx {
            Some(i) => ((pts[i].0, pts[i].1), pts[i + 1..].iter().chain(&pts[..=i]).copied().collect()),
            None => (mid(pts[pts.len() - 1], pts[0]), pts.iter().copied().chain([pts[0]]).collect()),
        };
        let mut cur = start;
        let mut ctrl: Option<(f32, f32)> = None;
        for p in order {
            let pt = (p.0, p.1);
            match (p.2, ctrl) {
                (true, None) => {
                    self.line(cur, pt);
                    cur = pt;
                }
                (true, Some(c)) => {
                    self.quad(cur, c, pt);
                    cur = pt;
                    ctrl = None;
                }
                (false, None) => ctrl = Some(pt),
                (false, Some(c)) => {
                    let m = ((c.0 + pt.0) * 0.5, (c.1 + pt.1) * 0.5);
                    self.quad(cur, c, m);
                    cur = m;
                    ctrl = Some(pt);
                }
            }
        }
        match ctrl {
            Some(c) => self.quad(cur, c, start),
            None => self.line(cur, start),
        }
    }

    fn quad(&mut self, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32)) {
        let dx = p0.0 - 2.0 * p1.0 + p2.0;
        let dy = p0.1 - 2.0 * p1.1 + p2.1;
        let dd = (dx * dx + dy * dy).sqrt();
        let n = 1 + (dd * 3.0).sqrt().floor() as usize; // ~0.1 px flattening tolerance
        let mut prev = p0;
        for i in 1..=n {
            let t = i as f32 / n as f32;
            let u = 1.0 - t;
            let p = (
                u * u * p0.0 + 2.0 * u * t * p1.0 + t * t * p2.0,
                u * u * p0.1 + 2.0 * u * t * p1.1 + t * t * p2.1,
            );
            self.line(prev, p);
            prev = p;
        }
    }

    fn line(&mut self, p0: (f32, f32), p1: (f32, f32)) {
        if (p0.1 - p1.1).abs() <= f32::EPSILON {
            return;
        }
        let (dir, p0, p1) = if p0.1 < p1.1 { (1.0, p0, p1) } else { (-1.0, p1, p0) };
        let dxdy = (p1.0 - p0.0) / (p1.1 - p0.1);
        let mut x = p0.0;
        if p0.1 < 0.0 {
            x -= p0.1 * dxdy;
        }
        let y_end = (p1.1.ceil().max(0.0) as usize).min(self.h);
        for y in (p0.1.max(0.0) as usize)..y_end {
            let row = y * self.w;
            let dy = ((y + 1) as f32).min(p1.1) - (y as f32).max(p0.1);
            let x_next = x + dxdy * dy;
            let d = dy * dir;
            let (x0, x1) = if x < x_next { (x, x_next) } else { (x_next, x) };
            let x0f = x0.floor();
            let x0i = x0f as isize;
            let x1c = x1.ceil();
            let x1i = x1c as isize;
            let at = |xi: isize| -> Option<usize> {
                let i = row as isize + xi.clamp(0, self.w as isize);
                (i >= 0).then_some(i as usize)
            };
            if x1i <= x0i + 1 {
                let xm = 0.5 * (x + x_next) - x0f;
                if let Some(i) = at(x0i) {
                    self.acc[i] += d - d * xm;
                    self.acc[i + 1] += d * xm;
                }
            } else {
                let s = (x1 - x0).recip();
                let x0frac = x0 - x0f;
                let a0 = 0.5 * s * (1.0 - x0frac) * (1.0 - x0frac);
                let x1frac = x1 - x1c + 1.0;
                let am = 0.5 * s * x1frac * x1frac;
                if let Some(i) = at(x0i) {
                    self.acc[i] += d * a0;
                }
                if x1i == x0i + 2 {
                    if let Some(i) = at(x0i + 1) {
                        self.acc[i] += d * (1.0 - a0 - am);
                    }
                } else {
                    let a1 = s * (1.5 - x0frac);
                    if let Some(i) = at(x0i + 1) {
                        self.acc[i] += d * (a1 - a0);
                    }
                    for xi in x0i + 2..x1i - 1 {
                        if let Some(i) = at(xi) {
                            self.acc[i] += d * s;
                        }
                    }
                    let a2 = a1 + (x1i - x0i - 3) as f32 * s;
                    if let Some(i) = at(x1i - 1) {
                        self.acc[i] += d * (1.0 - a2 - am);
                    }
                }
                if let Some(i) = at(x1i) {
                    self.acc[i] += d * am;
                }
            }
            x = x_next;
        }
    }

    /// Final 8-bit coverage, row-major, `w * h` bytes.
    pub fn coverage(&self) -> Vec<u8> {
        let mut sum = 0.0f32;
        self.acc[..self.w * self.h]
            .iter()
            .map(|&a| {
                sum += a;
                (sum.abs().min(1.0) * 255.0 + 0.5) as u8
            })
            .collect()
    }
}
