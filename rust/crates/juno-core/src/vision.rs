//! The image operations OCR needs, written to match the libraries the Python app uses: OpenCV (resize, perspective
//! crop, contours, rotated rectangles; cv2 5.0), pyclipper (rounded polygon offset; Clipper 6.4.2) and Pillow (the
//! bicubic resampling of Image.resize and thumbnail, greyscale, pasting on white). Close agreement matters: the text
//! RapidOCR reads depends on the exact pixels of each cropped line.

/// An 8-bit image, ``c`` channels interleaved, rows top to bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct Img {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub data: Vec<u8>,
}

impl Img {
    pub fn new(w: usize, h: usize, c: usize) -> Img {
        Img { w, h, c, data: vec![0; w * h * c] }
    }

    pub fn from_raw(w: usize, h: usize, c: usize, data: Vec<u8>) -> Img {
        debug_assert_eq!(data.len(), w * h * c);
        Img { w, h, c, data }
    }

    #[inline]
    fn at(&self, x: usize, y: usize, ch: usize) -> u8 {
        self.data[(y * self.w + x) * self.c + ch]
    }
}

// ------------------------------------------------------------------ OpenCV: resize (INTER_LINEAR)

const RESIZE_BITS: i32 = 11; // INTER_RESIZE_COEF_BITS
const RESIZE_SCALE: f32 = (1 << RESIZE_BITS) as f32;

/// cv2.resize(src, (w, h)) with INTER_LINEAR on 8-bit images: fixed-point weights, as OpenCV computes them.
pub fn resize_linear(src: &Img, w: usize, h: usize) -> Img {
    if w == src.w && h == src.h {
        return src.clone();
    }
    // exactly half the size: OpenCV switches to INTER_AREA, a 2x2 average
    if src.w == w * 2 && src.h == h * 2 {
        let mut out = Img::new(w, h, src.c);
        for y in 0..h {
            for x in 0..w {
                for ch in 0..src.c {
                    let s = src.at(2 * x, 2 * y, ch) as u32
                        + src.at(2 * x + 1, 2 * y, ch) as u32
                        + src.at(2 * x, 2 * y + 1, ch) as u32
                        + src.at(2 * x + 1, 2 * y + 1, ch) as u32;
                    out.data[(y * w + x) * src.c + ch] = ((s + 2) >> 2) as u8;
                }
            }
        }
        return out;
    }
    // (first source index, its weight, the next one's weight). Across, OpenCV moves a position before the first or
    // past the last pixel onto it with all the weight; down, it keeps the weights and only clamps the rows read.
    let axis = |dst: usize, size: usize, across: bool| -> Vec<(i64, i32, i32)> {
        let scale = 1.0 / (dst as f64 / size as f64);
        (0..dst)
            .map(|d| {
                let mut f = ((d as f64 + 0.5) * scale - 0.5) as f32;
                let mut s = f.floor() as i64;
                f -= s as f32;
                if across && s < 0 {
                    f = 0.0;
                    s = 0;
                }
                if across && s >= size as i64 - 1 {
                    f = 0.0;
                    s = size as i64 - 1;
                }
                let a0 = ((1.0 - f) * RESIZE_SCALE).round_ties_even() as i32;
                let a1 = (f * RESIZE_SCALE).round_ties_even() as i32;
                (s, a0, a1)
            })
            .collect()
    };
    let xs: Vec<(usize, i32, i32)> = axis(w, src.w, true).into_iter().map(|(s, a0, a1)| (s as usize, a0, a1)).collect();
    let row = |s: i64| s.clamp(0, src.h as i64 - 1) as usize;
    let ys: Vec<(usize, usize, i32, i32)> = axis(h, src.h, false).into_iter().map(|(s, b0, b1)| (row(s), row(s + 1), b0, b1)).collect();
    let c = src.c;
    // horizontal pass per source row, kept for the rows the vertical pass needs
    let hrow = |sy: usize| -> Vec<i32> {
        let row = &src.data[sy * src.w * c..(sy + 1) * src.w * c];
        let mut out = vec![0i32; w * c];
        for (dx, &(sx, a0, a1)) in xs.iter().enumerate() {
            let next = (sx + 1).min(src.w - 1);
            for ch in 0..c {
                out[dx * c + ch] = row[sx * c + ch] as i32 * a0 + row[next * c + ch] as i32 * a1;
            }
        }
        out
    };
    let mut out = Img::new(w, h, c);
    let mut cache: Option<(usize, usize, Vec<i32>, Vec<i32>)> = None;
    for (dy, &(sy, sy1, b0, b1)) in ys.iter().enumerate() {
        let (r0, r1) = match cache.take() {
            Some((a, b, r0, r1)) if a == sy && b == sy1 => (r0, r1),
            Some((_, b, _, r1)) if b == sy => (r1.clone(), if sy1 == sy { r1 } else { hrow(sy1) }),
            _ => (hrow(sy), hrow(sy1)),
        };
        let dst = &mut out.data[dy * w * c..(dy + 1) * w * c];
        for i in 0..w * c {
            // VResizeLinearVec_32s8u: (S >> 4) * beta, high halves, rounded by 2 bits
            let x0 = (((r0[i] >> 4) as i16 as i32) * b0) >> 16;
            let y0 = (((r1[i] >> 4) as i16 as i32) * b1) >> 16;
            dst[i] = ((x0 + y0 + 2) >> 2).clamp(0, 255) as u8;
        }
        cache = Some((sy, sy1, r0, r1));
    }
    out
}

// ------------------------------------------------------------------ OpenCV: perspective crop (INTER_CUBIC)

/// The 3x3 matrix mapping ``src`` corners onto ``dst`` corners (cv2.getPerspectiveTransform).
pub fn perspective_transform(src: &[[f32; 2]; 4], dst: &[[f32; 2]; 4]) -> [f64; 9] {
    let mut a = [[0f64; 9]; 8];
    for i in 0..4 {
        let (sx, sy) = (src[i][0] as f64, src[i][1] as f64);
        let (dx, dy) = (dst[i][0] as f64, dst[i][1] as f64);
        a[i] = [sx, sy, 1.0, 0.0, 0.0, 0.0, -sx * dx, -sy * dx, dx];
        a[i + 4] = [0.0, 0.0, 0.0, sx, sy, 1.0, -sx * dy, -sy * dy, dy];
    }
    let x = solve(&mut a);
    [x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], 1.0]
}

/// Gaussian elimination with partial pivoting on an augmented 8x9 system.
fn solve(a: &mut [[f64; 9]; 8]) -> [f64; 8] {
    let n = 8;
    for col in 0..n {
        let pivot = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs())).unwrap();
        a.swap(col, pivot);
        let p = a[col][col];
        if p == 0.0 {
            continue;
        }
        for row in col + 1..n {
            let f = a[row][col] / p;
            if f != 0.0 {
                for k in col..=n {
                    a[row][k] -= f * a[col][k];
                }
            }
        }
    }
    let mut x = [0f64; 8];
    for row in (0..n).rev() {
        let mut s = a[row][n];
        for k in row + 1..n {
            s -= a[row][k] * x[k];
        }
        x[row] = if a[row][row] != 0.0 { s / a[row][row] } else { 0.0 };
    }
    x
}

fn invert3(m: &[f64; 9]) -> [f64; 9] {
    let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if det == 0.0 {
        return [0.0; 9];
    }
    let d = 1.0 / det;
    [
        (m[4] * m[8] - m[5] * m[7]) * d,
        (m[2] * m[7] - m[1] * m[8]) * d,
        (m[1] * m[5] - m[2] * m[4]) * d,
        (m[5] * m[6] - m[3] * m[8]) * d,
        (m[0] * m[8] - m[2] * m[6]) * d,
        (m[2] * m[3] - m[0] * m[5]) * d,
        (m[3] * m[7] - m[4] * m[6]) * d,
        (m[1] * m[6] - m[0] * m[7]) * d,
        (m[0] * m[4] - m[1] * m[3]) * d,
    ]
}

/// cv2.warpPerspective with INTER_CUBIC and BORDER_REPLICATE as OpenCV 5 does it on x86: each output pixel samples
/// the source at its exact position (worked out in double, kept as float), with float bicubic weights (A = -0.75)
/// summed row by row in fused multiply-adds and rounded half to even.
pub fn warp_perspective_cubic(src: &Img, m: &[f64; 9], w: usize, h: usize) -> Img {
    let inv = invert3(m).map(|v| v as f32);
    let c = src.c;
    let mut out = Img::new(w, h, c);
    let (big_w, big_h) = (src.w.max(16) as f32, src.h.max(16) as f32);
    let clamp_x = |x: i32| x.clamp(0, src.w as i32 - 1) as usize;
    let clamp_y = |y: i32| y.clamp(0, src.h as i32 - 1) as usize;
    let weights = |alpha: f32| -> [f32; 4] {
        const A: f32 = -0.75;
        let a2 = alpha * alpha;
        let b = 1.0 - alpha;
        let b2 = b * b;
        let w0 = A * alpha * b2;
        let w3 = A * a2 * b;
        let w1 = a2 * ((A + 2.0) * alpha - (A + 3.0)) + 1.0;
        [w0, w1, 1.0 - w0 - w1 - w3, w3]
    };
    for y in 0..h {
        let yf = y as f32;
        let (mx, my, mz) = (yf * inv[1] + inv[2], yf * inv[4] + inv[5], yf * inv[7] + inv[8]);
        for x in 0..w {
            let xf = x as f64;
            let invz = 1.0 / (mz as f64 + inv[6] as f64 * xf);
            let fx = ((mx as f64 + inv[0] as f64 * xf) * invz) as f32;
            let fy = ((my as f64 + inv[3] as f64 * xf) * invz) as f32;
            let fx = fx.clamp(-big_w, big_w * 2.0);
            let fy = fy.clamp(-big_h, big_h * 2.0);
            let (ix, iy) = (fx.floor(), fy.floor());
            let (wx, wy) = (weights(fx - ix), weights(fy - iy));
            let (ix, iy) = (ix as i32 - 1, iy as i32 - 1);
            let cols = [clamp_x(ix), clamp_x(ix + 1), clamp_x(ix + 2), clamp_x(ix + 3)];
            for ch in 0..c {
                let mut acc = 0f32;
                for (k, wyk) in wy.iter().enumerate() {
                    let row = clamp_y(iy + k as i32) * src.w;
                    let v = |j: usize| src.data[(row + cols[j]) * c + ch] as f32;
                    let mut sum = v(1).mul_add(wx[1], v(0) * wx[0]);
                    sum = v(2).mul_add(wx[2], sum);
                    sum = v(3).mul_add(wx[3], sum);
                    acc = sum.mul_add(*wyk, acc);
                }
                out.data[(y * w + x) * c + ch] = acc.round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn norm(a: [f32; 2], b: [f32; 2]) -> f32 {
    let (dx, dy) = (a[0] - b[0], a[1] - b[1]);
    (dx * dx + dy * dy).sqrt()
}

/// RapidOCR's get_rotate_crop_image: the quadrilateral ``points`` cut out and straightened; a crop at least 1.5
/// times taller than wide is turned a quarter to the left (vertical text).
pub fn rotate_crop(src: &Img, points: &[[f32; 2]; 4]) -> Img {
    let w = norm(points[0], points[1]).max(norm(points[2], points[3])) as usize;
    let h = norm(points[0], points[3]).max(norm(points[1], points[2])) as usize;
    let target = [[0.0, 0.0], [w as f32, 0.0], [w as f32, h as f32], [0.0, h as f32]];
    let m = perspective_transform(points, &target);
    let crop = warp_perspective_cubic(src, &m, w, h);
    if crop.w > 0 && crop.h as f64 / crop.w as f64 >= 1.5 {
        rotate90_left(&crop)
    } else {
        crop
    }
}

/// np.rot90: a quarter turn to the left.
pub fn rotate90_left(src: &Img) -> Img {
    let mut out = Img::new(src.h, src.w, src.c);
    for y in 0..out.h {
        for x in 0..out.w {
            for ch in 0..src.c {
                out.data[(y * out.w + x) * src.c + ch] = src.at(src.w - 1 - y, x, ch);
            }
        }
    }
    out
}

/// cv2.rotate(img, ROTATE_180).
pub fn rotate180(src: &Img) -> Img {
    let mut out = src.clone();
    let c = src.c;
    let n = src.w * src.h;
    for i in 0..n {
        out.data[i * c..(i + 1) * c].copy_from_slice(&src.data[(n - 1 - i) * c..(n - i) * c]);
    }
    out
}

/// cv2.copyMakeBorder with black rows above and below.
pub fn pad_rows(src: &Img, top: usize, bottom: usize) -> Img {
    let row = src.w * src.c;
    let mut data = vec![0u8; row * (src.h + top + bottom)];
    data[row * top..row * (top + src.h)].copy_from_slice(&src.data);
    Img::from_raw(src.w, src.h + top + bottom, src.c, data)
}

// ------------------------------------------------------------------ OpenCV: binary maps

/// cv2.dilate with a 2x2 kernel of ones (anchor at its centre: each pixel takes the maximum of itself and its
/// left, upper and upper-left neighbours).
pub fn dilate2(mask: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut v = mask[y * w + x];
            if x > 0 {
                v = v.max(mask[y * w + x - 1]);
            }
            if y > 0 {
                v = v.max(mask[(y - 1) * w + x]);
                if x > 0 {
                    v = v.max(mask[(y - 1) * w + x - 1]);
                }
            }
            out[y * w + x] = v;
        }
    }
    out
}

/// The borders of the regions of a binary map, outer borders and holes alike (cv2.findContours with RETR_LIST):
/// Suzuki and Abe's border following, every border pixel as [x, y].
pub fn find_contours(mask: &[u8], w: usize, h: usize) -> Vec<Vec<[i32; 2]>> {
    // a frame of zeros around the map, so following a border never leaves it
    let (pw, ph) = (w + 2, h + 2);
    let mut f = vec![0i32; pw * ph];
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] != 0 {
                f[(y + 1) * pw + x + 1] = 1;
            }
        }
    }
    // neighbours clockwise on screen (y down), starting at the right: (dx, dy)
    const DIRS: [(i32, i32); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
    let at = |f: &Vec<i32>, x: i32, y: i32| f[y as usize * pw + x as usize];
    let dir_of = |fx: i32, fy: i32, tx: i32, ty: i32| DIRS.iter().position(|&(dx, dy)| dx == tx - fx && dy == ty - fy).unwrap();
    let mut contours = vec![];
    let mut nbd = 1;
    for y in 1..ph as i32 - 1 {
        for x in 1..pw as i32 - 1 {
            let v = at(&f, x, y);
            let (start_from, outer) = if v == 1 && at(&f, x - 1, y) == 0 {
                ((x - 1, y), true)
            } else if v >= 1 && at(&f, x + 1, y) == 0 {
                ((x + 1, y), false)
            } else {
                continue;
            };
            let _ = outer;
            nbd += 1;
            let mut points = vec![];
            // (3.1) clockwise from start_from, the first non-zero neighbour
            let d0 = dir_of(x, y, start_from.0, start_from.1);
            let mut first = None;
            for k in 0..8 {
                let (dx, dy) = DIRS[(d0 + k) % 8];
                if at(&f, x + dx, y + dy) != 0 {
                    first = Some((x + dx, y + dy));
                    break;
                }
            }
            let Some((x1, y1)) = first else {
                f[y as usize * pw + x as usize] = -nbd;
                points.push([x - 1, y - 1]);
                contours.push(points);
                continue;
            };
            let (mut x2, mut y2) = (x1, y1);
            let (mut x3, mut y3) = (x, y);
            loop {
                points.push([x3 - 1, y3 - 1]);
                // (3.3) counter-clockwise from the neighbour after (x2, y2), the first non-zero one
                let d = dir_of(x3, y3, x2, y2);
                let mut examined_right_zero = false;
                let mut next = (x3, y3);
                for k in 1..=8 {
                    let dir = (d + 8 - k) % 8;
                    let (dx, dy) = DIRS[dir];
                    if at(&f, x3 + dx, y3 + dy) != 0 {
                        next = (x3 + dx, y3 + dy);
                        break;
                    }
                    if dir == 0 {
                        examined_right_zero = true;
                    }
                }
                // (3.4)
                let cell = &mut f[y3 as usize * pw + x3 as usize];
                if examined_right_zero {
                    *cell = -nbd;
                } else if *cell == 1 {
                    *cell = nbd;
                }
                // (3.5)
                if next == (x, y) && (x3, y3) == (x1, y1) {
                    break;
                }
                x2 = x3;
                y2 = y3;
                x3 = next.0;
                y3 = next.1;
            }
            contours.push(points);
        }
    }
    contours
}

// ------------------------------------------------------------------ OpenCV: rotated rectangles

/// The convex hull of ``points`` (Andrew's monotone chain), counter-clockwise on screen (y down), no collinear points.
fn convex_hull(points: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut p: Vec<[f32; 2]> = points.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| {
        (a[0] as f64 - o[0] as f64) * (b[1] as f64 - o[1] as f64) - (a[1] as f64 - o[1] as f64) * (b[0] as f64 - o[0] as f64)
    };
    let mut hull: Vec<[f32; 2]> = Vec::with_capacity(p.len() * 2);
    for &pt in &p {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], pt) <= 0.0 {
            hull.pop();
        }
        hull.push(pt);
    }
    let lower = hull.len() + 1;
    for &pt in p.iter().rev().skip(1) {
        while hull.len() >= lower && cross(hull[hull.len() - 2], hull[hull.len() - 1], pt) <= 0.0 {
            hull.pop();
        }
        hull.push(pt);
    }
    hull.pop();
    opencv_start(points, hull)
}

/// Where cv2.convexHull (counter-clockwise, Sklansky's algorithm) starts the same hull: at the rightmost point (the
/// lowest of those), unless the hull's indices in ``points`` run up or down around the cycle, in which case it starts
/// at the smallest (or largest) one, as its own reordering does.
fn opencv_start(points: &[[f32; 2]], hull: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    let n = hull.len();
    if n < 3 {
        return hull;
    }
    let first = hull.iter().enumerate().max_by(|a, b| a.1[0].total_cmp(&b.1[0]).then(a.1[1].total_cmp(&b.1[1]))).map(|(i, _)| i).unwrap();
    let hull: Vec<[f32; 2]> = (0..n).map(|i| hull[(first + i) % n]).collect();
    let index = |p: &[f32; 2]| points.iter().position(|q| q == p).unwrap_or(0);
    let order: Vec<usize> = hull.iter().map(index).collect();
    let (mut min_idx, mut max_idx, mut lt) = (0usize, 0usize, 0usize);
    for i in 1..n {
        let idx = order[i];
        lt += (order[i - 1] < idx) as usize;
        if lt > 1 && lt < i {
            break;
        }
        if idx < order[min_idx] {
            min_idx = i;
        }
        if idx > order[max_idx] {
            max_idx = i;
        }
    }
    let mmdist = max_idx.abs_diff(min_idx);
    if (mmdist == 1 || mmdist == n - 1) && (lt <= 1 || lt >= n - 2) {
        let ascending = (max_idx + 1) % n == min_idx;
        let i0 = if ascending { min_idx } else { max_idx };
        if i0 > 0 {
            let mut j = i0;
            let mut shifted = Vec::with_capacity(n);
            for i in 0..n {
                let next_j = if j + 1 < n { j + 1 } else { 0 };
                shifted.push(hull[j]);
                if i < n - 1 && ascending != (order[j] < order[next_j]) {
                    return hull;
                }
                j = next_j;
            }
            return shifted;
        }
    }
    hull
}

/// cv2.minAreaRect then cv2.boxPoints: the corners of the smallest rotated rectangle around ``points`` and the
/// length of its shorter side. OpenCV's rotating calipers, in single precision as OpenCV does it, with its angle in
/// [-90, 0) degrees (so the corners come in OpenCV's order).
pub fn min_area_rect(points: &[[f32; 2]]) -> ([[f32; 2]; 4], f32) {
    let hull = convex_hull(points);
    let n = hull.len();
    let mut angle = -std::f64::consts::FRAC_PI_2; // a box without rotation, and a single point
    let (mut center, mut size) = ([0f32; 2], [0f32; 2]);
    if n > 2 {
        let out = rotating_calipers(&hull);
        center = [out[0] + (out[2] + out[4]) * 0.5, out[1] + (out[3] + out[5]) * 0.5];
        size = [
            ((out[4] as f64) * (out[4] as f64) + (out[5] as f64) * (out[5] as f64)).sqrt() as f32,
            ((out[2] as f64) * (out[2] as f64) + (out[3] as f64) * (out[3] as f64)).sqrt() as f32,
        ];
        if out[2] == 0.0 && out[3] > 0.0 {
            size.swap(0, 1);
        } else {
            angle = -(out[2] as f64).atan2(out[3] as f64);
        }
    } else if n == 2 {
        center = [(hull[0][0] + hull[1][0]) * 0.5, (hull[0][1] + hull[1][1]) * 0.5];
        let (dx, dy) = (hull[0][0] as f64 - hull[1][0] as f64, hull[0][1] as f64 - hull[1][1] as f64);
        size = [0.0, (dx * dx + dy * dy).sqrt() as f32];
        if dx == 0.0 {
            size.swap(0, 1);
        } else if dy < 0.0 {
            angle = dy.atan2(dx);
            size.swap(0, 1);
        } else if dy > 0.0 {
            angle = -dx.atan2(dy);
        }
    } else if n == 1 {
        center = hull[0];
    }
    let angle = (angle * 180.0 / std::f64::consts::PI) as f32;
    // boxPoints (RotatedRect::points; OpenCV 5 works out each corner from the centre)
    let radians = angle as f64 * std::f64::consts::PI / 180.0;
    let b = radians.cos() as f32 * 0.5;
    let a = radians.sin() as f32 * 0.5;
    let [cx, cy] = center;
    let [w, h] = size;
    let corners = [
        [cx - a * h - b * w, cy + b * h - a * w],
        [cx + a * h - b * w, cy - b * h - a * w],
        [cx + a * h + b * w, cy - b * h + a * w],
        [cx - a * h + b * w, cy + b * h + a * w],
    ];
    (corners, w.min(h))
}

/// OpenCV's rotatingCalipers (CALIPERS_MINAREARECT, a counter-clockwise hull): [corner x, y, side 1 x, y, side 2 x, y].
fn rotating_calipers(points: &[[f32; 2]]) -> [f32; 6] {
    let n = points.len();
    let mut vect = vec![[0f32; 2]; n];
    let mut inv_len = vec![0f32; n];
    let (mut left, mut bottom, mut right, mut top) = (0usize, 0usize, 0usize, 0usize);
    let mut pt0 = points[0];
    let (mut left_x, mut right_x, mut top_y, mut bottom_y) = (pt0[0], pt0[0], pt0[1], pt0[1]);
    for i in 0..n {
        if pt0[0] < left_x {
            left_x = pt0[0];
            left = i;
        }
        if pt0[0] > right_x {
            right_x = pt0[0];
            right = i;
        }
        if pt0[1] > top_y {
            top_y = pt0[1];
            top = i;
        }
        if pt0[1] < bottom_y {
            bottom_y = pt0[1];
            bottom = i;
        }
        let pt = points[if i + 1 < n { i + 1 } else { 0 }];
        let (dx, dy) = ((pt[0] - pt0[0]) as f64, (pt[1] - pt0[1]) as f64);
        vect[i] = [dx as f32, dy as f32];
        inv_len[i] = (1.0 / (dx * dx + dy * dy).sqrt()) as f32;
        pt0 = pt;
    }
    // the first vector is to the right of (clockwise from) the second
    let right_of = |v1: [f32; 2], v2: [f32; 2]| v1[1] * v2[0] + (-v1[0]) * v2[1] < 0.0;
    let mut seq = [bottom, right, top, left];
    let mut minarea = f32::MAX;
    let mut best = (0usize, 0f32, 0f32, 0f32, 0f32, 0usize);
    for _ in 0..n {
        let rot = [
            vect[seq[0]],
            [vect[seq[1]][1], -vect[seq[1]][0]],
            [-vect[seq[2]][0], -vect[seq[2]][1]],
            [-vect[seq[3]][1], vect[seq[3]][0]],
        ];
        let mut main = 0;
        for i in 1..4 {
            if right_of(rot[i], rot[main]) {
                main = i;
            }
        }
        let pindex = seq[main];
        let (lead_x, lead_y) = (vect[pindex][0] * inv_len[pindex], vect[pindex][1] * inv_len[pindex]);
        let (base_a, base_b) = match main {
            0 => (lead_x, lead_y),
            1 => (lead_y, -lead_x),
            2 => (-lead_x, -lead_y),
            _ => (-lead_y, lead_x),
        };
        seq[main] = if seq[main] + 1 == n { 0 } else { seq[main] + 1 };
        let (dx, dy) = (points[seq[1]][0] - points[seq[3]][0], points[seq[1]][1] - points[seq[3]][1]);
        let width = dx * base_a + dy * base_b;
        let (dx, dy) = (points[seq[2]][0] - points[seq[0]][0], points[seq[2]][1] - points[seq[0]][1]);
        let height = -dx * base_b + dy * base_a;
        let area = width * height;
        if area <= minarea {
            minarea = area;
            best = (seq[3], base_a, width, base_b, height, seq[0]);
        }
    }
    let (i0, a1, width, b1, height, i5) = best;
    let (a2, b2) = (-b1, a1);
    let c1 = a1 * points[i0][0] + points[i0][1] * b1;
    let c2 = a2 * points[i5][0] + points[i5][1] * b2;
    let idet = 1.0 / (a1 * b2 - a2 * b1);
    let px = (c1 * b2 - c2 * b1) * idet;
    let py = (a1 * c2 - a2 * c1) * idet;
    [px, py, a1 * width, b1 * width, a2 * height, b2 * height]
}

/// RapidOCR's box_score_fast: the mean of ``values`` (a w x h map) over the quadrilateral ``corners``, its outline
/// included (cv2.fillPoly as a mask, then cv2.mean).
pub fn box_score(values: &[f32], w: usize, h: usize, corners: &[[f32; 2]; 4]) -> f64 {
    let fold = |f: fn(f32, f32) -> f32, i: usize, start: f32| corners.iter().map(|p| p[i]).fold(start, f);
    let xmin = (fold(f32::min, 0, f32::MAX).floor() as i32).clamp(0, w as i32 - 1);
    let xmax = (fold(f32::max, 0, f32::MIN).ceil() as i32).clamp(0, w as i32 - 1);
    let ymin = (fold(f32::min, 1, f32::MAX).floor() as i32).clamp(0, h as i32 - 1);
    let ymax = (fold(f32::max, 1, f32::MIN).ceil() as i32).clamp(0, h as i32 - 1);
    let points: Vec<[i32; 2]> = corners.iter().map(|p| [(p[0] - xmin as f32) as i32, (p[1] - ymin as f32) as i32]).collect();
    let mw = (xmax - xmin + 1) as usize;
    let mh = (ymax - ymin + 1) as usize;
    let mut mask = vec![false; mw * mh];
    let local = points;
    let mut set = |x: i32, y: i32| {
        if x >= 0 && y >= 0 && (x as usize) < mw && (y as usize) < mh {
            mask[y as usize * mw + x as usize] = true;
        }
    };
    // the inside: per row, the span between the polygon's crossings of the row (pixel centres)
    let n = local.len();
    for y in 0..mh as i32 {
        let yc = y as f64;
        let mut lo = f64::MAX;
        let mut hi = f64::MIN;
        for i in 0..n {
            let (a, b) = (local[i], local[(i + 1) % n]);
            let (y0, y1) = (a[1] as f64, b[1] as f64);
            if (yc < y0.min(y1)) || (yc > y0.max(y1)) {
                continue;
            }
            if y0 == y1 {
                lo = lo.min(a[0].min(b[0]) as f64);
                hi = hi.max(a[0].max(b[0]) as f64);
            } else {
                let x = a[0] as f64 + (yc - y0) * (b[0] as f64 - a[0] as f64) / (y1 - y0);
                lo = lo.min(x);
                hi = hi.max(x);
            }
        }
        if lo <= hi {
            for x in lo.ceil() as i32..=hi.floor() as i32 {
                set(x, y);
            }
        }
    }
    // the outline, 8-connected lines between the corners
    for i in 0..n {
        let (a, b) = (local[i], local[(i + 1) % n]);
        let (mut x0, mut y0) = (a[0], a[1]);
        let (dx, dy) = ((b[0] - x0).abs(), -(b[1] - y0).abs());
        let (sx, sy) = (if x0 < b[0] { 1 } else { -1 }, if y0 < b[1] { 1 } else { -1 });
        let mut err = dx + dy;
        loop {
            set(x0, y0);
            if x0 == b[0] && y0 == b[1] {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x0 += sx;
            }
            if e2 <= dx {
                err += dx;
                y0 += sy;
            }
        }
    }
    let (mut sum, mut count) = (0f64, 0usize);
    for y in 0..mh {
        for x in 0..mw {
            if mask[y * mw + x] {
                sum += values[(y + ymin as usize) * w + x + xmin as usize] as f64;
                count += 1;
            }
        }
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}

// ------------------------------------------------------------------ pyclipper: rounded offset

/// Clipper's rounding of a coordinate: half away from zero.
fn round_away(v: f64) -> i64 {
    if v < 0.0 {
        (v - 0.5) as i64
    } else {
        (v + 0.5) as i64
    }
}

/// pyclipper.PyclipperOffset with JT_ROUND and ET_CLOSEDPOLYGON, Execute(delta) for one closed polygon given in
/// float coordinates (pyclipper truncates them to integers): the outline grown by ``delta`` with rounded corners.
/// Clipper's union of the result only tidies the outline, which does not change its convex hull.
pub fn offset_round(polygon: &[[f32; 2]], delta: f64) -> Vec<[i64; 2]> {
    let mut path: Vec<[i64; 2]> = vec![];
    for p in polygon {
        let q = [p[0] as i64, p[1] as i64];
        if path.last() != Some(&q) {
            path.push(q);
        }
    }
    while path.len() > 1 && path.first() == path.last() {
        path.pop();
    }
    if path.len() < 3 {
        return path;
    }
    // Clipper orients closed paths so their area is positive
    let area: f64 = (0..path.len())
        .map(|i| {
            let (a, b) = (path[i], path[(i + 1) % path.len()]);
            (a[0] as f64 + b[0] as f64) * (a[1] as f64 - b[1] as f64)
        })
        .sum::<f64>()
        * -0.5;
    if area < 0.0 {
        path.reverse();
    }
    const ARC_TOLERANCE: f64 = 0.25;
    let y = ARC_TOLERANCE.min(delta.abs() * 0.25);
    let mut steps = std::f64::consts::PI / (1.0 - y / delta.abs()).acos();
    if steps > delta.abs() * std::f64::consts::PI {
        steps = delta.abs() * std::f64::consts::PI;
    }
    let mut sin = (2.0 * std::f64::consts::PI / steps).sin();
    let cos = (2.0 * std::f64::consts::PI / steps).cos();
    let steps_per_rad = steps / (2.0 * std::f64::consts::PI);
    if delta < 0.0 {
        sin = -sin;
    }
    let n = path.len();
    let normals: Vec<[f64; 2]> = (0..n)
        .map(|j| {
            let (a, b) = (path[j], path[(j + 1) % n]);
            let (dx, dy) = ((b[0] - a[0]) as f64, (b[1] - a[1]) as f64);
            if dx == 0.0 && dy == 0.0 {
                return [0.0, 0.0];
            }
            let f = 1.0 / (dx * dx + dy * dy).sqrt();
            [dy * f, -dx * f]
        })
        .collect();
    let mut out = vec![];
    let mut k = n - 1;
    for j in 0..n {
        let (nk, nj) = (normals[k], normals[j]);
        let src = [path[j][0] as f64, path[j][1] as f64];
        let mut sin_a = nk[0] * nj[1] - nj[0] * nk[1];
        let push = |out: &mut Vec<[i64; 2]>, x: f64, y: f64| out.push([round_away(x), round_away(y)]);
        if (sin_a * delta).abs() < 1.0 {
            let cos_a = nk[0] * nj[0] + nj[1] * nk[1];
            if cos_a > 0.0 {
                push(&mut out, src[0] + nk[0] * delta, src[1] + nk[1] * delta);
                k = j;
                continue;
            }
        } else if sin_a > 1.0 {
            sin_a = 1.0;
        } else if sin_a < -1.0 {
            sin_a = -1.0;
        }
        if sin_a * delta < 0.0 {
            push(&mut out, src[0] + nk[0] * delta, src[1] + nk[1] * delta);
            out.push(path[j]);
            push(&mut out, src[0] + nj[0] * delta, src[1] + nj[1] * delta);
        } else {
            let a = sin_a.atan2(nk[0] * nj[0] + nk[1] * nj[1]);
            let count = (round_away(steps_per_rad * a.abs()) as i64).max(1);
            let (mut x, mut y) = (nk[0], nk[1]);
            for _ in 0..count {
                push(&mut out, src[0] + x * delta, src[1] + y * delta);
                let x2 = x;
                x = x * cos - sin * y;
                y = x2 * sin + y * cos;
            }
            push(&mut out, src[0] + nj[0] * delta, src[1] + nj[1] * delta);
        }
        k = j;
    }
    out
}

// ------------------------------------------------------------------ Pillow

const PIL_BITS: u32 = 22; // PRECISION_BITS for 8-bit images

fn pil_bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Pillow's precompute_coeffs for the bicubic filter: per output pixel, the first input pixel and fixed-point weights.
fn pil_coeffs(in_size: usize, in0: f64, in1: f64, out_size: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = (in1 - in0) / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    (0..out_size)
        .map(|xx| {
            let center = in0 + (xx as f64 + 0.5) * scale;
            let ss = 1.0 / filterscale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
            let count = xmax.saturating_sub(xmin);
            let mut k: Vec<f64> = (0..count).map(|x| pil_bicubic((x as f64 + xmin as f64 - center + 0.5) * ss)).collect();
            let total: f64 = k.iter().sum();
            if total != 0.0 {
                for v in &mut k {
                    *v /= total;
                }
            }
            let fixed = k
                .iter()
                .map(|&v| if v < 0.0 { (-0.5 + v * (1u64 << PIL_BITS) as f64) as i32 } else { (0.5 + v * (1u64 << PIL_BITS) as f64) as i32 })
                .collect();
            (xmin, fixed)
        })
        .collect()
}

fn pil_clip(v: i64) -> u8 {
    if v >= (1i64 << PIL_BITS << 8) {
        255
    } else if v <= 0 {
        0
    } else {
        (v >> PIL_BITS) as u8
    }
}

/// Image.resize((w, h), BICUBIC) on an 8-bit L or RGB image, over the source region ``box`` (x0, y0, x1, y1).
fn pil_resample(src: &Img, w: usize, h: usize, bx: (f64, f64, f64, f64)) -> Img {
    let c = src.c;
    let horizontal = w != src.w || bx.0 != 0.0 || bx.2 != w as f64;
    let vertical = h != src.h || bx.1 != 0.0 || bx.3 != h as f64;
    let mut img = src.clone();
    if horizontal {
        let coeffs = pil_coeffs(src.w, bx.0, bx.2, w);
        let mut out = Img::new(w, img.h, c);
        for y in 0..img.h {
            let row = &img.data[y * img.w * c..(y + 1) * img.w * c];
            for (x, (xmin, k)) in coeffs.iter().enumerate() {
                for ch in 0..c {
                    let mut ss: i64 = 1 << (PIL_BITS - 1);
                    for (i, &kv) in k.iter().enumerate() {
                        ss += row[(xmin + i) * c + ch] as i64 * kv as i64;
                    }
                    out.data[(y * w + x) * c + ch] = pil_clip(ss);
                }
            }
        }
        img = out;
    }
    if vertical {
        let coeffs = pil_coeffs(src.h, bx.1, bx.3, h);
        let mut out = Img::new(img.w, h, c);
        for (y, (ymin, k)) in coeffs.iter().enumerate() {
            for x in 0..img.w {
                for ch in 0..c {
                    let mut ss: i64 = 1 << (PIL_BITS - 1);
                    for (i, &kv) in k.iter().enumerate() {
                        ss += img.data[((ymin + i) * img.w + x) * c + ch] as i64 * kv as i64;
                    }
                    out.data[(y * img.w + x) * c + ch] = pil_clip(ss);
                }
            }
        }
        img = out;
    }
    img
}

/// Image.reduce((fx, fy)): each fx x fy block averaged (blocks at the right and bottom edges may be smaller).
fn pil_reduce(src: &Img, fx: usize, fy: usize) -> Img {
    let (w, h, c) = (src.w.div_ceil(fx), src.h.div_ceil(fy), src.c);
    let mut out = Img::new(w, h, c);
    for y in 0..h {
        for x in 0..w {
            let (x0, x1) = (x * fx, ((x + 1) * fx).min(src.w));
            let (y0, y1) = (y * fy, ((y + 1) * fy).min(src.h));
            let n = ((x1 - x0) * (y1 - y0)) as u32;
            for ch in 0..c {
                let mut s = 0u32;
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        s += src.at(xx, yy, ch) as u32;
                    }
                }
                out.data[(y * w + x) * c + ch] = ((s + n / 2) / n) as u8;
            }
        }
    }
    out
}

/// Image.resize(size, BICUBIC, reducing_gap=2.0) as Image.thumbnail calls it: large reductions first average
/// blocks of pixels, then resample the rest.
pub fn pil_resize_reducing(src: &Img, w: usize, h: usize) -> Img {
    let fx = ((src.w as f64 / w as f64 / 2.0) as usize).max(1);
    let fy = ((src.h as f64 / h as f64 / 2.0) as usize).max(1);
    if fx > 1 || fy > 1 {
        let reduced = pil_reduce(src, fx, fy);
        return pil_resample(&reduced, w, h, (0.0, 0.0, src.w as f64 / fx as f64, src.h as f64 / fy as f64));
    }
    pil_resize(src, w, h)
}

/// Image.resize((w, h)) with Pillow's default bicubic filter.
pub fn pil_resize(src: &Img, w: usize, h: usize) -> Img {
    if w == src.w && h == src.h {
        return src.clone();
    }
    pil_resample(src, w, h, (0.0, 0.0, src.w as f64, src.h as f64))
}

/// The size Image.thumbnail((side, side)) gives, or None when the image already fits.
pub fn thumbnail_size(w: usize, h: usize, side: usize) -> Option<(usize, usize)> {
    if side >= w && side >= h {
        return None;
    }
    let aspect = w as f64 / h as f64;
    let (x, y) = (side as f64, side as f64);
    let pick = |a: f64, b: f64, key: &dyn Fn(f64) -> f64| -> usize {
        let best = if key(b) < key(a) { b } else { a };
        (best as usize).max(1)
    };
    Some(if x / y >= aspect {
        let n = y * aspect;
        (pick(n.floor(), n.ceil(), &|v| (aspect - v / y).abs()), side)
    } else {
        let n = x / aspect;
        (side, pick(n.floor(), n.ceil(), &|v| if v == 0.0 { 0.0 } else { (aspect - x / v).abs() }))
    })
}

/// Image.thumbnail((side, side)): shrunk to fit, keeping its shape.
pub fn thumbnail(src: &Img, side: usize) -> Img {
    match thumbnail_size(src.w, src.h, side) {
        Some((w, h)) if (w, h) != (src.w, src.h) => pil_resize_reducing(src, w, h),
        _ => src.clone(),
    }
}

/// Image.convert('L') from RGB: ITU-R 601-2 luma, Pillow's fixed-point weights.
pub fn grey(src: &Img) -> Img {
    if src.c == 1 {
        return src.clone();
    }
    let data = src
        .data
        .chunks_exact(src.c)
        .map(|p| ((p[0] as u32 * 19595 + p[1] as u32 * 38470 + p[2] as u32 * 7471 + 0x8000) >> 16) as u8)
        .collect();
    Img::from_raw(src.w, src.h, 1, data)
}

/// An RGBA image pasted on white with its alpha channel as the mask (Pillow's paste: DIV255 blending).
pub fn on_white(w: usize, h: usize, rgba: &[u8]) -> Img {
    let mut data = Vec::with_capacity(w * h * 3);
    for p in rgba.chunks_exact(4) {
        let m = p[3] as u32;
        for &v in &p[..3] {
            let t = 255 * (255 - m) + v as u32 * m + 128;
            data.push((((t >> 8) + t) >> 8) as u8);
        }
    }
    Img::from_raw(w, h, 3, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offset_matches_pyclipper() {
        // pyclipper: PyclipperOffset().AddPath([[1.9,1.9],[10.7,1.2],[10.6,5.99],[1.1,5.5]], JT_ROUND,
        // ET_CLOSEDPOLYGON); Execute(2.0) -> [[12,0],[12,5],[11,7],[1,7],[-1,6],[-1,1],[0,-1],[10,-1]]
        let out = offset_round(&[[1.9, 1.9], [10.7, 1.2], [10.6, 5.99], [1.1, 5.5]], 2.0);
        let mut got: Vec<[i64; 2]> = out.clone();
        got.sort();
        got.dedup();
        let mut want = vec![[12, 0], [12, 5], [11, 7], [1, 7], [-1, 6], [-1, 1], [0, -1], [10, -1]];
        want.sort();
        // Clipper's union drops points on straight runs; every point it keeps is one of ours
        assert!(want.iter().all(|p| got.contains(p)), "{got:?}");
    }

    #[test]
    fn rectangles_and_contours() {
        // a contour from a real screenshot: OpenCV's corners exactly (an older port gave 347.99997 for 348)
        let rounded: Vec<[f32; 2]> = [
            [350, 713], [349, 714], [349, 715], [348, 716], [348, 724], [349, 725], [465, 725], [466, 724], [466, 714], [465, 713], [436, 713],
            [435, 714], [417, 714], [416, 713], [415, 713], [414, 714], [404, 714], [403, 713], [402, 713], [401, 714], [400, 714], [399, 713],
            [398, 713], [397, 714], [396, 714], [395, 713],
        ]
        .iter()
        .map(|p: &[i32; 2]| [p[0] as f32, p[1] as f32])
        .collect();
        assert_eq!(min_area_rect(&rounded).0, [[466.0, 725.0], [348.0, 725.0], [348.0, 713.0], [466.0, 713.0]]);
        let (rect, side) = min_area_rect(&[[0.0, 0.0], [10.0, 0.0], [10.0, 4.0], [0.0, 4.0], [5.0, 2.0]]);
        assert!((side - 4.0).abs() < 1e-4);
        let xs: Vec<f32> = rect.iter().map(|p| p[0]).collect();
        assert!(xs.iter().any(|&x| x.abs() < 1e-4) && xs.iter().any(|&x| (x - 10.0).abs() < 1e-4));
        // a 4x3 block with a hole in it: one outer border and one hole border
        let mut mask = vec![0u8; 6 * 5];
        for y in 1..4 {
            for x in 1..5 {
                mask[y * 6 + x] = 1;
            }
        }
        mask[2 * 6 + 2] = 0;
        mask[2 * 6 + 3] = 0;
        let contours = find_contours(&mask, 6, 5);
        assert_eq!(contours.len(), 2);
        assert!(contours[0].contains(&[1, 1]) && contours[0].contains(&[4, 3]));
    }

    #[test]
    fn resizing() {
        let src = Img::from_raw(4, 1, 1, vec![0, 100, 200, 255]);
        assert_eq!(resize_linear(&src, 2, 1).data.len(), 2);
        let up = resize_linear(&src, 8, 1);
        assert_eq!(up.data[0], 0);
        assert_eq!(*up.data.last().unwrap(), 255);
        assert_eq!(thumbnail_size(4000, 3000, 2400), Some((2400, 1800)));
        assert_eq!(thumbnail_size(100, 50, 2400), None);
        let grey = pil_resize(&Img::from_raw(2, 2, 1, vec![10, 10, 10, 10]), 1, 1);
        assert_eq!(grey.data, vec![10]);
    }
}


