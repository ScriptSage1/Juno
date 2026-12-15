//! Local OCR, a port of juno/ocr.py and the RapidOCR pipeline it drives: PP-OCRv6 text detection, the PP-OCR mobile
//! angle classifier and PP-OCRv6 recognition, on ONNX Runtime (the ort crate). The same three model files RapidOCR
//! ships, the same pre- and post-processing (crate::vision has the OpenCV and Pillow steps), the same lines out.
//!
//! Engines live in a pool planned from a CPU thread budget, as in Python: up to four engines, each limited to a few
//! threads, so ONNX Runtime doesn't oversubscribe the machine. Reading on the GPU (DirectML) is the Python app's
//! for now: here OCR runs on the CPU.

use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

use crate::vision::{self, Img};

pub const MIN_SCORE: f32 = 0.5;
/// Larger pictures are scaled down first; OCR accuracy doesn't improve past this.
pub const MAX_SIDE: usize = 2400;
const DET_MODEL: &str = "PP-OCRv6_det_small.onnx";
const CLS_MODEL: &str = "ch_ppocr_mobile_v2.0_cls_mobile.onnx";
const REC_MODEL: &str = "PP-OCRv6_rec_small.onnx";
pub const MODELS: [&str; 3] = [DET_MODEL, CLS_MODEL, REC_MODEL];

// RapidOCR's configuration (config.yaml) as Juno uses it
const MIN_SIDE_LEN: usize = 30;
const MAX_SIDE_LEN: usize = 2000;
const MIN_HEIGHT: usize = 30;
const WIDTH_HEIGHT_RATIO: f64 = 8.0;
const DET_LIMIT: usize = 736;
const DET_THRESH: f32 = 0.3;
const BOX_THRESH: f64 = 0.5;
const MAX_CANDIDATES: usize = 1000;
const UNCLIP_RATIO: f64 = 1.6;
const MIN_BOX: f32 = 3.0;
const CLS_SHAPE: (usize, usize) = (48, 192);
const CLS_BATCH: usize = 6;
const CLS_THRESH: f32 = 0.9;
const REC_SHAPE: (usize, usize) = (48, 320);
const REC_BATCH: usize = 6;
const TEXT_SCORE: f32 = 0.5;
const SORT_Y_THRESHOLD: f32 = 10.0;

/// The folder holding the three model files: JUNO_OCR_DIR (development), else an "ocr" folder beside Juno's program.
pub fn model_dir(home: &Path) -> Option<PathBuf> {
    let has_all = |dir: &Path| MODELS.iter().all(|name| dir.join(name).is_file());
    if let Some(dir) = std::env::var_os("JUNO_OCR_DIR").map(PathBuf::from) {
        return has_all(&dir).then_some(dir);
    }
    let mut places = vec![];
    if let Some(dir) = crate::runtime::program_dir(home) {
        places.push(dir.join("ocr"));
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        places.push(dir.join("ocr"));
    }
    places.into_iter().find(|dir| has_all(dir))
}

/// Why OCR can't run on this PC, or None.
pub fn missing(home: &Path) -> Option<String> {
    model_dir(home).is_none().then(|| "Reading text in pictures needs Juno's OCR models (the ocr folder beside Juno)".to_string())
}

/// (engines, threads per engine) for a CPU thread budget (thread_plan in Python).
pub fn thread_plan(budget: usize) -> (usize, usize) {
    let budget = budget.max(1);
    let engines = (budget / 4).clamp(1, 4);
    (engines, (budget / engines).clamp(1, 4))
}

/// One read line: its corners in the picture, text and confidence.
#[derive(Debug, Clone)]
pub struct Line {
    pub corners: [[f32; 2]; 4],
    pub text: String,
    pub score: f32,
}

/// Python's round() to 5 decimals (correctly rounded, ties to even on the exact value).
fn round5(x: f64) -> f64 {
    format!("{x:.5}").parse().unwrap_or(x)
}

/// Python 3's round() of a float to an integer: ties to even.
fn round_even(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// The size RapidOCR scales to: ``ratio`` times each side, then each a multiple of 32.
fn multiple_of_32(h: usize, w: usize, ratio: f64) -> (i64, i64) {
    let rh = (h as f64 * ratio) as i64;
    let rw = (w as f64 * ratio) as i64;
    (round_even(rh as f64 / 32.0) * 32, round_even(rw as f64 / 32.0) * 32)
}

/// ONNX Runtime's environment, one per process.
fn environment() -> Result<&'static ort::environment::Environment, String> {
    static ENV: std::sync::OnceLock<Result<ort::environment::Environment, String>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| ort::init().with_name("juno").build().map_err(|e| e.to_string())).as_ref().map_err(Clone::clone)
}

/// A session on the CPU, as RapidOCR makes it for Juno: every graph optimisation, ``threads`` threads, and no memory
/// arena (pictures come in every size; an arena keeps the largest one's memory, over a gigabyte after a few photos).
fn session(path: &Path, threads: usize) -> Result<Session, String> {
    let fail = |e: ort::Error<_>| e.to_string();
    Session::builder(environment()?)
        .map_err(|e| e.to_string())?
        .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(false).build()])
        .map_err(fail)?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(fail)?
        .with_intra_threads(threads)
        .map_err(fail)?
        .commit_from_file(path)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// RapidOCR with its three sessions.
pub struct Engine {
    det: Session,
    cls: Session,
    rec: Session,
    /// index 0 is the CTC blank, the last a space
    characters: Vec<String>,
}

impl Engine {
    pub fn new(dir: &Path, threads: usize) -> Result<Engine, String> {
        let rec = session(&dir.join(REC_MODEL), threads)?;
        let listed = rec.metadata().map_err(|e| e.to_string())?.custom("character").ok_or("The recognition model has no character list")?;
        let mut characters = vec!["blank".to_string()];
        characters.extend(crate::code_search::split_lines(&listed).into_iter().map(str::to_string));
        characters.push(" ".to_string());
        Ok(Engine { det: session(&dir.join(DET_MODEL), threads)?, cls: session(&dir.join(CLS_MODEL), threads)?, rec, characters })
    }

    /// The lines in an RGB picture (RapidOCR's __call__), in detection order, with corners in its coordinates;
    /// empty and low-confidence lines left out.
    pub fn read(&mut self, original: &Img) -> Result<Vec<Line>, String> {
        let (ori_h, ori_w) = (original.h, original.w);
        // preprocess: the longest side at most 2000, the shortest at least 30, both multiples of 32
        let mut img = original.clone();
        let (mut ratio_h, mut ratio_w) = (1f64, 1f64);
        if img.h.max(img.w) > MAX_SIDE_LEN {
            let ratio = MAX_SIDE_LEN as f64 / img.h.max(img.w) as f64;
            let (rh, rw) = multiple_of_32(img.h, img.w, ratio);
            if rh <= 0 || rw <= 0 {
                return Err("The picture is too small to read".into());
            }
            (ratio_h, ratio_w) = (img.h as f64 / rh as f64, img.w as f64 / rw as f64);
            img = vision::resize_linear(&img, rw as usize, rh as usize);
        }
        if img.h.min(img.w) < MIN_SIDE_LEN {
            let ratio = MIN_SIDE_LEN as f64 / img.h.min(img.w) as f64;
            let (rh, rw) = multiple_of_32(img.h, img.w, ratio);
            if rh <= 0 || rw <= 0 {
                return Err("The picture is too small to read".into());
            }
            (ratio_h, ratio_w) = (img.h as f64 / rh as f64, img.w as f64 / rw as f64);
            img = vision::resize_linear(&img, rw as usize, rh as usize);
        }
        // a low or very wide picture gets black bands above and below
        let mut top = 0usize;
        if img.h <= MIN_HEIGHT || img.w as f64 / img.h as f64 > WIDTH_HEIGHT_RATIO {
            let new_h = (((img.w as f64 / WIDTH_HEIGHT_RATIO) as usize).max(MIN_HEIGHT)) * 2;
            top = (new_h as f64 - img.h as f64).abs() as usize / 2;
            img = vision::pad_rows(&img, top, top);
        }
        let boxes = self.detect(&img)?;
        if boxes.is_empty() {
            return Ok(vec![]);
        }
        let crops: Vec<Img> = boxes.iter().map(|b| vision::rotate_crop(&img, b)).collect();
        let crops = self.classify(crops)?;
        let read = self.recognize(&crops)?;
        let mut lines = vec![];
        for (corners, (text, score)) in boxes.into_iter().zip(read) {
            if text.trim().is_empty() || score < TEXT_SCORE {
                continue;
            }
            let corners = corners.map(|p| {
                let x = ((p[0] - 0.0) * ratio_w as f32).clamp(0.0, ori_w as f32);
                let y = ((p[1] - top as f32) * ratio_h as f32).max(0.0).min(ori_h as f32);
                [x, y]
            });
            lines.push(Line { corners, text, score });
        }
        Ok(lines)
    }

    /// Text detection (TextDetector): the boxes of the lines in ``img``, sorted top to bottom, left to right.
    fn detect(&mut self, img: &Img) -> Result<Vec<[[f32; 2]; 4]>, String> {
        let (h, w) = (img.h, img.w);
        let ratio = if h.min(w) < DET_LIMIT { DET_LIMIT as f64 / h.min(w) as f64 } else { 1.0 };
        let (rh, rw) = multiple_of_32(h, w, ratio);
        if rh <= 0 || rw <= 0 {
            return Ok(vec![]);
        }
        let (rh, rw) = (rh as usize, rw as usize);
        let resized = vision::resize_linear(img, rw, rh);
        let scale = (1.0f64 / 255.0) as f32;
        let mut input = vec![0f32; 3 * rh * rw];
        for (i, px) in resized.data.chunks_exact(3).enumerate() {
            for ch in 0..3 {
                let t = px[ch] as f32 * scale;
                input[ch * rh * rw + i] = ((t as f64 - 0.5) / 0.5) as f32;
            }
        }
        let tensor = Tensor::from_array(([1usize, 3, rh, rw], input)).map_err(|e| e.to_string())?;
        let outputs = self.det.run(ort::inputs![tensor]).map_err(|e| e.to_string())?;
        let (shape, pred) = outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let (ph, pw) = (shape[2] as usize, shape[3] as usize);
        let mask: Vec<u8> = pred.iter().map(|&v| (v > DET_THRESH) as u8).collect();
        let mask = vision::dilate2(&mask, pw, ph);
        let mut boxes: Vec<[[f32; 2]; 4]> = vec![];
        for contour in vision::find_contours(&mask, pw, ph).into_iter().take(MAX_CANDIDATES) {
            let points: Vec<[f32; 2]> = contour.iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
            let (corners, side) = mini_box(&points);
            if side < MIN_BOX {
                continue;
            }
            if BOX_THRESH > vision::box_score(pred, pw, ph, &corners) {
                continue;
            }
            let grown: Vec<[f32; 2]> = unclip(&corners).iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
            if grown.is_empty() {
                continue;
            }
            let (corners, side) = mini_box(&grown);
            if side < MIN_BOX + 2.0 {
                continue;
            }
            let corners = corners.map(|p| {
                let x = (p[0] / pw as f32 * w as f32).round_ties_even().clamp(0.0, w as f32);
                let y = (p[1] / ph as f32 * h as f32).round_ties_even().clamp(0.0, h as f32);
                [x as i32 as f32, y as i32 as f32]
            });
            boxes.push(corners);
        }
        // filter_det_res: corners clockwise from top left, inside the picture, more than 3 pixels each way
        let mut kept = vec![];
        for corners in boxes {
            let ordered = clockwise(&corners).map(|p| [(p[0].max(0.0).min((w - 1) as f32)) as i32 as f32, (p[1].max(0.0).min((h - 1) as f32)) as i32 as f32]);
            let side = |a: [f32; 2], b: [f32; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt() as i32;
            if side(ordered[0], ordered[1]) <= 3 || side(ordered[0], ordered[3]) <= 3 {
                continue;
            }
            kept.push(ordered);
        }
        // sorted_boxes: by the top-left y (stable), lines that start within 10 pixels of the previous one are one
        // row, rows left to right
        kept.sort_by(|a, b| a[0][1].total_cmp(&b[0][1]));
        let mut line = 0;
        let mut keyed: Vec<(usize, f32, [[f32; 2]; 4])> = vec![];
        for (i, b) in kept.iter().enumerate() {
            if i > 0 && b[0][1] - kept[i - 1][0][1] >= SORT_Y_THRESHOLD {
                line += 1;
            }
            keyed.push((line, b[0][0], *b));
        }
        keyed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        Ok(keyed.into_iter().map(|(_, _, b)| b).collect())
    }

    /// The angle classifier (TextClassifier): crops read upside down are turned the right way up.
    fn classify(&mut self, mut crops: Vec<Img>) -> Result<Vec<Img>, String> {
        let (ch, cw) = CLS_SHAPE;
        let mut order: Vec<usize> = (0..crops.len()).collect();
        order.sort_by(|&a, &b| (crops[a].w as f64 / crops[a].h as f64).total_cmp(&(crops[b].w as f64 / crops[b].h as f64)));
        for batch in order.chunks(CLS_BATCH) {
            let mut input = vec![0f32; batch.len() * 3 * ch * cw];
            for (n, &i) in batch.iter().enumerate() {
                normalise_into(&crops[i], ch, cw, &mut input[n * 3 * ch * cw..(n + 1) * 3 * ch * cw]);
            }
            let tensor = Tensor::from_array(([batch.len(), 3, ch, cw], input)).map_err(|e| e.to_string())?;
            let outputs = self.cls.run(ort::inputs![tensor]).map_err(|e| e.to_string())?;
            let (_, probs) = outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            for (n, &i) in batch.iter().enumerate() {
                let (p0, p180) = (probs[n * 2], probs[n * 2 + 1]);
                if p180 > p0 && p180 > CLS_THRESH {
                    crops[i] = vision::rotate180(&crops[i]);
                }
            }
        }
        Ok(crops)
    }

    /// Text recognition (TextRecognizer): each crop's text and confidence, CTC-decoded.
    fn recognize(&mut self, crops: &[Img]) -> Result<Vec<(String, f32)>, String> {
        let (rh, rw) = REC_SHAPE;
        let ratio = |img: &Img| img.w as f64 / img.h as f64;
        let mut order: Vec<usize> = (0..crops.len()).collect();
        order.sort_by(|&a, &b| ratio(&crops[a]).total_cmp(&ratio(&crops[b])));
        let mut out = vec![(String::new(), 0f32); crops.len()];
        for batch in order.chunks(REC_BATCH) {
            let max_ratio = batch.iter().map(|&i| ratio(&crops[i])).fold(rw as f64 / rh as f64, f64::max);
            let width = (rh as f64 * max_ratio) as usize;
            let mut input = vec![0f32; batch.len() * 3 * rh * width];
            for (n, &i) in batch.iter().enumerate() {
                normalise_into(&crops[i], rh, width, &mut input[n * 3 * rh * width..(n + 1) * 3 * rh * width]);
            }
            let tensor = Tensor::from_array(([batch.len(), 3, rh, width], input)).map_err(|e| e.to_string())?;
            let outputs = self.rec.run(ort::inputs![tensor]).map_err(|e| e.to_string())?;
            let (shape, preds) = outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            let (steps, classes) = (shape[1] as usize, shape[2] as usize);
            for (n, &i) in batch.iter().enumerate() {
                let mut text = String::new();
                let mut confs: Vec<f64> = vec![];
                let mut previous = usize::MAX;
                for t in 0..steps {
                    let row = &preds[(n * steps + t) * classes..(n * steps + t + 1) * classes];
                    let (mut best, mut prob) = (0usize, row[0]);
                    for (k, &v) in row.iter().enumerate().skip(1) {
                        if v > prob {
                            best = k;
                            prob = v;
                        }
                    }
                    if best != 0 && best != previous {
                        text.push_str(self.characters.get(best).map(String::as_str).unwrap_or(""));
                        confs.push(round5(prob as f64));
                    }
                    previous = best;
                }
                let mean = if confs.is_empty() { 0.0 } else { confs.iter().sum::<f64>() / confs.len() as f64 };
                out[i] = (text, round5(mean) as f32);
            }
        }
        Ok(out)
    }
}

/// get_mini_boxes: the smallest rotated rectangle around ``points``, corners ordered top-left, top-right,
/// bottom-right, bottom-left (by RapidOCR's rule), and its shorter side.
fn mini_box(points: &[[f32; 2]]) -> ([[f32; 2]; 4], f32) {
    let (corners, side) = vision::min_area_rect(points);
    let mut p = corners.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0])); // Python's sorted: stable
    let (i1, i4) = if p[1][1] > p[0][1] { (0, 1) } else { (1, 0) };
    let (i2, i3) = if p[3][1] > p[2][1] { (2, 3) } else { (3, 2) };
    ([p[i1], p[i2], p[i3], p[i4]], side)
}

/// The box grown by area * 1.6 / perimeter, with rounded corners (unclip, through pyclipper).
fn unclip(corners: &[[f32; 2]; 4]) -> Vec<[i64; 2]> {
    let n = corners.len();
    let (mut area, mut length) = (0f64, 0f64);
    for i in 0..n {
        let (a, b) = (corners[i], corners[(i + 1) % n]);
        area += a[0] as f64 * b[1] as f64 - b[0] as f64 * a[1] as f64;
        length += ((b[0] as f64 - a[0] as f64).powi(2) + (b[1] as f64 - a[1] as f64).powi(2)).sqrt();
    }
    let area = area.abs() / 2.0;
    if length == 0.0 {
        return vec![];
    }
    vision::offset_round(corners, area * UNCLIP_RATIO / length)
}

/// order_points_clockwise: top-left, top-right, bottom-right, bottom-left.
fn clockwise(points: &[[f32; 2]; 4]) -> [[f32; 2]; 4] {
    let mut by_x = points.to_vec();
    by_x.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut left = [by_x[0], by_x[1]];
    let mut right = [by_x[2], by_x[3]];
    left.sort_by(|a, b| a[1].total_cmp(&b[1]));
    right.sort_by(|a, b| a[1].total_cmp(&b[1]));
    [left[0], right[0], right[1], left[1]]
}

/// A crop scaled to ``height`` (at most ``width`` wide, keeping its shape), as CHW floats in [-1, 1], padded with
/// zeros to ``width`` (resize_norm_img).
fn normalise_into(crop: &Img, height: usize, width: usize, out: &mut [f32]) {
    let ratio = crop.w as f64 / crop.h as f64;
    let wanted = (height as f64 * ratio).ceil();
    let resized_w = if wanted > width as f64 { width } else { wanted as usize };
    let resized = vision::resize_linear(crop, resized_w.max(1), height);
    for y in 0..height {
        for x in 0..resized.w.min(width) {
            for ch in 0..3 {
                let v = resized.data[(y * resized.w + x) * 3 + ch] as f32 / 255.0;
                out[ch * height * width + y * width + x] = (v - 0.5) / 0.5;
            }
        }
    }
}

/// The engine pool: engines are created on first use, up to the planned number, and lent out one picture at a time.
pub struct Ocr {
    dir: PathBuf,
    engines: usize,
    threads: usize,
    idle: Mutex<(Vec<Engine>, usize)>,
    returned: Condvar,
}

impl Ocr {
    /// A pool for a CPU thread ``budget`` (configure in Python, on the CPU).
    pub fn new(dir: PathBuf, budget: usize) -> Ocr {
        let (engines, threads) = thread_plan(budget);
        Ocr { dir, engines, threads, idle: Mutex::new((vec![], 0)), returned: Condvar::new() }
    }

    /// How many pictures can be read at once.
    pub fn engine_count(&self) -> usize {
        self.engines
    }

    fn borrow(&self) -> Result<Engine, String> {
        let mut state = self.idle.lock().unwrap();
        loop {
            if let Some(engine) = state.0.pop() {
                return Ok(engine);
            }
            if state.1 < self.engines {
                state.1 += 1;
                drop(state);
                let made = Engine::new(&self.dir, self.threads);
                if made.is_err() {
                    self.idle.lock().unwrap().1 -= 1;
                }
                return made;
            }
            state = self.returned.wait(state).unwrap();
        }
    }

    fn give_back(&self, engine: Engine) {
        self.idle.lock().unwrap().0.push(engine);
        self.returned.notify_one();
    }

    /// The text in an RGB picture, as lines in reading order (read_text in Python): pieces of one line joined by
    /// spaces, left to right.
    pub fn read_text(&self, picture: &Img) -> Result<String, String> {
        Ok(layout(&self.read_lines(picture)?))
    }

    /// The lines OCR finds in an RGB picture, before layout (corners in the prepared picture's pixels).
    pub fn read_lines(&self, picture: &Img) -> Result<Vec<Line>, String> {
        if picture.w.min(picture.h) < 8 {
            return Ok(vec![]);
        }
        let prepared = vision::thumbnail(picture, MAX_SIDE);
        let mut engine = self.borrow()?;
        let result = engine.read(&prepared);
        self.give_back(engine);
        result
    }
}

/// Lines in reading order: sorted by top edge, a line starting within 0.6 of a line height of the previous one
/// joins its row, each row left to right.
pub fn layout(lines: &[Line]) -> String {
    let mut found: Vec<(f32, f32, f32, &str)> = vec![];
    for line in lines {
        let text = line.text.trim();
        if line.score < MIN_SCORE || text.is_empty() {
            continue;
        }
        let ys = line.corners.map(|p| p[1]);
        let xs = line.corners.map(|p| p[0]);
        let top = ys.iter().cloned().fold(f32::MAX, f32::min);
        let bottom = ys.iter().cloned().fold(f32::MIN, f32::max);
        let left = xs.iter().cloned().fold(f32::MAX, f32::min);
        found.push((top, left, bottom - top, text));
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.total_cmp(&b.2)).then(a.3.cmp(b.3)));
    let mut rows: Vec<Vec<(f32, &str)>> = vec![];
    let mut current: Vec<(f32, &str)> = vec![];
    let mut last: Option<(f32, f32)> = None;
    for (top, left, height, text) in found {
        if let Some((last_top, last_height)) = last {
            if top - last_top > last_height.max(height) * 0.6 {
                rows.push(std::mem::take(&mut current));
            }
        }
        current.push((left, text));
        last = Some((top, height));
    }
    if !current.is_empty() {
        rows.push(current);
    }
    rows.into_iter()
        .map(|mut row| {
            row.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
            row.into_iter().map(|(_, t)| t).collect::<Vec<_>>().join(" ")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_and_layout() {
        assert_eq!(thread_plan(1), (1, 1));
        assert_eq!(thread_plan(18), (4, 4));
        assert_eq!(thread_plan(6), (1, 4));
        assert_eq!(multiple_of_32(100, 300, 1.0), (96, 288));
        assert_eq!(multiple_of_32(48, 80, 1.0), (64, 64)); // 1.5 and 2.5 both round to the even 2
        let line = |y: f32, x: f32, text: &str| Line { corners: [[x, y], [x + 50.0, y], [x + 50.0, y + 20.0], [x, y + 20.0]], text: text.into(), score: 0.9 };
        let text = layout(&[line(100.0, 10.0, "second"), line(0.0, 200.0, "world"), line(5.0, 0.0, "hello"), line(100.0, 300.0, "row")]);
        assert_eq!(text, "hello world\nsecond row");
    }
}
