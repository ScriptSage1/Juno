//! Pictures and videos for the OCR layer, as juno/extract.py and juno/ocr.py open them: a picture is decoded, turned
//! upright by its EXIF orientation and laid on white where it is transparent; a video is sampled one frame every
//! few seconds through ffmpeg, near-identical frames and repeated text read once.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use image::{DynamicImage, ImageDecoder};
use regex::Regex;
use serde_json::Value;

use crate::extract::{clean, Loc, Passage};
use crate::ocr::Ocr;
use crate::vision::{self, Img};

pub const MAX_VIDEO_BYTES: u64 = 4 * 1024 * 1024 * 1024;
pub const MAX_VIDEO_FRAMES: usize = 120;

/// OCR text worth indexing: at least three real words (drops stray characters read from photos).
pub fn meaningful(text: &str) -> bool {
    static WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\W\d_]{3,}").unwrap());
    WORD.find_iter(text).count() >= 3
}

/// A picture file as an RGB image, upright, transparency on white (Image.open, exif_transpose and prepare).
pub fn open_picture(path: &Path) -> Result<Img, String> {
    Ok(rgb(upright(path)?))
}

/// A picture file as an RGB image, upright, its transparency dropped (exif_transpose, then Image.convert('RGB'), as
/// the picture layer opens it).
pub fn open_picture_rgb(path: &Path) -> Result<Img, String> {
    let picture = upright(path)?;
    Ok(Img::from_raw(picture.width() as usize, picture.height() as usize, 3, picture.to_rgb8().into_raw()))
}

fn upright(path: &Path) -> Result<DynamicImage, String> {
    let reader = image::ImageReader::open(path).map_err(|e| e.to_string())?.with_guessed_format().map_err(|e| e.to_string())?;
    let mut decoder = reader.into_decoder().map_err(|e| e.to_string())?;
    let orientation = decoder.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut picture = DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    picture.apply_orientation(orientation);
    Ok(picture)
}

/// Decoded image bytes (a PNG frame, a rendered page) as RGB.
pub fn decode(bytes: &[u8]) -> Result<Img, String> {
    Ok(rgb(image::load_from_memory(bytes).map_err(|e| e.to_string())?))
}

fn rgb(picture: DynamicImage) -> Img {
    let (w, h) = (picture.width() as usize, picture.height() as usize);
    if picture.color().has_alpha() {
        return vision::on_white(w, h, picture.to_rgba8().as_raw());
    }
    Img::from_raw(w, h, 3, picture.to_rgb8().into_raw())
}

/// The ffmpeg program: JUNO_FFMPEG, else ffmpeg.exe beside Juno's program, else on the PATH.
pub fn ffmpeg(home: &Path) -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("JUNO_FFMPEG").map(PathBuf::from) {
        return path.is_file().then_some(path);
    }
    let name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    let mut places = vec![];
    if let Some(dir) = crate::runtime::program_dir(home) {
        places.push(dir.join(name));
        places.push(dir.join("ffmpeg").join(name));
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        places.push(dir.join(name));
    }
    if let Some(path) = std::env::var_os("PATH") {
        places.extend(std::env::split_paths(&path).map(|dir| dir.join(name)));
    }
    places.into_iter().find(|p| p.is_file())
}

fn hidden(command: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    command
}

/// Runs ffmpeg with ``args``, giving up after ``timeout`` (subprocess.run(..., timeout=...)): its stderr.
fn run(ffmpeg: &Path, args: &[String], timeout: Duration) -> Result<String, String> {
    let mut child = hidden(Command::new(ffmpeg).args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()))
        .spawn()
        .map_err(|e| format!("Could not start ffmpeg: {e}"))?;
    let mut stderr = child.stderr.take();
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        if let Some(err) = stderr.as_mut() {
            use std::io::Read;
            let mut bytes = vec![];
            let _ = err.read_to_end(&mut bytes);
            text = String::from_utf8_lossy(&bytes).into_owned();
        }
        text
    });
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if started.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("ffmpeg took too long".into());
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(reader.join().unwrap_or_default())
}

/// A video's length in seconds (video_duration).
pub fn duration(ffmpeg: &Path, path: &Path) -> Result<f64, String> {
    static DURATION: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)").unwrap());
    let args = vec!["-hide_banner".into(), "-i".into(), path.to_string_lossy().into_owned()];
    let stderr = run(ffmpeg, &args, Duration::from_secs(60))?;
    let found = DURATION.captures(&stderr).ok_or("Not a readable video")?;
    let part = |i: usize| found[i].parse::<f64>().unwrap_or(0.0);
    Ok(part(1) * 3600.0 + part(2) * 60.0 + part(3))
}

/// A folder of its own under the system temp folder, removed when dropped.
struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Result<TempDir, String> {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!("{prefix}{}-{}", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        Ok(TempDir(dir))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Frames of a video, ``step`` seconds apart (the fps filter samples mid-interval), at most ``count``, scaled to
/// ``width`` pixels wide: (frame number, picture), oldest first.
fn frames(ffmpeg: &Path, path: &Path, step: f64, count: usize, width: usize, timeout: Duration, prefix: &str) -> Result<Vec<Img>, String> {
    let dir = TempDir::new(prefix)?;
    let pattern = dir.0.join(if prefix.contains("keyframes") { "k%03d.png" } else { "f%04d.png" });
    let args: Vec<String> = vec![
        "-hide_banner".into(),
        "-loglevel".into(),
        "error".into(),
        "-i".into(),
        path.to_string_lossy().into_owned(),
        "-vf".into(),
        format!("fps=1/{step:.3},scale={width}:-2"),
        "-frames:v".into(),
        count.to_string(),
        pattern.to_string_lossy().into_owned(),
    ];
    run(ffmpeg, &args, timeout)?;
    let mut names: Vec<PathBuf> = std::fs::read_dir(&dir.0).map_err(|e| e.to_string())?.flatten().map(|e| e.path()).collect();
    names.sort();
    names.iter().map(|p| std::fs::read(p).map_err(|e| e.to_string()).and_then(|b| decode(&b))).collect()
}

/// A 160x90 greyscale thumbnail, to compare frames.
fn thumb(picture: &Img) -> Img {
    vision::pil_resize(&vision::grey(picture), 160, 90)
}

/// Whether two thumbnails show the same picture (a still slide, a paused screen).
fn same_picture(a: &Img, previous: Option<&Img>) -> bool {
    let Some(b) = previous else { return false };
    let total: u64 = a.data.iter().zip(&b.data).map(|(x, y)| x.abs_diff(*y) as u64).sum();
    (total as f64 / a.data.len().max(1) as f64) < 0.6
}

/// The share of words two texts have in common.
fn similar(a: &str, b: &str) -> f64 {
    let (a, b) = (a.to_lowercase(), b.to_lowercase());
    let wa: std::collections::HashSet<&str> = a.split_whitespace().collect();
    let wb: std::collections::HashSet<&str> = b.split_whitespace().collect();
    if wa.is_empty() || wb.is_empty() {
        return 0.0;
    }
    wa.intersection(&wb).count() as f64 / wa.union(&wb).count() as f64
}

/// Python's round(x, 1).
fn round1(x: f64) -> f64 {
    format!("{x:.1}").parse().unwrap_or(x)
}

/// The text of a picture file (extract.image).
pub fn picture_passages(ocr: &Ocr, path: &Path) -> Result<Vec<Passage>, String> {
    let text = clean(&ocr.read_text(&open_picture(path)?)?);
    if !meaningful(&text) {
        return Ok(vec![]);
    }
    let mut loc = Loc::new();
    loc.insert("ocr".into(), Value::Bool(true));
    Ok(vec![Passage { kind: "ocr".into(), text, loc }])
}

/// OCR of one frame every ``interval`` seconds (stretched so long videos stay under MAX_VIDEO_FRAMES); near-identical
/// frames and repeated text are read once (extract.video). A cancelled read returns what it has.
pub fn video_passages(ocr: &Ocr, ffmpeg: &Path, path: &Path, interval: f64, cancel: &AtomicBool) -> Result<Vec<Passage>, String> {
    let total = duration(ffmpeg, path)?;
    let step = interval.max(total / MAX_VIDEO_FRAMES as f64).max(1.0);
    let timeout = Duration::from_secs((total * 2.0).max(120.0) as u64);
    let pictures = frames(ffmpeg, path, step, MAX_VIDEO_FRAMES, 1280, timeout, "juno-frames-")?;
    let mut passages = vec![];
    let (mut previous_thumb, mut previous_text): (Option<Img>, String) = (None, String::new());
    for (number, picture) in pictures.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let seconds = round1((number as f64 * step + step / 2.0).min(total));
        let small = thumb(picture);
        if same_picture(&small, previous_thumb.as_ref()) {
            continue;
        }
        previous_thumb = Some(small);
        let text = clean(&ocr.read_text(picture)?);
        if meaningful(&text) && similar(&text, &previous_text) < 0.85 {
            let mut loc = Loc::new();
            loc.insert("seconds".into(), Value::from(seconds));
            loc.insert("ocr".into(), Value::Bool(true));
            passages.push(Passage { kind: "video".into(), text: text.clone(), loc });
            previous_text = text;
        }
    }
    Ok(passages)
}

/// Up to ``count`` frames spread over a video (one ffmpeg call), ``width`` pixels wide, near-identical neighbours
/// dropped: [(seconds, picture)] (extract.video_keyframes).
pub fn video_keyframes(ffmpeg: &Path, path: &Path, count: usize, width: usize) -> Result<Vec<(f64, Img)>, String> {
    let length = duration(ffmpeg, path)?;
    let step = (length / count.max(1) as f64).max(0.04);
    let timeout = Duration::from_secs((length as u64).max(120));
    let mut found = vec![];
    let mut previous: Option<Img> = None;
    for (number, picture) in frames(ffmpeg, path, step, count, width, timeout, "juno-keyframes-")?.into_iter().enumerate() {
        let small = thumb(&picture);
        if same_picture(&small, previous.as_ref()) {
            continue;
        }
        previous = Some(small);
        found.push((round1((number as f64 * step + step / 2.0).min(length)), picture));
    }
    Ok(found)
}

/// The pictures the picture layer embeds for one file, with their locations (_picture_frames in Python): the
/// picture, up to 8 keyframes of a video, or the given pages of a PDF, each at most ``side`` pixels on its longest side.
pub fn picture_frames(home: &Path, path: &str, pages: &[i64], side: usize) -> Result<Vec<(serde_json::Map<String, serde_json::Value>, Img)>, String> {
    use crate::extract::{suffix, VIDEO_SUFFIXES};
    use serde_json::{json, Value};
    let loc = |v: Value| v.as_object().cloned().unwrap_or_default();
    let s = suffix(path);
    if VIDEO_SUFFIXES.contains(&s.as_str()) {
        let program = ffmpeg(home).ok_or("Reading videos needs ffmpeg")?;
        let frames = video_keyframes(&program, Path::new(path), 8, side)?;
        return Ok(frames.into_iter().map(|(seconds, p)| (loc(json!({"visual": true, "seconds": seconds})), p)).collect());
    }
    if s == ".pdf" {
        let pictures = crate::pdf::page_pictures(path, pages, side)?;
        return Ok(pictures.into_iter().map(|(page, p)| (loc(json!({"visual": true, "page": page})), p)).collect());
    }
    let picture = open_picture_rgb(Path::new(path))?;
    Ok(vec![(loc(json!({"visual": true})), vision::thumbnail(&picture, side))])
}

/// What OCR reads in a picture, video or scanned PDF (extract.extract(path, True, interval, pdf_tables=False) in
/// Python): a PDF's pages with text keep it, the rest are read from pictures of the pages.
pub fn ocr_passages(ocr: &Ocr, home: &Path, path: &str, interval: f64, cancel: &AtomicBool) -> Result<Vec<Passage>, crate::extract::ExtractError> {
    use crate::extract::{suffix, ExtractError, IMAGE_SUFFIXES, VIDEO_SUFFIXES};
    let s = suffix(path);
    if s == ".pdf" {
        return crate::pdf::pages_with_ocr(path, &|picture| ocr.read_text(picture));
    }
    if VIDEO_SUFFIXES.contains(&s.as_str()) {
        let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        if size > MAX_VIDEO_BYTES {
            return Err(ExtractError::Unsupported("Video larger than 4 GB".into()));
        }
        let program = ffmpeg(home).ok_or_else(|| ExtractError::Failed("Reading videos needs ffmpeg".into()))?;
        return video_passages(ocr, &program, Path::new(path), interval, cancel).map_err(ExtractError::Failed);
    }
    if IMAGE_SUFFIXES.contains(&s.as_str()) {
        return picture_passages(ocr, Path::new(path)).map_err(ExtractError::Failed);
    }
    Err(ExtractError::Unsupported(format!("{s} is not read by OCR")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_and_frames() {
        assert!(meaningful("Quarterly sales report"));
        assert!(!meaningful("ab 12 x_y"));
        assert!((similar("a b c", "A B d") - 0.5).abs() < 1e-9);
        assert_eq!(round1(12.25), 12.2);
        let a = Img::from_raw(160, 90, 1, vec![100; 160 * 90]);
        let mut b = a.clone();
        assert!(same_picture(&b, Some(&a)));
        b.data.iter_mut().take(160 * 90 / 2).for_each(|v| *v = 110);
        assert!(!same_picture(&b, Some(&a)));
    }
}
