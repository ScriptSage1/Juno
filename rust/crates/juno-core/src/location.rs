//! Where in a file a passage is, in words: 'page 3', 'slide 2', 'October, rows 2–3', 'lines 10–24', 'at 00:25'.
//! A port of location_label and clock in juno/extract.py.

use serde_json::{Map, Value};

pub fn clock(seconds: f64) -> String {
    let s = seconds.max(0.0) as i64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s % 3600 / 60, s % 60)
    } else {
        format!("{:02}:{:02}", s / 60, s % 60)
    }
}

fn text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

fn truthy(loc: &Map<String, Value>, key: &str) -> bool {
    match loc.get(key) {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(_) => true,
    }
}

fn range(loc: &Map<String, Value>, one: &str, many: &str, start: &str, end: &str) -> String {
    let (a, b) = (loc.get(start).map(text).unwrap_or_default(), loc.get(end).map(text).unwrap_or_default());
    if a == b { format!("{one} {a}") } else { format!("{many} {a}–{b}") }
}

pub fn location_label(kind: &str, loc: &Map<String, Value>) -> String {
    let seconds = loc.get("seconds").and_then(Value::as_f64);
    if kind == "picture" || truthy(loc, "visual") {
        if let Some(s) = seconds {
            return format!("picture at {}", clock(s));
        }
        return match loc.get("page") {
            Some(page) => format!("page {} (picture)", text(page)),
            None => "picture".into(),
        };
    }
    let ocr_note = if truthy(loc, "ocr") { " (text read from image)" } else { "" };
    if let Some(s) = seconds {
        return format!("at {}{ocr_note}", clock(s));
    }
    if let Some(slide) = loc.get("slide") {
        return format!("slide {}", text(slide));
    }
    if let Some(sheet) = loc.get("sheet") {
        return format!("{}, {}", text(sheet), range(loc, "row", "rows", "row", "end_row"));
    }
    if let Some(page) = loc.get("page") {
        return format!("page {}{ocr_note}", text(page));
    }
    if loc.contains_key("paragraph") {
        return range(loc, "paragraph", "paragraphs", "paragraph", "end_paragraph");
    }
    if loc.contains_key("line") {
        return range(loc, "line", "lines", "line", "end_line");
    }
    if truthy(loc, "name_only") {
        return "file name".into();
    }
    if truthy(loc, "ocr") { "image text".into() } else { "text".into() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn label(kind: &str, loc: Value) -> String {
        location_label(kind, loc.as_object().unwrap())
    }

    #[test]
    fn labels() {
        assert_eq!(label("page", json!({"page": 3})), "page 3");
        assert_eq!(label("text", json!({"line": 10, "end_line": 24})), "lines 10–24");
        assert_eq!(label("text", json!({"line": 4, "end_line": 4})), "line 4");
        assert_eq!(label("sheet", json!({"sheet": "October", "row": 2, "end_row": 3})), "October, rows 2–3");
        assert_eq!(label("video", json!({"seconds": 25})), "at 00:25");
        assert_eq!(label("picture", json!({})), "picture");
        assert_eq!(label("file", json!({"name_only": true})), "file name");
        assert_eq!(clock(3725.0), "1:02:05");
    }
}
