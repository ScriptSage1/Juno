//! PDF page text through MuPDF, the engine the Python app reads PDFs with (pymupdf): the same text, page by page.
//! Calls go through mupdf-sys's wrapper functions, which catch MuPDF's errors in C and hand them back as values.

use std::ffi::{CStr, CString};
use std::ptr::null_mut;

use mupdf_sys as m;

use crate::extract::{clean, split, ExtractError, Loc, Passage};

/// pymupdf's TEXTFLAGS_TEXT: keep ligatures and whitespace, clip to the page, CIDs for unknown characters.
const TEXT_FLAGS: i32 = 1 | 2 | 64 | 128;

/// Each reading thread has its own MuPDF context. Clones of one context would share its resource store and locks:
/// with 18 threads reading at once they wait on each other, and a 2 ms PDF took 46 ms.
struct Ctx(*mut m::fz_context);

impl Drop for Ctx {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { m::fz_drop_context(self.0) }
        }
    }
}

thread_local! {
    static CONTEXT: Ctx = Ctx(unsafe { new_context() });
}

/// A context for one thread. Not mupdf_new_base_context: that re-initialises one global set of locks on every call
/// (a second thread's call resets locks the first holds, and both hang). A context used by one thread needs no
/// locks; its cache is kept small, as every reading thread has one.
unsafe fn new_context() -> *mut m::fz_context {
    const VERSION: &CStr = c"1.27.2"; // FZ_VERSION of the MuPDF mupdf-sys builds: a mismatch makes MuPDF refuse
    const STORE: usize = 32 << 20;
    let ctx = m::fz_new_context_imp(std::ptr::null(), std::ptr::null(), STORE, VERSION.as_ptr());
    if !ctx.is_null() {
        m::fz_register_document_handlers(ctx);
        m::fz_set_warning_callback(ctx, None, null_mut());
        m::fz_set_error_callback(ctx, None, null_mut());
    }
    ctx
}

/// Runs a wrapper call; its error, if any, becomes the message Python's pymupdf would roughly give.
unsafe fn call<T>(f: impl FnOnce(*mut *mut m::mupdf_error_t) -> T) -> Result<T, String> {
    let mut error: *mut m::mupdf_error_t = null_mut();
    let value = f(&mut error);
    if error.is_null() {
        return Ok(value);
    }
    let message = if (*error).message.is_null() {
        "MuPDF error".to_string()
    } else {
        CStr::from_ptr((*error).message).to_string_lossy().into_owned()
    };
    m::mupdf_drop_error(error);
    Err(message)
}

/// The text of each page, as pymupdf's page.get_text('text') gives it.
pub fn page_texts(path: &str) -> Result<Vec<String>, String> {
    let c = CONTEXT.with(|ctx| ctx.0);
    if c.is_null() {
        return Err("MuPDF could not start".into());
    }
    let name = CString::new(path).map_err(|_| "Bad file name")?;
    unsafe {
        let doc = call(|e| m::mupdf_open_document(c, name.as_ptr(), e))?;
        if doc.is_null() {
            return Err("Cannot open document".into());
        }
        let result = (|| {
            if call(|e| m::mupdf_needs_password(c, doc, e))? {
                return Err("PDF is password-protected".to_string());
            }
            let count = call(|e| m::mupdf_document_page_count(c, doc, e))?;
            let mut pages = Vec::with_capacity(count.max(0) as usize);
            let options = m::fz_stext_options { flags: TEXT_FLAGS, scale: 1.0, clip: std::mem::zeroed() };
            for number in 0..count {
                let page = call(|e| m::mupdf_load_page(c, doc, number, e))?;
                let text = call(|e| m::mupdf_new_stext_page_from_page(c, page, &options, e)).map(|stext| {
                    let text = plain_text(stext);
                    m::fz_drop_stext_page(c, stext);
                    text
                });
                m::fz_drop_page(c, page);
                pages.push(text?);
            }
            Ok(pages)
        })();
        m::fz_drop_document(c, doc);
        result
    }
}

/// The page's text as pymupdf writes it (JM_print_stext_page_as_text): the characters on the page, one newline per
/// line. MuPDF's own printer adds a blank line after every block, which reads differently.
unsafe fn plain_text(page: *mut m::fz_stext_page) -> String {
    let media = (*page).mediabox;
    let infinite = media.x0 > media.x1 || media.y0 > media.y1 || media.x1 - media.x0 > 1e30;
    let mut text = String::new();
    let mut block = (*page).first_block;
    while !block.is_null() {
        if (*block).type_ == 0 {
            // a text block
            let mut line = (*block).u.t.first_line;
            while !line.is_null() {
                let mut last = 0;
                let mut ch = (*line).first_char;
                while !ch.is_null() {
                    let q = (*ch).quad;
                    let xs = [q.ul.x, q.ur.x, q.ll.x, q.lr.x];
                    let ys = [q.ul.y, q.ur.y, q.ll.y, q.lr.y];
                    let (x0, x1) = (xs.iter().cloned().fold(f32::MAX, f32::min), xs.iter().cloned().fold(f32::MIN, f32::max));
                    let (y0, y1) = (ys.iter().cloned().fold(f32::MAX, f32::min), ys.iter().cloned().fold(f32::MIN, f32::max));
                    let overlaps = !(media.x0 >= x1 || media.y0 >= y1 || media.x1 <= x0 || media.y1 <= y0);
                    if infinite || overlaps {
                        last = (*ch).c;
                        text.push(char::from_u32(last as u32).unwrap_or('\u{fffd}'));
                    }
                    ch = (*ch).next;
                }
                if last != 10 && last > 0 {
                    text.push('\n');
                }
                line = (*line).next;
            }
        }
        block = (*block).next;
    }
    text
}

/// Passages of a PDF, page by page. Pages with too little text (scans) are not read: their numbers go to
/// ``deferred`` for OCR (pdf(path, tables=False, deferred=[...]) in Python, layer 2).
pub fn pages(path: &str, deferred: &mut Vec<i64>) -> Result<Vec<Passage>, ExtractError> {
    let texts = page_texts(path).map_err(ExtractError::Failed)?;
    let mut passages = vec![];
    for (index, raw) in texts.iter().enumerate() {
        let number = index as i64 + 1;
        let text = clean(raw);
        if text.chars().count() >= 20 {
            for piece in split(&text) {
                let mut loc = Loc::new();
                loc.insert("page".into(), number.into());
                passages.push(Passage { kind: "page".into(), text: piece, loc });
            }
        } else {
            deferred.push(number);
        }
    }
    Ok(passages)
}
