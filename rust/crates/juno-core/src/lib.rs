//! Juno's core: the index file shared with the Python app, and search over it.
//! See docs/RUST_REWRITE.md for the plan; each module names the Python code it ports.

pub mod index;
pub mod location;
pub mod settings;
pub mod text;

pub use index::{Excerpt, Index, SearchOptions, SearchResult};
pub use settings::{data_home, Settings};
