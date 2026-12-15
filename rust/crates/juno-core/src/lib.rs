//! Juno's core: the index file shared with the Python app, and search over it.
//! See docs/RUST_REWRITE.md for the plan; each module names the Python code it ports.

pub mod ask;
pub mod chats;
pub mod code_index;
pub mod code_search;
pub mod embed;
pub mod extract;
pub mod index;
pub mod indexer;
pub mod pdf;
pub mod keys;
pub mod proof;
pub mod providers;
pub mod runtime;
pub mod location;
pub mod mcp;
pub mod settings;
pub mod text;

pub use index::{Excerpt, Index, SearchOptions, SearchResult};
pub use indexer::{update, Progress, Summary};
pub use settings::{data_home, Settings};
