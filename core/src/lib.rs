//! pult-core: what every Pult module and every front end (plugin shell, CLI) share.
//!
//! - [`Module`]: the trait a processor implements (parameters in real units, process, report).
//! - [`ParamSpec`]: a parameter's schema: unit, range, step, display and parsing.
//! - [`Session`]: a chain of modules with meters around each one. `Session::handle(json) -> json`
//!   is the ONLY API: the plugin's control socket and the offline CLI both call it, and
//!   `Session::process` is the only audio path, so a live render and an offline one are the same code.
//! - [`chain`]: the readable text form of a chain / of a module's state.
pub mod chain;
pub mod meter;
pub mod module;
pub mod param;
pub mod session;

pub use module::{Module, ModuleInfo};
pub use param::{Kind, ParamSpec, Scale};
pub use session::{Factory, Session};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Words a parameter id must not use: they are keys of the command protocol and of chain files.
pub const RESERVED_IDS: &[&str] = &["cmd", "at", "as", "reset", "chain", "text", "id", "label", "path", "all", "json"];
