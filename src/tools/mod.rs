//! Memory tools (Phase 9b): one `Memory` tool — `action="write"` (create or
//! update one memory file and sync the index) or `action="delete"` (remove
//! the file and its index row).
//!
//! A dedicated tool instead of generic file writes so the LLM cannot write
//! broken frontmatter, the index is synced automatically, and writes are
//! serialized through the store's mutex. All actions share one
//! `Arc<MemoryStore>` bound to a single memory directory.
//!
//! Reading needs none of that, so it is not an action: the index row names the
//! file and the resident `Read` tool opens it.

use std::sync::Arc;

use agent_base::{Tool, ToolContext};

use crate::memory::MemoryStore;

mod memory;

pub use memory::MemoryTool;

/// Fixed, LLM-facing description of the memory tool. Substituted into
/// the `{tools_description}` placeholder of the memory prompt template.
pub const MEMORY_TOOLS_DESCRIPTION: &str = "\
`Memory` is the one memory tool:
- `Memory(action=\"write\", name, description, body, type?)` — create or update one memory and sync the index (`type` optional, default `project`).
- `Memory(action=\"delete\", name)` — delete a memory and remove its index line.
- Reading is not a tool: the index is `MEMORY.md` in the memory directory — open it and the files it names with `Read`.";

/// Create the memory tool bound to `store`.
pub fn create_memory_tools(store: Arc<MemoryStore>) -> Vec<Arc<dyn Tool>> {
    vec![Arc::new(MemoryTool::new(store))]
}

/// Best-effort session reference for `metadata.originSessionId`: the session's
/// external id when the consumer provides one (e.g. a UUID), else the numeric id.
fn session_ref(ctx: &ToolContext) -> String {
    ctx.session_id
        .external_id
        .clone()
        .unwrap_or_else(|| ctx.session_id.id.to_string())
}

/// Shared test helpers for the per-tool test modules.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use agent_base::Content;

    /// Extract the text of the first `Content` in a tool result (the memory
    /// tool always returns exactly one text content).
    pub(crate) fn first_text(out: &[Content]) -> String {
        match out.first() {
            Some(Content::Text { text }) => text.clone(),
            _ => String::new(),
        }
    }

    /// A `ToolContext` whose session carries an external id (UUID-like).
    pub(crate) fn ctx_with_external_id(id: &str) -> ToolContext {
        let mut ctx = ToolContext::for_test();
        ctx.session_id.external_id = Some(id.to_string());
        ctx
    }
}

#[cfg(test)]
mod description_guard {
    use super::*;

    /// Value: protects=the tool-choice guidance the memory tool carries — a
    /// description that says only what its tool does leaves the model picking
    /// among near-identical CRUD verbs by guesswork, and that guesswork is
    /// measured (a 67x rise in reasoning bought 18% more tool calls; see
    /// phimint's notes/tool-face-design.md §1.1). fails_when=a description is
    /// cut back to a one-liner or loses its routing markers.
    /// why_new=the descriptions were rewritten to carry routing.
    /// seam=description text; no_claim=that longer is better.
    #[test]
    fn memory_tool_descriptions_route_and_do_not_shrink() {
        let store = Arc::new(crate::memory::MemoryStore::new(
            std::env::temp_dir().join("mem-guard"),
            "MEMORY.md",
        ));
        let tools = create_memory_tools(store);
        for tool in tools {
            let d = tool.description();
            assert!(
                d.chars().count() >= 400,
                "{}: description shrank to a one-liner ({} chars)",
                tool.name(),
                d.chars().count()
            );
            assert!(
                d.contains("Do NOT") || d.contains("Do not") || d.contains("only when"),
                "{}: must say when NOT to use it: {d}",
                tool.name()
            );
        }
    }
}
