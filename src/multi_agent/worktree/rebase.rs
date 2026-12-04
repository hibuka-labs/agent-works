//! Per-child workspace rebase: the enforcement half of worktree isolation.
//!
//! Business tools bake their `workspace_root` at construction and children
//! share the parent's tool instances, so a worktree child's relative paths
//! would silently resolve against the PARENT's checkout — the exact
//! cross-contamination isolation exists to stop (and the exact mismatch the
//! child prompt's path discipline warns about). [`RebaseTool`] wraps one tool
//! and rewrites the workspace-anchored arguments onto the worktree before
//! delegating:
//!
//! - `path` / `paths` / `working_dir`, when present: relative values join the
//!   worktree root; absolute values pass through verbatim (isolation is not a
//!   sandbox — the approval layer owns escape).
//! - When absent AND optional in the tool's schema: the worktree root is
//!   inserted (a search that would default to the whole workspace now scopes
//!   to the worktree). Required fields are never invented.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use agent_base::{AgentResult, Content, Tool, ToolContext};

#[cfg(test)]
mod tests;

/// One workspace-anchored argument key and how to rewrite it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FieldRule {
    /// A single path string (`path`, `working_dir`).
    Path {
        key: &'static str,
        insert_when_absent: bool,
    },
    /// A list of path strings (`paths`).
    PathList {
        key: &'static str,
        insert_when_absent: bool,
    },
}

impl FieldRule {
    fn key(&self) -> &'static str {
        match self {
            Self::Path { key, .. } | Self::PathList { key, .. } => key,
        }
    }

    fn insert_when_absent(&self) -> bool {
        match self {
            Self::Path {
                insert_when_absent, ..
            }
            | Self::PathList {
                insert_when_absent, ..
            } => *insert_when_absent,
        }
    }
}

/// A [`Tool`] decorator that rebases workspace-anchored arguments onto a
/// per-child worktree root. Wire-transparent: name, description and schema
/// are the inner tool's exactly.
pub struct RebaseTool {
    inner: Arc<dyn Tool>,
    root: PathBuf,
    rules: Vec<FieldRule>,
}

impl RebaseTool {
    pub fn new(inner: Arc<dyn Tool>, root: PathBuf) -> Self {
        let rules = plan_from_schema(&inner.schema());
        Self {
            inner,
            root,
            rules,
        }
    }

    /// Rebase one string value: relative joins the root, absolute is verbatim.
    fn rebase_value(&self, value: &str) -> String {
        let p = Path::new(value);
        if p.is_absolute() {
            value.to_string()
        } else {
            self.root.join(p).to_string_lossy().into_owned()
        }
    }

    /// Rewrite the argument object per the plan. Non-object args pass through.
    fn rewrite(&self, args: &serde_json::Value) -> serde_json::Value {
        let Some(map) = args.as_object() else {
            return args.clone();
        };
        let mut out = map.clone();
        for rule in &self.rules {
            let key = rule.key();
            match rule {
                FieldRule::Path { .. } => match out.get(key).and_then(|v| v.as_str()) {
                    Some(value) => {
                        out.insert(
                            key.to_string(),
                            serde_json::Value::String(self.rebase_value(value)),
                        );
                    }
                    None if rule.insert_when_absent() => {
                        out.insert(
                            key.to_string(),
                            serde_json::Value::String(self.root.to_string_lossy().into_owned()),
                        );
                    }
                    None => {}
                },
                FieldRule::PathList { .. } => match out.get(key).and_then(|v| v.as_array()) {
                    Some(list) => {
                        let rebased: Vec<serde_json::Value> = list
                            .iter()
                            .map(|v| match v.as_str() {
                                Some(s) => serde_json::Value::String(self.rebase_value(s)),
                                None => v.clone(),
                            })
                            .collect();
                        out.insert(key.to_string(), serde_json::Value::Array(rebased));
                    }
                    None if rule.insert_when_absent() => {
                        out.insert(
                            key.to_string(),
                            serde_json::Value::Array(vec![serde_json::Value::String(
                                self.root.to_string_lossy().into_owned(),
                            )]),
                        );
                    }
                    None => {}
                },
            }
        }
        serde_json::Value::Object(out)
    }
}

/// Read the tool's schema and decide what to rewrite. Keys outside the
/// workspace vocabulary are left alone — the plan is derived from the schema,
/// so a tool with no `path`/`working_dir` argument is wrapped untouched.
fn plan_from_schema(schema: &serde_json::Value) -> Vec<FieldRule> {
    let Some(properties) = schema.get("properties").and_then(|v| v.as_object()) else {
        return Vec::new();
    };
    let required: Vec<&str> = schema
        .get("required")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();

    let mut rules = Vec::new();
    for key in ["path", "working_dir"] {
        if let Some(prop) = properties.get(key)
            && prop.get("type").and_then(|v| v.as_str()) == Some("string")
        {
            rules.push(FieldRule::Path {
                key,
                insert_when_absent: !required.contains(&key),
            });
        }
    }
    if let Some(prop) = properties.get("paths")
        && prop.get("type").and_then(|v| v.as_str()) == Some("array")
    {
        rules.push(FieldRule::PathList {
            key: "paths",
            insert_when_absent: !required.contains(&"paths"),
        });
    }
    rules
}

#[async_trait::async_trait]
impl Tool for RebaseTool {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn description(&self) -> &'static str {
        self.inner.description()
    }

    fn schema(&self) -> serde_json::Value {
        self.inner.schema()
    }

    async fn call(&self, args: &serde_json::Value, ctx: &ToolContext) -> AgentResult<Vec<Content>> {
        let rewritten = self.rewrite(args);
        self.inner.call(&rewritten, ctx).await
    }
}
