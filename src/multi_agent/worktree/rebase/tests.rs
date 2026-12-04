//! Rebase semantics against fixture tools with real schemas.

use std::sync::{Arc, Mutex};

use agent_base::{AgentResult, Content, Tool, ToolContext};

use super::RebaseTool;

/// Records the arguments it was called with; schema is supplied per test.
struct RecordingTool {
    name: &'static str,
    schema: serde_json::Value,
    seen: Mutex<Vec<serde_json::Value>>,
}

#[async_trait::async_trait]
impl Tool for RecordingTool {
    fn name(&self) -> &'static str {
        self.name
    }
    fn description(&self) -> &'static str {
        "fixture"
    }
    fn schema(&self) -> serde_json::Value {
        self.schema.clone()
    }
    async fn call(
        &self,
        args: &serde_json::Value,
        _ctx: &ToolContext,
    ) -> AgentResult<Vec<Content>> {
        self.seen.lock().unwrap().push(args.clone());
        Ok(vec![Content::text("ok")])
    }
}

fn ctx() -> ToolContext {
    ToolContext::for_test()
}

fn opt_string_schema(key: &str) -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": { key: { "type": "string" } },
        "required": []
    })
}

fn required_string_schema(key: &str) -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": { key: { "type": "string" } },
        "required": [key]
    })
}

/// Value: protects=the core isolation guarantee — every relative
/// workspace-anchored argument must land in the child's own worktree, or two
/// "isolated" children write the same parent file and the feature is a lie.
/// fails_when=a relative path reaches the inner tool unrebased, or the absent
/// optional default still points at the parent workspace. why_new=the wrapper
/// is the enforcement seam; nothing else knows the arg vocabulary.
/// seam=args rewriting; no_claim=about absolute paths (they pass through).
#[tokio::test(flavor = "multi_thread")]
async fn relative_paths_rebase_and_absolutes_pass_through() {
    let inner = Arc::new(RecordingTool {
        name: "read_file",
        schema: opt_string_schema("path"),
        seen: Mutex::new(Vec::new()),
    });
    let worktree = std::path::PathBuf::from("/wt");
    let tool = RebaseTool::new(inner.clone(), worktree.clone());

    tool.call(&serde_json::json!({"path": "src/a.rs"}), &ctx())
        .await
        .unwrap();
    tool.call(&serde_json::json!({"path": "/etc/hosts"}), &ctx())
        .await
        .unwrap();
    tool.call(&serde_json::json!({}), &ctx()).await.unwrap();

    let seen = inner.seen.lock().unwrap();
    assert_eq!(
        seen[0]["path"],
        serde_json::json!(worktree.join("src/a.rs").to_string_lossy()),
        "relative joins the worktree"
    );
    assert_eq!(
        seen[1]["path"],
        serde_json::json!("/etc/hosts"),
        "absolute passes through (isolation, not sandbox)"
    );
    assert_eq!(
        seen[2]["path"],
        serde_json::json!(worktree.to_string_lossy()),
        "an absent OPTIONAL path defaults to the worktree, not the parent workspace"
    );
}

/// Value: protects=the shell seam — `execute_command`-shaped tools take
/// `working_dir` and default to the process cwd (the PARENT's checkout) when
/// it is absent; a worktree child running git or cargo must run in its own
/// tree. fails_when=an absent/relative working_dir reaches the inner tool
/// unanchored. why_new=the cwd default is invisible in the args. seam=none.
#[tokio::test(flavor = "multi_thread")]
async fn working_dir_rebases_and_defaults_to_the_worktree() {
    let inner = Arc::new(RecordingTool {
        name: "execute_command",
        schema: opt_string_schema("working_dir"),
        seen: Mutex::new(Vec::new()),
    });
    let worktree = std::path::PathBuf::from("/wt");
    let tool = RebaseTool::new(inner.clone(), worktree.clone());

    tool.call(&serde_json::json!({}), &ctx()).await.unwrap();
    tool.call(&serde_json::json!({"working_dir": "sub"}), &ctx())
        .await
        .unwrap();
    tool.call(&serde_json::json!({"working_dir": "/srv/other"}), &ctx())
        .await
        .unwrap();

    let seen = inner.seen.lock().unwrap();
    assert_eq!(
        seen[0]["working_dir"],
        serde_json::json!(worktree.to_string_lossy())
    );
    assert_eq!(
        seen[1]["working_dir"],
        serde_json::json!(worktree.join("sub").to_string_lossy())
    );
    assert_eq!(seen[2]["working_dir"], serde_json::json!("/srv/other"));
}

/// Value: protects=the required/optional split — inventing a `path` for a
/// tool that requires one would turn a child's schema error into a surprise
/// write to the worktree root. fails_when=the wrapper inserts into required
/// fields. why_new=the insert rule must be schema-aware. seam=schema parse.
#[tokio::test(flavor = "multi_thread")]
async fn required_paths_rebase_but_are_never_invented() {
    let inner = Arc::new(RecordingTool {
        name: "write_file",
        schema: required_string_schema("path"),
        seen: Mutex::new(Vec::new()),
    });
    let worktree = std::path::PathBuf::from("/wt");
    let tool = RebaseTool::new(inner.clone(), worktree.clone());

    tool.call(
        &serde_json::json!({"path": "notes.md", "content": "hi"}),
        &ctx(),
    )
    .await
    .unwrap();
    tool.call(&serde_json::json!({"content": "hi"}), &ctx())
        .await
        .unwrap();

    let seen = inner.seen.lock().unwrap();
    assert_eq!(
        seen[0]["path"],
        serde_json::json!(worktree.join("notes.md").to_string_lossy())
    );
    assert!(
        seen[1].get("path").is_none(),
        "a REQUIRED path is never invented: {:?}",
        seen[1]
    );
}

/// Value: protects=wire transparency — the wrapped tool must look exactly
/// like the inner one to the model (same name/description/schema), or the
/// face count pins and the model's routing break. fails_when=wrapping changes
/// any of the three. why_new=the wrapper rides the registration loop.
#[tokio::test(flavor = "multi_thread")]
async fn wrapper_is_wire_transparent_and_leaves_other_args_alone() {
    let inner = Arc::new(RecordingTool {
        name: "read_file",
        schema: opt_string_schema("path"),
        seen: Mutex::new(Vec::new()),
    });
    let tool = RebaseTool::new(inner.clone(), std::path::PathBuf::from("/wt"));

    assert_eq!(tool.name(), "read_file");
    assert_eq!(tool.description(), "fixture");
    assert_eq!(tool.schema(), opt_string_schema("path"));

    tool.call(&serde_json::json!({"path": "a.rs", "offset": 7}), &ctx())
        .await
        .unwrap();
    let seen = inner.seen.lock().unwrap();
    assert_eq!(
        seen[0]["offset"],
        serde_json::json!(7),
        "other args untouched"
    );
}
