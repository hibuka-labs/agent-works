//! Worktree-isolation end-to-end (D 域 #19): a spawned child with
//! `isolation: worktree` gets its own detached checkout, its tools rebase
//! onto it, and its production lands at the root via the receipt pipeline.
//!
//! Acceptance fixtures (design §4): 并行两子代同名文件互不踩 / 干净 patch 可
//! apply / 冲突进收据且产出不丢 / 默认 none 不回归.

use std::collections::VecDeque;
use std::sync::Mutex;

use super::*;
use crate::multi_agent::worktree::WorktreeHandle;

/// Read a file with the line endings normalized.
///
/// The fixture pins `core.autocrlf=false`, but a checkout can still carry the
/// host's endings (a Windows runner's git config, a file written outside the
/// fixture). The contract under test is the CONTENT, not the platform's
/// newline spelling, so the comparison normalizes.
fn read_normalized(path: &std::path::Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .replace("\r\n", "\n")
}

/// A one-commit checkout fixture (the git layer's playground).
fn repo_with_commit() -> tempfile::TempDir {
    let tmp = tempfile::TempDir::new().unwrap();
    let git = |args: &[&str]| {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(tmp.path())
            .args([
                "-c",
                "user.name=phimint-test",
                "-c",
                "user.email=phimint@test.invalid",
                // The fixture's bytes are the contract: without this, a Windows
                // runner's autocrlf rewrites the line endings and every
                // content assertion becomes a platform accident.
                "-c",
                "core.autocrlf=false",
            ])
            .args(args)
            .output()
            .expect("git must run");
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    git(&["init", "-q", "-b", "main"]);
    std::fs::write(tmp.path().join("file.txt"), "base\n").unwrap();
    git(&["add", "-A"]);
    git(&["commit", "-q", "-m", "base"]);
    tmp
}

/// Fixture write tool: records the arguments it RECEIVED (post-rebase) and
/// writes to the path it was given.
#[derive(Default)]
struct WriteFixtureTool {
    seen: Mutex<Vec<(String, String)>>,
}

#[async_trait::async_trait]
impl Tool for WriteFixtureTool {
    fn name(&self) -> &'static str {
        "write_file"
    }
    fn description(&self) -> &'static str {
        "fixture writer"
    }
    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "content": { "type": "string" }
            },
            "required": ["path", "content"]
        })
    }
    async fn call(
        &self,
        args: &serde_json::Value,
        _ctx: &agent_base::ToolContext,
    ) -> agent_base::AgentResult<Vec<agent_base::Content>> {
        let path = args["path"].as_str().unwrap().to_string();
        let content = args["content"].as_str().unwrap().to_string();
        std::fs::write(&path, &content).map_err(|e| {
            agent_base::AgentError::internal(format!("fixture write {path} failed: {e}"))
        })?;
        self.seen.lock().unwrap().push((path, content));
        Ok(vec![agent_base::Content::text("written")])
    }
}

/// Record-only twin of [`WriteFixtureTool`] (no filesystem side effect) for
/// the shared-tree assertions.
#[derive(Default)]
struct RecordFixtureTool {
    seen: Mutex<Vec<String>>,
}

#[async_trait::async_trait]
impl Tool for RecordFixtureTool {
    fn name(&self) -> &'static str {
        "write_file"
    }
    fn description(&self) -> &'static str {
        "fixture recorder"
    }
    fn schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        })
    }
    async fn call(
        &self,
        args: &serde_json::Value,
        _ctx: &agent_base::ToolContext,
    ) -> agent_base::AgentResult<Vec<agent_base::Content>> {
        self.seen
            .lock()
            .unwrap()
            .push(args["path"].as_str().unwrap().to_string());
        Ok(vec![agent_base::Content::text("ok")])
    }
}

/// Emits one queued tool call per REQUEST, then plain text.
///
/// The queue is drained by the request's own turn, not by a global counter:
/// a request whose history already carries a tool result is the second turn
/// (the tool has run), so it gets text and the child ends. Only a request
/// with no tool result yet is the child's FIRST turn, and only those take a
/// queued call.
///
/// The distinction matters because the children share one provider instance.
/// A global FIFO handed the first child both queued calls whenever it
/// happened to reach its second turn before the other child started — the
/// other child then wrote nothing, and the "the two children never stomp
/// each other" claim was a race, not a fact.
struct QueuedCallsStub {
    tool: &'static str,
    calls: Mutex<VecDeque<String>>,
}

impl QueuedCallsStub {
    fn new(tool: &'static str, calls: Vec<String>) -> Self {
        Self {
            tool,
            calls: Mutex::new(calls.into()),
        }
    }
}

#[async_trait::async_trait]
impl agent_base::llm_trait::LlmProvider for QueuedCallsStub {
    async fn stream(
        &self,
        request: agent_base::llm_trait::ChatRequest,
    ) -> Result<agent_base::llm_trait::ChatStream, agent_base::llm_trait::LlmError> {
        // A tool result in the history means this is the turn AFTER the tool
        // ran — the child's final answer, not another call.
        let already_ran_a_tool = request
            .messages
            .iter()
            .any(|m| matches!(m, agent_base::llm_trait::ChatMessage::Tool { .. }));
        let next = if already_ran_a_tool {
            None
        } else {
            self.calls.lock().unwrap().pop_front()
        };
        let chunks: Vec<Result<agent_base::StreamChunk, agent_base::llm_trait::LlmError>> =
            match next {
                Some(arguments) => vec![
                    Ok(agent_base::StreamChunk::ToolCall(serde_json::json!({
                        "delta": { "tool_calls": [
                            { "index": 0, "id": "call_1",
                              "function": { "name": self.tool, "arguments": arguments } }
                        ] }
                    }))),
                    Ok(agent_base::StreamChunk::Stop {
                        finish_reason: Some("tool_calls".to_string()),
                    }),
                ],
                None => vec![
                    Ok(agent_base::StreamChunk::Text("stub done".to_string())),
                    Ok(agent_base::StreamChunk::Stop {
                        finish_reason: Some("stop".to_string()),
                    }),
                ],
            };
        Ok(agent_base::llm_trait::ChatStream::new(Box::pin(
            futures_util::stream::iter(chunks),
        )))
    }

    async fn chat(
        &self,
        _request: agent_base::llm_trait::ChatRequest,
    ) -> Result<agent_base::llm_trait::ChatResponse, agent_base::llm_trait::LlmError> {
        Ok(agent_base::llm_trait::ChatResponse {
            content: "stub done".to_string(),
            tool_calls: vec![],
            usage: agent_base::llm_trait::types::UsageInfo::default(),
            finish_reason: agent_base::llm_trait::response::FinishReason::Stop,
            raw: None,
            reasoning_content: None,
            thinking_signature: None,
        })
    }

    fn capabilities(&self) -> agent_base::llm_trait::Capabilities {
        agent_base::llm_trait::Capabilities::default()
    }

    fn info(&self) -> agent_base::llm_trait::ProviderInfo {
        agent_base::llm_trait::ProviderInfo {
            name: "queued-calls".to_string(),
            model: "stub".to_string(),
            version: None,
        }
    }
}

async fn spawn(
    ma: &Arc<MultiAgentRuntime>,
    name: &str,
    worktree: Option<WorktreeHandle>,
) -> String {
    ma.spawn_child_with_history(
        name,
        "fixture task".to_string(),
        false,
        None,
        None,
        None,
        &agent_base::SessionId::new(1),
        worktree,
    )
    .await
    .expect("spawn")
    .agent_path
}

/// Value: protects=干净 patch 可 apply (design §4) end to end — the child's
/// tool writes into its OWN tree (not the parent's), the wrap-up collects the
/// diff, the root apply lands it, and the receipt says so. fails_when=any
/// link breaks: unrebased write, missing apply, receipt without the verdict.
/// why_new=the whole chain is new. seam=real git + real child loop;
/// no_claim=about multi-task children (documented cumulative-patch seam).
#[tokio::test(flavor = "multi_thread")]
async fn worktree_child_lands_its_production_at_the_root() {
    let repo = repo_with_commit();
    let handle = WorktreeHandle::create(repo.path(), "e2e-apply").expect("create");
    let wt = handle.worktree_dir().to_path_buf();
    let writer = Arc::new(WriteFixtureTool::default());
    let ma = make_ma_runtime_with_tools(
        Arc::new(ToolCallOnceStub::new(
            "write_file",
            r#"{"path":"new.txt","content":"hello"}"#,
        )),
        vec![writer.clone()],
    );

    let path = spawn(&ma, "w", Some(handle)).await;
    ma.send_task(&path, "write it".to_string(), false).unwrap();
    let r = ma.wait_for_result(Some(&path), 10_000).await;
    assert_eq!(r.status, "ok");

    // Rebase: the write landed in the child's own tree, not the parent's.
    let (seen_path, seen_content) = writer.seen.lock().unwrap()[0].clone();
    assert_eq!(seen_path, wt.join("new.txt").to_string_lossy());
    assert_eq!(seen_content, "hello");
    assert!(wt.join("new.txt").exists());

    // Root apply + receipt.
    let receipt = r.result.expect("receipt text");
    assert!(receipt.contains("status=\"applied\""), "{receipt}");
    assert!(receipt.contains("new.txt"), "{receipt}");
    assert_eq!(
        read_normalized(&repo.path().join("new.txt")),
        "hello",
        "the patch must land at the root"
    );

    // Teardown: Done takes the worktree down (claurst's remove form).
    ma.close_agent(&path).unwrap();
    poll_until("worktree removed", || !wt.exists()).await;
}

/// Value: protects=冲突 → 收据含冲突块、子代产出不丢 (design §4) — the root
/// moved under the child; the apply conflicts all-or-nothing, the receipt
/// carries the verdict AND the full patch, and the root keeps its own
/// version. fails_when=the patch is applied anyway, dropped, or the receipt
/// omits it. why_new=the conflict policy is the recovery design.
#[tokio::test(flavor = "multi_thread")]
async fn conflicting_production_rides_the_receipt_un_applied() {
    let repo = repo_with_commit();
    let handle = WorktreeHandle::create(repo.path(), "e2e-conflict").expect("create");
    let writer = Arc::new(WriteFixtureTool::default());
    let ma = make_ma_runtime_with_tools(
        Arc::new(ToolCallOnceStub::new(
            "write_file",
            r#"{"path":"new.txt","content":"hello"}"#,
        )),
        vec![writer.clone()],
    );

    let path = spawn(&ma, "w", Some(handle)).await;
    // The root claims the same name after the worktree was created.
    std::fs::write(repo.path().join("new.txt"), "root's\n").unwrap();
    ma.send_task(&path, "write it".to_string(), false).unwrap();
    let r = ma.wait_for_result(Some(&path), 10_000).await;

    let receipt = r.result.expect("receipt text");
    assert!(receipt.contains("status=\"conflicts\""), "{receipt}");
    assert!(
        receipt.contains("hello"),
        "产出不丢: the child's production rides the receipt: {receipt}"
    );
    assert_eq!(
        read_normalized(&repo.path().join("new.txt")),
        "root's\n",
        "all-or-nothing: a conflict never hard-merges"
    );
}

/// Value: protects=并行两子代改同名文件互不踩 (design §4) — two worktree
/// children writing the same-named file see only their own tree, and their
/// two patches cannot silently overwrite each other at the root (the second
/// one conflicts instead). fails_when=both writes land in one tree, or one
/// patch silently clobbers the other at the root. why_new=互踩 is THE
/// motivation of the whole domain. seam=real git; runs the two tasks
/// concurrently.
#[tokio::test(flavor = "multi_thread")]
async fn parallel_children_same_file_never_stomp_each_other() {
    let repo = repo_with_commit();
    let h1 = WorktreeHandle::create(repo.path(), "e2e-par-1").expect("create");
    let h2 = WorktreeHandle::create(repo.path(), "e2e-par-2").expect("create");
    let (wt1, wt2) = (
        h1.worktree_dir().to_path_buf(),
        h2.worktree_dir().to_path_buf(),
    );
    let writer = Arc::new(WriteFixtureTool::default());
    let ma = make_ma_runtime_with_tools(
        Arc::new(QueuedCallsStub::new(
            "write_file",
            vec![
                r#"{"path":"same.txt","content":"one"}"#.to_string(),
                r#"{"path":"same.txt","content":"two"}"#.to_string(),
            ],
        )),
        vec![writer.clone()],
    );

    let p1 = spawn(&ma, "a", Some(h1)).await;
    let p2 = spawn(&ma, "b", Some(h2)).await;
    ma.send_task(&p1, "write".to_string(), false).unwrap();
    ma.send_task(&p2, "write".to_string(), false).unwrap();
    let r1 = ma.wait_for_result(Some(&p1), 10_000).await;
    let r2 = ma.wait_for_result(Some(&p2), 10_000).await;

    // 不互踩: each tree holds exactly its own version.
    let one = read_normalized(&wt1.join("same.txt"));
    let two = read_normalized(&wt2.join("same.txt"));
    let mut got = [one.as_str(), two.as_str()];
    got.sort();
    assert_eq!(
        got,
        ["one", "two"],
        "each worktree must hold exactly its own version (got {one:?} / {two:?})"
    );

    // The root gets one applied and one conflict — never a silent clobber.
    let (ra, rb) = (r1.result.unwrap_or_default(), r2.result.unwrap_or_default());
    let applied = [ra.as_str(), rb.as_str()]
        .iter()
        .filter(|t| t.contains("status=\"applied\""))
        .count();
    let conflicts = [ra.as_str(), rb.as_str()]
        .iter()
        .filter(|t| t.contains("status=\"conflicts\""))
        .count();
    assert_eq!(applied, 1, "exactly one patch lands: {ra}\n---\n{rb}");
    assert_eq!(conflicts, 1, "exactly one conflicts: {ra}\n---\n{rb}");
}

/// Value: protects=默认 none 路径与现状逐字节一致 (design §4) — without an
/// isolation request the child runs on the shared tree with raw args and the
/// receipt carries no patch section. fails_when=the none path starts rebasing
/// or annotating. why_new=the no-regression bar is the first acceptance.
/// seam=none.
#[tokio::test(flavor = "multi_thread")]
async fn default_spawn_stays_on_the_shared_tree_untouched() {
    let recorder = Arc::new(RecordFixtureTool::default());
    let ma = make_ma_runtime_with_tools(
        Arc::new(ToolCallOnceStub::new("write_file", r#"{"path":"new.txt"}"#)),
        vec![recorder.clone()],
    );

    let path = spawn(&ma, "w", None).await;
    ma.send_task(&path, "write it".to_string(), false).unwrap();
    let r = ma.wait_for_result(Some(&path), 10_000).await;

    assert_eq!(
        recorder.seen.lock().unwrap()[0],
        "new.txt",
        "the none path must not rewrite arguments"
    );
    let receipt = r.result.expect("receipt text");
    assert!(
        !receipt.contains("workspace_patch"),
        "the none path must not annotate the receipt: {receipt}"
    );
}
