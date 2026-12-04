use super::*;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Emits a reasoning-only response on its first turn (thinking channel only —
/// no text, no tool call) and plain text afterwards. Drives a child through
/// the reasoning-only scene: the guard must nudge instead of failing, and the
/// task must still complete. `turns` counts LLM calls so the test can pin the
/// nudge round.
struct ReasoningOnlyThenTextStub {
    turns: AtomicUsize,
}

#[async_trait::async_trait]
impl agent_base::llm_trait::LlmProvider for ReasoningOnlyThenTextStub {
    async fn stream(
        &self,
        _request: agent_base::llm_trait::ChatRequest,
    ) -> Result<agent_base::llm_trait::ChatStream, agent_base::llm_trait::LlmError> {
        let turn = self.turns.fetch_add(1, Ordering::SeqCst);
        let chunks: Vec<Result<agent_base::StreamChunk, agent_base::llm_trait::LlmError>> =
            if turn == 0 {
                vec![
                    Ok(agent_base::StreamChunk::Thought(
                        "thinking out loud, nothing to show yet".to_string(),
                    )),
                    Ok(agent_base::StreamChunk::Stop {
                        finish_reason: Some("stop".to_string()),
                    }),
                ]
            } else {
                vec![
                    Ok(agent_base::StreamChunk::Text("child ok".to_string())),
                    Ok(agent_base::StreamChunk::Stop {
                        finish_reason: Some("stop".to_string()),
                    }),
                ]
            };
        Ok(agent_base::llm_trait::ChatStream::new(Box::pin(
            futures_util::stream::iter(chunks),
        )))
    }

    async fn chat(
        &self,
        _request: agent_base::llm_trait::ChatRequest,
    ) -> Result<agent_base::llm_trait::ChatResponse, agent_base::llm_trait::LlmError> {
        // The child guard runs with its LLM judge off, so this is never the
        // judge; return the same answer shape as the stream for safety.
        Ok(agent_base::llm_trait::ChatResponse {
            content: "child ok".to_string(),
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
            name: "reasoning-only-then-text".to_string(),
            model: "stub-model".to_string(),
            version: None,
        }
    }
}

/// Regression probe for sessions 20261122_c2c1e323 and 20261202_95aeb562:
/// a child whose model thinks out loud without answering used to run under
/// the engine's `NoopGuard`, which fails the whole task on that single turn
/// ("model produced only reasoning, no output") and discards the work. The
/// child builder now mounts `DefaultGuard`, which nudges instead — the next
/// turn answers and the task completes.
///
/// Teeth: unmount the guard in `build_child_runtime_with_config` and this
/// test fails — the receipt becomes "task failed: model produced only
/// reasoning, no output" and `turns` stops at 1.
#[tokio::test(flavor = "multi_thread")]
async fn child_survives_reasoning_only_turn() {
    let stub = Arc::new(ReasoningOnlyThenTextStub {
        turns: AtomicUsize::new(0),
    });
    let ma = make_ma_runtime_with(Arc::clone(&stub) as Arc<dyn agent_base::llm_trait::LlmProvider>);

    let path = ma
        .spawn_child(
            "worker",
            "child system prompt".to_string(),
            0,
            false,
            vec![],
        )
        .await
        .expect("spawn child");
    assert_eq!(path, "root/worker");

    assert!(
        ma.send_task("root/worker", "do the thing".to_string(), false)
            .unwrap()
    );

    let result = ma.wait_for_result(Some("root/worker"), 5000).await;
    assert_eq!(result.status, "ok");
    assert_eq!(result.result.as_deref(), Some("child ok"));
    // One reasoning-only turn (nudged) + the answering turn: the task went
    // through the guard's nudge instead of dying on turn one.
    assert_eq!(stub.turns.load(Ordering::SeqCst), 2);
}
