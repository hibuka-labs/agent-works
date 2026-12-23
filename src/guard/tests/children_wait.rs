//! The children-in-flight exemption (session 20261223_dfc48186).
//!
//! A turn that parks on dispatched sub-agents ("launched, will summarize
//! when the reports return") is the product's own fan-in protocol, not an
//! incomplete answer — the reports arrive as a synthetic turn and the run
//! continues on its own. The completion judge cannot see that state (it
//! sees only inputs and the narrative), and its "Continue working" nudge
//! made the model redo the children's work itself: double tokens and two
//! copies of the same analysis in one context.
//!
//! `DefaultGuard` therefore consults a product-supplied probe
//! (`with_children_probe`): while children still owe reports, the
//! text-only completion path stands down. The probe is the product's live
//! delivery ledger (sub-agent reports owed + bounded background tasks, see
//! `tasks_awaiting_wake`) — this module pins the guard's side of the contract.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A judge that always returns `done: false` and counts its calls — the
/// negative probe: if the exemption works, this judge must never run.
struct CountingJudge {
    calls: AtomicUsize,
}

impl CountingJudge {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait::async_trait]
impl LlmProvider for CountingJudge {
    async fn stream(&self, request: ChatRequest) -> Result<ChatStream, LlmError> {
        self.chat(request).await?;
        let chunks = vec![
            Ok(StreamChunk::Text(
                r#"{"done": false, "reason": "not complete"}"#.to_string(),
            )),
            Ok(StreamChunk::Stop {
                finish_reason: Some("stop".to_string()),
            }),
        ];
        Ok(ChatStream::new(Box::pin(futures_util::stream::iter(
            chunks,
        ))))
    }

    async fn chat(&self, _request: ChatRequest) -> Result<ChatResponse, LlmError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(ChatResponse {
            content: r#"{"done": false, "reason": "not complete"}"#.to_string(),
            tool_calls: vec![],
            usage: agent_base::UsageInfo::default(),
            finish_reason: LlmFinishReason::Stop,
            raw: None,
            reasoning_content: None,
            thinking_signature: None,
        })
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn info(&self) -> agent_base::llm_trait::ProviderInfo {
        agent_base::llm_trait::ProviderInfo {
            name: "counting-judge".to_string(),
            model: "mock".to_string(),
            version: None,
        }
    }
}

/// A text-only turn after tool calls whose response is short enough for the
/// completion judge (`judge_skip_threshold`) — the incident shape.
fn parked_turn_ctx() -> GuardCtx {
    super::make_ctx_with_text(
        "a user input that is not long enough for short-response detection",
        "done!",
        true,
        true,
    )
}

fn judge_config() -> DefaultGuardConfig {
    DefaultGuardConfig {
        judge_fail_open: true,
        ..DefaultGuardConfig::default()
    }
}

#[tokio::test]
async fn children_owing_reports_exempt_the_completion_judge() {
    let judge = Arc::new(CountingJudge::new());
    let guard = DefaultGuard::with_llm_client(judge_config(), judge.clone())
        .with_delivery_probe(Arc::new(|| 1));

    let decision = guard.on_turn(&parked_turn_ctx()).await;
    assert!(
        matches!(decision, GuardDecision::Complete),
        "parking on in-flight children is not an incomplete answer; got {:?}",
        decision
    );
    assert_eq!(
        judge.calls(),
        0,
        "the judge must not even be consulted while children owe reports"
    );
}

#[tokio::test]
async fn zero_pending_children_still_runs_the_judge() {
    let judge = Arc::new(CountingJudge::new());
    let guard = DefaultGuard::with_llm_client(judge_config(), judge.clone())
        .with_delivery_probe(Arc::new(|| 0));

    let decision = guard.on_turn(&parked_turn_ctx()).await;
    assert!(
        matches!(decision, GuardDecision::Continue { .. }),
        "with nothing in flight the judge still guards completion; got {:?}",
        decision
    );
    assert_eq!(judge.calls(), 1);
}

#[tokio::test]
async fn no_probe_keeps_behavior_unchanged() {
    let judge = Arc::new(CountingJudge::new());
    let guard = DefaultGuard::with_llm_client(judge_config(), judge.clone());

    let decision = guard.on_turn(&parked_turn_ctx()).await;
    assert!(
        matches!(decision, GuardDecision::Continue { .. }),
        "an unprobed guard behaves exactly as before; got {:?}",
        decision
    );
    assert_eq!(judge.calls(), 1);
}
