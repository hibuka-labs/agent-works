//! Nudge voice (P2): guard nudges must identify themselves as automated
//! messages, not the human user (session 20261223_dfc48186: the completion
//! nudge arrived as a user message, the model's thinking read "The user is
//! telling me my response was incomplete", and it answered the human with
//! "收到" for a message the human never sent). Both completion-family nudges
//! carry the one shared prefix and forbid conversational acknowledgment.

use super::*;
use crate::guard::AUTOMATED_NUDGE_PREFIX;

/// The completion judge's nudge for the "done:false" verdict — the exact
/// voice from the incident.
async fn judge_nudge() -> String {
    let judge = Arc::new(MockJudgeClient::new(
        serde_json::json!({"done": false, "reason": "not complete"}),
    ));
    let guard = DefaultGuard::with_llm_client(DefaultGuardConfig::default(), judge);
    let ctx = make_ctx_with_text(
        "a user input that is not long enough for short-response detection",
        "done!",
        true,
        true,
    );
    match guard.on_turn(&ctx).await {
        GuardDecision::Continue { nudge } => nudge.expect("a done:false verdict carries a nudge"),
        other => panic!("expected Continue, got {:?}", other),
    }
}

#[tokio::test]
async fn the_completion_nudge_is_marked_as_automated_and_non_conversational() {
    let nudge = judge_nudge().await;
    assert!(
        nudge.starts_with(AUTOMATED_NUDGE_PREFIX),
        "the nudge must identify itself, not pass as the user: {nudge}"
    );
    assert!(nudge.contains("do not acknowledge"), "{nudge}");
    // The payload the model still needs stays intact.
    assert!(nudge.contains("Your answer is incomplete"), "{nudge}");
}

#[test]
fn the_short_response_nudge_is_marked_as_automated() {
    let nudge = &DefaultGuardConfig::default().short_response_nudge;
    assert!(
        nudge.starts_with(AUTOMATED_NUDGE_PREFIX),
        "the nudge must identify itself, not pass as the user: {nudge}"
    );
    assert!(nudge.contains("do not acknowledge"), "{nudge}");
}
