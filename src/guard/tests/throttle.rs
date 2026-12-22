//! ThrottleGuard scenario tests — the ported probe battery (2026-12-19
//! throttle_core checks) plus the product gates (model patterns, callbacks).

#[allow(unused_imports)]
use agent_base::engine::react_loop_guard::{GuardCtx, GuardDecision, ReactLoopGuard};
use agent_base::types::HistoryOp;
use std::sync::{Arc, Mutex};

use super::super::throttle::{GENERIC_CONTRACT, ThrottleConfig, ThrottleGuard};
use super::make_ctx;

/// A recording inner guard — proves delegation order (throttle first).
struct Inner {
    seen: Mutex<usize>,
}

#[async_trait::async_trait]
impl ReactLoopGuard for Inner {
    async fn on_turn(&self, _ctx: &GuardCtx) -> GuardDecision {
        *self.seen.lock().unwrap() += 1;
        GuardDecision::Complete
    }
}

fn inner() -> Arc<Inner> {
    Arc::new(Inner {
        seen: Mutex::new(0),
    })
}

fn call(name: &str, digest: &str) -> agent_base::engine::react_loop_guard::GuardToolCall {
    agent_base::engine::react_loop_guard::GuardToolCall {
        name: name.to_string(),
        args_digest: digest.to_string(),
    }
}

fn ctx_hot_with(calls: Vec<agent_base::engine::react_loop_guard::GuardToolCall>) -> GuardCtx {
    let mut ctx = make_ctx(0, 0, true, false, false, true);
    ctx.thinking_tokens = 3000;
    ctx.turn_tool_calls = calls;
    ctx
}

fn ctx_hot_empty() -> GuardCtx {
    ctx_hot_with(vec![])
}

fn enabled_cfg() -> ThrottleConfig {
    ThrottleConfig {
        enabled: true,
        ..Default::default()
    }
}

fn throttle(cfg: ThrottleConfig) -> ThrottleGuard {
    ThrottleGuard::new(inner(), cfg)
}

/// Value: protects=the immediate empty-turn trigger — a hot turn with zero
/// tool calls is the surest spiral signature (the 16K-cap burns).
/// fails_when=the empty burn turn passes unthrottled. why_new=the guard is new.
#[tokio::test]
async fn empty_burn_turn_fires_deep_rollback() {
    let g = throttle(enabled_cfg());
    match g.on_turn(&ctx_hot_empty()).await {
        GuardDecision::HistoryControl(HistoryOp::Rollback { steps, then }) => {
            assert_eq!(steps, usize::MAX);
            let payload = then.expect("payload");
            assert!(payload.contains(GENERIC_CONTRACT), "{payload}");
        }
        other => panic!("expected rollback, got {other:?}"),
    }
}

/// Value: protects=the design-window protection — two hot turns in a
/// pure-read window must NOT fire (a design phase looks like a spiral
/// until proven otherwise; the false-fire replay ran hot 1-2 on wins).
/// fails_when=the guard interrupts a healthy design phase.
/// why_new=the guard is new.
#[tokio::test]
async fn two_hot_turns_in_a_clean_window_do_not_fire() {
    let g = throttle(enabled_cfg());
    let read = || ctx_hot_with(vec![call("Read", "/x")]);
    assert!(matches!(g.on_turn(&read()).await, GuardDecision::Complete));
    assert!(matches!(g.on_turn(&read()).await, GuardDecision::Complete));
}

/// Value: protects=the spiral trigger — three hot turns in a clean window
/// fire the rollback (the ruff spiral signature).
/// fails_when=a confirmed spiral passes unthrottled. why_new=the guard is new.
#[tokio::test]
async fn three_hot_turns_in_a_clean_window_fire() {
    let g = throttle(enabled_cfg());
    let read = || ctx_hot_with(vec![call("Read", "/x")]);
    g.on_turn(&read()).await;
    g.on_turn(&read()).await;
    assert!(matches!(
        g.on_turn(&read()).await,
        GuardDecision::HistoryControl(_)
    ));
}

/// Value: protects=the hands-off rule the user set (2026-12-19): once the
/// window touched a write, the guard never rolls back — in-flight work and
/// side effects (sub-agents!) stay visible.
/// fails_when=a write window gets rolled back. why_new=the guard is new.
#[tokio::test]
async fn write_makes_the_window_hands_off() {
    let g = throttle(enabled_cfg());
    g.on_turn(&ctx_hot_with(vec![call("Edit", "/x")])).await;
    for _ in 0..5 {
        assert!(matches!(
            g.on_turn(&ctx_hot_empty()).await,
            GuardDecision::Complete
        ));
    }
}

/// Value: protects=unknown tools classifying as write (conservative): an
/// unfamiliar tool name taints the window like a write.
/// fails_when=an unknown tool leaves the window rollback-eligible.
/// why_new=the classifier is new.
#[tokio::test]
async fn unknown_tool_taints_the_window() {
    let g = throttle(enabled_cfg());
    g.on_turn(&ctx_hot_with(vec![call("browser_click", "")]))
        .await;
    assert!(matches!(
        g.on_turn(&ctx_hot_empty()).await,
        GuardDecision::Complete
    ));
}

/// Value: protects=the read-only command classification — exploratory shell
/// (grep/cat/git log) keeps the window clean, the ruff-type spiral stays
/// rollback-eligible.
/// fails_when=exploration commands taint the window. why_new=the classifier
/// is new.
#[tokio::test]
async fn exploration_commands_keep_the_window_clean() {
    let g = throttle(enabled_cfg());
    let probe = || ctx_hot_with(vec![call("execute_command", "grep -rn foo crates/")]);
    g.on_turn(&probe()).await;
    g.on_turn(&probe()).await;
    assert!(matches!(
        g.on_turn(&probe()).await,
        GuardDecision::HistoryControl(_)
    ));
}

/// Value: protects=the re-arm spacing — after a throttle, the guard stays
/// quiet until `rearm_burn_count` more hot turns accumulate (no fighting
/// the model every turn).
/// fails_when=the guard re-fires inside the cooldown. why_new=the guard is new.
#[tokio::test]
async fn rearm_spacing_holds_then_fires_again() {
    let g = throttle(enabled_cfg());
    g.on_turn(&ctx_hot_empty()).await; // fire #1
    for _ in 0..8 {
        assert!(matches!(
            g.on_turn(&ctx_hot_with(vec![call("Read", "/x")])).await,
            GuardDecision::Complete
        ));
    }
    assert!(matches!(
        g.on_turn(&ctx_hot_with(vec![call("Read", "/x")])).await,
        GuardDecision::HistoryControl(_)
    ));
}

/// Value: protects=configurability — the burn threshold and spacing are
/// knobs, not constants (products pick their model's temperature).
/// fails_when=a raised threshold stops matching the same run.
/// why_new=the knobs are new.
#[tokio::test]
async fn knobs_are_configurable() {
    let mut cfg = enabled_cfg();
    cfg.burn_threshold = 5000;
    let g = throttle(cfg);
    assert!(matches!(
        g.on_turn(&ctx_hot_empty()).await, // 3000 < 5000
        GuardDecision::Complete
    ));
    let mut cfg = enabled_cfg();
    cfg.pre_write_consecutive_burns = 1;
    let g = throttle(cfg);
    assert!(matches!(
        g.on_turn(&ctx_hot_with(vec![call("Read", "/x")])).await,
        GuardDecision::HistoryControl(_)
    ));
}

/// Value: protects=the product trigger gates — model patterns AND the
/// fire_gate callback each veto the fire (phimint's "only flash models"
/// lives here).
/// fails_when=a disallowed model still gets rolled back.
/// why_new=the gates are new.
#[tokio::test]
async fn product_gates_veto_the_fire() {
    let mut cfg = enabled_cfg();
    cfg.trigger_model_patterns = vec!["*-flash-*".into()];
    let g = throttle(cfg);
    let mut ctx = ctx_hot_empty();
    ctx.model = "big-model-1".to_string();
    assert!(matches!(g.on_turn(&ctx).await, GuardDecision::Complete));
    ctx.model = "deepseek-flash-1".to_string();
    assert!(matches!(
        g.on_turn(&ctx).await,
        GuardDecision::HistoryControl(_)
    ));

    let mut cfg = enabled_cfg();
    cfg.fire_gate = Some(Arc::new(|ctx: &GuardCtx| ctx.turn_count > 10));
    let g = throttle(cfg);
    assert!(matches!(
        g.on_turn(&ctx_hot_empty()).await,
        GuardDecision::Complete
    ));
}

/// Value: protects=the product wording hooks — `contract` and the
/// `contract_for` picker both land in the rollback payload (phimint's
/// lite-model bug-fix wording lives here).
/// fails_when=the custom wording never reaches the model.
/// why_new=the hooks are new.
#[tokio::test]
async fn contract_is_customizable_per_situation() {
    let mut cfg = enabled_cfg();
    cfg.contract = "CUSTOM-CONTRACT".to_string();
    let g = throttle(cfg);
    match g.on_turn(&ctx_hot_empty()).await {
        GuardDecision::HistoryControl(HistoryOp::Rollback { then, .. }) => {
            assert!(then.unwrap().contains("CUSTOM-CONTRACT"));
        }
        other => panic!("expected rollback, got {other:?}"),
    }

    let mut cfg = enabled_cfg();
    cfg.contract_for = Some(Arc::new(|ctx: &GuardCtx| {
        if ctx.model.contains("lite") {
            "LITE-CONTRACT".to_string()
        } else {
            GENERIC_CONTRACT.to_string()
        }
    }));
    let g = throttle(cfg);
    let mut ctx = ctx_hot_empty();
    ctx.model = "mimo-lite".to_string();
    match g.on_turn(&ctx).await {
        GuardDecision::HistoryControl(HistoryOp::Rollback { then, .. }) => {
            assert!(then.unwrap().contains("LITE-CONTRACT"));
        }
        other => panic!("expected rollback, got {other:?}"),
    }
}

/// Value: protects=the payload's three parts — task, change-ledger and
/// contract all ride the rollback (the ledger is what keeps a rollback
/// from losing record of past effects).
/// fails_when=the payload drops the task or the ledger. why_new=the guard
/// is new.
#[tokio::test]
async fn payload_carries_task_ledger_and_contract() {
    let g = throttle(enabled_cfg());
    g.on_turn(&ctx_hot_with(vec![call("Read", "/x")])).await;
    match g.on_turn(&ctx_hot_empty()).await {
        GuardDecision::HistoryControl(HistoryOp::Rollback { then, .. }) => {
            let p = then.unwrap();
            assert!(p.starts_with("test"), "{p}");
            assert!(p.contains("State so far:"), "{p}");
            assert!(p.contains(GENERIC_CONTRACT), "{p}");
        }
        other => panic!("expected rollback, got {other:?}"),
    }
}

/// Value: protects=disabled-by-default — with `enabled: false` the guard is
/// a pure pass-through (the user's ship condition).
/// fails_when=a default config fires. why_new=the guard is new.
#[tokio::test]
async fn disabled_by_default_is_passthrough() {
    let g = throttle(ThrottleConfig::default());
    for _ in 0..3 {
        assert!(matches!(
            g.on_turn(&ctx_hot_empty()).await,
            GuardDecision::Complete
        ));
    }
}

/// Value: protects=standalone usage — with no inner guard a miss returns
/// `Pass` (so a GuardChain falls through) and a hit still rolls back.
/// fails_when=a solo throttle returns Complete on a miss or never fires;
/// why_new=solo/Pass support is new (guard framework 2026-12-22).
#[tokio::test]
async fn solo_misses_return_pass_and_hits_roll_back() {
    let disabled = ThrottleGuard::solo(ThrottleConfig::default());
    assert!(matches!(
        disabled.on_turn(&ctx_hot_empty()).await,
        GuardDecision::Pass
    ));

    let g = ThrottleGuard::solo(enabled_cfg());
    assert!(matches!(
        g.on_turn(&ctx_hot_with(vec![call("Read", "/x")])).await,
        GuardDecision::Pass
    ));
    assert!(matches!(
        g.on_turn(&ctx_hot_with(vec![call("Read", "/x")])).await,
        GuardDecision::Pass
    ));
    assert!(matches!(
        g.on_turn(&ctx_hot_with(vec![call("Read", "/x")])).await,
        GuardDecision::HistoryControl(_)
    ));
}

/// Value: protects=solo chain wiring — a standalone throttle in a GuardChain
/// passes misses to the lower-priority entry and short-circuits on a hit.
/// fails_when=a solo miss swallows the chain or a hit lets the inner run.
/// why_new=GuardChain wiring is new (guard framework 2026-12-22).
#[tokio::test]
async fn solo_throttle_in_a_guard_chain_falls_through_and_short_circuits() {
    let chain = agent_base::GuardChain::new()
        .push(20, Arc::new(ThrottleGuard::solo(enabled_cfg())))
        .push(0, inner());
    assert!(matches!(
        chain.on_turn(&ctx_hot_with(vec![call("Read", "/x")])).await,
        GuardDecision::Complete
    ));
    assert!(matches!(
        chain.on_turn(&ctx_hot_with(vec![call("Read", "/x")])).await,
        GuardDecision::Complete
    ));
    assert!(matches!(
        chain.on_turn(&ctx_hot_with(vec![call("Read", "/x")])).await,
        GuardDecision::HistoryControl(_)
    ));
}

/// Value: protects=the on_tool_call forwarding gap fix — an inner guard's
/// `on_tool_call` verdict is reachable through ThrottleGuard; standalone
/// returns Pass.
/// fails_when=the wrapper swallows inner on_tool_call (old default Complete);
/// why_new=behavior fix (guard framework 2026-12-22 §3.5 item 3).
#[tokio::test]
async fn on_tool_call_forwards_to_inner_and_solo_passes() {
    struct ToolInner;
    #[async_trait::async_trait]
    impl ReactLoopGuard for ToolInner {
        async fn on_turn(&self, _ctx: &GuardCtx) -> GuardDecision {
            GuardDecision::Complete
        }
        async fn on_tool_call(&self, _ctx: &GuardCtx) -> GuardDecision {
            GuardDecision::RetryTurn
        }
    }
    let wrapped = ThrottleGuard::new(Arc::new(ToolInner), ThrottleConfig::default());
    assert!(matches!(
        wrapped.on_tool_call(&ctx_hot_empty()).await,
        GuardDecision::RetryTurn
    ));
    let solo = ThrottleGuard::solo(enabled_cfg());
    assert!(matches!(
        solo.on_tool_call(&ctx_hot_empty()).await,
        GuardDecision::Pass
    ));
}
