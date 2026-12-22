//! ThrottleGuard — spiral-shaped burn suppression (opt-in).
//!
//! Mechanism (2026-12-19 evidence): a run that burns without landing feeds
//! itself from its own history. This guard watches per-turn thinking and
//! tool calls; when the run is spinning in a CLEAN window (no write/side
//! effect yet — writes make it hands-off), it rolls the history back to
//! task + change-ledger + contract and lets the model continue from facts.
//! Product semantics stay out: trigger conditions (model patterns, the
//! `fire_gate` callback) and wording (contract / `contract_for`) are the
//! product's; the mechanism knows nothing about tasks or models.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;

use agent_base::engine::react_loop_guard::{
    GuardCtx, GuardDecision, GuardToolCall, ReactLoopGuard,
};
use agent_base::types::HistoryOp;
use agent_base::{NoticeHandle, ProviderHandle};

/// Final-word trigger gate: return false to skip this fire entirely.
pub type FireGate = Arc<dyn Fn(&GuardCtx) -> bool + Send + Sync>;
/// Per-situation contract picker (model/task-sensitive wording).
pub type ContractPicker = Arc<dyn Fn(&GuardCtx) -> String + Send + Sync>;

/// The generic contract — state the deliverable, take the smallest checkable
/// step, let the result decide. Task-agnostic on purpose; products that want
/// bug-fix wording override via `contract` / `contract_for`.
pub const GENERIC_CONTRACT: &str = "Before more exploring: state the deliverable \
in one line, then take the smallest step that can be checked against it. Let \
the result - not more thinking - decide the next step.";

/// Throttle configuration — every knob is configurable; the feature ships
/// disabled (`enabled: false`) and only acts when a product mounts it.
pub struct ThrottleConfig {
    /// Master switch. Default off.
    pub enabled: bool,
    /// Thinking tokens per turn that count as "hot". Default 2000
    /// (healthy 4-78, spiral 2k-4k measured 2026-12-18).
    pub burn_threshold: u64,
    /// A hot turn with zero tool calls fires immediately. Default true.
    pub empty_turn_fires: bool,
    /// Consecutive hot turns (clean window) before firing. Default 3 —
    /// a design phase in a pure-read window looks like a spiral until
    /// proven otherwise (false-fire replay: winning runs run hot 1-2).
    pub pre_write_consecutive_burns: usize,
    /// Hot turns to accumulate after a throttle before the next one.
    /// Default 8 (one full land-and-verify cycle plus margin).
    pub rearm_burn_count: usize,
    /// Rollback depth in logical turns. Default `usize::MAX` (deep): the
    /// dose experiment showed shallow rollback does not defuse the spiral.
    pub rollback_steps: usize,
    /// Contract injected with the rollback. Default [`GENERIC_CONTRACT`].
    pub contract: String,
    /// Per-situation contract override (model/task-sensitive wording).
    pub contract_for: Option<ContractPicker>,
    /// Tool names that are read-only. Required config: tool faces differ
    /// per agent. Unknown tools classify as write (conservative).
    pub read_only_tools: Vec<String>,
    /// Command digests that mark `execute_command` read-only (prefix
    /// match): "cat ", "grep ", "ls", "git log", ...
    pub read_only_commands: Vec<String>,
    /// Tool names with side effects — once one runs in the window the
    /// guard is hands-off (a rollback there risks the in-flight work).
    pub write_tools: Vec<String>,
    /// Fire only for models matching these `*`-glob patterns
    /// (e.g. ["*-flash-*"]); empty = no model filter.
    pub trigger_model_patterns: Vec<String>,
    /// Product callback — the final word before firing.
    pub fire_gate: Option<FireGate>,
    /// Optional paranoia cap on rollbacks per run. Default: no cap.
    pub max_rollbacks: Option<usize>,
}

impl Default for ThrottleConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            burn_threshold: 2000,
            empty_turn_fires: true,
            pre_write_consecutive_burns: 3,
            rearm_burn_count: 8,
            rollback_steps: usize::MAX,
            contract: GENERIC_CONTRACT.to_string(),
            contract_for: None,
            read_only_tools: vec!["Read".into()],
            read_only_commands: vec![
                "cat ".into(),
                "grep ".into(),
                "rg ".into(),
                "ls".into(),
                "find ".into(),
                "head ".into(),
                "tail ".into(),
                "wc ".into(),
                "pwd".into(),
                "echo ".into(),
                "git log".into(),
                "git diff".into(),
                "git show".into(),
                "git status".into(),
                "git blame".into(),
                "sed -n".into(),
                "awk ".into(),
                "which ".into(),
                "stat ".into(),
            ],
            write_tools: vec![
                "Edit".into(),
                "Cell".into(),
                "Agent".into(),
                "Skill".into(),
                "UpdatePlan".into(),
            ],
            trigger_model_patterns: vec![],
            fire_gate: None,
            max_rollbacks: None,
        }
    }
}

#[derive(Default)]
struct ThrottleState {
    turn_index: i64,
    think_hist: Vec<u64>,
    burns_since_throttle: usize,
    last_throttle_index: Option<i64>,
    /// A write/side effect happened in the current window -> hands off.
    tainted: bool,
    ever_mutated: bool,
    ledger: Vec<String>,
    rollbacks_fired: usize,
}

/// A guard wrapper that adds spiral throttling on top of an inner guard.
/// The inner guard's verdicts win (`Fail`/`Complete` end the run); the
/// throttle only ever ADDS `HistoryControl` rollbacks. Not mounted = the
/// mechanism does not exist for that agent.
///
/// Also usable standalone ([`ThrottleGuard::solo`]): with no inner guard, a
/// non-firing turn returns `GuardDecision::Pass` so a `GuardChain` can hand
/// the turn to the next entry.
pub struct ThrottleGuard {
    inner: Option<Arc<dyn ReactLoopGuard>>,
    cfg: ThrottleConfig,
    state: Mutex<ThrottleState>,
}

impl ThrottleGuard {
    pub fn new(inner: Arc<dyn ReactLoopGuard>, cfg: ThrottleConfig) -> Self {
        Self {
            inner: Some(inner),
            cfg,
            state: Mutex::new(ThrottleState::default()),
        }
    }

    /// Standalone form: no inner guard — a non-firing turn returns `Pass`.
    pub fn solo(cfg: ThrottleConfig) -> Self {
        Self {
            inner: None,
            cfg,
            state: Mutex::new(ThrottleState::default()),
        }
    }

    /// Classify one tool call: READ or WRITE. Unknown -> WRITE.
    fn classify(&self, call: &GuardToolCall) -> bool {
        // true = write
        if self.cfg.write_tools.iter().any(|w| w == &call.name) {
            return true;
        }
        if self.cfg.read_only_tools.iter().any(|r| r == &call.name) {
            return false;
        }
        if call.name == "execute_command" {
            return !self
                .cfg
                .read_only_commands
                .iter()
                .any(|p| call.args_digest.starts_with(p.as_str()));
        }
        true
    }

    fn model_matches(&self, model: &str) -> bool {
        self.cfg.trigger_model_patterns.is_empty()
            || self
                .cfg
                .trigger_model_patterns
                .iter()
                .any(|p| glob_match(p, model))
    }

    /// Observe the turn and decide whether to fire. Pure bookkeeping + the
    /// four gates (spiral signature, hands-off, spacing, product gates).
    fn evaluate(&self, ctx: &GuardCtx) -> Option<String> {
        if !self.cfg.enabled {
            return None;
        }
        let mut st = self.state.lock().expect("throttle state poisoned");
        st.turn_index += 1;
        st.think_hist.push(ctx.thinking_tokens);

        let mut mutated = false;
        for call in &ctx.turn_tool_calls {
            let is_write = self.classify(call);
            if is_write {
                st.tainted = true;
                st.ledger
                    .push(format!("side effect: {} {}", call.name, call.args_digest));
                if call.name != "execute_command" {
                    mutated = true;
                }
            }
        }
        if mutated {
            st.ever_mutated = true;
            let last = st.ledger.last().cloned().unwrap_or_default();
            st.ledger.pop();
            st.ledger.push(format!("edited ({last})"));
        }

        // ── spiral signature ──
        let hot = ctx.thinking_tokens >= self.cfg.burn_threshold;
        if hot {
            st.burns_since_throttle += 1;
        }
        let empty_fire = self.cfg.empty_turn_fires && hot && ctx.turn_tool_calls.is_empty();
        let n = self.cfg.pre_write_consecutive_burns;
        let consecutive = st.think_hist.len() >= n
            && st.think_hist[st.think_hist.len() - n..]
                .iter()
                .all(|&t| t >= self.cfg.burn_threshold);
        if !(empty_fire || consecutive) {
            return None;
        }

        // ── spacing, hands-off, product gates ──
        if st.last_throttle_index.is_some() && st.burns_since_throttle <= self.cfg.rearm_burn_count
        {
            return None;
        }
        if st.tainted {
            return None;
        }
        if let Some(cap) = self.cfg.max_rollbacks
            && st.rollbacks_fired >= cap
        {
            return None;
        }
        if !self.model_matches(&ctx.model) {
            return None;
        }
        if let Some(gate) = &self.cfg.fire_gate
            && !gate(ctx)
        {
            return None;
        }

        // ── fire: build payload (task + ledger + contract) ──
        st.last_throttle_index = Some(st.turn_index);
        st.burns_since_throttle = 0;
        st.rollbacks_fired += 1;
        st.tainted = false;
        st.think_hist.clear();
        let ledger_txt = if st.ledger.is_empty() {
            "(no edits or effects yet)".to_string()
        } else {
            st.ledger[..st.ledger.len().min(10)].join("; ")
        };
        drop(st);
        let contract = self
            .cfg
            .contract_for
            .as_ref()
            .map(|f| f(ctx))
            .unwrap_or_else(|| self.cfg.contract.clone());
        let task = ctx
            .all_user_inputs
            .first()
            .unwrap_or(&ctx.user_input)
            .clone();
        Some(format!(
            "{task}\n\nState so far: {ledger_txt}\n\n{contract}"
        ))
    }
}

#[async_trait]
impl ReactLoopGuard for ThrottleGuard {
    async fn on_turn(&self, ctx: &GuardCtx) -> GuardDecision {
        if let Some(payload) = self.evaluate(ctx) {
            return GuardDecision::HistoryControl(HistoryOp::Rollback {
                steps: self.cfg.rollback_steps,
                then: Some(payload),
            });
        }
        match &self.inner {
            Some(inner) => inner.on_turn(ctx).await,
            None => GuardDecision::Pass,
        }
    }

    async fn on_tool_call(&self, ctx: &GuardCtx) -> GuardDecision {
        match &self.inner {
            Some(inner) => inner.on_tool_call(ctx).await,
            None => GuardDecision::Pass,
        }
    }

    fn set_notice(&self, handle: NoticeHandle) {
        if let Some(inner) = &self.inner {
            inner.set_notice(handle);
        }
    }

    fn set_provider_source(&self, handle: ProviderHandle) {
        if let Some(inner) = &self.inner {
            inner.set_provider_source(handle);
        }
    }
}

/// Minimal `*`-glob matcher (only `*` wildcards, whole-string match).
fn glob_match(pattern: &str, text: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == text;
    }
    let mut pos = 0usize;
    for (i, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if i == 0 {
            if !text[pos..].starts_with(part) {
                return false;
            }
            pos += part.len();
        } else if i == parts.len() - 1 {
            if !text[pos..].ends_with(part) {
                return false;
            }
        } else {
            match text[pos..].find(part) {
                Some(off) => pos += off + part.len(),
                None => return false,
            }
        }
    }
    true
}
