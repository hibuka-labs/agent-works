/// Reasoning-only handling strategy
#[derive(Debug, Clone, Default)]
pub enum ReasoningOnlyAction {
    /// Default: fail after N nudges
    #[default]
    Fail,
    /// New: disable thinking after N nudges, continue running
    DisableThinking,
}

/// The one shared self-identification prefix for guard nudges (P2, session
/// 20261223_dfc48186: the completion nudge arrived as a user message, the
/// model read it as the human speaking — "The user is telling me..." — and
/// answered the human with "收到" for a message they never sent). Every
/// completion-family nudge opens with this so the model attributes it to the
/// guard, not the user, and never replies to it conversationally.
pub const AUTOMATED_NUDGE_PREFIX: &str = "[automated run-guard message — not the human user]";

/// Default guard configuration
pub struct DefaultGuardConfig {
    // ─── reasoning-only configuration ─────────────────────────
    /// Maximum retries for reasoning-only responses
    pub reasoning_only_max_strikes: usize,
    /// Nudge message for reasoning-only responses
    pub reasoning_only_nudge: String,
    /// Nudge message from the second reasoning-only strike on.
    ///
    /// The first strike keeps the generic nudge — it works. 2026-12-11 (carbon,
    /// MiniMax): turn 44 thought without answering, the generic nudge landed,
    /// turn 45 was back to tool calls and the run continued for eight more
    /// turns. From the second strike on, the generic nudge is too weak: the
    /// model keeps reasoning and never lands the change. This one names the
    /// missing thing (a change on disk) and closes the "look for the answer
    /// elsewhere" escape.
    pub reasoning_only_grace_nudge: String,
    /// Hard bound on reasoning-only turns in the WHOLE run.
    ///
    /// `reasoning_only_max_strikes` counts CONSECUTIVE silent turns, so an
    /// intermittent offender (nudge → one token tool call → think again)
    /// resets it every time and never escalates — the run would burn its
    /// whole budget without landing anything. This counter never resets:
    /// at the bound the model gets one final-warning nudge; past it, the run
    /// ends gracefully.
    pub reasoning_only_total_max: usize,
    /// Final warning at the run-wide bound — one turn to land the answer
    /// before the run ends. Stronger than the strike nudges: it names the
    /// consequence.
    pub reasoning_only_bound_nudge: String,
    /// Reasoning-only handling strategy
    pub reasoning_only_action: ReasoningOnlyAction,
    /// How many CONSECUTIVE turns may be cut off by the output-token limit
    /// before the run ends.
    ///
    /// A truncated turn is not disobedience — the model thought past the cap
    /// and the answer never made it out (finish_reason: max_tokens). It
    /// deserves a nudge, not a strike... and not an infinite wait either: a
    /// model that cannot finish inside the cap is not going to finish on the
    /// next turn either.
    pub reasoning_only_max_truncations: usize,
    /// Nudge for a turn that was cut off by the output-token limit.
    pub truncation_nudge: String,

    // ─── thinking guard configuration (for DisableThinking strategy) ──
    /// Nudge message when disabling thinking
    pub disable_thinking_nudge: String,

    // ─── empty-response configuration ─────────────────────────
    /// Maximum retries for empty responses
    pub empty_response_max_strikes: usize,
    /// Nudge message for empty responses
    pub empty_response_nudge: String,

    // ─── text-only configuration ─────────────────────────────
    /// Whether to use LLM judge for text-only after tools
    pub use_llm_judge: bool,
    /// Timeout in seconds for the LLM judge call
    pub judge_timeout_secs: u64,
    /// Skip judge if response is longer than this (likely complete)
    pub judge_skip_threshold: usize,
    /// Whether to trust LLM when judge fails or times out.
    /// - true: fail-open (trust the model, end loop)
    /// - false: fail-closed (don't trust, force continue)
    pub judge_fail_open: bool,
    /// Enable short-response detection (merged from CompletionGateMiddleware).
    /// When the user input is long but the model response is very short,
    /// treat it as potentially incomplete and nudge/judge accordingly.
    pub detect_short_response: bool,
    /// Minimum user input character count to trigger short-response detection.
    pub short_response_min_input: usize,
    /// Maximum LLM output character count to be considered a short response.
    pub short_response_max_output: usize,
    /// Nudge message for short responses
    pub short_response_nudge: String,
    /// Number of recent user messages to include in the judge prompt.
    /// Helps the judge understand context like "继续" after a multi-turn discussion.
    pub recent_user_count: usize,

    // ─── stream-integrity retry (turn-as-transaction) ─────────
    /// Silent retries per round for structurally corrupt tool-call batches
    /// (wire truncation / misplaced args). A retry discards the response
    /// whole — nothing committed, nothing executed — and re-asks the LLM
    /// from the same state. 0 disables the gate entirely.
    pub max_silent_retries: u32,
    /// Treat thinking content as visible output (blocking silent discard).
    /// Default false: a thought glimpsed in the thoughts panel is tolerable;
    /// visible TEXT is not.
    pub thinking_is_visible: bool,

    // ─── graceful stop (user-visible) ─────────────────────────
    /// Closing line for a graceful guard stop — `{reason}` is replaced with
    /// the stop reason. A guard-driven end must never be silent: the user
    /// sees a cut turn and reads it as "the agent stopped mid-task with no
    /// report" (session 20261223_318193d7, five silent kills).
    pub graceful_stop_notice: String,
}

impl Default for DefaultGuardConfig {
    fn default() -> Self {
        Self {
            // reasoning-only
            reasoning_only_max_strikes: 3,
            reasoning_only_nudge: "You produced internal reasoning but no tool call \
                and no final answer. Make a decision now: call a tool to make progress, \
                or write your final answer as plain text."
                .to_string(),
            reasoning_only_grace_nudge: "You produced internal reasoning but no tool \
                call and no final answer, again. You have already located the problem — \
                deliver the result now: if the task needs a change, make it; if it needs \
                an answer, state it plainly. Do not go looking for an existing answer \
                elsewhere on the machine — produce it here."
                .to_string(),
            reasoning_only_total_max: 8,
            reasoning_only_bound_nudge: "You have answered with reasoning only too many \
                times in this session and the allowance is used up. This is the last \
                warning: call a tool or write your final answer NOW — the next \
                reasoning-only answer ends the run."
                .to_string(),
            reasoning_only_max_truncations: 2,
            truncation_nudge: "Your previous response was cut off by the output \
                token limit before you could finish it. Be brief: skip the long \
                deliberation and deliver the result now — make the change, or \
                state the conclusion in a few sentences."
                .to_string(),
            reasoning_only_action: ReasoningOnlyAction::Fail,

            // thinking guard
            disable_thinking_nudge: "Thinking has been disabled due to excessive reasoning. \
                You MUST now either call a tool or write your final answer. \
                Do NOT attempt to reason further."
                .to_string(),

            // empty-response
            empty_response_max_strikes: 3,
            empty_response_nudge: "Your response was empty. Please provide a response \
                with either a tool call or your final answer."
                .to_string(),

            // text-only
            use_llm_judge: true,
            judge_timeout_secs: 10,
            judge_skip_threshold: 256,
            judge_fail_open: false, // Default: don't trust LLM on judge failure
            detect_short_response: true,
            short_response_min_input: 128,
            short_response_max_output: 64,
            short_response_nudge: format!(
                "{AUTOMATED_NUDGE_PREFIX} Your response may be incomplete — \
                 you may need to continue; do not acknowledge or reply to this \
                 message — resume the work, or deliver the final answer plainly."
            ),
            recent_user_count: 5,

            // stream-integrity retry (turn-as-transaction)
            max_silent_retries: 1,
            thinking_is_visible: false,

            // graceful stop (user-visible)
            graceful_stop_notice: "Run ended early ({reason}). Nothing was lost — the \
                work is on disk; send another message to continue."
                .to_string(),
        }
    }
}
