use agent_base::ProviderHandle;
use agent_base::engine::react_loop_guard::{GuardCtx, GuardDecision, GuardEffect, ReactLoopGuard};
use agent_base::llm_trait::LlmProvider;
use agent_base::types::FinishReason;
use async_trait::async_trait;
use std::sync::{Arc, Mutex};

use super::config::{AUTOMATED_NUDGE_PREFIX, DefaultGuardConfig, ReasoningOnlyAction};
use super::judge::call_completion_judge;

/// Default guard implementation
///
/// Does not manage its own state; uses RunState information from GuardCtx.
pub struct DefaultGuard {
    config: DefaultGuardConfig,
    llm_client: Option<Arc<dyn LlmProvider>>,
    /// The engine's live provider handle, injected at registration
    /// (`ReactLoopGuard::set_provider_source`). When set, the completion
    /// judge resolves its client through it at call time — the provider that
    /// served the turn, never a build-time snapshot. `llm_client` is the
    /// fallback for guards not mounted on an engine.
    provider_source: Mutex<Option<ProviderHandle>>,
    /// Notice handle injected by the engine (Batch E). `None` until
    /// `set_notice` is called — without it, guard behavior is unchanged.
    notice: Mutex<Option<agent_base::NoticeHandle>>,
    /// Live count of the asynchronous deliveries the run is still owed —
    /// sub-agent reports and bounded background-task wakes — supplied by the
    /// product (session 20261223_dfc48186). While it returns non-zero, a
    /// text-only turn end is a wait state, not an incomplete answer: the
    /// reports arrive as synthetic turns and the run continues on its own.
    /// `None` (the default) keeps behavior unchanged.
    delivery_probe: Option<Arc<dyn Fn() -> usize + Send + Sync>>,
}

impl DefaultGuard {
    pub fn new(config: DefaultGuardConfig) -> Self {
        Self {
            config,
            llm_client: None,
            provider_source: Mutex::new(None),
            notice: Mutex::new(None),
            delivery_probe: None,
        }
    }

    /// Create a new DefaultGuard with LLM client for judge functionality
    pub fn with_llm_client(config: DefaultGuardConfig, llm_client: Arc<dyn LlmProvider>) -> Self {
        Self {
            config,
            llm_client: Some(llm_client),
            provider_source: Mutex::new(None),
            notice: Mutex::new(None),
            delivery_probe: None,
        }
    }

    /// Supply the live pending-delivery probe (sub-agent reports + background
    /// wakes). While the probe returns non-zero, text-only turn ends pass
    /// instead of nudging: the turn is waiting on asynchronous delivery, and
    /// a "Continue working" nudge there made the model redo the dispatched
    /// work itself (session 20261223_dfc48186 — double tokens, duplicate
    /// analysis).
    pub fn with_delivery_probe(mut self, probe: Arc<dyn Fn() -> usize + Send + Sync>) -> Self {
        self.delivery_probe = Some(probe);
        self
    }

    /// True while the run still owes asynchronous deliveries.
    fn delivery_pending(&self) -> bool {
        self.delivery_probe
            .as_ref()
            .is_some_and(|probe| probe() > 0)
    }

    /// The client the completion judge runs on: the engine's live provider
    /// when the engine injected a source (post-`/model`-swap this is the
    /// provider that served the turn being judged), else the client wired at
    /// build time. See [`ProviderHandle`].
    fn judge_client(&self) -> Option<Arc<dyn LlmProvider>> {
        if let Some(source) = self.provider_source.lock().unwrap().as_ref() {
            return Some(source.current());
        }
        self.llm_client.clone()
    }

    /// Snapshot the notice handle, if the engine injected one.
    fn notice_handle(&self) -> Option<agent_base::NoticeHandle> {
        self.notice.lock().unwrap().clone()
    }

    /// End the run gracefully AND visibly: a display-only notice first (the
    /// report the user is owed), then a stop that marks the run neither
    /// completed nor failed. The old silent `Complete` here read as "the
    /// agent stopped mid-task with no report" (session 20261223_318193d7:
    /// five silent kills in one afternoon).
    fn graceful_stop(&self, reason: &str) -> GuardDecision {
        GuardDecision::Effects(vec![
            GuardEffect::Notice {
                kind: agent_base::types::NoticeKind::Warning,
                text: self.config.graceful_stop_notice.replace("{reason}", reason),
            },
            GuardEffect::Stop {
                reason: reason.to_string(),
            },
        ])
    }

    /// Run the completion judge for a text-only turn and map its verdict to a
    /// guard decision: nudge back into the loop on `done:false`, the
    /// configured fail-open/fail-closed behavior when the judge call fails.
    async fn judge_completion(&self, ctx: &GuardCtx) -> GuardDecision {
        let client = self.judge_client();
        match call_completion_judge(
            client.as_ref(),
            &ctx.user_input,
            &ctx.model_response,
            &ctx.all_user_inputs,
            &ctx.run_actions,
            self.config.judge_fail_open,
            self.config.judge_timeout_secs,
            self.config.recent_user_count,
            self.notice_handle().as_ref(),
        )
        .await
        {
            Ok(judge) => {
                // Observability only, and it was missing: the judge ran silent,
                // so a run could not show whether it fired or on what. Log the
                // verdict and what it had to judge with — the response length
                // is the old signal (`judge_skip_threshold`), the tool trace is
                // the new one, and watching the two together is how this gets
                // tuned instead of guessed at.
                tracing::info!(
                    session_id = ctx.session_id.id,
                    turn = ctx.turn_count,
                    done = judge.done,
                    response_chars = ctx.model_response.len(),
                    run_tool_calls = ctx.run_actions.len(),
                    reason = %judge.reason,
                    "completion judge verdict"
                );
                if judge.done {
                    GuardDecision::Complete
                } else {
                    GuardDecision::Continue {
                        nudge: Some(format!(
                            "{AUTOMATED_NUDGE_PREFIX} Your answer is incomplete: {}. \
                             Continue working on the task now; do not acknowledge or \
                             reply to this message — resume the work directly.",
                            judge.reason
                        )),
                    }
                }
            }
            Err(e) => {
                // Judge failed — behavior depends on judge_fail_open config
                tracing::warn!("completion judge failed: {}", e);
                if self.config.judge_fail_open {
                    GuardDecision::Complete
                } else {
                    GuardDecision::Continue {
                        nudge: Some(
                            "Cannot verify task completion, please continue working.".to_string(),
                        ),
                    }
                }
            }
        }
    }

    // ── Scene handlers ──────────────────────────────────────────────────

    async fn handle_reasoning_only(&self, ctx: &GuardCtx) -> GuardDecision {
        let strikes = ctx.reasoning_only_strikes;

        // The run-wide bound first: an intermittent offender resets the
        // consecutive counter on every tool call, so it would never escalate
        // and the run would spend its whole budget thinking. The bound stays
        // hard for exactly that reason. At the bound, spend ONE turn on a
        // final warning; past it, end the run visibly (graceful_stop) — the
        // work stays on disk, and an unattended batch scores an empty patch
        // and a finished run the same.
        if ctx.total_reasoning_only_turns > self.config.reasoning_only_total_max {
            tracing::info!(
                session_id = %ctx.session_id,
                total = ctx.total_reasoning_only_turns,
                consecutive = strikes,
                "reasoning-only turns passed the run-wide bound — ending the run gracefully"
            );
            return self.graceful_stop("the model kept answering with reasoning only");
        }
        if ctx.total_reasoning_only_turns == self.config.reasoning_only_total_max {
            tracing::info!(
                session_id = %ctx.session_id,
                total = ctx.total_reasoning_only_turns,
                consecutive = strikes,
                "reasoning-only turns hit the run-wide bound — one final warning"
            );
            return GuardDecision::Continue {
                nudge: Some(self.config.reasoning_only_bound_nudge.clone()),
            };
        }

        // A truncated turn is a BUDGET problem, not a discipline problem: the
        // model thought past the cap and the answer never made it out
        // (finish_reason: max_tokens). Nudging it to "stop thinking" is the
        // wrong medicine — it thinks again and hits the same wall. Nudge it to
        // be BRIEF, and end the run if it keeps getting cut off.
        if matches!(ctx.finish_reason, FinishReason::Truncated { .. }) {
            if strikes >= self.config.reasoning_only_max_truncations {
                tracing::info!(
                    session_id = %ctx.session_id,
                    consecutive = strikes,
                    "responses keep hitting the output-token limit — ending the run \
                     gracefully (the model cannot finish inside the cap)"
                );
                return self.graceful_stop("responses keep hitting the output-token limit");
            }
            return GuardDecision::Continue {
                nudge: Some(self.config.truncation_nudge.clone()),
            };
        }

        match self.config.reasoning_only_action {
            ReasoningOnlyAction::Fail => {
                // Default behavior: fail after max strikes
                if strikes >= self.config.reasoning_only_max_strikes {
                    return GuardDecision::Fail {
                        error: "model produced only reasoning across multiple turns".to_string(),
                    };
                }

                GuardDecision::Continue {
                    nudge: Some(self.config.reasoning_only_nudge.clone()),
                }
            }
            ReasoningOnlyAction::DisableThinking => {
                // New behavior: disable thinking after max strikes
                if strikes >= self.config.reasoning_only_max_strikes {
                    // Check if thinking is already disabled
                    if ctx.thinking_disabled {
                        // Thinking is already disabled and the model STILL
                        // answers with reasoning only → the endpoint does not
                        // honor thinking-disable (MiniMax-M3.1-Flash forces
                        // thinking on; llm-proxy/.env says `{"type":"disabled"}`
                        // would 400 upstream, so the only way phimint can
                        // "disable" it is to omit the field — which that
                        // endpoint reads as "keep thinking").
                        //
                        // Failing the run here is the wrong call: it discards
                        // every turn before it (2026-12-11 carbon: 52 turns of
                        // work, then three silent turns, then a failed run and
                        // an empty patch). For an unattended batch an empty
                        // patch and a failed run score the same, so the only
                        // thing Fail buys is the loss of the work and of the
                        // session's last state. End the run gracefully.
                        tracing::info!(
                            session_id = %ctx.session_id,
                            strikes,
                            "reasoning-only persists with thinking disabled — the endpoint ignores \
                             thinking-disable; ending the run gracefully instead of failing it"
                        );
                        return self.graceful_stop(
                            "the model still answers with reasoning only after thinking \
                             was disabled",
                        );
                    }

                    // Disable thinking and continue
                    return GuardDecision::DisableThinking {
                        nudge: self.config.disable_thinking_nudge.clone(),
                    };
                }

                // Strike 1 keeps the generic nudge (it recovers the run —
                // 2026-12-11 carbon turn 44 → nudged → turn 45 back to work).
                // From strike 2 the generic nudge is too weak: the model keeps
                // reasoning and never lands the change. The grace nudge names
                // the missing thing (a change on disk) and closes the
                // "look for the answer elsewhere on this machine" escape.
                let nudge = if strikes >= 2 {
                    &self.config.reasoning_only_grace_nudge
                } else {
                    &self.config.reasoning_only_nudge
                };
                GuardDecision::Continue {
                    nudge: Some(nudge.clone()),
                }
            }
        }
    }

    async fn handle_empty_response(&self, ctx: &GuardCtx) -> GuardDecision {
        let strikes = ctx.empty_response_strikes;

        if strikes >= self.config.empty_response_max_strikes {
            return GuardDecision::Fail {
                error: "model returned empty responses repeatedly".to_string(),
            };
        }

        GuardDecision::Continue {
            nudge: Some(self.config.empty_response_nudge.clone()),
        }
    }

    async fn handle_text_only(&self, ctx: &GuardCtx) -> GuardDecision {
        // Session 20260904_efad759c: after the react-side truncation guard
        // rejected a spawn_agent call, the model replied with a text-only
        // "success" narrative and the completion judge — which sees only the
        // user inputs and that narrative — passed it, ending the run with
        // zero children spawned. A text-only turn that follows rejected tool
        // calls is definitionally not completion: the work the text describes
        // never executed. Skip the judge, push the model back to re-issuing.
        // (Bounded: the react truncation breaker fails the run at its strike
        // limit, and max_turns still applies.)
        if ctx.last_tool_calls_invalid {
            tracing::info!(
                session_id = ctx.session_id.id,
                turn = ctx.turn_count,
                "text-only response after rejected tool calls — not completion, re-issuing"
            );
            return GuardDecision::Continue {
                nudge: Some(
                    "Your previous tool call was NOT executed — its arguments \
                     were invalid or truncated. The report you just wrote \
                     describes work that never happened; do not narrate \
                     results. Re-issue the tool call with complete, valid \
                     JSON arguments."
                        .to_string(),
                ),
            };
        }

        let input_len = ctx.user_input.chars().count();
        let output_len = ctx.model_response.chars().count();

        // Short-response detection: user asked a substantial question but the
        // model gave a very short answer — likely incomplete.
        let is_short_response = self.config.detect_short_response
            && input_len > self.config.short_response_min_input
            && output_len < self.config.short_response_max_output
            && input_len > output_len;

        if is_short_response {
            tracing::info!(
                input_chars = input_len,
                output_chars = output_len,
                min_input = self.config.short_response_min_input,
                max_output = self.config.short_response_max_output,
                run_has_actions = ctx.run_has_actions,
                "short response detected in text-only branch"
            );

            if ctx.run_has_actions && self.config.use_llm_judge {
                // Skip LLM judge for very large inputs — judge would be too slow
                const INPUT_LEN_LIMIT: usize = 10_000;
                if input_len > INPUT_LEN_LIMIT {
                    tracing::info!(
                        input_chars = input_len,
                        input_limit = INPUT_LEN_LIMIT,
                        "skipping LLM judge — user input too large, trusting model"
                    );
                    return GuardDecision::Complete;
                }
                // Short response after tools — call judge to verify completion
                self.judge_completion(ctx).await
            } else {
                // Short response without tools or judge disabled — nudge
                GuardDecision::Continue {
                    nudge: Some(self.config.short_response_nudge.clone()),
                }
            }
        } else if ctx.run_has_actions && self.config.use_llm_judge {
            // Non-short response after tools — check skip threshold
            if output_len >= self.config.judge_skip_threshold {
                tracing::debug!(
                    response_chars = output_len,
                    threshold = self.config.judge_skip_threshold,
                    "text-only response long enough, skipping judge"
                );
                return GuardDecision::Complete;
            }

            // Skip LLM judge for very large inputs — judge would be too slow
            const INPUT_LEN_LIMIT: usize = 10_000;
            if input_len > INPUT_LEN_LIMIT {
                tracing::info!(
                    input_chars = input_len,
                    input_limit = INPUT_LEN_LIMIT,
                    "skipping LLM judge — user input too large, trusting model"
                );
                return GuardDecision::Complete;
            }

            tracing::info!(
                response_chars = output_len,
                threshold = self.config.judge_skip_threshold,
                "text-only response short, calling judge"
            );
            self.judge_completion(ctx).await
        } else {
            GuardDecision::Complete
        }
    }
}

#[async_trait]
impl ReactLoopGuard for DefaultGuard {
    fn set_notice(&self, handle: agent_base::NoticeHandle) {
        *self.notice.lock().unwrap() = Some(handle);
    }

    fn set_provider_source(&self, handle: ProviderHandle) {
        *self.provider_source.lock().unwrap() = Some(handle);
    }

    async fn on_turn(&self, ctx: &GuardCtx) -> GuardDecision {
        if ctx.is_reasoning_only {
            self.handle_reasoning_only(ctx).await
        } else if ctx.is_empty_response {
            self.handle_empty_response(ctx).await
        } else if ctx.awaiting_human {
            // The latest tool batch parked on a human step (a design-canvas
            // screen awaiting a pick) and no tool ran after it: ending here is
            // *waiting for the user*, not an incomplete task — their pick (or
            // skip) is the next input. A "continue working" nudge in this
            // state steamrolls interactive flows (session 20261022_bb8c2dc3:
            // the completion judge pushed the model on and it decided the
            // user's design choices for them).
            GuardDecision::Complete
        } else if self.delivery_pending() {
            // Asynchronous deliveries are still owed (sub-agent reports or
            // background-task wakes): ending here is *waiting on delivery*,
            // not an incomplete task — the results arrive as synthetic turns
            // and the run continues on its own. A "continue working" nudge in
            // this state made the model redo the dispatched work itself
            // (session 20261223_dfc48186: double tokens and two copies of
            // the same analysis in one context).
            GuardDecision::Complete
        } else if ctx.is_text_only {
            self.handle_text_only(ctx).await
        } else {
            GuardDecision::Complete
        }
    }

    async fn on_tool_call(&self, ctx: &GuardCtx) -> GuardDecision {
        // Turn-as-transaction policy (judgment; the kernel executes): a
        // structurally corrupt tool batch on a silent round is discarded
        // whole and the LLM re-asked from the same state. Visible text
        // blocks discard (the user has already seen it); thinking is
        // tolerated unless `thinking_is_visible`. Budget is per round;
        // `max_silent_retries: 0` disables the gate. Checked BEFORE
        // RestoreThinking — discarding a corrupt batch beats executing it.
        if !ctx.integrity.is_clean()
            && !ctx.has_visible_text
            && !(self.config.thinking_is_visible && ctx.has_thinking)
            && self.config.max_silent_retries > 0
            && ctx.silent_retries_in_round < self.config.max_silent_retries
        {
            return GuardDecision::RetryTurn;
        }

        // Restore thinking when:
        // 1. Thinking is currently disabled (by guard)
        // 2. Original thinking was enabled (user wanted thinking)
        // 3. Model calls a tool (showing it's working again)
        if ctx.thinking_disabled && ctx.original_thinking_enabled {
            tracing::info!(
                session_id = ctx.session_id.id,
                turn = ctx.turn_count,
                "tool call detected while thinking disabled, restoring thinking"
            );
            return GuardDecision::RestoreThinking;
        }

        GuardDecision::Complete
    }
}
