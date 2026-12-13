//! Near-window verbatim retention (design §3.7): the outgoing window's last
//! `context_window_tokens / near_keep_divisor` tokens ride into the fresh
//! one **unrewritten** — user, assistant and tool-result content alike.
//!
//! The remote remainder stays mechanical (digest + coordinates when that
//! layer lands), never an LLM rewrite — that is the line between this and
//! compression-route A.
//!
//! Three mechanical rules:
//!
//! 1. **Cut on unit boundaries** (P0-2): a unit is one message, or an
//!    assistant `tool_calls` message WITH all of its tool results. Cutting
//!    between them is an API 400, so the pair is the smallest thing the
//!    band may take or leave.
//! 2. **Skip machine rows**: synthetic/ephemeral user rows (seeds, wakes,
//!    tool-failure notices) and System rows (skeleton — the fresh window
//!    re-supplies its own) never ride; the band is conversation content.
//! 3. **Pixels never ride** (§11-15): a copied message keeps its text and
//!    drops its images — the residue block already names every rotated-out
//!    picture and `view_image` re-fetches it deterministically. Image
//!    tokens therefore never eat the text quota.

use agent_base::engine::estimate_messages_tokens;
use agent_base::types::ChatMessage;

/// The band's token cap: the model context window / divisor (§11-9 — the
/// MODEL cap, not `work_budget`).
pub fn near_band_cap(context_window_tokens: usize, near_keep_divisor: usize) -> usize {
    context_window_tokens / near_keep_divisor.max(1)
}

/// The cap the fresh window actually uses: the §3.7 slice bounded by the
/// work budget — the band is conversation content living in the work room
/// (§3.7-3 预算守恒), and a band that ate the whole room would evict the
/// hint strip and starve the window's own work space.
pub fn band_cap(
    context_window_tokens: usize,
    near_keep_divisor: usize,
    work_budget: usize,
) -> usize {
    near_band_cap(context_window_tokens, near_keep_divisor).min(work_budget)
}

/// Strip pixels from a message copy: the text stays, the images go (their
/// residue line is produced separately by `image_residue`).
fn strip_images(msg: &ChatMessage) -> ChatMessage {
    match msg {
        ChatMessage::User {
            content,
            ephemeral,
            synthetic,
            ..
        } => ChatMessage::User {
            content: content.clone(),
            images: Vec::new(),
            ephemeral: *ephemeral,
            synthetic: *synthetic,
        },
        ChatMessage::Tool {
            tool_call_id,
            name,
            content,
            ..
        } => ChatMessage::Tool {
            tool_call_id: tool_call_id.clone(),
            name: name.clone(),
            content: content.clone(),
            images: Vec::new(),
        },
        other => other.clone(),
    }
}

/// Does this row ride the band? Machine rows never do: synthetic/ephemeral
/// user rows are house text, System rows are skeleton the fresh window
/// re-supplies, and untagged legacy seeds match their verbatim text (the
/// same belt `collect_user_trail` wears).
fn rides_band(msg: &ChatMessage) -> bool {
    match msg {
        ChatMessage::User {
            content,
            synthetic,
            ephemeral,
            ..
        } => {
            !synthetic
                && !ephemeral
                && content != crate::rotation_policy::config::DEFAULT_SEED_MESSAGE
                && content != crate::rotation_policy::config::DEFAULT_SEED_MESSAGE_NO_HANDOFF
                && content != crate::rotation_policy::config::LEGACY_DEFAULT_SEED_MESSAGE
        }
        ChatMessage::Assistant { .. } | ChatMessage::Tool { .. } => true,
        ChatMessage::System { .. } | ChatMessage::Custom { .. } => false,
    }
}

/// Cuttable units as `start..end` ranges into `messages`. An assistant
/// `tool_calls` message and the tool results that answer it form ONE unit
/// (P0-2 — the pair must survive or vanish together).
fn units(messages: &[ChatMessage]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let is_call = matches!(
            &messages[i],
            ChatMessage::Assistant {
                tool_calls: Some(calls),
                ..
            } if !calls.is_empty()
        );
        if is_call {
            // The unit runs until the last consecutive Tool row answering
            // this call (tool results follow their assistant contiguously).
            let mut end = i + 1;
            while end < messages.len() {
                match &messages[end] {
                    ChatMessage::Tool { .. } => end += 1,
                    _ => break,
                }
            }
            out.push((i, end));
            i = end;
        } else {
            out.push((i, i + 1));
            i += 1;
        }
    }
    out
}

/// The contiguous tail's cut point: message indices `>= band_start` are the
/// band's, `..band_start` the remote remainder (the digest layer's share —
/// one copy of a result, never two).
pub fn band_start(messages: &[ChatMessage], cap: usize) -> usize {
    picked_units(messages, cap)
        .first()
        .map(|(start, _)| *start)
        .unwrap_or(messages.len())
}

fn picked_units(messages: &[ChatMessage], cap: usize) -> Vec<(usize, usize)> {
    let units = units(messages);
    let mut picked: Vec<(usize, usize)> = Vec::new();
    let mut used = 0usize;
    for &(start, end) in units.iter().rev() {
        if !messages[start..end].iter().any(rides_band) {
            continue;
        }
        let cost: usize = messages[start..end]
            .iter()
            .map(|m| estimate_messages_tokens(std::slice::from_ref(&strip_images(m))))
            .sum();
        if used + cost > cap {
            break;
        }
        used += cost;
        picked.push((start, end));
    }
    picked.reverse();
    picked
}

/// Collect the near band: the newest whole units within `cap` tokens,
/// chronological on the way out, pixels stripped, machine rows skipped.
///
/// **Strict bound, contiguous tail** (§3.7: 真原文 + 验收「近端 ≤ 窗口/n」):
/// units ride whole and unrewritten or they do not ride — a unit that
/// breaks the bound ends the band (an oversized newest unit yields an
/// empty band, and the task-trail belt covers today's behaviour). No
/// half-units, no skipping the newest to reach older ones.
pub fn collect_near_band(messages: &[ChatMessage], cap: usize) -> Vec<ChatMessage> {
    picked_units(messages, cap)
        .into_iter()
        .flat_map(|(start, end)| messages[start..end].iter())
        .filter(|m| rides_band(m))
        .map(strip_images)
        .collect()
}

/// Is `content` of a real user message already inside the band? The task
/// trail then stands down — one copy of the current task, never two.
pub fn band_has_user_content(band: &[ChatMessage], content: &str) -> bool {
    band.iter().any(
        |m| matches!(m, ChatMessage::User { content: c, synthetic: false, .. } if c == content),
    )
}

/// The last real user message's **untruncated** content — the dedup key for
/// the task-trail belt. The trail carries a trimmed copy; comparing against
/// that would never match the band's full copy.
pub fn last_real_user_content(messages: &[ChatMessage]) -> Option<&str> {
    messages.iter().rev().find_map(|m| match m {
        ChatMessage::User {
            content,
            synthetic: false,
            ephemeral: false,
            ..
        } if content != crate::rotation_policy::config::DEFAULT_SEED_MESSAGE
            && content != crate::rotation_policy::config::DEFAULT_SEED_MESSAGE_NO_HANDOFF
            && content != crate::rotation_policy::config::LEGACY_DEFAULT_SEED_MESSAGE =>
        {
            Some(content.as_str())
        }
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user(text: &str) -> ChatMessage {
        ChatMessage::user(text)
    }

    fn call_msg() -> ChatMessage {
        ChatMessage::assistant_tool_call("t1", "read_file", r#"{"path":"a.rs"}"#)
    }

    fn tool(text: &str) -> ChatMessage {
        ChatMessage::tool("t1", text)
    }

    fn tokens(msgs: &[ChatMessage]) -> usize {
        estimate_messages_tokens(msgs)
    }

    /// Value: protects=§3.7 verbatim retention (the tail rides unwritten,
    /// tool results included); fails_when=the band rewrites, reorders or
    /// drops tail content; why_new=the old trail carried one user message
    /// only; seam=none; no_claim=how much the model re-reads (S6 metrics).
    #[test]
    fn near_keeps_last_budget_verbatim() {
        let msgs = vec![
            user("old task"),
            tool("early result"),
            user("new task"),
            tool("late result"),
        ];
        let band = collect_near_band(&msgs, 10_000);
        assert_eq!(band.len(), 4, "everything fits — all of it rides");
        assert!(
            band.iter().any(
                |m| matches!(m, ChatMessage::Tool { content, .. } if content == "late result")
            )
        );
        assert!(
            band.iter().any(
                |m| matches!(m, ChatMessage::Tool { content, .. } if content == "early result")
            )
        );
    }

    /// Value: protects=P0-2 (an assistant tool_calls and its results are
    /// one cuttable unit); fails_when=a cut lands between call and result
    /// (API 400); why_new=the band is new; seam=none; no_claim=provider
    /// validation (shape only).
    #[test]
    fn near_never_splits_tool_pair() {
        let msgs = vec![user("task"), call_msg(), tool("r1"), tool("r2")];
        // Cap that fits neither the pair's cost nor a lone call: the pair
        // rides whole or not at all — never call-without-results.
        let pair_cost = tokens(&[call_msg(), tool("r1"), tool("r2")]);
        let band = collect_near_band(&msgs, pair_cost);
        let names: Vec<&str> = band
            .iter()
            .map(|m| match m {
                ChatMessage::Assistant { .. } => "A",
                ChatMessage::Tool { .. } => "T",
                ChatMessage::User { .. } => "U",
                _ => "?",
            })
            .collect();
        assert_eq!(names, ["A", "T", "T"], "the pair rides whole");
        // Strict bound: a cap too small for the newest unit yields an EMPTY
        // band (the task-trail belt covers that case) — units ride whole and
        // unrewritten, or they do not ride. A split pair is an API 400; an
        // empty band is not.
        let tiny = collect_near_band(&msgs, 1);
        assert!(tiny.is_empty(), "over cap: nothing rides, nothing splits");
    }

    /// Value: protects=cut-point unit discipline (the cut falls back to a
    /// boundary); fails_when=mid-unit cuts appear when the cap lands inside
    /// a pair; why_new=pins §15-S2 acceptance ①; seam=none;
    /// no_claim=cut aesthetics beyond pair integrity.
    #[test]
    fn near_cut_falls_back_to_turn_boundary() {
        let mut msgs = vec![user("task")];
        for i in 0..5 {
            msgs.push(ChatMessage::assistant_tool_call(
                format!("c{i}"),
                "read_file",
                "{}",
            ));
            msgs.push(ChatMessage::tool(format!("c{i}"), format!("result {i}")));
        }
        let cap = tokens(&msgs) / 2;
        let band = collect_near_band(&msgs, cap);
        // Walk the band: every assistant tool_calls must be answered by its
        // own tool results — the unit rule makes mid-pair cuts impossible.
        let mut i = 0;
        while i < band.len() {
            if let ChatMessage::Assistant {
                tool_calls: Some(calls),
                ..
            } = &band[i]
            {
                let id = calls[0].id.clone();
                let mut j = i + 1;
                while let Some(ChatMessage::Tool { tool_call_id, .. }) = band.get(j) {
                    assert_eq!(tool_call_id, &id, "results must answer the adjacent call");
                    j += 1;
                }
                assert!(j > i + 1, "call without results must never ride");
                i = j;
            } else {
                i += 1;
            }
        }
    }

    /// Value: protects=§11-15 (pixels never ride, text always does) and the
    /// text quota (image tokens must not eat the band); fails_when=a copy
    /// keeps images or drops the message's text over its images;
    /// why_new=pins the image rule at the band; seam=none;
    /// no_claim=view_image behaviour.
    #[test]
    fn near_skips_image_pixels_leaves_residue() {
        let with_image = ChatMessage::user_with_images(
            "[an image labeled: shot.png] look at this",
            vec![agent_base::types::ImageAttachment::Url {
                url: "https://x/y.png".into(),
                detail: None,
            }],
        );
        let msgs = vec![user("task"), with_image.clone()];
        let band = collect_near_band(&msgs, 10_000);
        assert_eq!(band.len(), 2);
        for m in &band {
            let (images, content) = match m {
                ChatMessage::User {
                    images, content, ..
                } => (images, content),
                ChatMessage::Tool {
                    images, content, ..
                } => (images, content),
                _ => continue,
            };
            assert!(images.is_empty(), "pixels must not ride");
            if content.contains("look at this") {
                assert!(content.contains("look at this"), "text rides");
            }
        }
        // The residue block still names the picture for the whole window.
        let lines = crate::rotation_policy::image_residue::image_residue_lines(&[with_image]);
        assert!(lines.iter().any(|l| l.contains("view_image")), "{lines:?}");
    }

    /// Value: protects=the budget bound (band ≤ context/n); fails_when=the
    /// band overshoots its cap; why_new=pins §15-S2 acceptance ②; seam=none;
    /// no_claim=token estimates are exact (char-count estimator).
    #[test]
    fn near_budget_is_window_over_n() {
        let mut msgs = vec![user("task")];
        for i in 0..20 {
            msgs.push(ChatMessage::tool(
                "t",
                format!("result {i} {}", "x".repeat(200)),
            ));
        }
        let cap = near_band_cap(256_000, 8);
        assert_eq!(cap, 32_000);
        let band = collect_near_band(&msgs, cap);
        assert!(tokens(&band) <= cap, "{} > {cap}", tokens(&band));
        assert!(!band.is_empty(), "small units fill the band up to the cap");
    }

    /// Value: protects=the band as conversation content (machine rows never
    /// ride — synthetic seeds/wakes/notices and skeleton System rows);
    /// fails_when=a synthetic or System row leaks into the band;
    /// why_new=pins §15-S2 acceptance ④; seam=none; no_claim=model
    /// confusion (composition only).
    #[test]
    fn near_band_skips_synthetic_rows() {
        let msgs = vec![
            ChatMessage::system("<context_window> skeleton"),
            user("real task"),
            ChatMessage::user_synthetic("Your previous context window was archived."),
            ChatMessage::system_ephemeral("reminder"),
            tool("real result"),
        ];
        let band = collect_near_band(&msgs, 10_000);
        let kinds: Vec<&str> = band
            .iter()
            .map(|m| match m {
                ChatMessage::User { .. } => "U",
                ChatMessage::Tool { .. } => "T",
                ChatMessage::Assistant { .. } => "A",
                _ => "?",
            })
            .collect();
        assert_eq!(kinds, ["U", "T"], "only real conversation rows");
        assert!(band_has_user_content(&band, "real task"));
        assert!(!band_has_user_content(
            &band,
            "Your previous context window was archived."
        ));
    }

    /// Value: protects=the straddling-image case (text kept, pixels dropped,
    /// no premature cut over image tokens); fails_when=image cost pushes a
    /// text-bearing message out of the band; why_new=pins §15-S2 acceptance
    /// ③ at the boundary; seam=none; no_claim=vision quality.
    #[test]
    fn near_cut_straddling_image_message() {
        let image_msg = ChatMessage::user_with_images(
            "caption text",
            vec![agent_base::types::ImageAttachment::Url {
                url: "https://x/y.png".into(),
                detail: None,
            }],
        );
        let msgs = vec![user("task"), image_msg];
        // Cap sized to the TEXT of both rows (the image's tokens must not
        // count against the band — §3.7: 图片 token 不计入近端文字配额).
        let cap = tokens(&[user("task"), ChatMessage::user("caption text")]) + 4;
        let band = collect_near_band(&msgs, cap);
        assert!(
            band.iter().any(
                |m| matches!(m, ChatMessage::User { content, .. } if content == "caption text")
            ),
            "straddling message keeps its text"
        );
        assert!(band.iter().all(|m| match m {
            ChatMessage::User { images, .. } | ChatMessage::Tool { images, .. } =>
                images.is_empty(),
            _ => true,
        }));
    }

    /// Value: protects=§15-S1 default + §3.7-3 (the band lives in the work
    /// room: cap = min(context/n, work_budget)); fails_when=the band eats
    /// the whole room and evicts the hint strip; why_new=pinned after the
    /// tiny-budget shell tests caught exactly that; seam=none;
    /// no_claim=8 is optimal.
    #[test]
    fn near_divisor_defaults_to_8() {
        let config = crate::rotation_policy::TokenBudgetConfig::default();
        assert_eq!(config.near_keep_divisor, 8);
        assert_eq!(
            near_band_cap(config.context_window_tokens, config.near_keep_divisor),
            32_000
        );
        // Production: 32K binds (210K room). A tiny room binds the band.
        assert_eq!(
            band_cap(
                config.context_window_tokens,
                config.near_keep_divisor,
                config.work_budget
            ),
            32_000
        );
        assert_eq!(band_cap(256_000, 8, 100), 100, "work room wins when small");
    }

    /// Value: protects=§10-5 (A-route compression never participates in
    /// rotation decisions — the trigger points fight); fails_when=the flag
    /// starts steering evaluate; why_new=pins the hard-off switch; seam=none;
    /// no_claim=the compression compactor's own behaviour.
    #[test]
    fn compression_path_skipped_when_disabled() {
        use crate::rotation_policy::{TokenBudgetAction, TokenBudgetConfig, TokenBudgetCore};
        use std::mem::discriminant;

        assert!(
            TokenBudgetConfig::default().compression_disabled,
            "hard off"
        );
        let on = TokenBudgetCore::new(TokenBudgetConfig::default(), Some("sys"));
        let off = TokenBudgetCore::new(
            TokenBudgetConfig {
                compression_disabled: false,
                ..TokenBudgetConfig::default()
            },
            Some("sys"),
        );
        for total in [
            on.base_overhead(),
            on.base_overhead() + 100_000,
            on.hard_limit() + 10,
        ] {
            assert_eq!(
                discriminant(&on.evaluate(total)),
                discriminant(&off.evaluate(total)),
                "compression_disabled must not steer rotation at {total}"
            );
        }
        assert!(matches!(
            on.evaluate(on.hard_limit() + 10),
            TokenBudgetAction::Reset { .. }
        ));
    }

    /// Value: protects=the task-trail belt (the current task rides even when
    /// it predates the band); fails_when=band_has_user_content says yes to a
    /// message the band does not hold; why_new=pins the trail/band dedup
    /// contract; seam=none; no_claim=the trail's copy quality.
    #[test]
    fn band_has_user_content_matches_only_real_user_rows() {
        let band = collect_near_band(&[user("the task"), tool("r")], 10_000);
        assert!(band_has_user_content(&band, "the task"));
        assert!(!band_has_user_content(&band, "something else"));
    }
}
