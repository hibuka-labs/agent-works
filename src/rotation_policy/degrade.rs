//! Slot-level degradation for the fresh window's hint strip.
//!
//! Three tiers (design: `notes/token-budget-hybrid-design.md` §7):
//!
//! 1. **In-block entry drop** — each block's own renderer trims its oldest
//!    entries first (e.g. the handoff block drops the oldest `Decisions`).
//!    Not here; that lives with each block's format owner.
//! 2. **Whole-block sacrifice** ([`fit_strip`]) — the strip never carries a
//!    half block: whole blocks go in [`SACRIFICE_ORDER`] until the window
//!    fits.
//! 3. **Whole-strip drop** — the exhausted state: every block gone, the
//!    window starts with no hint at all (the pre-tier behaviour).
//!
//! "All or nothing" means the sacrifice *unit* is a whole block — never
//! "every block cut in half" — and the strip is only fully gone once the
//! order is exhausted.

use super::config::HintSlot;

/// One part of the hint strip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotKey {
    ResultDigest,
    Ledger,
    ArtifactIndex,
    NotesIndex,
    Handoff,
    Plan,
}

impl SlotKey {
    /// Stable label for logs.
    pub fn as_str(self) -> &'static str {
        match self {
            SlotKey::ResultDigest => "result_digest",
            SlotKey::Ledger => "ledger",
            SlotKey::ArtifactIndex => "artifact_index",
            SlotKey::NotesIndex => "notes_index",
            SlotKey::Handoff => "handoff",
            SlotKey::Plan => "plan",
        }
    }
}

/// Most expendable first — `result_digest` leads (largest, most
/// re-derivable: its bodies are one `History` call away).
pub const SACRIFICE_ORDER: [SlotKey; 6] = [
    SlotKey::ResultDigest,
    SlotKey::Ledger,
    SlotKey::ArtifactIndex,
    SlotKey::NotesIndex,
    SlotKey::Handoff,
    SlotKey::Plan,
];

/// Drop the most expendable block that is still present. `None` when the
/// strip is already empty — the cue that only the whole-strip drop (tier 3)
/// is left.
pub fn drop_next(hint: &mut HintSlot) -> Option<SlotKey> {
    for key in SACRIFICE_ORDER {
        let slot = match key {
            SlotKey::ResultDigest => &mut hint.result_digest,
            SlotKey::Ledger => &mut hint.ledger,
            SlotKey::ArtifactIndex => &mut hint.artifact_index,
            SlotKey::NotesIndex => &mut hint.notes_index,
            SlotKey::Handoff => &mut hint.handoff,
            SlotKey::Plan => &mut hint.plan,
        };
        if slot.take().is_some() {
            return Some(key);
        }
    }
    None
}

/// What [`fit_strip`] did to the strip.
pub struct StripFit {
    /// The surviving strip (possibly empty).
    pub hint: HintSlot,
    /// Blocks sacrificed, in the order they went.
    pub dropped: Vec<SlotKey>,
    /// True when every block was dropped and `fits` still refuses — the
    /// tier-3 state: the window starts with no hint at all.
    pub exhausted: bool,
}

/// Tier 2 then tier 3: sacrifice whole blocks in [`SACRIFICE_ORDER`] until
/// `fits(&hint)` or the strip is empty. `fits` is evaluated on the candidate
/// strip (the caller assembles-and-estimates, or uses any other predicate).
pub fn fit_strip(mut hint: HintSlot, fits: &mut dyn FnMut(&HintSlot) -> bool) -> StripFit {
    let mut dropped = Vec::new();
    if hint.is_empty() {
        return StripFit {
            hint,
            dropped,
            exhausted: false,
        };
    }
    while !fits(&hint) {
        match drop_next(&mut hint) {
            Some(key) => dropped.push(key),
            None => {
                return StripFit {
                    hint,
                    dropped,
                    exhausted: true,
                };
            }
        }
    }
    StripFit {
        hint,
        dropped,
        exhausted: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full_hint() -> HintSlot {
        HintSlot {
            handoff: Some("HANDOFF".into()),
            plan: Some("PLAN".into()),
            notes_index: Some("NOTES".into()),
            artifact_index: Some("ARTIFACT".into()),
            result_digest: Some("DIGEST".into()),
            ledger: Some("LEDGER".into()),
        }
    }

    /// Value: protects=the sacrifice order ledger→artifact→notes→handoff→plan;
    /// fails_when=drop_next walks the strip in any other order; why_new=no
    /// other test pins the order; seam=none; no_claim=budget math (pure order).
    #[test]
    fn hint_overflow_drops_in_sacrifice_order() {
        let mut hint = full_hint();
        let mut order = Vec::new();
        while let Some(key) = drop_next(&mut hint) {
            order.push(key.as_str());
        }
        assert_eq!(
            order,
            [
                "result_digest",
                "ledger",
                "artifact_index",
                "notes_index",
                "handoff",
                "plan"
            ]
        );
        assert!(hint.is_empty());
    }

    /// Value: protects=the strip never survives half-eaten after the order is
    /// exhausted; fails_when=drop_next leaves a block behind or loops on the
    /// empty strip; why_new=pins the tier-3 cue; seam=none;
    /// no_claim=window fit (the caller's predicate decides that).
    #[test]
    fn hint_all_or_nothing_after_sacrifice_exhausted() {
        let mut hint = full_hint();
        let mut drops = 0;
        // A predicate that never accepts: the order must exhaust cleanly.
        let fit = fit_strip(hint, &mut |_| false);
        hint = fit.hint;
        drops += fit.dropped.len();
        assert_eq!(drops, 6);
        assert!(fit.exhausted);
        assert!(hint.is_empty());
        assert_eq!(drop_next(&mut hint), None);
    }

    /// Value: protects=a strip that already fits is untouched;
    /// fails_when=fit_strip sacrifices anyway; why_new=companion to the
    /// overflow cases; seam=none; no_claim=fit predicate quality.
    #[test]
    fn fit_strip_keeps_a_fitting_hint_whole() {
        let fit = fit_strip(full_hint(), &mut |_| true);
        assert!(fit.dropped.is_empty());
        assert!(!fit.exhausted);
        assert!(!fit.hint.is_empty());
    }

    #[test]
    fn fit_strip_on_empty_hint_is_a_noop() {
        let fit = fit_strip(HintSlot::default(), &mut |_| false);
        assert!(fit.dropped.is_empty());
        assert!(!fit.exhausted);
    }

    /// Value: protects=partial sacrifice keeps the spine (plan) last;
    /// fails_when=plan goes before handoff or earlier blocks survive;
    /// why_new=pins the "spine is sacrificed last" contract;
    /// seam=none; no_claim=renderer caps (tier 1).
    #[test]
    fn fit_strip_sacrifices_down_to_the_spine() {
        // Fits once only handoff + plan remain (drops = ledger, artifact, notes).
        let mut calls = 0;
        let fit = fit_strip(full_hint(), &mut |h| {
            calls += 1;
            h.ledger.is_none() && h.artifact_index.is_none() && h.notes_index.is_none()
        });
        assert_eq!(
            fit.dropped.iter().map(|k| k.as_str()).collect::<Vec<_>>(),
            ["result_digest", "ledger", "artifact_index", "notes_index"]
        );
        assert!(!fit.exhausted);
        assert!(fit.hint.handoff.is_some());
        assert!(fit.hint.plan.is_some());
        assert!(calls >= 4);
    }
}
