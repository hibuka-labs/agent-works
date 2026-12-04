//! Detached git-worktree isolation for sub-agents (D 域 #19, design
//! `notes/competitor-improve/D-multi-agent.md` §3.1).
//!
//! The shape is claurst's `isolation: "worktree"` (its `agent_tool.rs:48-84`):
//! `git worktree add --detach <tmp> HEAD` at spawn, `git worktree remove
//! --force` when the child is done. The recovery half is our own (§3.1 拍板
//! (a)): the child's wrap-up collects `git diff` as a patch, the root side
//! applies it, and an apply conflict rides the receipt for human adjudication
//! — never a hard merge.
//!
//! Invariants this module keeps:
//! - **Isolation, not sandbox**: a worktree child's tools are rebased onto
//!   its own checkout so parallel children cannot stomp each other's files.
//!   Absolute paths still leave the tree (the approval layer is the guard) —
//!   the same contract as the file tools' open mode.
//! - **Apply is all-or-nothing**: `git apply` (no `--reject`) lands the whole
//!   patch or nothing, so a conflicting task never half-mutates the root.
//! - **The child's production is never dropped**: whatever the apply verdict,
//!   the collected patch is handed to the caller for the receipt.
//! - **No git-side bookkeeping**: a collected patch is everything the child
//!   changed since the worktree was created (cumulative). The spawn model
//!   sends one task per child, and a rare follow-up task's patch simply
//!   re-delivers the earlier hunks — the root apply then reports the overlap
//!   as a conflict and the human adjudicates, the sanctioned path (§3.1).
//!
//! The worktree shares the host repository's object store, so hooks and
//! config are shared too — this layer runs no git command that commits,
//! merges or touches the host's branches, which is also why a worktree child
//! is isolation and not a sandbox.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub(crate) mod rebase;

#[cfg(test)]
mod tests;

/// Walk up from `start` looking for the checkout root (a `.git` directory or
/// a linked-worktree `.git` file). `None` when the tree is not a git checkout
/// — isolation then cannot be granted and the spawn must say so, not silently
/// share the parent's tree.
pub fn find_git_root(start: &Path) -> Option<PathBuf> {
    let mut dir = start.to_path_buf();
    loop {
        if dir.join(".git").exists() {
            return Some(dir);
        }
        if !dir.pop() {
            return None;
        }
    }
}

/// What one wrap-up collected from the worktree.
#[derive(Debug, Default)]
pub struct PatchOutcome {
    /// Full patch body (unified diff, `--binary` safe). Empty = no changes.
    pub patch: String,
    /// Paths touched (as diff headers spell them), for the receipt's summary.
    pub changed_files: Vec<String>,
}

impl PatchOutcome {
    pub fn is_empty(&self) -> bool {
        self.patch.trim().is_empty()
    }
}

/// The root-side apply verdict.
#[derive(Debug, PartialEq, Eq)]
pub enum ApplyStatus {
    /// The patch landed in the root checkout.
    Applied,
    /// Nothing was applied (all-or-nothing); the human decides.
    Conflicts,
    /// There was nothing to apply.
    Empty,
    /// The task ended before completion (timeout, provider error): the patch
    /// rides the receipt un-applied — half-edits are for the human, never for
    /// the root (残稿收据 doctrine: partial work still gets out).
    Carried,
}

/// What the root-side apply did, plus what the receipt must carry.
#[derive(Debug)]
pub struct ApplyOutcome {
    pub status: ApplyStatus,
    /// git's complaint on conflict (`error: patch failed: …`) — the failing
    /// hunk locations, verbatim.
    pub conflict_report: String,
}

/// A live detached worktree plus the root checkout it will be applied to.
///
/// Dropping the handle is the single teardown point (`git worktree remove
/// --force`): normal completion, spawn rollback and panic unwind all clean up
/// through `Drop`, so no exit path leaks a registration in the repo's
/// `.git/worktrees`.
#[derive(Debug)]
pub struct WorktreeHandle {
    git_root: PathBuf,
    worktree_dir: PathBuf,
    removed: bool,
}

/// `git -C <dir> …` with a pinned identity for any command that could touch
/// authorship state — the host's `user.name` may be unset, and a failure there
/// must not lose the child's work. Output is trimmed (for rev-parse &c.).
fn git(dir: &Path, args: &[&str]) -> Result<String, String> {
    Ok(git_raw(dir, args)?.trim().to_string())
}

/// Like [`git`] but hands back the exact stdout — patches must keep their
/// final newline or `git apply` reads the last hunk line as corrupt.
fn git_raw(dir: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args([
            "-c",
            "user.name=phimint",
            "-c",
            "user.email=phimint@localhost",
        ])
        .args(args)
        .output()
        .map_err(|e| format!("failed to run git: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// A stable, filesystem-safe unique directory name for one child. The label
/// is model-supplied (`task_name`) and may carry `/`, spaces or non-ASCII —
/// it only decorates; uniqueness comes from the pid + sequence suffix.
fn worktree_dir_name(label: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let slug: String = label
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .take(40)
        .collect();
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir()
        .join("phimint-worktrees")
        .join(format!("{slug}-{}-{n}", std::process::id()))
}

impl WorktreeHandle {
    /// Create a detached worktree of the checkout at `workspace_root`'s git
    /// root, pinned at the current `HEAD` (claurst's create shape).
    pub fn create(workspace_root: &Path, label: &str) -> Result<Self, String> {
        let git_root = find_git_root(workspace_root).ok_or_else(|| {
            format!(
                "isolation=worktree needs a git checkout; {} is not inside one",
                workspace_root.display()
            )
        })?;
        let worktree_dir = worktree_dir_name(label);
        if worktree_dir.exists() {
            // Stale directory from a killed process (its Drop never ran): take
            // it down and start clean rather than failing the spawn.
            let _ = git(
                &git_root,
                &[
                    "worktree",
                    "remove",
                    "--force",
                    &worktree_dir.to_string_lossy(),
                ],
            );
            let _ = std::fs::remove_dir_all(&worktree_dir);
        }
        if let Some(parent) = worktree_dir.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("worktree base dir: {e}"))?;
        }
        git(
            &git_root,
            &[
                "worktree",
                "add",
                "--detach",
                &worktree_dir.to_string_lossy(),
                "HEAD",
            ],
        )?;
        Ok(Self {
            git_root,
            worktree_dir,
            removed: false,
        })
    }

    /// The directory the child's tools resolve against.
    pub fn worktree_dir(&self) -> &Path {
        &self.worktree_dir
    }

    /// The root checkout the patch will be applied to.
    pub fn git_root(&self) -> &Path {
        &self.git_root
    }

    /// Collect everything the child changed since the worktree was created as
    /// one patch: tracked edits, new files and deletions (`add -A` stages the
    /// lot, `diff --cached --binary` keeps binary payloads intact).
    pub fn collect_patch(&self) -> Result<PatchOutcome, String> {
        git(&self.worktree_dir, &["add", "-A"])?;
        let patch = git_raw(&self.worktree_dir, &["diff", "--cached", "--binary"])?;
        let changed_files = diff_files(&patch);
        Ok(PatchOutcome {
            patch,
            changed_files,
        })
    }

    /// Apply `patch` to the root checkout. All-or-nothing: on any conflict
    /// `git apply` lands nothing and the caller ships the patch to the receipt
    /// for human adjudication (design §3.1: 冲突块进收据、不硬合).
    ///
    /// Serialized process-wide: parallel children wrap up concurrently and
    /// two `git apply` runs on one checkout would race each other's
    /// existence checks (the parallel-same-file fixture pins this).
    pub fn apply_to_root(&self, patch: &str) -> Result<ApplyOutcome, String> {
        static APPLY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _serial = APPLY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if patch.trim().is_empty() {
            return Ok(ApplyOutcome {
                status: ApplyStatus::Empty,
                conflict_report: String::new(),
            });
        }
        let mut child = Command::new("git")
            .arg("-C")
            .arg(&self.git_root)
            .args(["apply", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to run git apply: {e}"))?;
        {
            use std::io::Write;
            let stdin = child.stdin.as_mut().ok_or("git apply stdin unavailable")?;
            stdin
                .write_all(patch.as_bytes())
                .map_err(|e| format!("failed to feed git apply: {e}"))?;
        }
        let out = child
            .wait_with_output()
            .map_err(|e| format!("git apply did not finish: {e}"))?;
        if out.status.success() {
            Ok(ApplyOutcome {
                status: ApplyStatus::Applied,
                conflict_report: String::new(),
            })
        } else {
            Ok(ApplyOutcome {
                status: ApplyStatus::Conflicts,
                conflict_report: String::from_utf8_lossy(&out.stderr).trim().to_string(),
            })
        }
    }

    /// Explicit teardown; `Drop` calls this too. Idempotent.
    pub fn remove(&mut self) {
        if self.removed {
            return;
        }
        self.removed = true;
        let _ = git(
            &self.git_root,
            &[
                "worktree",
                "remove",
                "--force",
                &self.worktree_dir.to_string_lossy(),
            ],
        );
        // Belt for a worktree git never registered (create half-failed).
        let _ = std::fs::remove_dir_all(&self.worktree_dir);
    }
}

impl Drop for WorktreeHandle {
    fn drop(&mut self) {
        self.remove();
    }
}

/// The file list a patch touches, in first-seen order (header spellings:
/// `+++ b/<path>`, `--- a/<path>`), deletions included.
fn diff_files(patch: &str) -> Vec<String> {
    let mut seen: Vec<String> = Vec::new();
    for line in patch.lines() {
        let path = line
            .strip_prefix("+++ b/")
            .or_else(|| line.strip_prefix("--- a/"))
            .map(str::trim_end);
        if let Some(path) = path
            && path != "/dev/null"
            && !seen.iter().any(|p| p == path)
        {
            seen.push(path.to_string());
        }
    }
    seen
}

/// The receipt section one wrap-up appends to the child's result text (design
/// §3.1: patch 随收据回传; 冲突块进收据、人工裁决). Wire format, English:
///
/// - `empty` / `applied` carry only the verdict (+ the touched file list) —
///   an applied patch is already in the root, inlining it is pure token burn.
/// - `conflicts` carries the git complaint (the failing hunks' locations) AND
///   the full patch body: the apply landed nothing, so the receipt is the
///   child's only surviving production (子代产出不丢) and the human resolves
///   it by hand.
pub fn receipt_section(outcome: &PatchOutcome, apply: &ApplyOutcome) -> String {
    let status = match apply.status {
        ApplyStatus::Applied => "applied",
        ApplyStatus::Conflicts => "conflicts",
        ApplyStatus::Empty => "empty",
        ApplyStatus::Carried => "carried",
    };
    match apply.status {
        ApplyStatus::Empty => {
            format!("<workspace_patch status=\"{status}\" />\n")
        }
        ApplyStatus::Applied => {
            format!(
                "<workspace_patch status=\"{status}\">\nfiles: {}\n</workspace_patch>\n",
                outcome.changed_files.join(", ")
            )
        }
        ApplyStatus::Conflicts | ApplyStatus::Carried => {
            let verdict = match apply.status {
                ApplyStatus::Conflicts => {
                    "apply failed all-or-nothing: nothing was applied, human adjudication needed."
                }
                _ => "the task ended before completion: nothing was applied, the draft is below.",
            };
            let report = if apply.conflict_report.is_empty() {
                String::new()
            } else {
                format!(
                    "<conflict_report>\n{}\n</conflict_report>\n",
                    apply.conflict_report
                )
            };
            format!(
                "<workspace_patch status=\"{status}\">\n{verdict}\n{report}\
                 <patch>\n{}\n</patch>\n\
                 </workspace_patch>\n",
                outcome.patch
            )
        }
    }
}

/// One task's wrap-up (design §3.1: 子代收尾在 worktree 里 git diff 产 patch):
/// collect the child's production, land it at the root when the task ended
/// `Ok`, and return the result text with the receipt section appended.
///
/// - Nothing changed → the text comes back untouched (receipt hygiene: a
///   read-only probe in a worktree must not spam empty patch blocks).
/// - Task `Ok` → apply at the root; a conflict rides the receipt un-applied.
/// - Task failed → the draft rides the receipt (`carried`), never the root.
/// - git itself failing → the failure rides the receipt (`error`) — the
///   parent must never see a clean report over a lost production.
pub fn wrap_up_task(
    handle: &WorktreeHandle,
    task_ok: bool,
    result_text: Option<String>,
) -> Option<String> {
    let base = result_text.unwrap_or_default();
    let section = match handle.collect_patch() {
        Err(why) => Some(format!(
            "<workspace_patch status=\"error\">\nthe wrap-up could not collect the \
             worktree diff ({why}); the worktree is being removed.\n</workspace_patch>\n"
        )),
        Ok(outcome) if outcome.is_empty() => None,
        Ok(outcome) => {
            let apply = if task_ok {
                handle
                    .apply_to_root(&outcome.patch)
                    .unwrap_or_else(|why| ApplyOutcome {
                        status: ApplyStatus::Carried,
                        conflict_report: why,
                    })
            } else {
                ApplyOutcome {
                    status: ApplyStatus::Carried,
                    conflict_report: String::new(),
                }
            };
            Some(receipt_section(&outcome, &apply))
        }
    };
    match section {
        Some(section) if !base.is_empty() => Some(format!("{base}\n\n{section}")),
        Some(section) => Some(section),
        None if base.is_empty() => None,
        None => Some(base),
    }
}
