//! Fixture-backed tests for the worktree git layer — real git in a temp
//! checkout, no mocks: the behaviour under test IS git's.

use std::path::Path;
use std::process::Command;

use super::*;

use tempfile::TempDir;

/// `git -C <dir> …` on the fixture with a pinned identity, asserted green.
fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args([
            "-c",
            "user.name=phimint-test",
            "-c",
            "user.email=phimint@test.invalid",
            // The fixture's bytes are the contract: without this, a Windows
            // runner's autocrlf turns "base\n" into "base\r\n" and every
            // content assertion becomes a platform accident.
            "-c",
            "core.autocrlf=false",
        ])
        .args(args)
        .output()
        .expect("git must run");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// A one-commit checkout: `file.txt` = "base\n".
fn repo_with_commit() -> TempDir {
    let tmp = TempDir::new().unwrap();
    git(tmp.path(), &["init", "-q", "-b", "main"]);
    std::fs::write(tmp.path().join("file.txt"), "base\n").unwrap();
    git(tmp.path(), &["add", "-A"]);
    git(tmp.path(), &["commit", "-q", "-m", "base"]);
    tmp
}

/// Read a file with the line endings normalized.
///
/// The contract under test is the CONTENT, not the platform's newline
/// spelling, so the comparison normalizes.
fn read_normalized(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .replace("\r\n", "\n")
}

/// Does `git worktree list` name this worktree?
///
/// The match is on the worktree's DIRECTORY NAME, not its full path: git
/// prints the path in its own normalized form (macOS resolves `/var` to
/// `/private/var`; Windows spells it its own way), so a full-path comparison
/// misses a worktree that is registered perfectly well. The name is unique
/// per worktree — it carries the label, the pid and a sequence number — so
/// naming it is the same fact as naming the worktree.
fn worktree_list_mentions(list: &str, wt: &Path) -> bool {
    let Some(name) = wt.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    list.lines().any(|line| {
        line.split_whitespace()
            .next()
            .and_then(|p| p.rsplit(['/', '\\']).next())
            == Some(name)
    })
}

// ── Group 1: git root discovery + worktree lifecycle ────────────────────────

/// Value: protects=the create/remove lifecycle that every isolation spawn
/// depends on — a worktree that leaks is a repo-poisoning registration under
/// `.git/worktrees`, and a create that is not detached would fight the host
/// checkout's branch. fails_when=the handle's tree stays registered after
/// remove/drop, or the tree is not detached. why_new=the layer is new.
/// seam=real git; no_claim=about concurrent creates (serialized by git's
/// own locks, not tested here).
#[test]
fn create_installs_a_detached_worktree_and_remove_takes_it_down() {
    let repo = repo_with_commit();
    let mut handle = WorktreeHandle::create(repo.path(), "unit-lifecycle").expect("create");
    let wt = handle.worktree_dir().to_path_buf();

    assert!(wt.join("file.txt").exists(), "the tree is a full checkout");
    assert_eq!(
        git(&wt, &["rev-parse", "--abbrev-ref", "HEAD"]),
        "HEAD",
        "claurst's form is a DETACHED worktree"
    );
    assert!(
        worktree_list_mentions(&git(repo.path(), &["worktree", "list"]), &wt),
        "the worktree must be registered with the repo"
    );

    handle.remove();
    assert!(!wt.exists(), "remove must take the directory down");
    assert!(
        !worktree_list_mentions(&git(repo.path(), &["worktree", "list"]), &wt),
        "remove must unregister the worktree"
    );
    // Idempotent: a second remove is a no-op, not a panic.
    handle.remove();
}

/// Value: protects=RAII teardown — spawn rollback and panic unwind have no
/// explicit cleanup path, so Drop is the only thing between a failed spawn and
/// a leaked worktree registration. fails_when=duplicating the handle (Clone)
/// or skipping removal on drop. why_new=the ownership model is the teardown
/// mechanism. seam=drop order; no_claim=about drop timing under abort.
#[test]
fn dropping_the_handle_removes_the_worktree() {
    let repo = repo_with_commit();
    let wt;
    {
        let handle = WorktreeHandle::create(repo.path(), "unit-drop").expect("create");
        wt = handle.worktree_dir().to_path_buf();
        assert!(wt.exists());
    }
    assert!(!wt.exists(), "Drop must remove the worktree");
    assert!(!git(repo.path(), &["worktree", "list"]).contains(&wt.to_string_lossy().to_string()));
}

/// Value: protects=the location gate — without a git checkout there is no
/// base to detach from, and silently sharing the parent tree would fake the
/// isolation the caller asked for. fails_when=an Err-less fallback to the
/// shared tree. why_new=the failure policy is a product decision (fail loud).
/// seam=none; no_claim=about the message wording.
#[test]
fn create_outside_a_checkout_fails_loud_instead_of_sharing_the_tree() {
    let plain = TempDir::new().unwrap();
    let err = WorktreeHandle::create(plain.path(), "unit-nogit").expect_err("must fail");
    assert!(
        err.contains("git checkout"),
        "the error must name the missing precondition: {err}"
    );
}

/// Value: protects=the label shape — the spawn's task_name is model-supplied
/// and can carry `/`, spaces or CJK; a directory name built from it verbatim
/// would break `git worktree` on some platforms. fails_when=create fails on
/// an ugly-but-legal label. why_new=the input is untrusted. seam=fs name only.
#[test]
fn create_survives_an_ugly_label() {
    let repo = repo_with_commit();
    let handle = WorktreeHandle::create(repo.path(), "审计/报告 v2 (final) FINAL").expect("create");
    assert!(handle.worktree_dir().exists());
}

/// Value: protects=git-root discovery across both checkout shapes — a plain
/// repo (`.git` dir) and a linked worktree (`.git` FILE) both count as a
/// checkout root for isolation. fails_when=the walk stops at a nested dir or
/// rejects the linked-worktree `.git` file. why_new=both shapes occur in real
/// use (sessions run inside linked worktrees — the shared-worktree lesson).
/// seam=none; no_claim=about submodules.
#[test]
fn find_git_root_sees_both_checkout_shapes() {
    let repo = repo_with_commit();
    let nested = repo.path().join("a/b/c");
    std::fs::create_dir_all(&nested).unwrap();
    assert_eq!(find_git_root(&nested).as_deref(), Some(repo.path()));

    // Linked-worktree shape: `.git` is a file, not a directory.
    let linked = repo.path().join("linked");
    git(
        repo.path(),
        &["worktree", "add", "-q", "--detach", "linked", "HEAD"],
    );
    assert!(
        linked.join(".git").is_file(),
        "linked worktree: .git is a file"
    );
    assert_eq!(
        find_git_root(&linked).as_deref(),
        Some(linked.as_path()),
        "a linked worktree root is its own checkout root"
    );
    assert_eq!(
        find_git_root(&linked.join("deep/deeper")).as_deref(),
        Some(linked.as_path())
    );

    assert_eq!(
        find_git_root(&std::env::temp_dir().join("definitely-not-a-repo")),
        None
    );
}

// ── Group 2: patch collection, root apply, receipt composition ──────────────

/// Value: protects=产出回收's whole surface — the patch must carry every
/// shape of child production (edited, created, deleted files) or the apply
/// silently drops part of the work. fails_when=any of the three shapes is
/// missing from the collected patch. why_new=the collection semantics are the
/// recovery design (§3.1 拍板 (a)), not a default of any tool.
/// seam=real git diff; no_claim=about submodule/gitlink changes.
#[test]
fn collect_patch_picks_up_modified_new_and_deleted_files() {
    let repo = repo_with_commit();
    std::fs::write(repo.path().join("doomed.txt"), "gone soon\n").unwrap();
    git(repo.path(), &["add", "-A"]);
    git(repo.path(), &["commit", "-q", "-m", "second"]);

    let handle = WorktreeHandle::create(repo.path(), "unit-collect").expect("create");
    let wt = handle.worktree_dir().to_path_buf();
    std::fs::write(wt.join("file.txt"), "edited\n").unwrap();
    std::fs::write(wt.join("fresh.txt"), "brand new\n").unwrap();
    std::fs::remove_file(wt.join("doomed.txt")).unwrap();

    let outcome = handle.collect_patch().expect("collect");
    assert!(!outcome.is_empty());
    assert!(
        outcome.patch.contains("edited"),
        "modified content must ride: {}",
        outcome.patch
    );
    assert!(
        outcome.patch.contains("brand new"),
        "a NEW file must ride the patch (git diff alone would miss untracked files)"
    );
    assert!(
        outcome.patch.contains("gone soon")
            || outcome.changed_files.iter().any(|f| f == "doomed.txt"),
        "a deletion must ride the patch"
    );
    for expected in ["file.txt", "fresh.txt", "doomed.txt"] {
        assert!(
            outcome.changed_files.iter().any(|f| f == expected),
            "{expected} must be listed; got {:?}",
            outcome.changed_files
        );
    }
    // Cumulative semantics: a second collect without new edits re-delivers
    // the same patch (documented seam — no git-side bookkeeping).
    let again = handle.collect_patch().expect("collect again");
    assert_eq!(again.patch, outcome.patch);
}

/// Value: protects=binary production — without `--binary` a binary change
/// degrades to "Binary files differ" and `git apply` reproduces NOTHING, which
/// is exactly the 产出不丢 failure. fails_when=round-tripping a binary file
/// through collect+apply loses its bytes. why_new=the flag is load-bearing.
/// seam=real git; no_claim=about LFS pointers.
#[test]
fn collect_patch_is_binary_safe_through_a_root_apply() {
    let repo = repo_with_commit();
    let handle = WorktreeHandle::create(repo.path(), "unit-binary").expect("create");
    let wt = handle.worktree_dir().to_path_buf();
    let bytes: Vec<u8> = vec![0, 159, 146, 150, 0, 1, 2, 255];
    std::fs::write(wt.join("blob.bin"), &bytes).unwrap();

    let outcome = handle.collect_patch().expect("collect");
    let apply = handle.apply_to_root(&outcome.patch).expect("apply");
    assert_eq!(apply.status, ApplyStatus::Applied);
    assert_eq!(
        std::fs::read(repo.path().join("blob.bin")).expect("root has the blob"),
        bytes,
        "the binary payload must survive collect → apply byte-for-byte"
    );
}

/// Value: protects=the root apply on the clean path — the whole recovery
/// design rests on "collect at the child, land at the root". fails_when=a
/// clean patch reports anything but Applied, or the root keeps its old
/// content. why_new=new mechanism. seam=real git apply.
#[test]
fn apply_clean_patch_lands_in_root() {
    let repo = repo_with_commit();
    let handle = WorktreeHandle::create(repo.path(), "unit-apply-clean").expect("create");
    let wt = handle.worktree_dir().to_path_buf();
    std::fs::write(wt.join("file.txt"), "child's version\n").unwrap();
    std::fs::write(wt.join("new-file.md"), "hello\n").unwrap();

    let outcome = handle.collect_patch().expect("collect");
    let apply = handle.apply_to_root(&outcome.patch).expect("apply");
    assert_eq!(
        apply.status,
        ApplyStatus::Applied,
        "clean apply failed: {} (patch: {})",
        apply.conflict_report,
        outcome.patch
    );
    assert_eq!(
        read_normalized(&repo.path().join("file.txt")),
        "child's version\n"
    );
    assert_eq!(read_normalized(&repo.path().join("new-file.md")), "hello\n");
}

/// Value: protects=不硬合 — a conflicting patch must land NOTHING (the whole
/// point of all-or-nothing), and the child's production must survive in the
/// patch text for human adjudication. fails_when=git apply --reject-style
/// partial application, a dropped patch, or a conflict report that names no
/// file. why_new=the conflict policy is a product decision (§3.1: 人工裁决).
/// seam=real git apply; no_claim=about which side "should" win.
#[test]
fn apply_conflict_lands_nothing_and_keeps_the_production() {
    let repo = repo_with_commit();
    let handle = WorktreeHandle::create(repo.path(), "unit-apply-conflict").expect("create");
    let wt = handle.worktree_dir().to_path_buf();
    std::fs::write(wt.join("file.txt"), "child's version\n").unwrap();
    // A second, perfectly clean production in the same patch: it must NOT
    // land either — one patch is one transaction (the --reject probe).
    std::fs::write(wt.join("other.txt"), "sibling clean\n").unwrap();
    let outcome = handle.collect_patch().expect("collect");

    // The root moves under the child's feet after the worktree was created.
    std::fs::write(repo.path().join("file.txt"), "root's version\n").unwrap();

    let apply = handle.apply_to_root(&outcome.patch).expect("apply");
    assert_eq!(apply.status, ApplyStatus::Conflicts);
    assert_eq!(
        std::fs::read_to_string(repo.path().join("file.txt")).unwrap(),
        "root's version\n",
        "all-or-nothing: a conflicting patch must not half-mutate the root"
    );
    assert!(
        !repo.path().join("other.txt").exists(),
        "all-or-nothing: the CLEAN half of a conflicting patch must not land \
         either (a --reject-style partial apply would create it)"
    );
    assert!(
        apply.conflict_report.contains("file.txt"),
        "the report must name the failing file: {}",
        apply.conflict_report
    );
    // 产出不丢: the collected patch still carries the child's version.
    assert!(outcome.patch.contains("child's version"));
}

/// Value: protects=收据语义 for all three verdicts — the parent (and the
/// human reading over its shoulder) must be able to act on the receipt alone:
/// which files landed, or, on conflict, what failed AND the full patch.
/// fails_when=an applied receipt leaks the whole patch (token burn) or a
/// conflict receipt drops the patch (产出不丢). why_new=the receipt shape is
/// the recovery design's wire format. seam=receipt text; no_claim=about
/// rendering on screen.
#[test]
fn receipt_section_carries_the_verdict_and_never_drops_the_patch() {
    let outcome = PatchOutcome {
        patch: "diff --git a/file.txt b/file.txt\n+child's version\n".to_string(),
        changed_files: vec!["file.txt".to_string()],
    };

    let empty = receipt_section(
        &PatchOutcome::default(),
        &ApplyOutcome {
            status: ApplyStatus::Empty,
            conflict_report: String::new(),
        },
    );
    assert!(empty.contains("status=\"empty\""), "{empty}");
    assert!(!empty.contains("diff --git"), "an empty patch has no body");

    let applied = receipt_section(
        &outcome,
        &ApplyOutcome {
            status: ApplyStatus::Applied,
            conflict_report: String::new(),
        },
    );
    assert!(applied.contains("status=\"applied\""), "{applied}");
    assert!(
        applied.contains("file.txt"),
        "the applied summary names the files"
    );
    assert!(
        !applied.contains("child's version"),
        "an applied patch is already in the root — the body is token burn"
    );

    let conflicts = receipt_section(
        &outcome,
        &ApplyOutcome {
            status: ApplyStatus::Conflicts,
            conflict_report: "error: patch failed: file.txt:1".to_string(),
        },
    );
    assert!(conflicts.contains("status=\"conflicts\""), "{conflicts}");
    assert!(
        conflicts.contains("file.txt:1"),
        "the git complaint (the failing hunk) rides the receipt: {conflicts}"
    );
    assert!(
        conflicts.contains("child's version"),
        "冲突块进收据、子代产出不丢: the patch body must be in the receipt: {conflicts}"
    );
}

// ── Group 3: the task wrap-up composer ──────────────────────────────────────

/// Value: protects=产出不丢 on the FAILED path — a child that died mid-task
/// (timeout, provider error) still has partial production in its tree, and
/// the wall-hit precedent (残稿收据) says partial work rides the receipt; it
/// must never be applied to the root though (half-edits are for the human).
/// fails_when=a failed task's changes vanish with the worktree, or get
/// applied. why_new=the wrap-up policy is a product decision. seam=none.
#[test]
fn wrap_up_carries_partial_production_when_the_task_failed() {
    let repo = repo_with_commit();
    let handle = WorktreeHandle::create(repo.path(), "unit-wrapfail").expect("create");
    let wt = handle.worktree_dir().to_path_buf();
    std::fs::write(wt.join("draft.md"), "half-finished\n").unwrap();

    let result = wrap_up_task(&handle, false, Some("task timed out".to_string()))
        .expect("receipt rides the result text");
    assert!(
        result.starts_with("task timed out"),
        "the child's own words come first"
    );
    assert!(result.contains("status=\"carried\""), "{result}");
    assert!(
        result.contains("half-finished"),
        "the draft rides: {result}"
    );
    assert!(
        !repo.path().join("draft.md").exists(),
        "a failed task's production must NOT be applied to the root"
    );
}

/// Value: protects=receipt hygiene — a worktree child that changed nothing
/// (read-only probe work) must not spam every receipt with an empty patch
/// block. fails_when=the empty case appends anything. why_new=the receipt is
/// injected into the parent's context — noise costs tokens. seam=none.
#[test]
fn wrap_up_stays_silent_when_nothing_changed() {
    let repo = repo_with_commit();
    let handle = WorktreeHandle::create(repo.path(), "unit-wrapidle").expect("create");
    let result = wrap_up_task(&handle, true, Some("all clear".to_string())).expect("same text");
    assert_eq!(
        result, "all clear",
        "no section when there is nothing to say"
    );
}

/// Value: protects=the error-report path — if git itself fails during the
/// wrap-up the parent must still hear about it (a silent drop would fake a
/// clean report while the child's work dies with the worktree).
/// fails_when=collect errors are swallowed. why_new=fail-loud policy.
/// seam=none; no_claim=about recovering the patch after a git failure.
#[test]
fn wrap_up_reports_a_git_failure_instead_of_dropping_the_work() {
    let repo = repo_with_commit();
    let handle = WorktreeHandle::create(repo.path(), "unit-wrapgit").expect("create");
    // Rip the worktree out from under the handle to force a collect failure.
    let wt = handle.worktree_dir().to_path_buf();
    std::fs::remove_dir_all(&wt).unwrap();
    std::fs::create_dir_all(&wt).unwrap();

    let result = wrap_up_task(&handle, true, Some("done".to_string())).expect("section rides");
    assert!(result.contains("status=\"error\""), "{result}");
    assert!(result.contains("done"), "the child's report is kept");
}
