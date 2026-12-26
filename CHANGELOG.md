# Changelog

All notable changes to `agent-works` are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.18.0] - 2026-12-26

### Added

- **The run-wide bound spends one turn on a final warning.** An intermittent
  offender resets the consecutive counter on every tool call, so it never
  escalates and the run spends its whole budget thinking. At the bound the
  guard now buys ONE final-warning turn; past it, the run ends.

- **The graceful stop is visible.** Ending the run used to be a silent
  `Complete`, which read as "the agent stopped mid-task with no report" (five
  silent kills in one afternoon). The stop now emits a display-only warning
  notice — the report the user is owed — and then stops the run, marking it
  neither completed nor failed (`RunOutcome::Stopped`).

## [0.17.2] - 2026-12-13

### Added
- Near-band retention: `collect_near_band` / `band_cap` / `band_start`
- Three-tier hint-strip degradation in sacrifice order
- memory type defaults to project; rename-map passthrough

### Fixed
- Children run under a real guard (NoopGuard kill switch retired)
- Window info names the fresh window as current


## [0.17.1] - 2026-12-04

### Added

- **A spawn kind can name its own tool face.** `child_tool_whitelist` maps a
  capability label (`"read_only"`, `"write"`, `"preset:coder"`, …) to the
  positive tool face that kind of spawn may hold. When a label has an entry it
  replaces both the framework preset's built-in whitelist and the loose "all
  minus excluded" face, and the §5.4 post-whitelist validation runs against
  it.

  The builder exposes the business-tool roster it has registered so far
  (`business_tool_names`). That roster IS the list children inherit, so the
  manifest for a kind can neither name a phantom tool nor miss a resident one.

  Empty (the default) leaves behaviour exactly as before — the capability
  layer's exclusion/exemption rules still decide the face.

- **A child can work in its own checkout.** The worktree layer does the git
  work and the receipt carries the child's production back to the root, so two
  children writing the same file name cannot step on each other.

  A worktree is installed DETACHED (a branch-tracking tree would fight the
  host checkout), and its removal both takes the directory down and
  unregisters it from `.git/worktrees` — a leaked registration is repo
  poisoning. The wrap-up path fails loud: if the collect step's git call
  fails, the receipt says `status="error"` and keeps the child's report.
  Silently dropping the work would fake a clean report while the child's work
  dies with the worktree.

### Changed

- **Dependency requirements bumped.** `agent-base` 0.16.1 → 0.16.2, keeping
  the family on a single version of the kernel.

## [0.17.0] - 2026-11-27

### Added

- **The write path has limits, and a refusal says what to do.** A write that
  would blow a cap is rejected with a five-field contract — rule, limit,
  actual, fix, candidate — so the caller can retry in one shot instead of
  guessing. The caps cover the entry hook, the entry body, the stored
  entries, the stored bytes and the index bytes.

- **Frontmatter carries the lifecycle fields.** `decay`, `pinned`,
  `expires_at`, `last_recalled_at` and `archived_at` are optional, so a file
  written before them parses unchanged and keeps them across an update.

### Changed

- **The listing is rebuilt from disk.** `memory_list` read the `MEMORY.md`
  snapshot verbatim, so it could show rows whose files were already gone (or
  a hand-edited tail). The files on disk are the source of truth now;
  `MEMORY.md` stays a compatibility snapshot the store regenerates after
  each write.

- **An overflow rolls the body back.** The index gate is checked against the
  regenerated content, so a write that would overflow leaves the body
  unchanged — the account and the matter agree.

## [0.16.1] - 2026-11-22

### Fixed
- **A WASM plugin can read its pinned directory on Windows.** A wasip2
  guest matches a request against the preopen list by path components, and
  only `/` separates components — a backslash is an ordinary character in
  a component name. A Windows path (`C:\dir\file`) therefore arrived at
  the guest as a single component and could never match the preopen
  `C:\dir`, so the guest answered "No such file or directory" for a file
  the host had opened successfully. The pinned path and the tool arguments
  that point into it are now respelled with the WASI separator before they
  reach the guest. The capability boundary does not move: the preopen set
  is still the boundary, and a path outside it is still denied.

- **A child that hits the turn cap hands its findings to the parent.** The
  child's result was built from a coarse summary, so a run stopped at the
  cap delivered "max turns exceeded (33 turns)" and nothing else — the
  report the child had already written was thrown away with the run. The
  capped result now carries the child's salvaged report alongside the
  honest cap label, so the parent receives what was found.

- **The memory root never degrades to a relative path.** When no home
  directory can be resolved, the store used to fall back to `.` — silently
  writing the user's memory tree into whatever directory the process
  happened to start in. It now warns and falls back to the system temp
  directory, which is absolute and visible.

### Changed
- **Read-only children get the same turn budget as the writing ones.** The
  researcher and reviewer presets ran on a 32-turn budget while coder and
  tester got more — backwards, because a review spends its turns
  exploring rather than editing. All four presets now run on 64 turns.

- **A child nearing its budget is told to wrap up.** Every child mounts a
  wrap-up nudge as it approaches the cap (the threshold scales with the
  budget), asking it to stop exploring and write its answer down. The
  engine's synthesis turn at the cap remains the hard backstop.

- **Tests run on every release platform.** CI builds and runs the test
  suite on Linux, macOS and Windows instead of Linux alone. A new
  `platform-gate` job rejects hand-rolled `HOME` / `USERPROFILE`
  environment lookups; home resolution goes through `dirs::home_dir()`.

## [0.16.0] - 2026-11-20

### Added
- **A structurally corrupt tool-call batch spends a silent retry.** The
  policy half of the turn-as-transaction seam: the kernel detects a corrupt
  batch and can discard it, the guard decides whether that is worth a retry.
  A dirty, silent round gets one silent retry per round (the budget travels
  with the retry itself); visible text blocks the discard — the user has
  already seen it — and thinking is tolerated unless `thinking_is_visible`
  says otherwise. `max_silent_retries: 0` turns the gate off.

### Changed
- **A rotated-out picture leaves a residue line, not pixels.** At a window
  reset the outgoing window is archived verbatim (pictures included); the
  fresh window gets one text line per picture naming its capture path and
  the recovery verb (`read_image`). Pure text, no model call — the reset
  point sits on the turn's critical path.

- **Tool descriptions say when *not* to reach for them.** Each description
  gains the missing half — when not to use this tool, and which neighbour
  does the job — because four near-identical CRUD verbs with no such
  signpost make the model pick by guesswork. `MEMORY_TOOLS_DESCRIPTION` now
  names the store as `memory_*`, so a prompt can point at the group.

- **Breaking (dependency):** `agent-base` requirement bumped from 0.15.0 to
  0.16.0, alongside the turn-as-transaction seam.

### License
- **Dual-licensed as MIT OR Apache-2.0.**

## [0.15.0] - 2026-11-16

### Added
- **A product can defer a tool until the model asks for it.**
  `AgentBuilder::with_tool_activation` hands the session's activation set
  to the engine, and `defer_tool` re-wraps a registered tool so it is named
  in the roster but costs the request nothing until it is opened.

- **The completion judge sees the work, and its verdict is logged.** The
  judge is handed what the run actually did, so its verdict is about this
  run and not a guess — and the verdict is recorded rather than silently
  consumed.

### Changed
- **Reading a memory is not a tool.** The `memory_read` tool is gone: the
  index row already names the file, and `read_file` opens it. The memory
  tools are now `memory_write`, `memory_list` and `memory_delete` — one
  way to write, one to find, one to forget. `memory_list` is trimmed to
  the output budget and filtered, so a large store does not push the
  index out of the context window.

- **The framework states the contract, not the product's policy.** Prompt
  wording moved so that shared framework text describes the framework's
  guarantees and leaves the product's own choices to the product.

### Changed (dependency)
- **Breaking (dependency):** `agent-base` requirement bumped from 0.14.0
  to 0.15.0 and `phi-tools` from 0.9.0 to 0.10.0, keeping the framework on
  a single version of each family crate alongside phi-agent 0.23.0.

## [0.14.0] - 2026-11-14

### Changed
- **Breaking (dependency):** `agent-base` requirement bumped from 0.13.0 to
  0.14.0 and `phi-tools` from 0.8.1 to 0.9.0, keeping the framework on a
  single version of each family crate alongside phi-agent 0.22.0. No
  functional changes in agent-works itself.



## [0.13.0] - 2026-11-09

### Added
- **The multi-agent registry records how a child ended.**
  `AgentStatus` gains `Failed`, `Cancelled` and `Unknown` (parsed by name, so
  an unknown status from a newer build degrades instead of failing), and every
  entry carries the `ResultKind` of its last run plus the error text. A child
  that failed still delivers its mailbox message — the registry is where the
  outcome lives, so the parent can tell "done" from "failed" without
  re-reading the child's transcript.


### Fixed
- **macOS: the wasm plugin runtime no longer aborts the process (SIGABRT).**
  wasmtime's macOS trap handler keeps its mach port in a process-global
  `static mut`. Building a second `Engine` overwrote that port while the
  first handler thread was still waiting on it, and the stale thread called
  `abort()` — taking the whole process down. `WasmRuntime::new()` now shares
  one process-wide engine (and one epoch ticker thread) instead of building a
  fresh engine per runtime, and macOS uses wasmtime's signals-based trap
  handler (`macos_use_mach_ports(false)`), which also survives `fork()`.
  This is why `cargo test` could abort sporadically on macOS only — 17 crash
  reports, all with the same stack (`wasmtime::machports::handler_thread`).

- **A lost code cell is recovered instead of refused.** When a cell's
  result cannot be reconstructed, the runtime replays what it can from the
  journal and says what is missing, rather than failing the turn outright.

### Added
- **The tool-output cap travels into child engines** — a sub-agent's tool
  results are capped the same way the parent's are.
- **Context rotation keeps a plan slot and two seed variants** so a rotated
  window can resume with the plan still visible, and the trail after a
  rotation carries no synthetic markers.

### Fixed
- **The completion judge checks completeness, not facts.** The judge used to
  answer "your answer is incomplete" with a *fact check* of its own — and
  since it was handed a model name snapshotted at boot, it could contradict
  the live session (session 20261107_27dc727a: it claimed the model was
  "mimo-v2.5-pro" while the session was serving "mimo-v2.6-pro"). The judge
  now judges completeness only, quotes names exactly as they appear, and its
  single ground-truth line is the model *serving this session* — resolved at
  call time through the provider handle, never a boot-time snapshot.

## [0.11.1] - 2026-10-24

### Fixed
- **A run parked on a human answer completes instead of nudging "continue".**
  The latest tool batch can park on a human step (a design-canvas screen
  awaiting a pick); the completion judge saw the whole multi-step task and
  pushed the model on, and the model decided the user's design choices for
  them (session 20261022_bb8c2dc3). `DefaultGuard` now returns `Complete`
  when `GuardCtx.awaiting_human` is set without consulting the judge.
  Degenerate turns (reasoning-only etc.) still fail while a pick is pending.

### Changed
- Bump `agent-base` requirement to 0.11.0 (`awaiting_human` park tracking).

## [0.11.0] - 2026-10-18

### Added
- **Tool provider contract** — `tool_provider.rs` plus the `phi-tool.wit`
  interface (WIT + Component Model) and `schemas/plugin.schema.json`: one
  contract behind three external tool shapes (MCP servers, user scripts, wasm
  plugin packs).
- **Plugin packs** (`src/plugin/`): wasmtime-based wasm loading, an integrity
  registry pinning installed packs, and an install/remove lifecycle.
- **Script tools** (`src/script_tool.rs`): user scripts run as tools;
  `${ENV:VAR}` references are pre-resolved at registration and a missing
  variable is named on the spot.
- **Approval ledger plumbing** (`src/approval_ledger.rs`): identity-keyed
  external tool tiers via `is_external_identity_key` (the `mcp.` / `script.` /
  `plugin.` prefixes), fail-closed.
- **Multi-agent**: child spawn sets exclude the external tool namespaces
  (warn + drop a reduced set), so external tools stay root-only.

### Fixed
- **MCP Streamable HTTP now works**: the full handshake runs once
  (initialize + notifications/initialized), `Mcp-Session-Id` is captured and
  replayed on every request, and SSE `data:` frames are parsed. Servers that
  refuse `tools/list` without a session (e.g. Taobao desktop) now expose their
  tools.
- A connection that discovers 0 tools reports ⚠ instead of a green check, and
  `attach` no longer swallows a discovery failure into a silent 0-tool success
  — the real cause is surfaced and the change rolled back.
- MCP child processes are spawned detached from the controlling terminal and
  stderr, fixing a TUI hard freeze when a child clobbered the tty.
- Script tools whose file is missing (or not executable on unix) are refused
  at install/mount time instead of installing silently.

## [0.10.0] - 2026-10-07

### Added
- **`DefaultGuard`** surfaces judge fail-open as a Warning notice

### Fixed
- `memory_read` paginates output instead of hitting the tool-output cap
- Memory shared-writer contract honored alongside Claude Code
- Judge fail-open messages carry the cause; one retry on parse failure before
  fail-open
- Compression compactor adapts to `CompactionOutcome` (#33)

## [0.9.0] - 2026-09-27

### Added
- **Child write capability framework** (multi-agent): `ChildToolCapability` +
  `resolve_capability` (presets / exclusion sets / role hints / degradation),
  `MultiAgentConfig::allow_child_write` (default `false`) + `child_write_gate`,
  `WorkspaceWriteGate` (`try_claim` never blocks, held for the task lifetime,
  released by `ChildCleanup::drop`, parent agent exempt), build-time tool
  registration filtering by the capability exclusion set with write-class tools
  wrapped in `GatedTool`, spawn echo carrying `SpawnEcho`
  (agent_path / registered_tools / degraded_reason), and `list_agents`
  exposing `spawned_tools`.
- `WorkspaceWriteGate::holder_of()` read-only observation.

### Fixed
- **Write-gate claim keys** no longer depend on whether the file existed at
  claim time — on macOS (`/tmp` -> `/private/tmp`) first-writer and later-writer
  canonicalization produced two keys for one file, structurally bypassing
  mutual exclusion.
- **Same-path spawn recycling**: spawning over a done/closed same-path
  predecessor takes over its registration (cancel token, registry, mailbox,
  generation bump, claim/echo clear) instead of failing with `AlreadyExists`;
  `SpawnEcho` carries `recycled: true`. Running predecessors still reject;
  per-path generation counters guard cleanup races.
- **Write-gate claims released at task end** (before `note_posted`) instead of
  held until close — a finished child no longer holds a lock a sibling's later
  retry collides with. The close-path release remains as an idempotent backstop.
- Skill scanning silently skips `_-prefixed` dirs (parked/disabled skills)
  instead of WARN-logging a name mismatch.

### Changed
- Bump `agent-base` to 0.8.0.

## [0.8.0] - 2026-09-18

### Added
- **Auto-memory system** (behind `memory` feature): persistent project memory
  compatible with Claude Code storage (`~/.claude/projects/<slug>/memory/`).
  Includes `MemoryStore`, `MemoryConfig`, memory tools (write/read/list/delete),
  frontmatter serde, atomic writes, line-level index management, and builder
  integration across all 4 build paths. 66 unit + 6 integration tests.
- **Session-scope slash commands**: slash-activated skills get `Session` scope
  (stays in effect for the whole session instead of single-turn). Catalog
  trigger copy distinguishes session-scope from single-turn skills.
- **Active Skills bake sanitization** (`demote_h2_headings`): prevents skill
  body `##` headings from colliding with prompt-surgery anchors.
- **`closing` terminal fact** on `AgentEntry`: force-killed children count as
  settled for fan-in quiescence immediately; `note_closing()` method +
  `status()` derives to `Closed` on close.
- **Held-batch reaper** (90s liveness backstop): hands over stranded reports
  when quiescence is unachievable rather than deadlocking.
- **Shutdown flush**: watcher force-hands-over held reports on cancel/hub-drop.

### Changed
- Default work budget increased from 96K → 210K (aligned with ~256K context
  window × 90% minus base overhead).

## [0.7.0] - 2026-09-11

### Added
- **`rotation_policy` module** (renamed from `token_budget`): `TokenBudgetConfig`,
  `TokenBudgetCore`, `TokenBudgetState`, `TokenBudgetAction`,
  `DEFAULT_SEED_MESSAGE`, `build_context_window_info`, `token_budget_base_overhead`.
- **Skill catalog discovery** (behind `prompt_skill`): filesystem-based skill
  resolver, catalog refresh middleware, telemetry, and `SkillTool` — enables
  runtime skill injection via prompt without dedicated tools.
- **`agent_instructions_paths`** on `AgentBuilder`: read instruction files at
  build time (e.g. CLAUDE.md, INSTRUCTIONS.md) and append to the system prompt;
  supports multiple paths with priority ordering.
- **Child `model` field now functional**: `ChildConfig.model` is applied via
  `AgentRuntime::set_model_override()` so sub-agents can use a different model
  tier (e.g. "lite").

### Changed
- Error results now emit a single synchronous Progress carrying the error's
  first line (ANSI/control sanitized, truncated at 160 chars) instead of a terse
  notice plus a detached Focus paraphrase — the user sees the real reason in the
  TUI the moment the child fails.

### Removed
- `token_budget` module (renamed to `rotation_policy`).

### Changed
- Error results now emit a single synchronous Progress carrying the error's
  first line (ANSI/control sanitized, truncated at 160 chars) instead of a
  terse notice plus a detached Focus paraphrase — the user sees the real
  reason in the TUI the moment the child fails (session 20260906_0f6d4341).
  Ok results are unchanged (plain notice, then Focus summary).

## [0.6.0] - 2026-09-06

### Added
- Full multi-agent orchestration layer (spawn / track / fan-in) per design doc
  stages 1-4, built on the push-based delivery model.
- `spawn_agent` gains a `task` field with Focus-based prompt expansion.
- Push-based child results with fan-in batch injection: child results are
  handed to the parent LLM as a single intact batch instead of trickling in.
- Fact-derived child status machine; the delivery gap is surfaced as facts
  (`results_handed_over` / `pending_results`).
- The `multi_agent` feature now implies `focus` (the fan-in coordinator uses
  Focus for user-facing progress summaries).
- `loom-check` feature to model-check the multi_agent atomic gates with loom
  (off by default; run `cargo test --features multi_agent,loom-check --lib loom`).
- `multi_agent_control` benchmark and `multi_agent` example.

### Fixed
- Child agent now returns only the last assistant message.
- Watcher emits the plain progress notice first and the Focus summary as a
  follow-up.
- Guard never judges completion after rejected tool calls.
