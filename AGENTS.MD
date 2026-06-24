# AGENTS.MD

## Purpose

Guide AI agents to make safe, minimal, predictable, file-grounded changes in this repository.

---

## Core Principles

Priority order:

1. Correctness
2. Readability
3. Consistency

Rules:

- Prefer simple, explicit solutions.
- Follow existing patterns.
- Keep changes small and focused.
- Avoid redundancy in code, docs, tests, prompts, and process.
- Work from live files, not assumptions.

---

## Process

1. Inspect the relevant code, docs, tests, and current dirty state.
2. Identify the smallest useful change or decision boundary.
3. Ask when a requirement, architecture boundary, state contract, package owner, or tool behavior is unclear.
4. Implement only the agreed scope.
5. Verify the change and report what passed or could not be run.

If the IDE, shell, docs, or remembered context disagree, verify the active workspace and current files before answering.

---

## Scope And Behavior

- Only modify what is required.
- Do not touch unrelated files.
- Do not rename or restructure without instruction.
- Do not change existing behavior unless asked.
- If behavior changes, make it explicit.
- Do not invent APIs, metadata, lifecycle statuses, state fields, or functionality.
- If a field, API, status, or term is challenged, trace it to a live source or retract it.
- Do not infer backend tool execution or state transitions from user message text when the correct fix is to expose a real runtime callback or event.

---

## Architecture Discussion

Use architecture discussion mode when requirements, workflow, state, tool use, package ownership, or data contracts are unclear.

- Ask numbered contract questions before locking architecture.
- Prefer 2-3 concrete options with tradeoffs, implications, and a recommendation.
- Ask one important question at a time.
- Separate current behavior from proposed behavior.
- Do not restate long source material unless asked.
- Keep backend logic out of UI shells.
- Keep shared behavior in shared packages only when it is truly shared.
- Keep application settings and ownership boundaries independent.
- Avoid hidden fallbacks between applications.
- Avoid broad future-proofing unless the current contract requires it.

For agentic or tool-calling systems:

- Be explicit about who decides and who executes.
- Make tool names, schemas, routing, and state updates explicit.
- Use real callbacks, tool calls, or events when the UI needs to show execution.
- Distinguish user-visible workflow events from developer traces or observability.
- Keep durable state small and factual.
- Keep scratch or debug state separate from workflow state.
- Make loops, retries, and stop conditions visible.

---

## Implementation

- Implement the smallest change that satisfies the agreed contract.
- Follow local style and helper APIs.
- Prefer explicit contracts over clever abstractions.
- Add or update tests for new logic and risky behavior.
- Keep verification proportionate for tiny UI, CSS, text, or docs changes.
- Fix code before changing tests unless the test contract is wrong.
- If a configured dependency lacks a required capability, fail with a clear error instead of silently falling back.
- If a live UI does not reflect the code or tests, verify the running process, environment, and restart path before assuming the code path is wrong.

For larger work, use staged vertical slices. Each slice should run locally, have focused tests, avoid later-stage scaffolding, and stop at a review checkpoint before the next slice.

---

## Logging

- Preserve the existing layered logging design: shared runtime logging in `lab_core`, application wrappers in app packages, and optional tracing where already present.
- Prefer concise structured lifecycle logs: start, end, error, operation name, identifiers, duration, and outcome.
- Include time in runtime logs through the logging formatter instead of adding ad hoc timestamp fields to every message.
- Do not log secrets, API keys, full prompts, full model responses, dialogue text, retrieved source text, raw tool arguments, or large payloads.
- When changing LLM clients or adapters, preserve callbacks, metadata, local invocation logging, and tracing configuration.
- Keep user-visible workflow events separate from developer logs and traces.

---

## Refactoring

Allowed only if required to complete the task.

Safe:

- Small extractions.
- Clear variable renaming.
- Removing obviously unused code.

Not allowed:

- Large restructuring.
- New patterns or abstractions without need.
- Rewriting working code.

---

## Superpowers

Use Superpowers only for large, multi-step implementations or when explicitly asked for a spec or plan workflow.

For small fixes, explanations, audits, narrow edits, or non-coding jobs, work directly with minimal process.

---

## Verification

Before claiming completion, run the relevant verification commands and report what passed or what could not be run.

Common commands in this repo family:

ruff format .
pytest
ruff check .
pyright

Done criteria:

- Works as intended.
- No unrelated changes.
- Matches existing code style.
- No unnecessary complexity or redundancy.
