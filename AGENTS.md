<!-- repo-guides template instructions v10 @5.13.0 -->
# AGENTS — ffmpeg_toolkit

Start at [CONTEXT.md](CONTEXT.md). Guide: repo-guides 5.13.0, Profile: dev.
Follow the conduct of that profile (`repo-guides` skill, references/profiles/dev.md).
User-level instructions win a contradiction with this file, except for `conduct.no-destroy`,
`conduct.no-secrets`, `conduct.backup-outside-git`, and `ops.remote-gate`: there the stricter applies.

## Pinned MUST rules

- `conduct.record-now` — write findings, decisions, follow-ups to their file in the same turn.
- `conduct.align-done` — state facts, unknowns, what done looks like and how it is checked; confirm understanding before execution (pure questions exempt; the pace `direct` skips it, `run` asks it once at the start).
- `conduct.approve-change` — every change waits for explicit approval, except records `conduct.record-now` requires, kinds listed under `## Authorized without asking`, and in-repo changes git undoes under a current pace the owner set (`conduct.pace`; never a deletion, a secret, a tag, or a release); an approved plan covers only its listed steps.
- `conduct.scratch-not-evidence` — committed docs never cite gitignored scratch.
- `conduct.no-destroy` — no permanent deletion unless the owner names it; trash or archive.
- `conduct.verify-real` — claim done only after checking the real result, not an exit code.
- `conduct.no-secrets` — no secret written or printed; never guess one; ask the owner.
- `conduct.backup-outside-git` — back up anything git does not track before changing it.
- `conduct.task-commit` — each task ends with its changelog entry, docs, and one commit before the next.
- `conduct.service-inbox` — if the repo has or reads a service inbox, triage it at session start, before other work.
- `dev.plan-before-code` — before writing code, present the plan (files, approach, checks) and wait for approval, unless a pace the owner set lifts the wait (`conduct.pace`).
- `dev.bugfix-report` — a bug fix starts with a diagnosis report that ends the turn and waits for approval; no fix is exempt; only the pace `run` lifts the wait, with the report written down first (`conduct.pace`).

## This repo

- Host or cross-repo facts this repo lacks: `~/.config/repo-guides/index.md`, if it exists (`docs.host-index`).
- Overrides: docs.language — one debug record stays in Chinese as written ([ADR 0001](docs/adr/0001-chinese-language-records.md)).
