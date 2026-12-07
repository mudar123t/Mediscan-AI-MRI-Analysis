# Claude memory notes (copied into the repo 2026-12-07)

Claude Code keeps per-machine memory notes outside the repository (`~/.claude/projects/<path>/memory/`). These are copies of Kareem's notes as of 2026-12-07, so a Claude session on another computer has the same background. **HANDOFF.md stays the source of truth;** where a note and HANDOFF disagree, HANDOFF wins. Notes reflect the date they were written.

## Working rules (feedback)
Kareem runs Mediscan AI (graduation project) in strict phases with STOP gates; never start the next phase without explicit approval. No AI co-author/attribution lines in commits or PRs. Label claims VERIFIED/INFERRED/UNKNOWN; never fabricate papers or numbers. Prefers a clean repo (git history was rewritten to remove data on 2026-11-19).
- **Why:** aiming for AA grade and possible publication; rigour and documentation over speed.
- **How to apply:** read project-log/HANDOFF.md first; update HANDOFF + CHANGELOG after every change (the Stop hook enforces it).

## Long runs and scope (feedback, 2026-11-20)
Before any long training/inference run (roughly > 30 min), say what runs, how long (from a probe or measured epoch times, labelled [I]) and when it should finish, and wait for the go. Do not add things to the plan that are not needed; suggest additions only when necessary and label them optional.
- **Why:** the laptop GPU is busy during runs, and the scope should stay as approved.

## GPU reliability (project, 2026-11-20; specific to Kareem's laptop)
Windows event logs: 18 TDR resets of the AMD iGPU driver, then Windows moved the display to the RTX 3050 and a CUDA training run died (`CUDA error: unknown error`). No hardware errors; 24 unclean shutdowns in 14 days.
- **How to apply:** long runs write outputs per unit and skip finished units; wrap them in an auto-retry loop with a pause; use pipefail / check the real exit status; check logs for Traceback before claiming success; keep the laptop plugged in, no sleep. Never change system settings. (On another computer this risk may not exist, but resumable runs are still the rule.)

## Project state pointers (project, 2026-11-19)
Source of truth: project-log/HANDOFF.md. A pre-rewrite history backup exists on Kareem's machine (`../mediscan-backup-2026-11-19/mediscan-original-history.bundle`). The system Python has CPU-only torch; use the `.venv` (CUDA build). Kareem's GPU: RTX 3050 Laptop, 4 GB. The supervisor may co-publish a good idea.

## Contribution direction (project, 2026-12-05)
- nnU-Net is ruled out; do not propose it again.
- A pure data-integrity audit of public brain-tumour MRI sets is mostly published: Asare (arXiv 2611.11793), Uddin & Ferdouse 2026 (JIIM, doi 10.1007/s10278-026-02489-8; flip-aware, 79.0 % of Figshare in BDNeuro), Farhan et al. 2026 (submitted manuscript). Treat these three as the "advanced competitors"; check every novelty claim against them first (literature-matrix rows 12, 30, 31). The mirrored-copy finding is not novel; ours is the tracing to 229/233 patients, the 0.931 → 0.845 external effect, and EXP-015 (hash-only screens miss mirrors).
- This led to Track A (benchmark images in foundation-model corpora; EXP-016–018) and Track B (conditional conformal referral; EXP-020), see plan-A-B.md.
