# Setting up Mediscan AI on another computer

This guide gets a second computer to the same state as Kareem's: the code and logs come from GitHub; the data, trained models and thesis drafts (ignored by git) come from a separate bundle. Claude Code then picks up from `project-log/HANDOFF.md`.

## 1. Get the code
```bash
git clone https://github.com/mudar123t/Mediscan-AI-MRI-Analysis.git
cd Mediscan-AI-MRI-Analysis
git checkout research/a-fm-exposure      # the working branch (main is the stable older state)
```
Or check out the branch named in the bundle's `MANIFEST.json`.

## 2. Get the bundle
Kareem shares a folder (Google Drive / OneDrive / USB) with `MANIFEST.json` and these zips:

| Part | Size (approx.) | Contents | Needed? |
|---|---|---|---|
| `01_datasets.zip` | 1.4 GB | Figshare `.mat` + `cvind.mat`, BRISC, Nickparvar, BDNeuro, semester-1 output | yes |
| `02_data.zip` | 0.35 GB | processed arrays (`data/processed/…`) | yes |
| `03_runs.zip` | 3.4 GB | trained weights, out-of-fold predictions, run logs | yes (retraining takes > 10 GPU hours) |
| `04_outputs.zip` | 0.2 GB | EXP-018 outputs, cached weights, pilot outputs, demo examples | yes |
| `05_docs.zip` | 0.06 GB | thesis drafts (contain student IDs), university thesis rules, defence notes | for the write-up; **private** |
| `06_scan.zip` | ~6.5 GB | PMC-OA scan work files | only if present and only to re-run A1–A3 |

Total ≈ 5.5 GB without part 06. Download all zips and `MANIFEST.json` into one folder **outside** the repository.

## 3. Unpack and verify (needs only Python 3, any version ≥ 3.9)
From the repository root:
```bash
python scripts/unpack_share_bundle.py --bundle "<folder with the zips>"
```
It checks each zip, extracts it into the right place, and verifies every file (size + SHA-256). It must end with `ALL FILES VERIFIED`. It takes a few minutes.

## 4. Python environment
Follow "Key commands" in `CLAUDE.md`:
```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install -r requirements.txt && .venv/Scripts/python -m pip install -e . --no-deps
.venv/Scripts/python -m pytest -q          # should pass; gpu tests skip without CUDA
```
- On Linux/macOS use `.venv/bin/python`. Without an NVIDIA GPU, install the CPU build of torch; reading and analysis work, GPU runs will be slow.
- MedSAM / SAM weights download from Hugging Face on first use (~375 MB each), or they are already in `outputs/models` / the HF cache.
- The Claude hooks in `.claude/settings.json` call `python` (any Python 3 on PATH).

## 5. Continue with Claude Code
Open the folder in Claude Code. The SessionStart hook prints `project-log/HANDOFF.md`. Start with:
```
Read project-log/HANDOFF.md and project-log/plan-A-B.md, then continue from the current state.
```
- `CLAUDE.md` holds the project rules (phases with STOP gates, no fabrication, logging); `project-log/claude-memory.md` holds Kareem's Claude memory notes.
- The rules say "ask Kareem" for decisions; agree with Kareem who decides what before changing plans.
- **Before working:** pull first (`git pull`). Work on your own branch (e.g. `research/<topic>-<name>`) and coordinate with Kareem on HANDOFF.md / CHANGELOG.md, which both of you edit, to avoid merge conflicts.

## Notes
- Never commit data, weights or `docs/` (see `.gitignore`); share them through a new bundle instead.
- Kareem rebuilds the bundle with: `.venv/Scripts/python scripts/make_share_bundle.py --out "<folder outside the repo>"` (add `--with-scan` for part 06).
- Dataset licences: Figshare CC BY 4.0 (cite DOI 10.6084/m9.figshare.1512427 + Cheng 2015); BRISC CC BY 4.0; Nickparvar and BDNeuro per their Kaggle/Mendeley pages. Do not redistribute beyond the project.
