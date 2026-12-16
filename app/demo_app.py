"""Mediscan AI — local demo (Gradio). Research prototype, not a medical device.

Upload one brain-MRI slice (T1 contrast-enhanced, like the Figshare set). The app shows:
- the tumour type, from the averaged crop + full-image classifiers (ADR-0011), with calibrated confidence;
- the referral decision: conformal prediction with per-class calibration (M1, ADR-0013) at alpha 0.10 by
  default, or the standard rule of thesis Chapter 5 (M0);
- a training-data check: the frozen Track A copy detector (EXP-016/017) looks for the slice, or an edited
  copy of it, among the 3,064 Figshare slices and says whether these models trained on it;
- the predicted mask, the segmentation-uncertainty map and the crop the classifier saw;
- for a slice the demo recognises as a Figshare slice: the expert's outline next to the model's, the
  Dice on that slice and the expert's tumour type, so the answer can be checked against the truth.
Models and policy parameters: one cross-validation fold (configs/demo.yaml).

Usage (from the repository root):
    .venv/Scripts/python app/demo_app.py [--config configs/demo.yaml] [--device cpu] [--port 7860] [--no-copy-check]
Needs the trained weights in runs/ (git-ignored) and app/params_<fold>.json (scripts/export_demo_params.py);
the training-data check also needs the EXP-016/017 files in outputs/ and is skipped if they are missing.
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import gradio as gr
import numpy as np

from mediscan.dedup.lookup import CopyMatch, FigshareCopyChecker
from mediscan.demo import (CLASS_NAMES, DemoResult, analyse, crop_box_view, load_params, overlay_compare,
                           overlay_mask, overlay_uncertainty, preprocess_upload)
from mediscan.expert import ExpertLookup, ExpertRef, dice
from mediscan.pipeline import FoldModels
from mediscan.utils.repro import load_config

RULE_CHOICES = [("Per-class calibration (recommended)", "M1"), ("Standard calibration (thesis Ch. 5)", "M0")]
ALPHA_CHOICES = [("α = 0.10 (refers more, fewer wrong answers)", "0.1"), ("α = 0.05 (answers more often)", "0.05")]

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
.ms-hero { padding: 20px 4px 6px; }
.ms-hero h1 { font-size: 1.9rem; font-weight: 700; margin: 0; letter-spacing: -0.01em; }
.ms-hero p { margin: 6px 0 0; color: var(--body-text-color-subdued); font-size: 1rem; }
.ms-pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .78rem; font-weight: 600;
           margin: 10px 8px 0 0; border: 1px solid var(--border-color-primary); color: var(--body-text-color-subdued); }
.ms-pill.warn { border-color: rgba(217,119,6,.45); color: #b45309; background: rgba(217,119,6,.08); }
.ms-card { border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 18px 20px;
           background: var(--block-background-fill); }
.ms-card + .ms-card { margin-top: 12px; }
.ms-empty { color: var(--body-text-color-subdued); text-align: center; padding: 38px 10px; }
.ms-kicker { font-size: .74rem; text-transform: uppercase; letter-spacing: .08em; font-weight: 700;
             color: var(--body-text-color-subdued); margin-bottom: 6px; }
.ms-verdict { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
.ms-class { font-size: 1.75rem; font-weight: 700; text-transform: capitalize; line-height: 1.15; }
.ms-sub { color: var(--body-text-color-subdued); margin-top: 2px; }
.ms-status { padding: 8px 14px; border-radius: 10px; font-weight: 700; font-size: .95rem; white-space: nowrap; }
.ms-ok { background: rgba(16,148,104,.12); color: #0d8a5f; border: 1px solid rgba(16,148,104,.35); }
.ms-refer { background: rgba(217,119,6,.12); color: #b45309; border: 1px solid rgba(217,119,6,.40); }
.ms-bars { margin-top: 16px; }
.ms-bar { display: grid; grid-template-columns: 104px 1fr 52px; align-items: center; gap: 10px; margin: 7px 0; }
.ms-bar .name { text-transform: capitalize; font-size: .92rem; }
.ms-bar .track { height: 10px; border-radius: 999px; background: var(--border-color-primary); overflow: hidden; }
.ms-bar .fill { height: 100%; border-radius: 999px; background: var(--color-accent); opacity: .35; }
.ms-bar.top .fill { opacity: 1; }
.ms-bar .pct { text-align: right; font-variant-numeric: tabular-nums; font-size: .9rem; }
.ms-chips { margin-top: 12px; font-size: .9rem; color: var(--body-text-color-subdued); }
.ms-chip { display: inline-block; padding: 2px 9px; margin: 0 4px; border-radius: 999px; font-weight: 600;
           text-transform: capitalize; border: 1px solid var(--border-color-primary); color: var(--body-text-color); }
.ms-reason { margin-top: 10px; font-size: .92rem; }
.ms-note { margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border-color-primary);
           font-size: .84rem; color: var(--body-text-color-subdued); }
.ms-check { display: flex; gap: 12px; align-items: flex-start; }
.ms-icon { flex: 0 0 34px; height: 34px; border-radius: 10px; display: grid; place-items: center;
           font-weight: 800; font-size: 1.05rem; }
.ms-check.test .ms-icon { background: rgba(16,148,104,.14); color: #0d8a5f; }
.ms-check.val .ms-icon, .ms-check.new .ms-icon, .ms-check.off .ms-icon { background: rgba(37,99,235,.12); color: #2563eb; }
.ms-check.train .ms-icon, .ms-check.wrong .ms-icon { background: rgba(220,38,38,.12); color: #dc2626; }
.ms-check.right .ms-icon { background: rgba(16,148,104,.14); color: #0d8a5f; }
.ms-check.referred .ms-icon { background: rgba(217,119,6,.12); color: #b45309; }
.ms-key { display: inline-block; width: 18px; height: 3px; border-radius: 2px; vertical-align: middle; margin: 0 4px 0 2px; }
.ms-check b { display: block; margin-bottom: 2px; }
.ms-check span { color: var(--body-text-color-subdued); font-size: .92rem; }
.ms-table { width: 100%; border-collapse: collapse; font-size: .93rem; }
.ms-table, .ms-table tr, .ms-table td, .ms-table th { border: none !important; background: transparent !important; }
.ms-table td, .ms-table th { padding: 8px 10px; border-bottom: 1px solid var(--border-color-primary) !important; text-align: left; }
.ms-table td:last-child { white-space: nowrap; color: var(--body-text-color-subdued); font-size: .85rem; }
.ms-table th { font-size: .75rem; text-transform: uppercase; letter-spacing: .06em; color: var(--body-text-color-subdued); }
.ms-table td.num { font-variant-numeric: tabular-nums; font-weight: 600; white-space: nowrap; }
.ms-foot { color: var(--body-text-color-subdued); font-size: .82rem; text-align: center; padding: 14px 0 4px; }
#ms-analyse { font-size: 1.02rem; }
.ms-caption { color: var(--body-text-color-subdued); font-size: .86rem; margin: 2px 2px 0; }
.dark .ms-ok { color: #34d399; } .dark .ms-refer, .dark .ms-pill.warn { color: #fbbf24; }
.dark .ms-check.test .ms-icon, .dark .ms-check.right .ms-icon { color: #34d399; }
.dark .ms-check.train .ms-icon, .dark .ms-check.wrong .ms-icon { color: #f87171; }
.dark .ms-check.referred .ms-icon { color: #fbbf24; }
.dark .ms-check.val .ms-icon, .dark .ms-check.new .ms-icon, .dark .ms-check.off .ms-icon { color: #60a5fa; }
"""

HERO = """
<div class="ms-hero">
  <h1>Mediscan AI</h1>
  <p>Brain-tumour MRI: tumour outline, tumour type, a check against the training data, and a referral when the
     model is not sure.</p>
  <span class="ms-pill warn">Research prototype · not a medical device</span>
  <span class="ms-pill warn">Assumes a tumour is present · cannot say "no tumour"</span>
  <span class="ms-pill">Figshare T1-CE slices · glioma / meningioma / pituitary</span>
</div>
"""

EMPTY = ('<div class="ms-card ms-empty">Upload a slice that shows a tumour, or click an example, then press '
         '<b>Analyse</b>.<br>The system assumes a tumour is present: it was trained only on tumour slices and '
         'cannot tell that a brain is healthy.</div>')

ABOUT = """
<div class="ms-card">
<div class="ms-kicker">How well it works (from the thesis experiments)</div>
<table class="ms-table">
<tr><th>Measure</th><th>Result</th><th>Source</th></tr>
<tr><td>Tumour outline (Dice, ResNet-34 U-Net, patient-wise test folds)</td><td class="num">0.795</td><td>EXP-022</td></tr>
<tr><td>Tumour type, final system (balanced accuracy, 3,064 test slices)</td><td class="num">0.949 [0.926, 0.966]</td><td>EXP-014</td></tr>
<tr><td>Worst case under 13 kinds of image damage</td><td class="num">0.594</td><td>EXP-014</td></tr>
<tr><td>Outside data: 374 truly new BDNeuro images</td><td class="num">0.721</td><td>EXP-022</td></tr>
<tr><td>Referral, standard (α 0.10): coverage · meningioma · referred</td><td class="num">0.885 · 0.780 · 10&nbsp;%</td><td>EXP-020</td></tr>
<tr><td>Referral, per-class (α 0.10, demo default): coverage · meningioma · referred</td><td class="num">0.890 · 0.869 · 8.8&nbsp;%</td><td>EXP-020</td></tr>
<tr><td>Referral, per-class (α 0.05): coverage · meningioma · referred</td><td class="num">0.936 · 0.919 · 5.5&nbsp;%</td><td>EXP-020</td></tr>
<tr><td>Wrong answers given without referral: per-class α 0.10 · α 0.05</td><td class="num">2.2&nbsp;% · 3.5&nbsp;%</td><td>EXP-020</td></tr>
<tr><td>Copy detector: hidden copies found (validation)</td><td class="num">96&nbsp;%</td><td>EXP-016</td></tr>
</table>
</div>
<div class="ms-card">
<div class="ms-kicker">What to keep in mind</div>
<ul>
<li><b>It assumes a tumour is present.</b> All training slices show a glioma, meningioma or pituitary tumour,
    so the models always answer one of these three types. There is no "no tumour" answer: on a healthy slice the
    result is meaningless. Detecting whether a tumour is present was outside the scope of this project.</li>
<li><b>Not a diagnosis.</b> Research prototype only.</li>
<li><b>Referral is a promise on average, not for each case.</b> Coverage means: how often the true type is among the
    classes the system keeps. Per-class calibration closes most of the meningioma gap, but our pre-set target was not
    met, so it is recommended, not certified.</li>
<li><b>The promise breaks on unusual images.</b> Under strong image damage and on outside hospitals' images, the
    referral rule no longer keeps its coverage, and accuracy drops (0.721 on truly new images).</li>
<li><b>Training-data check.</b> Many public "external" MRI sets contain copies of Figshare slices: 84&nbsp;% of BDNeuro did.
    A copy of a training slice gives an unfairly good answer, so the demo looks for one first.</li>
<li>All models shown here are those of one cross-validation fold (fold 3).</li>
</ul>
</div>
"""


ASSUME_NOTE = "This system assumes the slice shows a tumour; it cannot tell that there is none."
NO_TUMOUR_NOTE = ("<b>No tumour region was found in this slice.</b> The system assumes a tumour is present and "
                  "cannot confirm a healthy brain, so the type above may be meaningless.")


# ----------------------------------------------------------------------------- HTML cards
def verdict_card(r: DemoResult) -> str:
    probs = r.probs["average"]
    order = np.argsort(-probs)
    bars = "".join(
        f'<div class="ms-bar{" top" if c in r.conformal_set else ""}"><span class="name">{CLASS_NAMES[c]}</span>'
        f'<div class="track"><div class="fill" style="width:{100 * probs[c]:.1f}%"></div></div>'
        f'<span class="pct">{100 * probs[c]:.0f}%</span></div>' for c in order)
    if r.answer is None:
        status = '<div class="ms-status ms-refer">Refer to a radiologist</div>'
        head, sub = CLASS_NAMES[r.pred], f"most likely type, but not certain enough ({100 * r.confidence:.0f}%)"
    else:
        status = '<div class="ms-status ms-ok">Confident answer</div>'
        head = CLASS_NAMES[r.answer]
        sub = (f"calibrated confidence {100 * r.confidence:.0f}%" if r.answer == r.pred else
               f"chosen by the per-class rule · highest probability: {CLASS_NAMES[r.pred]} "
               f"{100 * r.confidence:.0f}%")
    kept = "".join(f'<span class="ms-chip">{CLASS_NAMES[c]}</span>' for c in r.conformal_set) or \
        '<span class="ms-chip">none</span>'
    return (f'<div class="ms-card"><div class="ms-kicker">Tumour type</div>'
            f'<div class="ms-verdict"><div><div class="ms-class">{head}</div>'
            f'<div class="ms-sub">{sub}</div></div>{status}</div>'
            f'<div class="ms-bars">{bars}</div>'
            f'<div class="ms-chips">Plausible types: {kept}</div>'
            f'<div class="ms-reason">{html.escape(r.reason_refer)}</div>'
            f'<div class="ms-note">{NO_TUMOUR_NOTE if int(r.mask.sum()) == 0 else ASSUME_NOTE}</div></div>')


def check_card(m: CopyMatch | None, enabled: bool, fold: int) -> str:
    if not enabled:
        kind, icon, title, text = ("off", "i", "Training-data check not available",
                                   "The copy-detector files (outputs/exp016, outputs/exp017) were not found.")
    elif m is None:
        kind, icon, title, text = ("new", "i", "New image for these models",
                                   "No copy of any of the 3,064 Figshare slices was found (also checked flipped, "
                                   "rotated, cropped and resized). On truly new outside images accuracy is lower "
                                   "(0.721 on 374 BDNeuro images) and the referral promise does not hold.")
    elif m.role == "test":
        kind, icon, title, text = ("test", "✓", "Held-out test slice: a fair test",
                                   f"Figshare slice {m.row} (patient {m.pid}) is in fold {m.fold}, which these "
                                   f"models never saw. Matched by {m.evidence}.")
    elif m.role == "val":
        kind, icon, title, text = ("val", "i", "Calibration slice",
                                   f"Figshare slice {m.row} (patient {m.pid}, fold {m.fold}) was used to calibrate "
                                   f"these models, not to train them. Matched by {m.evidence}.")
    else:
        kind, icon, title, text = ("train", "!", "Seen in training: not a fair test",
                                   f"This image is (a copy of) Figshare slice {m.row} (patient {m.pid}, fold "
                                   f"{m.fold}), which the fold-{fold} models were trained on. Matched by "
                                   f"{m.evidence}. Expect an unfairly good answer.")
    return (f'<div class="ms-card"><div class="ms-kicker">Training-data check</div>'
            f'<div class="ms-check {kind}"><div class="ms-icon">{icon}</div>'
            f'<div><b>{html.escape(title)}</b><span>{html.escape(text)}</span></div></div></div>')


KEY_MODEL = '<span class="ms-key" style="background:#2a78d6"></span>'
KEY_EXPERT = '<span class="ms-key" style="background:#facc15"></span>'


def truth_card(r: DemoResult, ref: ExpertRef | None, enabled: bool, match: CopyMatch | None) -> str:
    """The expert's label and outline for a recognised Figshare slice, compared with the system's answer."""
    if not enabled:
        kind, icon, title, text = ("off", "i", "Expert comparison not available",
                                   "The Figshare files in data/processed/figshare_256 were not found.")
    elif ref is None:
        why = ("it matched a Figshare slice only as a cropped or resized copy, so the outlines cannot be laid "
               "on top of each other" if match is not None else "it was not recognised as one of the 3,064 Figshare slices")
        kind, icon, title, text = ("new", "i", "No expert answer for this image", f"There is no expert outline: {why}.")
    else:
        truth = CLASS_NAMES[ref.label]
        d = dice(r.mask, ref.mask)
        outline = (f"Outline overlap with the expert (Dice, this slice): {d:.2f}. "
                   f"Images tab: model {KEY_MODEL} expert {KEY_EXPERT}.")
        if r.answer is None:
            kept = " / ".join(CLASS_NAMES[c] for c in r.conformal_set) or "none"
            inside = "includes" if ref.label in r.conformal_set else "does not include"
            kind, icon, title = ("referred", "?", f"Expert: {truth} · the system referred this slice")
            text = (f"Its plausible types ({kept}) {inside} the expert's type. " if r.conformal_set else
                    "No type was plausible enough, so it did not guess. ")
        elif r.answer == ref.label:
            kind, icon, title, text = ("right", "✓", f"Expert: {truth} · the system's answer is correct", "")
        else:
            kind, icon, title = ("wrong", "✗", f"Expert: {truth} · the system's answer is wrong")
            text = f"It answered {CLASS_NAMES[r.answer]} without referring: a confident error. "
        src = f"Figshare slice {ref.row}" + ("" if ref.how == "exact" else ", turned to match the upload")
        if match is not None and match.role == "train":
            src += "; the models trained on this slice, so this is not a fair test"
        return (f'<div class="ms-card"><div class="ms-kicker">Compare with the expert</div>'
                f'<div class="ms-check {kind}"><div class="ms-icon">{icon}</div>'
                f'<div><b>{html.escape(title)}</b><span>{html.escape(text)}{outline} '
                f'({html.escape(src)}.)</span></div></div></div>')
    return (f'<div class="ms-card"><div class="ms-kicker">Compare with the expert</div>'
            f'<div class="ms-check {kind}"><div class="ms-icon">{icon}</div>'
            f'<div><b>{html.escape(title)}</b><span>{html.escape(text)}</span></div></div></div>')


def details_md(r: DemoResult, params: dict) -> str:
    view = lambda v: ", ".join(f"{CLASS_NAMES[c]} {r.probs[v][c]:.2f}" for c in range(3))  # noqa: E731
    return (f"**Mask quality.** {r.reason_route}\n\n"
            f"**Referral.** {r.reason_refer}\n\n"
            f"| | meningioma | glioma | pituitary |\n|---|---|---|---|\n"
            + "".join(f"| {name} | " + " | ".join(f"{r.probs[v][c]:.3f}" for c in range(3)) + " |\n"
                      for name, v in (("crop classifier", "crop32"), ("full-image classifier", "full"),
                                      ("**average (final)**", "average")))
            + f"\nPredicted tumour area {int(r.mask.sum())} px · mask-quality score u = {r.u:.3f} "
              f"(threshold {r.tau1:.3f}) · fold {params['fold']} models.")


# ----------------------------------------------------------------------------- app
def build_app(models: FoldModels, params: dict, cfg: dict, checker: FigshareCopyChecker | None,
              examples: list[Path], preview: Path | None = None, expert: ExpertLookup | None = None) -> gr.Blocks:
    fold = int(params["fold"])

    def run(image: np.ndarray | None, normalise: bool, rule: str, alpha: str):
        if image is None:
            raise gr.Error("Upload a slice or pick an example first.")
        gray = _gray_u8(image)
        x = preprocess_upload(gray) if normalise else _as_256(gray)
        r = analyse(x, models, params, float(alpha), rule)
        match = checker.check(gray) if checker is not None else None
        ref = expert.find(x, match.row if match is not None else None) if expert is not None else None
        view = crop_box_view(x, r.mask) if int(r.mask.sum()) > 0 else x
        compare = overlay_compare(x, r.mask, ref.mask) if ref is not None else None
        return (verdict_card(r), check_card(match, checker is not None, fold),
                truth_card(r, ref, expert is not None, match), overlay_mask(x, r.mask), compare,
                overlay_uncertainty(x, r.uncertainty), view, details_md(r, params))

    with gr.Blocks(title="Mediscan AI") as demo:
        gr.HTML(HERO)
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=300):
                inp = gr.Image(value=str(preview) if preview else None, label="MRI slice", type="numpy",
                               image_mode="L", height=330, sources=["upload", "clipboard"])
                btn = gr.Button("Analyse", variant="primary", size="lg", elem_id="ms-analyse")
                with gr.Accordion("Settings", open=False):
                    rule = gr.Radio(RULE_CHOICES, value=cfg.get("rule_default", "M1"), label="Referral rule")
                    alpha = gr.Radio(ALPHA_CHOICES, value=str(cfg.get("alpha_default", 0.1)),
                                     label="Error level α")
                    norm = gr.Checkbox(value=preview is None, label="Normalise intensities (on for your own images; "
                                                         "examples are already normalised)")
                if examples:
                    gr.Examples(examples=[[str(p), False] for p in examples], inputs=[inp, norm],
                                example_labels=[_label(p) for p in examples],
                                label="Examples (held-out test slices)")
            with gr.Column(scale=7, min_width=360):
                out_verdict = gr.HTML(EMPTY)
                out_check = gr.HTML("")
                out_truth = gr.HTML("")
                with gr.Tabs():
                    with gr.Tab("Images"):
                        gr.HTML(f'<div class="ms-caption">Model outline {KEY_MODEL} (blue); expert outline '
                                f'{KEY_EXPERT} (yellow, only for recognised Figshare slices). Orange: pixels where '
                                'the three U-Nets disagree. Last: the 32 px context crop the classifier read.</div>')
                        with gr.Row():
                            out_mask = gr.Image(label="Model outline", height=250, buttons=["fullscreen"])
                            out_cmp = gr.Image(label="Model vs expert", height=250, buttons=["fullscreen"])
                        with gr.Row():
                            out_unc = gr.Image(label="Uncertainty", height=250, buttons=["fullscreen"])
                            out_view = gr.Image(label="Classifier crop", height=250, buttons=["fullscreen"])
                    with gr.Tab("How it decided"):
                        out_md = gr.Markdown("Run an analysis to see the details.")
                    with gr.Tab("About the model"):
                        gr.HTML(ABOUT)
        gr.HTML('<div class="ms-foot">Mediscan AI · graduation project · trained on the public Figshare brain-tumour '
                'set (Cheng et al., CC BY 4.0) · not for clinical use</div>')

        outs = [out_verdict, out_check, out_truth, out_mask, out_cmp, out_unc, out_view, out_md]
        btn.click(run, inputs=[inp, norm, rule, alpha], outputs=outs)
        inp.upload(lambda: True, outputs=norm)  # own images need normalisation; examples set it back to False
        if preview:
            demo.load(run, inputs=[inp, norm, rule, alpha], outputs=outs)
    return demo


def _label(p: Path) -> str:
    """'fold3_row739_glioma_crop.png' -> 'Glioma'; '..._meningioma_full' -> 'Meningioma (doubtful mask)'."""
    parts = p.stem.split("_")
    name, tag = parts[2].capitalize(), parts[3] if len(parts) > 3 else ""
    return {"full": f"{name} (doubtful mask)", "referred": f"{name} (hard case)"}.get(tag, name)


def _gray_u8(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 3:
        img = img[..., :3].mean(-1)
    if img.dtype != np.uint8:
        lo, hi = float(img.min()), float(img.max())
        img = (img - lo) / (hi - lo + 1e-8) * 255.0
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def _as_256(gray: np.ndarray) -> np.ndarray:
    """Use an already-preprocessed slice as is (resize only if needed)."""
    if gray.shape != (256, 256):
        import cv2

        gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    return gray


def theme() -> gr.themes.Base:
    return gr.themes.Soft(primary_hue="teal", secondary_hue="slate", neutral_hue="slate",
                          font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
                          radius_size="lg").set(button_primary_background_fill="*primary_600",
                                                button_primary_background_fill_hover="*primary_700")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-copy-check", action="store_true", help="skip the training-data check")
    ap.add_argument("--preview", type=Path, default=None,
                    help="open with this (already normalised) example analysed, e.g. app/examples/<file>.png")
    args = ap.parse_args()
    cfg = load_config(args.config)
    params = load_params(Path(cfg["params_out"]))
    models = FoldModels(int(cfg["fold"]), Path("runs"), [params["score"].split(":")[0]], params["ensemble_runs"],
                        device=args.device, views=("crop32", "full"))
    checker = None if args.no_copy_check else FigshareCopyChecker.maybe(cfg.get("copy_check"), int(cfg["fold"]),
                                                                       models.device)
    expert = ExpertLookup.maybe(cfg.get("expert"))
    examples = sorted(Path(cfg["examples_dir"]).glob("*.png"))
    print(f"models of fold {cfg['fold']} loaded on {models.device}; {len(examples)} examples; "
          f"training-data check {'on' if checker else 'off'}; expert comparison {'on' if expert else 'off'}")
    build_app(models, params, cfg, checker, examples, args.preview, expert).launch(server_name="127.0.0.1", server_port=args.port,
                                                             theme=theme(), css=CSS)


if __name__ == "__main__":
    main()
