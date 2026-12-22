"""SafeScape prototype (Gradio, CPU only).

  python -m app.app                       # from the repository root; opens http://127.0.0.1:7860

Tab 1 predicts women's and men's perceived-safety rating distributions for one photo.
Its "Why?" button shows an occlusion map: which parts of the photo move the model's prediction.
Tab 2 shows zone-level summaries of observed ratings and model predictions.
This is a research prototype about perceived-safety RATINGS of one campus. It does not
measure crime, danger or actual safety and must not be used to choose routes.
"""
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no outbound calls during a demo
import gradio as gr  # noqa: E402
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.predictor import Predictor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "results" / "final_model"
ZONES = ROOT / "results" / "final_model" / "zone_summary.csv"
EXAMPLES = ROOT / "app" / "examples"
DEMO_SET = ROOT / "results" / "final_model" / "demo_set.csv"
MIN_SUPPORT = 10
LIMITS = """**Read this before using the numbers.**
- These are predicted *perceived-safety ratings* from a survey of {n_raters} raters at NUST H-12 (convenience sample, December 2026), not crime or danger.
- Trained on one campus only. Photos from elsewhere are outside what the model has seen; the unfamiliar-input flag warns about this.
- The per-photo women-men gap is close to the measurement floor (noise ceiling 0.31): read the gap as an average offset, not a property of this one photo.
- The photo model reads the scene from the pixels only. Your day/night choice sets the time-of-day baseline shown beside it, not the photo model. On the unseen test zone this baseline was the more accurate of the two, so read the photo model as a second opinion. Camera and time of day are partly confounded in the training photos.
- No response times were recorded in the survey, so fast random clicking could not be screened out.
"""

_pred = None


def predictor():
    global _pred
    if _pred is None:
        _pred = Predictor(BUNDLE)
    return _pred


def dist_plot(dist):
    fig, ax = plt.subplots(figsize=(6, 3))
    w = 0.38
    x = np.arange(1, 6)
    ax.bar(x - w / 2, dist["women"], w, label="women", color="#7b3fa0")
    ax.bar(x + w / 2, dist["men"], w, label="men", color="#2f7f6f")
    ax.set_xticks(x, ["1\nvery unsafe", "2", "3", "4", "5\nvery safe"])
    ax.set_ylabel("predicted share of raters")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.close(fig)          # Gradio renders the returned figure; closing it stops figures piling up
    return fig


def run(image_path, time_of_day):
    if time_of_day not in ("day", "night"):
        return None, "Choose day or night first: it sets the time-of-day baseline shown beside the photo model.", ""
    try:
        r = predictor().predict(image_path, night=time_of_day == "night")
    except ValueError as e:
        return None, f"**Could not rate this input.** {e}", ""
    lines = [f"**Expected rating** - women {r['mean']['women']:.2f}, men {r['mean']['men']:.2f} (1-5 scale).",
             f"**Women-men difference** - men rate {r['gap']:+.2f} points higher (low reliability per photo; see limitations).",
             f"Seed-to-seed spread of the expected rating: women {r['seed_sd']['women']:.2f}, men {r['seed_sd']['men']:.2f}."]
    if r["baseline"] is None:
        lines.append(f"**Time-of-day baseline unavailable** - it could not be fitted from `data/` "
                     f"({predictor().c0_error}). The photo model above is unaffected.")
    if r["baseline"] is not None:
        lines.append(f"**Time-of-day baseline** ({time_of_day} photos in the training zones) - women {r['baseline']['women']:.2f}, "
                     f"men {r['baseline']['men']:.2f}. The photo model above ignores your day/night choice and reads the scene itself.")
    if r["unfamiliar"]:
        lines.insert(0, f"**Unfamiliar input.** This photo is further from the training photos than 95% of held-out "
                        f"campus photos were (distance {r['nn_distance']:.3f} > {r['threshold']:.3f}). Treat the numbers below with extra caution.")
    else:
        lines.append(f"Familiarity check passed (distance {r['nn_distance']:.3f} <= {r['threshold']:.3f}).")
    b = predictor().b
    meta = (f"Model {b['config']} {b['hyperparams']}, {len(b['models'])} seeds, data manifest {b['manifest_hash']}. "
            f"Preprocessing: {b['preprocessing']}. Inference {r['latency_ms']:.0f} ms on CPU.")
    return dist_plot(r["dist"]), "\n\n".join(lines), meta


def clear_outputs():
    return None, "", "", None, ""


def explain(image_path, time_of_day):
    if time_of_day not in ("day", "night"):
        return None, "Choose day or night first."
    try:
        r = predictor().occlusion(image_path, night=time_of_day == "night")
    except ValueError as e:
        return None, f"**Could not explain this input.** {e}"
    lim = max(0.05, max(float(np.abs(v).max()) for v in r["maps"].values()))
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, g in zip(axes, ("women", "men")):
        ax.imshow(r["image"])
        h = ax.imshow(r["maps"][g], cmap="RdBu", vmin=-lim, vmax=lim, alpha=0.5,
                      extent=(0, 224, 224, 0), interpolation="nearest")
        ax.set_title(f"{g}: expected {r['full'][g]:.2f}", fontsize=10)
        ax.axis("off")
    cb = fig.colorbar(h, ax=axes, fraction=0.03)
    cb.set_label("change in expected rating when the area is hidden\n(blue = area makes it look safer)")
    plt.close(fig)
    note = ("**How to read this.** Each square of the photo was hidden in turn (filled with the photo's average colour) "
            "and the photo model was run again. Blue squares are areas that push the predicted rating up, red squares push it down. "
            "This shows what the **model** responds to, not why raters gave their ratings, and it is about the photo model only "
            "(the time-of-day baseline has no image input). Read only the strongest squares: small changes are weak evidence.")
    return fig, note


def zone_map(source, layer, tod):
    if not ZONES.exists():
        return None, "Zone summaries are built after the final evaluation."
    z = pd.read_csv(ZONES)
    z = z[(z.time_of_day == tod) & (z.source == source)].set_index("zone")
    col = {"women": "women", "men": "men", "gap (men minus women)": "gap"}[layer]
    order = [["Z1", "Z2", "Z3"], ["Z4", "Z5", "Z6"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    if col == "gap":
        cmap, vmin, vmax = plt.get_cmap("PuOr"), -1, 1
    else:
        cmap, vmin, vmax = plt.get_cmap("viridis"), 1, 5
    for r, row in enumerate(order):
        for c, zn in enumerate(row):
            ok = zn in z.index and z.loc[zn, "n_images"] >= MIN_SUPPORT and np.isfinite(z.loc[zn, col])
            face = cmap((z.loc[zn, col] - vmin) / (vmax - vmin)) if ok else "#dddddd"
            ax.add_patch(plt.Rectangle((c, 1 - r), 0.96, 0.92, color=face))
            txt = (f"{zn} ({z.loc[zn, 'role']})\n{z.loc[zn, col]:+.2f}" if col == "gap" else f"{zn} ({z.loc[zn, 'role']})\n{z.loc[zn, col]:.2f}") if ok \
                else f"{zn}\ninsufficient data\n(< {MIN_SUPPORT} images)" if zn in z.index else f"{zn}\nnot available"
            if ok:
                txt += f"\n{int(z.loc[zn, 'n_images'])} photos"
            ax.text(c + 0.48, 1 - r + 0.46, txt, ha="center", va="center", fontsize=9,
                    color="black" if not ok or col == "gap" else "white")
    ax.set_xlim(0, 3); ax.set_ylim(0, 2); ax.axis("off")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
    cb = fig.colorbar(sm, ax=ax, fraction=0.04)
    cb.set_label("men minus women (points)" if col == "gap" else "mean perceived-safety rating (1-5)")
    ax.set_title(f"{source.capitalize()} - {layer} - {tod} (schematic zone layout, not to scale)", fontsize=10)
    fig.tight_layout()
    plt.close(fig)
    note = ("Zone-level only: no photo locations are shown. A zone-time cell with fewer than "
            f"{MIN_SUPPORT} photos is greyed out. Predicted values for development zones are out-of-fold; "
            "the test zone shows its single final evaluation. A gap is a difference in survey perceptions, not in objective risk.")
    return fig, note


def examples():
    """The rule-chosen demo set, shipped as files so the demo works without network access."""
    if not DEMO_SET.exists():
        return []
    d = pd.read_csv(DEMO_SET).drop_duplicates("image_id")
    return [[str(EXAMPLES / f"{i}.jpg"), t] for i, t in zip(d.image_id, d.time_of_day)
            if (EXAMPLES / f"{i}.jpg").exists()]


def build():
    n_raters = 601
    with gr.Blocks(title="SafeScape - perceived-safety ratings (research prototype)") as demo:
        gr.Markdown("# SafeScape\nPredicted perceived-safety ratings of NUST campus photographs, separately for women and men. Research prototype.")
        with gr.Tab("Rate a photo"):
            with gr.Row():
                with gr.Column():
                    img = gr.Image(type="filepath", label="Campus photo (JPEG or PNG)")
                    tod = gr.Radio(["day", "night"], label="When was it taken?")
                    btn = gr.Button("Predict", variant="primary")
                with gr.Column():
                    plot = gr.Plot(label="Predicted rating distribution")
                    text = gr.Markdown()
                    meta = gr.Markdown()
            with gr.Row():
                why = gr.Button("Why? Show what the model looks at (occlusion map)")
            with gr.Row():
                why_plot = gr.Plot(label="Occlusion map")
            why_text = gr.Markdown()
            ex = examples()
            if ex:
                gr.Markdown("**Demo photos** from the sealed test zone Z4, chosen by a fixed rule (5 random day, "
                            "5 random night, 3 best, 3 worst; `results/final_model/demo_set.csv`). Observed ratings "
                            "for each are in that file. Any other photo can be uploaded.")
                gr.Examples(ex, [img, tod], label="Click a photo to load it with its time of day")
            gr.Markdown(LIMITS.format(n_raters=n_raters))
            btn.click(run, [img, tod], [plot, text, meta])
            # a new photo or a new day/night choice clears every earlier result, so numbers on
            # screen always belong to the photo and setting shown
            for w in (img, tod):
                w.change(clear_outputs, None, [plot, text, meta, why_plot, why_text])
            why.click(explain, [img, tod], [why_plot, why_text])
        with gr.Tab("Campus zones"):
            with gr.Row():
                src = gr.Radio(["observed", "predicted"], value="observed", label="Source")
                layer = gr.Radio(["women", "men", "gap (men minus women)"], value="women", label="Layer")
                zt = gr.Radio(["all", "day", "night"], value="all", label="Time of day (recorded label)")
            zplot = gr.Plot()
            znote = gr.Markdown()
            for w in (src, layer, zt):
                w.change(zone_map, [src, layer, zt], [zplot, znote])
            demo.load(zone_map, [src, layer, zt], [zplot, znote])
    return demo


if __name__ == "__main__":
    build().launch()
