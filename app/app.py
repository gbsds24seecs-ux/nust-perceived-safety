"""SafeScape prototype (Gradio, CPU only).

  python -m app.app                       # from the repository root; opens http://127.0.0.1:7860

Tabs: Rate a photo (prediction, time-of-day baseline, "Why?" occlusion map and measured
scene cues), Demo photos (rule-chosen test-zone photos beside their survey ratings), Same
place, day and night (the 18 matched pairs), Edit the photo (how the model reacts to
lighting and other edits), Campus map (zone averages over an OpenStreetMap base map) and
How to use. This is a research prototype about perceived-safety RATINGS of one campus. It
does not measure crime, danger or actual safety and must not be used to choose routes.
"""
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no outbound calls during a demo
import gradio as gr  # noqa: E402
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.predictor import Predictor, open_photo  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "results" / "final_model"
ZONES = ROOT / "results" / "final_model" / "zone_summary.csv"
EXAMPLES = ROOT / "app" / "examples"
DEMO_SET = ROOT / "results" / "final_model" / "demo_set.csv"
DATA = ROOT / "data"
MIN_SUPPORT = 10
WOMEN, MEN = "#7b3fa0", "#2f7f6f"
GUIDE = (ROOT / "app" / "USER_GUIDE.md")

_pred = None


def predictor():
    global _pred
    if _pred is None:
        _pred = Predictor(BUNDLE)
    return _pred


# ------------------------------------------------------------------ survey data for known photos
_known = None


def known():
    """Survey results and the model's evaluation predictions for the 612 published photos.
    Evaluation predictions are C3's: out-of-fold for development zones (each photo predicted by
    a model that never trained on its zone) and the single final run for the test zone."""
    global _known
    if _known is None:
        man = pd.read_csv(DATA / "manifest_public.csv")
        t = pd.read_csv(DATA / "targets.csv")[["image_id", "mean_women", "mean_men", "n_women", "n_men"]]
        k = man.merge(t, on="image_id", how="left")
        preds = []
        for f in (ROOT / "results/final_dev/dev_oof_predictions.csv", ROOT / "results/final_test/test_predictions.csv"):
            if f.exists():
                p = pd.read_csv(f)
                preds.append(p[p.config == "C3"].pivot(index="image_id", columns="group", values="pred_mean"))
        if preds:
            p = pd.concat(preds).add_prefix("model_")
            k = k.merge(p, left_on="image_id", right_index=True, how="left")
        _known = k.set_index("image_id")
    return _known


def survey_row(path):
    if not path:
        return None
    i = Path(str(path)).stem
    k = known()
    return k.loc[i] if i in k.index and pd.notna(k.loc[i, "mean_women"]) else None


# ------------------------------------------------------------------ scene cues
CUES = [("luminance", "Brightness"), ("edge_density", "Visual detail (edges, clutter)"), ("sharpness", "Sharpness")]
_cue_ref = None


def cue_reference():
    """Measured cues of the 504 development photos, by time of day, and how each cue relates to
    the observed mean rating WITHIN a time of day (Spearman), from the shipped files."""
    global _cue_ref
    if _cue_ref is None:
        from scipy.stats import spearmanr
        p = pd.read_csv(ROOT / "results/final_dev/failure/image_properties.csv")
        m = pd.read_csv(DATA / "manifest_public.csv")[["image_id", "time_of_day"]]
        t = pd.read_csv(DATA / "targets.csv")[["image_id", "mean_all"]]
        d = p.merge(m, on="image_id").merge(t, on="image_id")
        r = {(c, tod): float(spearmanr(s[c], s.mean_all).statistic) for c, _ in CUES for tod, s in d.groupby("time_of_day")}
        _cue_ref = (d, r)
    return _cue_ref


def cue_text(image_path, tod):
    from src.failure_analysis import props_of
    d, r = cue_reference()
    pr = props_of(open_photo(image_path))
    ref = d[d.time_of_day == tod]
    rows = ["| cue | this photo vs campus " + tod + " photos | link to ratings in our survey |", "|---|---|---|"]
    for c, name in CUES:
        pct = int(round(100 * (ref[c] < pr[c]).mean()))
        rr = r[(c, tod)]
        strength = "weak" if abs(rr) < 0.3 else "moderate" if abs(rr) < 0.5 else "strong"
        rows.append(f"| {name} | higher than {pct}% | {strength} (r = {rr:+.2f}) |")
    return ("**Scene cues** (measured from the pixels)\n\n" + "\n".join(rows) +
            "\n\nOnce day or night is known, these cues relate only weakly to how safe people felt.")


# ------------------------------------------------------------------ plots
def dist_plot(dist):
    fig, ax = plt.subplots(figsize=(6, 3))
    w = 0.38
    x = np.arange(1, 6)
    ax.bar(x - w / 2, dist["women"], w, label="women", color=WOMEN)
    ax.bar(x + w / 2, dist["men"], w, label="men", color=MEN)
    ax.set_xticks(x, ["1\nvery unsafe", "2", "3", "4", "5\nvery safe"])
    ax.set_ylabel("predicted share of raters")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.close(fig)          # Gradio renders the returned figure; closing it stops figures piling up
    return fig


def means_plot(bars, title=""):
    """bars: list of (label, women, men); draws expected ratings on the 1-5 scale."""
    fig, ax = plt.subplots(figsize=(6, 3))
    x = np.arange(len(bars))
    w = 0.38
    ax.bar(x - w / 2, [b[1] for b in bars], w, color=WOMEN, label="women")
    ax.bar(x + w / 2, [b[2] for b in bars], w, color=MEN, label="men")
    for i, b in enumerate(bars):
        ax.text(i - w / 2, b[1] + 0.05, f"{b[1]:.2f}", ha="center", fontsize=8)
        ax.text(i + w / 2, b[2] + 0.05, f"{b[2]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, [b[0] for b in bars])
    ax.set_ylim(1, 5.4)
    ax.set_ylabel("rating (1 very unsafe - 5 very safe)", fontsize=8)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.close(fig)
    return fig


def upload_path(x):
    """Uploaded photos reach the handlers unprocessed (preprocess=False), so an unreadable or
    huge file gets this app's own message instead of a bare "Error" from Gradio, and the
    phone's rotation flag is applied by open_photo. Accepts a raw upload or a plain path."""
    if isinstance(x, dict):
        return x.get("path")
    return getattr(x, "path", x)


# ------------------------------------------------------------------ tab 1: rate a photo
def run(image_path, time_of_day):
    image_path = upload_path(image_path)
    if time_of_day not in ("day", "night"):
        return None, "Choose day or night first."
    try:
        r = predictor().predict(image_path, night=time_of_day == "night")
    except ValueError as e:
        return None, f"**Could not rate this input.** {e}"
    lines = []
    if r["unfamiliar"]:
        lines.append("⚠️ **Unfamiliar input** - this does not look like the campus photos the model learned from, "
                     "so treat the numbers with extra caution.")
    lines.append(f"### Women {r['mean']['women']:.2f} · Men {r['mean']['men']:.2f}")
    lines.append(f"Predicted rating on a 1-5 scale. Men are predicted {r['gap']:+.2f} higher.")
    if r["baseline"] is not None:
        lines.append(f"**Typical {time_of_day} rating** on campus: women {r['baseline']['women']:.2f}, "
                     f"men {r['baseline']['men']:.2f} (the simple day/night baseline).")
    else:
        lines.append(f"**Day/night baseline unavailable** ({predictor().c0_error}). The prediction above is unaffected.")
    s = survey_row(image_path)
    if s is not None:
        lines.append(f"**Survey result for this photo:** women {s.mean_women:.2f} ({int(s.n_women)} raters), "
                     f"men {s.mean_men:.2f} ({int(s.n_men)} raters).")
    b = predictor().b
    lines.append(f"<sub>Model {b['config']}, {len(b['models'])} seeds, {r['latency_ms']:.0f} ms. "
                 f"Familiarity distance {r['nn_distance']:.3f} (limit {r['threshold']:.3f}).</sub>")
    return dist_plot(r["dist"]), "\n\n".join(lines)


def clear_outputs():
    return None, "", None, ""


AREAS = {0: "top", 1: "middle", 2: "bottom"}
COLS = {0: "left", 1: "centre", 2: "right"}


def area_name(i, j, n):
    return f"{AREAS[min(2, 3 * i // n)]}-{COLS[min(2, 3 * j // n)]}"


def explain(image_path, time_of_day):
    image_path = upload_path(image_path)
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
        ax.set_title(f"{g}: {r['full'][g]:.2f}", fontsize=10)
        ax.axis("off")
    cb = fig.colorbar(h, ax=axes, fraction=0.03)
    cb.set_label("blue: looks safer   red: looks less safe", fontsize=8)
    plt.close(fig)
    m = (r["maps"]["women"] + r["maps"]["men"]) / 2
    n = m.shape[0]
    up = np.unravel_index(np.argmax(m), m.shape)
    dn = np.unravel_index(np.argmin(m), m.shape)
    lines = ["**What the model responded to**"]
    if m.max() >= 0.03:
        lines.append(f"- The **{area_name(*up, n)}** area raises the prediction most "
                     f"(hiding it lowers it by {m.max():.2f}).")
    if m.min() <= -0.03:
        lines.append(f"- The **{area_name(*dn, n)}** area lowers the prediction most "
                     f"(hiding it raises it by {-m.min():.2f}).")
    if len(lines) == 1:
        lines.append("- No single area changes the prediction by more than 0.03: the model reads the scene as a whole.")
    return fig, "\n".join(lines) + "\n\n" + cue_text(image_path, time_of_day)


# ------------------------------------------------------------------ tab 2: demo photos
def demo_rows():
    if not DEMO_SET.exists():
        return pd.DataFrame(columns=["image_id", "time_of_day", "path"])
    d = pd.read_csv(DEMO_SET).drop_duplicates("image_id").copy()
    d["path"] = [str(EXAMPLES / f"{i}.jpg") for i in d.image_id]
    return d[[Path(p).exists() for p in d.path]].reset_index(drop=True)


def examples():
    """The rule-chosen demo set, shipped as files so the demo works without network access."""
    d = demo_rows()
    return [[p, t] for p, t in zip(d.path, d.time_of_day)]


def demo_pick(tod, evt: gr.SelectData):
    d = demo_rows()
    d = d[d.time_of_day == tod].reset_index(drop=True)
    row = d.iloc[evt.index]
    r = predictor().predict(row.path, night=tod == "night")
    s = survey_row(row.path)
    bars = [("model", r["mean"]["women"], r["mean"]["men"])]
    txt = f"### Model: women {r['mean']['women']:.2f} · men {r['mean']['men']:.2f}"
    if s is not None:
        bars.append(("survey", s.mean_women, s.mean_men))
        err = (abs(r["mean"]["women"] - s.mean_women) + abs(r["mean"]["men"] - s.mean_men)) / 2
        txt += (f"\n\n**Survey:** women {s.mean_women:.2f} ({int(s.n_women)} raters), men {s.mean_men:.2f} "
                f"({int(s.n_men)} raters).\n\nThe model is off by {err:.2f} points on average.")
    return row.path, means_plot(bars, f"{tod} photo {row.image_id}"), txt


def demo_pick_day(evt: gr.SelectData):
    return demo_pick("day", evt)


def demo_pick_night(evt: gr.SelectData):
    return demo_pick("night", evt)


# ------------------------------------------------------------------ tab 3: same place, day and night
def pair_table():
    k = known().reset_index()
    p = k.dropna(subset=["pair_id"])
    out = []
    for n, (pid, g) in enumerate(sorted(p.groupby("pair_id"), key=lambda x: (x[1].zone.iloc[0], str(x[0]))), 1):
        if set(g.time_of_day) != {"day", "night"}:
            continue
        out.append((f"Spot {n} ({g.zone.iloc[0]})", g.set_index("time_of_day")))
    return out


def pair_show(label):
    pairs = dict(pair_table())
    if label not in pairs:
        return None, None, None, ""
    g = pairs[label]
    paths = {t: str(EXAMPLES / "pairs" / f"{g.loc[t, 'image_id']}.jpg") for t in ("day", "night")}
    bars = [("survey, day", g.loc["day", "mean_women"], g.loc["day", "mean_men"]),
            ("survey, night", g.loc["night", "mean_women"], g.loc["night", "mean_men"])]
    if "model_women" in g and g.model_women.notna().all():
        bars += [("model, day", g.loc["day", "model_women"], g.loc["day", "model_men"]),
                 ("model, night", g.loc["night", "model_women"], g.loc["night", "model_men"])]
    gd = g.loc["day", "mean_men"] - g.loc["day", "mean_women"]
    gn = g.loc["night", "mean_men"] - g.loc["night", "mean_women"]
    txt = (f"After dark the survey rating drops by **{g.loc['day', 'mean_women'] - g.loc['night', 'mean_women']:.2f}** for women "
           f"and **{g.loc['day', 'mean_men'] - g.loc['night', 'mean_men']:.2f}** for men. "
           f"The women-men gap is {gd:+.2f} by day and {gn:+.2f} at night.\n\n"
           "<sub>Each rater saw only one of the two photos. The day and night photos were taken on different phones. "
           "Model values are C3's evaluation predictions (made without training on this zone).</sub>")
    return (paths["day"] if Path(paths["day"]).exists() else None,
            paths["night"] if Path(paths["night"]).exists() else None,
            means_plot(bars, label), txt)


# ------------------------------------------------------------------ tab 4: edit the photo
def edit_image(path, brightness, contrast, saturation, warmth, blur):
    im = open_photo(path)
    im = ImageEnhance.Brightness(im).enhance(brightness)
    im = ImageEnhance.Contrast(im).enhance(contrast)
    im = ImageEnhance.Color(im).enhance(saturation)
    if warmth:
        a = np.asarray(im).astype(np.float32)
        a[..., 0] *= 1 + 0.25 * warmth
        a[..., 2] *= 1 - 0.25 * warmth
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if blur > 0:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    return im


def edit_reset():
    return 1.0, 1.0, 1.0, 0.0, 0.0, None, None, ""


def edit_run(path, tod, brightness, contrast, saturation, warmth, blur):
    path = upload_path(path)
    if not path:
        return None, None, "Upload a photo or pick a demo photo first."
    if tod not in ("day", "night"):
        return None, None, "Choose day or night first."
    try:
        orig = predictor().predict(path, night=tod == "night")
        im = edit_image(path, brightness, contrast, saturation, warmth, blur)
        new = predictor().predict(im, night=tod == "night")
    except ValueError as e:
        return None, None, f"**Could not rate this input.** {e}"
    dw, dm = new["mean"]["women"] - orig["mean"]["women"], new["mean"]["men"] - orig["mean"]["men"]
    txt = ""
    if new["unfamiliar"]:
        txt += "⚠️ **Unfamiliar input** - the edited photo no longer looks like the campus photos the model learned from.\n\n"
    txt += (f"### Women {new['mean']['women']:.2f} ({dw:+.2f}) · Men {new['mean']['men']:.2f} ({dm:+.2f})\n\n"
            f"Original photo: women {orig['mean']['women']:.2f}, men {orig['mean']['men']:.2f}.\n\n"
            "<sub>This shows how the model reacts to an edited image, not what a real change on campus would do.</sub>")
    bars = [("original", orig["mean"]["women"], orig["mean"]["men"]), ("edited", new["mean"]["women"], new["mean"]["men"])]
    return im, means_plot(bars), txt


MAP_DIR = ROOT / "app" / "map"
ZONE_RADIUS_M = 150          # datasheet rule: nearest landmark within 150 m, otherwise Z6
_zone_grid = None


def zone_grid(n=360):
    """Zone of every point on the base map under the project's zone rule (nearest campus
    landmark within 150 m, otherwise Z6). Derived from the public landmark table only:
    no photo location is used or shown."""
    global _zone_grid
    if _zone_grid is None:
        import json
        meta = json.loads((MAP_DIR / "nust_h12_osm.json").read_text(encoding="utf-8"))
        lm = pd.read_csv(MAP_DIR / "campus_landmarks.csv")
        lat = np.linspace(meta["lat_max"], meta["lat_min"], n)
        lon = np.linspace(meta["lon_min"], meta["lon_max"], n)
        LON, LAT = np.meshgrid(lon, lat)
        k = np.cos(np.radians(lm.lat.mean()))
        d = np.sqrt(((LAT[..., None] - lm.lat.values) * 111_320) ** 2
                    + ((LON[..., None] - lm.lon.values) * 111_320 * k) ** 2)
        near = d.argmin(-1)
        zone = np.where(d.min(-1) <= ZONE_RADIUS_M, lm.zone.values[near], "Z6")
        # Z6 is also the fallback for everything further than 150 m from any landmark; only its own
        # landmarks' areas are shaded, so the map is not dominated by the fallback
        zone = np.where(d.min(-1) <= ZONE_RADIUS_M, zone, "")
        _zone_grid = (zone, meta, lm, k)
    return _zone_grid


def zone_map(source, layer, tod):
    if not ZONES.exists():
        return None, "Zone summaries are built after the final evaluation."
    z = pd.read_csv(ZONES)
    z = z[(z.time_of_day == tod) & (z.source == source)].set_index("zone")
    col = {"women": "women", "men": "men", "gap (men minus women)": "gap"}[layer]
    if col == "gap":
        cmap, vmin, vmax = plt.get_cmap("PuOr"), -1, 1
    else:
        cmap, vmin, vmax = plt.get_cmap("viridis"), 1, 5
    zone, meta, lm, k = zone_grid()
    base = plt.imread(MAP_DIR / "nust_h12_osm.png")
    ext = (meta["lon_min"], meta["lon_max"], meta["lat_min"], meta["lat_max"])
    fig, ax = plt.subplots(figsize=(8, 7.4))
    ax.imshow(base, extent=ext, aspect=1 / k, zorder=0)
    rgba = np.zeros(zone.shape + (4,))
    from scipy import ndimage
    lat = np.linspace(meta["lat_max"], meta["lat_min"], zone.shape[0])
    lon = np.linspace(meta["lon_min"], meta["lon_max"], zone.shape[1])
    for zn in sorted(set(zone.ravel()) - {""}):
        ok = zn in z.index and z.loc[zn, "n_images"] >= MIN_SUPPORT and np.isfinite(z.loc[zn, col])
        face = cmap((z.loc[zn, col] - vmin) / (vmax - vmin)) if ok else (0.6, 0.6, 0.6, 1)
        rgba[zone == zn] = (*face[:3], 0.55 if ok else 0.35)
        lab, nlab = ndimage.label(zone == zn)
        big = 1 + int(np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, nlab + 1))))
        cy, cx = ndimage.center_of_mass(lab == big)
        if ok:
            val = f"{z.loc[zn, col]:+.2f}" if col == "gap" else f"{z.loc[zn, col]:.2f}"
            txt = f"{zn} ({z.loc[zn, 'role']})\n{val}\n{int(z.loc[zn, 'n_images'])} photos"
        else:
            txt = f"{zn}\ninsufficient data" if zn in z.index else f"{zn}\nnot available"
        ax.text(lon[int(cx)], lat[int(cy)], txt, ha="center", va="center", fontsize=8, zorder=3,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    ax.imshow(rgba, extent=ext, aspect=1 / k, interpolation="nearest", zorder=1)
    for _, r_ in lm.iterrows():              # small zone code on each landmark's area
        ax.text(r_.lon, r_.lat, r_.zone, ha="center", va="center", fontsize=6.5, color="#222222", alpha=0.75, zorder=2)
    codes = {zn: i for i, zn in enumerate(sorted(set(zone.ravel())))}
    num = np.vectorize(codes.get)(zone)
    ax.contour(lon, lat, num, levels=np.arange(len(codes)) + 0.5, colors="black", linewidths=0.6, zorder=2)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.995, 0.005, meta["attribution"], transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1), zorder=4)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("men minus women (points)" if col == "gap" else "mean perceived-safety rating (1-5)")
    ax.set_title(f"NUST H-12 - {source} - {layer} - {tod}", fontsize=10)
    fig.tight_layout()
    plt.close(fig)
    note = ("<sub>Shaded: the area within 150 m of each zone's campus landmarks. Z6 also covers everything "
            "further out (not shaded). Zone averages only, no photo locations. Grey = fewer than "
            f"{MIN_SUPPORT} photos. Base map © OpenStreetMap contributors.</sub>")
    return fig, note


# ------------------------------------------------------------------ layout
def build():
    with gr.Blocks(title="SafeScape - perceived safety at NUST (research prototype)") as demo:
        gr.Markdown("# SafeScape\nPredicts how safe women and men would **feel** at a spot on the NUST campus, "
                    "from one photo. It does not measure crime or actual danger.")
        with gr.Tab("Rate a photo"):
            with gr.Row():
                with gr.Column():
                    img = gr.Image(type="filepath", label="Campus photo")
                    tod = gr.Radio(["day", "night"], label="When was it taken?")
                    btn = gr.Button("Predict", variant="primary")
                with gr.Column():
                    plot = gr.Plot(label="Predicted ratings")
                    text = gr.Markdown()
            why = gr.Button("Why? Show what the model looks at")
            why_plot = gr.Plot(label="What the model looks at")
            why_text = gr.Markdown()
            btn.click(run, [img, tod], [plot, text], preprocess=False)
            why.click(explain, [img, tod], [why_plot, why_text], preprocess=False)
            # a new photo or day/night choice clears every earlier result, so numbers on screen
            # always belong to the photo and setting shown
            for w in (img, tod):
                w.change(clear_outputs, None, [plot, text, why_plot, why_text])

        with gr.Tab("Demo photos"):
            gr.Markdown("## Demo photos\nPhotos from the test zone, which the model never saw during training, "
                        "picked by a fixed rule (random, best and worst cases). Click one to compare the model with the "
                        "real survey ratings.")
            d = demo_rows()
            sel = {}
            with gr.Row():
                with gr.Column():
                    for t in ("day", "night"):
                        gr.Markdown(f"### {t.capitalize()}")
                        sel[t] = gr.Gallery([p for p, tt in zip(d.path, d.time_of_day) if tt == t], columns=4,
                                            height="auto", allow_preview=False, show_label=False)
                with gr.Column():
                    demo_img = gr.Image(label="Selected photo", interactive=False, height=260)
                    demo_plot = gr.Plot(label="Model vs survey")
                    demo_text = gr.Markdown()
            sel["day"].select(demo_pick_day, None, [demo_img, demo_plot, demo_text])
            sel["night"].select(demo_pick_night, None, [demo_img, demo_plot, demo_text])

        with gr.Tab("Same place, day and night"):
            gr.Markdown("## Same place, day and night\nEighteen spots were photographed both by day and at night. "
                        "Pick one to see how much safer it feels by day, for women and for men.")
            labels = [lab for lab, _ in pair_table()]
            spot = gr.Dropdown(labels, value=labels[0] if labels else None, label="Spot")
            with gr.Row():
                p_day = gr.Image(label="Day", interactive=False, height=260)
                p_night = gr.Image(label="Night", interactive=False, height=260)
            p_plot = gr.Plot(label="Ratings")
            p_text = gr.Markdown()
            spot.change(pair_show, spot, [p_day, p_night, p_plot, p_text])
            demo.load(pair_show, spot, [p_day, p_night, p_plot, p_text])

        with gr.Tab("Edit the photo"):
            gr.Markdown("## Edit the photo\nChange the lighting and other properties of a photo and see how the "
                        "model's prediction moves. This shows how the model reacts, not what a real change on campus would do.")
            with gr.Row():
                with gr.Column():
                    e_img = gr.Image(type="filepath", label="Photo")
                    e_tod = gr.Radio(["day", "night"], label="When was it taken?")
                    sb = gr.Slider(0.3, 1.7, 1.0, step=0.05, label="Brightness")
                    sc = gr.Slider(0.5, 1.5, 1.0, step=0.05, label="Contrast")
                    ss = gr.Slider(0.0, 2.0, 1.0, step=0.1, label="Colour")
                    sw = gr.Slider(-1.0, 1.0, 0.0, step=0.1, label="Warmth (blue to orange)")
                    sbl = gr.Slider(0.0, 6.0, 0.0, step=0.5, label="Blur")
                    e_btn = gr.Button("Apply", variant="primary")
                with gr.Column():
                    e_out = gr.Image(label="Edited photo", interactive=False)
                    e_plot = gr.Plot(label="Original vs edited")
                    e_text = gr.Markdown()
            ins = [e_img, e_tod, sb, sc, ss, sw, sbl]
            e_btn.click(edit_run, ins, [e_out, e_plot, e_text], preprocess=False)
            for s_ in (sb, sc, ss, sw, sbl):
                s_.release(edit_run, ins, [e_out, e_plot, e_text], preprocess=False)
            # a new photo resets the sliders and clears the old edited photo and scores
            e_img.change(edit_reset, None, [sb, sc, ss, sw, sbl, e_out, e_plot, e_text])
            e_tod.change(lambda: (None, None, ""), None, [e_out, e_plot, e_text])
            ex = examples()
            if ex:
                gr.Examples(ex, [e_img, e_tod], label="Or start from a demo photo", examples_per_page=8)

        with gr.Tab("Campus map"):
            gr.Markdown("## Campus map\nAverage ratings for each of the six campus zones, from the survey or from the model.")
            with gr.Row():
                src = gr.Radio(["observed", "predicted"], value="observed", label="Source")
                layer = gr.Radio(["women", "men", "gap (men minus women)"], value="women", label="Show")
                zt = gr.Radio(["all", "day", "night"], value="all", label="Time of day")
            zplot = gr.Plot(show_label=False)
            znote = gr.Markdown()
            for w in (src, layer, zt):
                w.change(zone_map, [src, layer, zt], [zplot, znote])
            demo.load(zone_map, [src, layer, zt], [zplot, znote])

        with gr.Tab("How to use"):
            gr.Markdown(GUIDE.read_text(encoding="utf-8") if GUIDE.exists() else "See app/USER_GUIDE.md.")
    return demo


if __name__ == "__main__":
    print("Loading the model. The first run downloads the CLIP weights (about 605 MB); later runs start offline.",
          flush=True)
    predictor()                     # load before the page opens, so the first prediction is not slow
    build().launch()
