"""Figure of report section 6: AUC and macro-F1 of the main models, from the prediction files (Islam).

    python -m src.ens.make_figure [output.png]        # default: report/figures/fig_6_models.png

Filled dot = score of oof.csv (line: +/- 1 std over the 5 folds). Open dot = same model with nested decision offsets
(early-fusion files are saved without them). Only Pillow is needed.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.common.classes import CLASSES
from src.ens import stack
from src.ens.common import cv_scores, read_predictions, trainval_and_test

GROUPS = [
    ("Tabular", "#257de0", [("XGBoost, demographics only", "tab_xgb_demo_01"), ("XGBoost, MONET only", "tab_xgb_monet_01"), ("XGBoost, all tabular", "tab_xgb_01")]),
    ("Bagging / boosting", "#f47230", [("Random forest (bagging)", "bag_rf_01"), ("AdaBoost", "boost_ada_01"), ("Gradient boosting (HistGB)", "boost_gb_01"), ("XGBoost", "boost_xgb_01")]),
    ("Early fusion", "#00b894", [("Concat MLP, DINOv2", "concat_mlp_01"), ("Concat LR, DINOv2", "concat_lr_01"), ("Concat LR, skin encoder", "concat_omake_lr_01"), ("Concat LR, both encoders", "concat_mix_lr_01")]),
    ("Late fusion (stack)", "#6a4ce2", [("Stack 03: DINOv2, no tabular", "stack_lr_03"), ("Stack 01: DINOv2 + tabular", "stack_lr_01"), ("Stack 05: skin encoder + tabular", "stack_lr_05"), ("Stack 10: 05 + small-class models", "stack_lr_10")]),
    ("Final model", "#ee7fac", [("One lesion at a time", "chain_pb_ind_01"), ("Whole batch", "chain_pb_01")]),
]
S, INK, MUTED, GRID = 2, "#191919", "#666666", "#e8e8e8"       # drawn at 2x, then reduced
W, ROW, HEAD, TOP = 2250, 53, 62, 84
PANELS = [("Mean AUC", "auc", 615, 1290, np.arange(0.65, 0.951, 0.05), "{:.2f}"), ("Macro-F1", "macro_f1", 1435, 2000, np.arange(0.1, 0.61, 0.1), "{:.1f}")]


def font(size, style=""):
    names = {"": ("segoeui.ttf", "DejaVuSans.ttf"), "b": ("segoeuib.ttf", "DejaVuSans-Bold.ttf"), "i": ("segoeuii.ttf", "DejaVuSans-Oblique.ttf")}[style]
    for name in names:
        try:
            return ImageFont.truetype(name, size * S)
        except OSError:
            continue
    raise OSError("no font found")


def tint(color, share=0.55):
    return tuple(round(int(color[i:i + 2], 16) * share + 255 * (1 - share)) for i in (1, 3, 5))


def scores():
    trainval, y, _ = trainval_and_test(".")
    ids, folds, out = trainval.lesion_id.tolist(), trainval.fold.to_numpy(), {}
    for family, _, models in GROUPS:
        for _, exp in models:
            P = read_predictions(".", f"islam_{exp}", "oof").set_index("lesion_id").loc[ids, list(CLASSES)].to_numpy()
            out[exp] = dict(cv_scores(y, P, folds))
            if family == "Early fusion":
                V = P.copy()
                for k in range(5):
                    V[folds == k] = stack.apply_bias(P[folds == k], stack.tune_bias(P[folds != k], y[folds != k]))
                out[exp]["offsets"] = cv_scores(y, V, folds)["macro_f1"][0]
    return out


def main(path="report/figures/fig_6_models.png"):
    data, n = scores(), sum(len(g[2]) for g in GROUPS)
    bottom = TOP + len(GROUPS) * HEAD + n * ROW + 22
    H = bottom + 165
    img = Image.new("RGB", (W * S, H * S), "white")
    d = ImageDraw.Draw(img)
    text = lambda x, y, s, f, fill=INK, anchor="mm": d.text((x * S, y * S), s, font=f, fill=fill, anchor=anchor)
    dot = lambda x, y, r, fill: d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=fill)
    pos = lambda v, p: p[2] + (v - p[4][0]) / (p[4][-1] - p[4][0]) * (p[3] - p[2])
    for p in PANELS:
        text(p[2] - 20, 44, p[0], font(38, "b"), anchor="lm")
        for v in p[4]:
            x = pos(v, p)
            d.line([x * S, TOP * S, x * S, bottom * S], fill=GRID, width=3 * S)
            text(x, bottom + 30, p[5].format(v), font(32), MUTED)
    y0 = TOP
    for family, color, models in GROUPS:
        y0 += HEAD
        text(568, y0 - 26, family, font(32, "i"), MUTED, "rm")
        for label, exp in models:
            yc, last = y0 + ROW / 2, family == "Final model"
            text(578, yc, label, font(32, "b" if last else ""), anchor="rm")
            for p in PANELS:
                m, s = data[exp][p[1]]
                x = pos(m, p)
                d.line([pos(m - s, p) * S, yc * S, pos(m + s, p) * S, yc * S], fill=tint(color), width=6 * S)
                dot(x, yc, 16, "white")
                dot(x, yc, 12, color)
                if p[1] == "macro_f1" and "offsets" in data[exp]:
                    xo = pos(data[exp]["offsets"], p)
                    dot(xo, yc, 18, "white"); dot(xo, yc, 15, color); dot(xo, yc, 9, "white")
                if last or exp == "stack_lr_10":
                    text(pos(m + s, p) + 14, yc, f"{m:.3f}", font(32, "b" if last else ""), anchor="lm")
            y0 += ROW
    yl = bottom + 112
    dot(380, yl, 15, MUTED)
    text(424, yl, "score of the prediction file (line: ± 1 std over 5 folds)", font(32), anchor="lm")
    dot(1280, yl, 15, MUTED); dot(1280, yl, 9, "white")
    text(1323, yl, "early fusion + decision offsets", font(32), anchor="lm")
    img.resize((W, H), Image.LANCZOS).save(Path(path), dpi=(300, 300))
    print(path, (W, H), {e: round(v["macro_f1"][0], 4) for e, v in data.items()})


if __name__ == "__main__":
    main(*sys.argv[1:2])
