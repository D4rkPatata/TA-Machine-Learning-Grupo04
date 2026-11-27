"""Tarea A, fase 1b: transformacion del objetivo (predecir el residuo respecto a una base conocida). Solo usa validacion (F1, F2)."""
import _bootstrap  # noqa: F401  (agrega src/ al path)
import json
import numpy as np, pandas as pd
from puntualidad.config import *
from puntualidad.splits import FOLDS, split
from puntualidad.modelos import *
S = pd.read_parquet(f"{DATA}/samples.parquet"); F1 = json.load(open(f"{OUT}/regresion_fase1.json")); FEATS = F1["variables_finales"]
LOSS = {"L2 (MSE)": {}, "L1 (MAE)": {"objective": "regression_l1"}, "Huber a=60": {"objective": "huber", "alpha": 60.0}, "Huber a=150": {"objective": "huber", "alpha": 150.0}, "Fair": {"objective": "fair"}}[F1["mejor_perdida"]]
FD = {n: split(S, a, b) for n, (a, b) in FOLDS.items()}; R = {}
log = open(f"{OUT}/regresion_fase1b.log", "w", encoding="utf-8")
for kind in TT_KINDS:
    maes = {}
    for f, (tr, va) in FD.items():
        va = va[~va.y_outlier]; m = Shifted("LightGBM", {"n": 300, "lr": 0.07, **LOSS}, FEATS, kind).fit(tr); maes[f] = float(np.mean(np.abs(m.predict(va) - va.y.values)))
    maes["mean"] = float(np.mean([maes["F1"], maes["F2"]])); R[kind] = maes; s = f"objetivo = y - base[{kind:14s}]: MAE F1 {maes['F1']:.1f} F2 {maes['F2']:.1f} media {maes['mean']:.2f}"; print(s, flush=True); log.write(s + "\n")
R["mejor"] = min(TT_KINDS, key=lambda k: R[k]["mean"]); print("mejor:", R["mejor"]); json.dump(R, open(f"{OUT}/regresion_fase1b.json", "w"), indent=1)
