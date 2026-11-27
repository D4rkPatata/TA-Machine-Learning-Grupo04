"""Ablacion final (OE5): aporte de GPS, regimenes de congestion y bus anterior sobre los modelos FINALES de A y B (hiperparametros ya ajustados).
Escenarios: (1) solo horario/estado de la vuelta = base_E2 + calendario ; (2) + GPS ; (3) + GPS + regimenes ; (4) variables finales ; (5) variables finales + regimenes ; (6) todas.
Validacion: folds F1/F2 (decision). Se reporta tambien el resultado en S4 (informativo; la decision de que variables usar ya estaba tomada en validacion)."""
import _bootstrap  # noqa: F401  (agrega src/ al path)
import json
import numpy as np, pandas as pd
from puntualidad.config import *
from puntualidad.features import FEATURE_GROUPS, FEATURE_GROUPS_REG, REG_FEATS
from puntualidad.splits import FOLDS, FINAL, split
from puntualidad.modelos import *
from puntualidad.modelos_clf import *

S = pd.read_parquet(f"{DATA}/samples_reg.parquet"); S["c"] = classify(S.y.values)
RF = json.load(open(f"{OUT}/regresion_fase1.json")); RT = json.load(open(f"{OUT}/regresion_tuning.json")); CT = json.load(open(f"{OUT}/clasificacion_tuning.json")); CF = json.load(open(f"{OUT}/clasificacion_final.json"))
RFIN = json.load(open(f"{OUT}/regresion_final.json")); best_r = RFIN["mejor"]; best_c = CF["mejor"]
FIN_R, FIN_C = RF["variables_finales"], CF["variables"]
G = FEATURE_GROUPS
sc = {"1 solo horario y estado de la vuelta": G["base_E2"] + G["calendario"],
      "2 + GPS reciente": G["base_E2"] + G["calendario"] + G["gps"],
      "3 + GPS + regimenes": G["base_E2"] + G["calendario"] + G["gps"] + REG_FEATS,
      "4 + bus anterior": G["base_E2"] + G["calendario"] + G["bus_anterior"],
      "5 variables finales": None, "6 variables finales + regimenes": None, "7 todas las variables": sum(G.values(), []), "8 todas + regimenes": sum(G.values(), []) + REG_FEATS}
FD = {n: split(S, a, b) for n, (a, b) in FOLDS.items()}; VAL = {n: v[~v.y_outlier] for n, (t, v) in FD.items()}
tr_f, te_f = split(S, *FINAL); te_f = te_f[~te_f.y_outlier]
log = open(f"{OUT}/ablacion_regimen.log", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
out = {"A": {}, "B": {}}
P(f"modelo A: {best_r} ({RT[best_r]['tt']}) | modelo B: {best_c}")
for nm, fl in sc.items():
    if nm.startswith("5 "): fa, fb = list(FIN_R), list(FIN_C)
    elif nm.startswith("6 "): fa, fb = list(dict.fromkeys(FIN_R + REG_FEATS)), list(dict.fromkeys(FIN_C + REG_FEATS))
    else: fa = fb = list(dict.fromkeys(fl))
    ra = {}
    for f, (tr, _) in FD.items():
        m = Shifted(best_r, RT[best_r]["params"], fa, RT[best_r]["tt"]).fit(tr); ra[f] = float(np.mean(np.abs(m.predict(VAL[f]) - VAL[f].y.values)))
    m = Shifted(best_r, RT[best_r]["params"], fa, RT[best_r]["tt"]).fit(tr_f); ra["S4_informativo"] = float(np.mean(np.abs(m.predict(te_f) - te_f.y.values))); ra["media_val"] = float(np.mean([ra["F1"], ra["F2"]])); ra["n_vars"] = len(fa)
    rb = {}
    for f, (tr, _) in FD.items():
        mm = build_clf(best_c, CT[best_c]["params"], fb); fit_clf(mm, best_c, XY(tr, fb), tr.c.values, class_weights(tr.c.values, CT[best_c]["cw"])); pr = mm.predict_proba(XY(VAL[f], fb))
        rb[f] = float(f1_score(VAL[f].c.values, pr.argmax(1), average="macro")); rb[f + "_atras_recall"] = float(((pr.argmax(1) == 2) & (VAL[f].c.values == 2)).sum() / (VAL[f].c.values == 2).sum())
    mm = build_clf(best_c, CT[best_c]["params"], fb); fit_clf(mm, best_c, XY(tr_f, fb), tr_f.c.values, class_weights(tr_f.c.values, CT[best_c]["cw"])); pr = mm.predict_proba(XY(te_f, fb))
    rb["S4_informativo"] = float(f1_score(te_f.c.values, pr.argmax(1), average="macro")); rb["media_val"] = float(np.mean([rb["F1"], rb["F2"]])); rb["n_vars"] = len(fb)
    out["A"][nm] = ra; out["B"][nm] = rb
    P(f"{nm:38s} A: MAE val {ra['media_val']:.2f} (F1 {ra['F1']:.1f}, F2 {ra['F2']:.1f}) S4 {ra['S4_informativo']:.1f} [{ra['n_vars']} vars] | B: F1 macro val {rb['media_val']:.4f} S4 {rb['S4_informativo']:.4f} [{rb['n_vars']} vars]")
json.dump(out, open(f"{OUT}/ablacion_regimen.json", "w"), indent=1)
P("ABLACION OK")
