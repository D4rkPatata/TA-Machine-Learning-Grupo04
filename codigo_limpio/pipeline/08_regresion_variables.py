"""Tarea A, fase 1: baselines, seleccion de variables (por grupos y por variable) y funcion de perdida, con LightGBM por defecto.
Todo se decide SOLO con los folds de validacion (F1: S1->S2, F2: S1+S2->S3). La semana de prueba S4 no se toca."""
import _bootstrap  # noqa: F401  (agrega src/ al path)
import json, time, itertools
import numpy as np, pandas as pd
from puntualidad.config import *
from puntualidad.features import FEATURE_GROUPS, ALL_FEATS
from puntualidad.splits import FOLDS, split
from puntualidad.modelos import *
BASEP = {"n": 300, "lr": 0.07}          # LightGBM base para la fase 1 (rapido y suficiente para comparar variables)

S = pd.read_parquet(f"{DATA}/samples.parquet")
FD = {n: split(S, a, b) for n, (a, b) in FOLDS.items()}                 # fold -> (train limpio, val completa)
VAL = {n: v[~v.y_outlier] for n, (t, v) in FD.items()}                  # la seleccion usa validacion limpia
log = open(f"{OUT}/regresion_fase1.log", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
R = {"baselines": {}, "grupos_forward": [], "leave_group_out": {}, "perdidas": {}, "familias": {}}

def mae_folds(name, params, feats, vid_cat=False):
    out = {}
    for f, (tr, _) in FD.items():
        m, (p,), tfit, _ = fit_predict(name, params, feats, tr, [VAL[f]])
        out[f] = reg_metrics(VAL[f].y.values, p)["MAE"]
    out["mean"] = float(np.mean([out["F1"], out["F2"]])); return out

# ---------------- baselines ----------------
P("== Baselines (MAE s en validacion limpia) ==")
def hist_e2(tr, te):          # media historica estilo E2: (punto objetivo, franja 2 h de salida, domingo)
    k = ["target_pt", "slot", "sunday"]
    for d in (tr, te): d["slot"] = (d.dep_hour // 2).astype(int)
    m = tr.groupby(k).y.mean(); return te.set_index(k).index.map(m).fillna(tr.y.mean()).values
for f, (tr, _) in FD.items():
    va = VAL[f]; tr = tr.copy(); va = va.copy()
    b = {"Media historica (E2)": hist_e2(tr, va), "Persistencia": va.d_k.values,
         "Historia solo-pasado (hist_d_j)": va.hist_d_j.fillna(va.d_k).values,
         "Persistencia + delta historico": (va.d_k + va.hist_delta.fillna(0)).values,
         "Ultimo retraso conocido en destino": va.last_d_target.fillna(va.hist_d_j).fillna(va.d_k).values,
         "Prom. 0.5*persistencia + 0.5*hist": (0.5 * va.d_k + 0.5 * va.hist_d_j.fillna(va.d_k)).values}
    for n, p in b.items(): R["baselines"].setdefault(n, {})[f] = reg_metrics(va.y.values, p)["MAE"]
for n, v in R["baselines"].items(): v["mean"] = float(np.mean(list(v.values()))); P(f"  {n:42s} F1={v['F1']:.1f} F2={v['F2']:.1f} media={v['mean']:.1f}")

# ---------------- seleccion de grupos (forward) ----------------
P("\n== Seleccion de variables por grupo (LightGBM por defecto) ==")
groups = list(FEATURE_GROUPS.keys()); sel = ["base_E2"]
feats_of = lambda gs: [f for g in gs for f in FEATURE_GROUPS[g]]
base = mae_folds("LightGBM", BASEP, feats_of(sel)); P(f"  base_E2 (replica E2): {base}"); R["grupos_forward"].append({"paso": 0, "grupos": list(sel), "cand": None, **base})
cur = base["mean"]; remaining = [g for g in groups if g not in sel]
while remaining:
    cands = {}
    for g in remaining:
        cands[g] = mae_folds("LightGBM", BASEP, feats_of(sel + [g])); P(f"    + {g:14s} -> {cands[g]['mean']:.2f} (F1 {cands[g]['F1']:.1f}, F2 {cands[g]['F2']:.1f})")
    best = min(cands, key=lambda g: cands[g]["mean"])
    if cur - cands[best]["mean"] < 0.3: P(f"  parada: mejor candidato '{best}' mejora {cur - cands[best]['mean']:.2f} s (<0.3)"); break
    sel.append(best); cur = cands[best]["mean"]; remaining.remove(best)
    R["grupos_forward"].append({"paso": len(sel) - 1, "grupos": list(sel), "agrega": best, **cands[best]}); P(f"  -> agrega '{best}': MAE medio {cur:.2f}")
# leave-one-group-out sobre el conjunto de TODOS los grupos
P("\n== Leave-one-group-out desde TODAS las variables ==")
full = mae_folds("LightGBM", BASEP, ALL_FEATS); R["leave_group_out"]["TODAS"] = full; P(f"  todas: {full['mean']:.2f}")
for g in groups:
    r = mae_folds("LightGBM", BASEP, [f for f in ALL_FEATS if f not in FEATURE_GROUPS[g]]); R["leave_group_out"][g] = r; P(f"  sin {g:14s}: {r['mean']:.2f} (delta {r['mean'] - full['mean']:+.2f})")
# decision: conjunto = seleccion forward; se verifica contra TODAS
sel_feats = feats_of(sel); r_sel = mae_folds("LightGBM", BASEP, sel_feats); P(f"\nGrupos elegidos: {sel} -> {r_sel['mean']:.2f}  vs TODAS {full['mean']:.2f}")
if full["mean"] < r_sel["mean"] - 0.3: sel_feats = ALL_FEATS; sel = groups; P("  TODAS mejora mas de 0.3 s: se usa TODAS")
# vid
for variant, fl in {"sin vid": [f for f in sel_feats if f != "vid"], "con vid": sel_feats + (["vid"] if "vid" not in sel_feats else [])}.items():
    r = mae_folds("LightGBM", BASEP, fl); R["leave_group_out"][variant] = r; P(f"  {variant}: {r['mean']:.2f}")
if R["leave_group_out"]["sin vid"]["mean"] <= R["leave_group_out"]["con vid"]["mean"] + 0.2: sel_feats = [f for f in sel_feats if f != "vid"]; P("  se descarta 'vid'")

# ---------------- poda por variable (importancia por permutacion en validacion F2) ----------------
P("\n== Poda por variable (permutacion en F2) ==")
tr2, va2 = FD["F2"][0], VAL["F2"]
m, (p,), _, _ = fit_predict("LightGBM", BASEP, sel_feats, tr2, [va2]); base_mae = reg_metrics(va2.y.values, p)["MAE"]
rng = np.random.default_rng(SEED); imp = {}; sub = va2.sample(min(40000, len(va2)), random_state=SEED); Xs = XY(sub, sel_feats); ys = sub.y.values; b0 = np.mean(np.abs(m.predict(Xs) - ys))
for i, f in enumerate(sel_feats):
    d = []
    for _ in range(2):
        Xp = Xs.copy(); Xp[:, i] = rng.permutation(Xp[:, i]); d.append(np.mean(np.abs(m.predict(Xp) - ys)) - b0)
    imp[f] = float(np.mean(d))
imp = dict(sorted(imp.items(), key=lambda x: -x[1])); R["perm_importance_F2"] = imp
for f, v in imp.items(): P(f"  {f:22s} {v:+.2f}")
weak = [f for f, v in imp.items() if v < 0.15]
pruned = [f for f in sel_feats if f not in weak]; r_pr = mae_folds("LightGBM", BASEP, pruned); r_before = mae_folds("LightGBM", BASEP, sel_feats)
P(f"\nvariables debiles (<0.15 s): {weak}\n  antes {r_before['mean']:.2f} ({len(sel_feats)} vars) | despues {r_pr['mean']:.2f} ({len(pruned)} vars)")
R["poda"] = {"debiles": weak, "antes": r_before, "despues": r_pr}
final_feats = pruned if r_pr["mean"] <= r_before["mean"] + 0.2 else sel_feats
P(f"VARIABLES FINALES ({len(final_feats)}): {final_feats}")
R["variables_finales"] = final_feats; R["grupos_elegidos"] = sel

# ---------------- funcion de perdida ----------------
P("\n== Funcion de perdida (LightGBM, variables finales) ==")
for nm, pr in {"L2 (MSE)": {}, "L1 (MAE)": {"objective": "regression_l1"}, "Huber a=60": {"objective": "huber", "alpha": 60.0}, "Huber a=150": {"objective": "huber", "alpha": 150.0}, "Fair": {"objective": "fair"}}.items():
    r = mae_folds("LightGBM", {**BASEP, **pr}, final_feats); R["perdidas"][nm] = r; P(f"  {nm:12s} MAE medio {r['mean']:.2f} (F1 {r['F1']:.1f}, F2 {r['F2']:.1f})")
best_loss = min(R["perdidas"], key=lambda k: R["perdidas"][k]["mean"]); R["mejor_perdida"] = best_loss; P("  mejor perdida:", best_loss)

# ---------------- familias de modelos con parametros por defecto (tiempos incluidos) ----------------
P("\n== Familias de modelos (por defecto, variables finales) ==")
loss_map = {"L2 (MSE)": {}, "L1 (MAE)": {"objective": "regression_l1"}, "Huber a=60": {"objective": "huber", "alpha": 60.0}, "Huber a=150": {"objective": "huber", "alpha": 150.0}, "Fair": {"objective": "fair"}}
fams = {"Ridge": {}, "Random Forest": {"n": 150}, "Extra Trees": {"n": 150}, "HistGB": {}, "LightGBM": {**BASEP, **loss_map[best_loss]}, "XGBoost": {}, "CatBoost": {}, "MLP": {}}
for nm, pr in fams.items():
    t0 = time.time(); tr, _ = FD["F2"]; m, (p,), tfit, tpred = fit_predict(nm, pr, final_feats, tr, [VAL["F2"]])
    mae2 = reg_metrics(VAL["F2"].y.values, p)["MAE"]; R["familias"][nm] = {"MAE_F2": mae2, "t_entrenamiento_s": tfit, "t_pred_us_por_muestra": tpred * 1e6, "n_train": len(tr)}
    P(f"  {nm:14s} MAE F2 {mae2:.1f} | entrenar {tfit:.1f}s sobre {len(tr):,} filas | predecir {tpred*1e6:.1f} us/muestra")
json.dump(R, open(f"{OUT}/regresion_fase1.json", "w"), indent=1, default=str)
P("FASE 1 OK")
