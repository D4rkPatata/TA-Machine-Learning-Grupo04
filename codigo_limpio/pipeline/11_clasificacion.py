"""Tarea B: clasificacion de puntualidad (adelantado < -60 s, a tiempo, atrasado > +300 s).
Pasos: (1) variables (leave-one-group-out) y pesos de clase en validacion, (2) ajuste de hiperparametros (Optuna, <= 9 min por modelo, objetivo F1 macro),
(3) decision: escalas por clase ajustadas en validacion, calibracion (temperatura / isotonica) y decision por costos, (4) evaluacion FINAL unica en S4 (limpio y completo),
(5) enfoques alternativos (umbrales sobre el regresor, ordinal acumulativo). La semana S4 no se usa para ninguna decision."""
import _bootstrap  # noqa: F401  (agrega src/ al path)
import json, time, sys, joblib
import numpy as np, pandas as pd, optuna
from puntualidad.config import *
from puntualidad.features import FEATURE_GROUPS, ALL_FEATS
from puntualidad.splits import FOLDS, FINAL, split
from puntualidad.modelos import XY, day_table, holm
from puntualidad.modelos_clf import *
optuna.logging.set_verbosity(optuna.logging.WARNING)

S = pd.read_parquet(f"{DATA}/samples.parquet"); S["c"] = classify(S.y.values)
RF = json.load(open(f"{OUT}/regresion_fase1.json")); REGFEATS = RF["variables_finales"]
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else BUDGET_S
FD = {n: split(S, a, b) for n, (a, b) in FOLDS.items()}; VAL = {n: v[~v.y_outlier] for n, (t, v) in FD.items()}
log = open(f"{OUT}/clasificacion.log", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
R = {}
BASEP = {"n": 250, "lr": 0.08}

def fold_scores(name, p, feats, cw=0.5, want_proba=False):
    out, probs = {}, {}
    for f, (tr, _) in FD.items():
        m = build_clf(name, p, feats); fit_clf(m, name, XY(tr, feats), tr.c.values, class_weights(tr.c.values, cw))
        pr = m.predict_proba(XY(VAL[f], feats)); probs[f] = pr; yv = VAL[f].c.values
        out[f] = {"F1": f1_score(yv, pr.argmax(1), average="macro"), "LL": log_loss(yv, np.clip(pr, 1e-6, 1), labels=[0, 1, 2])}
    out["F1_mean"] = float(np.mean([out["F1"]["F1"], out["F2"]["F1"]])); out["LL_mean"] = float(np.mean([out["F1"]["LL"], out["F2"]["LL"]]))
    return (out, probs) if want_proba else out

# ---------- 1. variables y pesos de clase ----------
P("== Variables (LightGBM por defecto, F1 macro medio en validacion) ==")
sc_all = fold_scores("LightGBM", BASEP, ALL_FEATS); P(f"  TODAS ({len(ALL_FEATS)}): F1 {sc_all['F1_mean']:.4f} logloss {sc_all['LL_mean']:.4f}")
sc_reg = fold_scores("LightGBM", BASEP, REGFEATS); P(f"  variables de regresion ({len(REGFEATS)}): F1 {sc_reg['F1_mean']:.4f} logloss {sc_reg['LL_mean']:.4f}")
R["variables"] = {"TODAS": sc_all, "regresion": sc_reg, "sin_grupo": {}}
cur = list(ALL_FEATS); cur_sc = sc_all["F1_mean"]
for g in FEATURE_GROUPS:
    if g == "base_E2": continue
    trial = [f for f in cur if f not in FEATURE_GROUPS[g]]; s = fold_scores("LightGBM", BASEP, trial); R["variables"]["sin_grupo"][g] = s
    P(f"  sin {g:14s}: F1 {s['F1_mean']:.4f} (delta {s['F1_mean'] - cur_sc:+.4f}) logloss {s['LL_mean']:.4f}")
    if s["F1_mean"] >= cur_sc - 0.001: cur, cur_sc = trial, max(cur_sc, s["F1_mean"]); P(f"     -> se descarta '{g}'")
FEATS = cur
s_v = fold_scores("LightGBM", BASEP, [f for f in FEATS if f != "vid"] if "vid" in FEATS else FEATS + ["vid"])
if "vid" in FEATS and s_v["F1_mean"] >= cur_sc - 0.001: FEATS = [f for f in FEATS if f != "vid"]; P("  se descarta vid")
elif "vid" not in FEATS and s_v["F1_mean"] > cur_sc + 0.002: FEATS = FEATS + ["vid"]; P("  se agrega vid")
P(f"VARIABLES FINALES CLASIFICACION ({len(FEATS)}): {FEATS}"); R["variables_finales"] = FEATS
P("\n== Pesos de clase (potencia de la frecuencia inversa) ==")
R["pesos"] = {}
for pw in (0.0, 0.5, 1.0):
    s = fold_scores("LightGBM", BASEP, FEATS, cw=pw); R["pesos"][pw] = s; P(f"  potencia {pw}: F1 {s['F1_mean']:.4f} logloss {s['LL_mean']:.4f}")

# ---------- 2. tuning ----------
def sub_trips(df, frac, seed=SEED):
    if frac >= 1: return df
    tr = df.trip.unique(); keep = np.random.default_rng(seed).choice(tr, int(len(tr) * frac), replace=False); return df[df.trip.isin(keep)]
SPACE = {
    "Reg. logistica": (1.0, lambda t: {"C": t.suggest_float("C", 1e-4, 10, log=True)}),
    "Random Forest": (0.5, lambda t: {"n": t.suggest_int("n", 100, 250), "depth": t.suggest_int("depth", 8, 30), "leaf": t.suggest_int("leaf", 5, 100), "mf": t.suggest_float("mf", 0.3, 1.0)}),
    "Extra Trees": (0.5, lambda t: {"n": t.suggest_int("n", 100, 250), "depth": t.suggest_int("depth", 8, 30), "leaf": t.suggest_int("leaf", 5, 100), "mf": t.suggest_float("mf", 0.3, 1.0)}),
    "HistGB": (1.0, lambda t: {"lr": t.suggest_float("lr", 0.03, 0.2, log=True), "n": t.suggest_int("n", 100, 400), "leaves": t.suggest_int("leaves", 15, 255), "mcs": t.suggest_int("mcs", 20, 200), "l2": t.suggest_float("l2", 1e-3, 10, log=True)}),
    "LightGBM": (1.0, lambda t: {"lr": t.suggest_float("lr", 0.02, 0.2, log=True), "n": t.suggest_int("n", 100, 450), "leaves": t.suggest_int("leaves", 15, 255), "mcs": t.suggest_int("mcs", 20, 300),
                                 "subsample": t.suggest_float("subsample", 0.5, 1.0), "colsample": t.suggest_float("colsample", 0.4, 1.0), "l2": t.suggest_float("l2", 1e-3, 30, log=True)}),
    "XGBoost": (1.0, lambda t: {"lr": t.suggest_float("lr", 0.03, 0.2, log=True), "n": t.suggest_int("n", 100, 400), "depth": t.suggest_int("depth", 4, 12), "mcw": t.suggest_int("mcw", 1, 100),
                                "subsample": t.suggest_float("subsample", 0.5, 1.0), "colsample": t.suggest_float("colsample", 0.4, 1.0), "l2": t.suggest_float("l2", 1e-3, 30, log=True)}),
    "CatBoost": (0.6, lambda t: {"lr": t.suggest_float("lr", 0.05, 0.3, log=True), "n": t.suggest_int("n", 200, 700), "depth": t.suggest_int("depth", 4, 10), "l2": t.suggest_float("l2", 1, 20)}),
    "MLP": (0.2, lambda t: {"hl": {"a": (128, 64), "b": (64, 32), "c": (256, 128, 64), "d": (64,)}[t.suggest_categorical("arch", ["a", "b", "c", "d"])], "alpha": t.suggest_float("alpha", 1e-6, 1e-2, log=True),
                            "lr": t.suggest_float("lr", 3e-4, 3e-3, log=True), "bs": t.suggest_categorical("bs", [256, 512, 1024]), "epochs": 15}),
}
def tune(name):
    frac, sample = SPACE[name]; t0 = time.time(); trs = {f: sub_trips(FD[f][0], frac) for f in FD}
    def obj(trial):
        p = sample(trial); cw = trial.suggest_categorical("cw", [0.0, 0.5, 1.0]); fs = []
        for f in FD:
            tr = trs[f]; m = build_clf(name, p, FEATS); fit_clf(m, name, XY(tr, FEATS), tr.c.values, class_weights(tr.c.values, cw))
            fs.append(f1_score(VAL[f].c.values, m.predict_proba(XY(VAL[f], FEATS)).argmax(1), average="macro"))
        return -float(np.mean(fs))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=8)); st.optimize(obj, timeout=BUDGET, n_trials=60, gc_after_trial=True)
    bp = dict(st.best_params); cw = bp.pop("cw")
    if name == "MLP": bp = {"hl": {"a": (128, 64), "b": (64, 32), "c": (256, 128, 64), "d": (64,)}[bp.pop("arch")], **bp, "epochs": 15}
    return bp, cw, -st.best_value, len(st.trials), time.time() - t0
TUNED = {}
for name in SPACE:
    bp, cw, bv, nt, el = tune(name); TUNED[name] = {"params": bp, "cw": cw, "val_F1_medio": bv, "n_trials": nt, "tiempo_tuning_s": el, "sub_train_frac": SPACE[name][0]}
    P(f"[tuning] {name:15s} F1 macro validacion {bv:.4f} | {nt} configuraciones en {el:.0f}s | cw={cw} | {bp}")
json.dump(TUNED, open(f"{OUT}/clasificacion_tuning.json", "w"), indent=1, default=str)

# ---------- 3. predicciones OOF de validacion (para escalas, calibracion) ----------
OOF = {}
for name, info in TUNED.items():
    ys, ps = [], []
    for f, (tr, _) in FD.items():
        m = build_clf(name, info["params"], FEATS); fit_clf(m, name, XY(tr, FEATS), tr.c.values, class_weights(tr.c.values, info["cw"])); ps.append(m.predict_proba(XY(VAL[f], FEATS))); ys.append(VAL[f].c.values)
    OOF[name] = (np.concatenate(ys), np.vstack(ps))
SCALES = {n: tune_class_scales(*OOF[n]) for n in OOF}; P("\nEscalas por clase (adelantado, a tiempo, atrasado) ajustadas en validacion:", {n: (np.round(s[0], 2).tolist(), round(s[1], 4)) for n, s in SCALES.items()})

# ---------- 4. EVALUACION FINAL ----------
P("\n===== EVALUACION FINAL EN S4 =====")
tr, te = split(S, *FINAL); sets = {"limpio": te[~te.y_outlier], "completo": te}; ytr = tr.c.values
P(f"train {len(tr):,} | test completo {len(te):,} | limpio {len(sets['limpio']):,} | distribucion limpia {np.round(np.bincount(sets['limpio'].c.values) / len(sets['limpio']), 3).tolist()}")
res = {sn: {} for sn in sets}; proba = {sn: {} for sn in sets}; models = {}; timing = {}
def hist_class(trn, tst):
    k = ["target_pt", "slot", "sunday"]; a, b = trn.copy(), tst.copy()
    for d_ in (a, b): d_["slot"] = (d_.dep_hour // 2).astype(int)
    return b.set_index(k).index.map(a.groupby(k).c.agg(lambda x: np.bincount(x, minlength=3).argmax())).fillna(1).astype(int).values
base_preds = {"Clase mas frecuente": lambda d_: np.full(len(d_), 1), "Persistencia": lambda d_: classify(d_.d_k.values), "Clase historica (punto, franja, dia)": lambda d_: hist_class(tr, d_),
              "Persistencia + delta historico": lambda d_: classify((d_.d_k + d_.hist_delta.fillna(0)).values)}
for n, fn in base_preds.items():
    for sn, d_ in sets.items(): res[sn][n] = clf_metrics(d_.c.values, fn(d_))
for name, info in TUNED.items():
    t0 = time.time(); m = build_clf(name, info["params"], FEATS); fit_clf(m, name, XY(tr, FEATS), ytr, class_weights(ytr, info["cw"])); tf = time.time() - t0
    t1 = time.time(); pr = {sn: m.predict_proba(XY(d_, FEATS)) for sn, d_ in sets.items()}; tp = (time.time() - t1) / (len(te) + len(sets["limpio"])) * 1e6; timing[name] = (tf, tp); models[name] = m
    for sn, d_ in sets.items():
        proba[sn][name] = pr[sn]; res[sn][name] = clf_metrics(d_.c.values, pr[sn].argmax(1), pr[sn])
        res[sn][name + " [escalas val.]"] = clf_metrics(d_.c.values, (pr[sn] * SCALES[name][0]).argmax(1), pr[sn])
    P(f"  {name:15s} entrenado {tf:.1f}s | inferencia {tp:.1f} us/muestra | F1 macro limpio {res['limpio'][name]['F1_macro']:.4f} | con escalas {res['limpio'][name + ' [escalas val.]']['F1_macro']:.4f}")
# umbrales sobre el regresor
regm = joblib.load(f"{DATA}/modelos_reg.joblib"); RFIN = json.load(open(f"{OUT}/regresion_final.json")); rbest = RFIN["mejor"]; rfe = RFIN["variables"]
for sn, d_ in sets.items():
    pr_ = regm[rbest].predict(d_); res[sn][f"Umbrales sobre regresor ({rbest})"] = clf_metrics(d_.c.values, classify(pr_))
# ordinal acumulativo: P(d>-60) y P(d>300) con LightGBM
bp = TUNED["LightGBM"]["params"]; cw = TUNED["LightGBM"]["cw"]
ordm = []
for thr_cls in (0, 1):        # modelo 0: y>=1 (no adelantado); modelo 1: y>=2 (atrasado)
    yb = (ytr > thr_cls).astype(int); w = np.where(yb == 1, 1.0, 1.0)
    mm = lgb.LGBMClassifier(n_estimators=bp.get("n", 300), learning_rate=bp.get("lr", 0.06), num_leaves=bp.get("leaves", 63), min_child_samples=bp.get("mcs", 50), subsample=bp.get("subsample", .8), subsample_freq=1,
                            colsample_bytree=bp.get("colsample", .8), reg_lambda=bp.get("l2", 1.0), n_jobs=10, random_state=SEED, verbose=-1).fit(XY(tr, FEATS), yb); ordm.append(mm)
for sn, d_ in sets.items():
    p_ge1, p_ge2 = ordm[0].predict_proba(XY(d_, FEATS))[:, 1], ordm[1].predict_proba(XY(d_, FEATS))[:, 1]; p_ge2 = np.minimum(p_ge2, p_ge1)
    po = np.column_stack([1 - p_ge1, p_ge1 - p_ge2, p_ge2]); proba[sn]["Ordinal acumulativo (LightGBM)"] = po
    res[sn]["Ordinal acumulativo (LightGBM)"] = clf_metrics(d_.c.values, po.argmax(1), po)
tabs = {sn: pd.DataFrame(res[sn]).T.sort_values("F1_macro", ascending=False) for sn in sets}
for sn in sets:
    P(f"\n--- Test {sn} ---"); cols = ["F1_macro", "Exact_balanceada", "Kappa", "MCC", "Recall_atras", "Prec_atras", "Recall_adel", "LogLoss", "PR_AUC_atras", "ECE_atras"]; P(tabs[sn][[c for c in cols if c in tabs[sn]]].round(4).to_string())
cand = [n for n in TUNED]; best = max(cand, key=lambda n: res["limpio"][n]["F1_macro"]); P("\nMEJOR CLASIFICADOR DIRECTO (F1 macro limpio, argmax):", best)

# ---------- 5. calibracion y decision por costos (ajustadas en validacion, evaluadas en S4) ----------
P("\n===== Calibracion y decision por costos =====")
yv, pv = OOF[best]; T = fit_temperature(yv, pv); iso = IsoCalibrator().fit(yv, pv); d_ = sets["limpio"]; yt = d_.c.values; p0 = proba["limpio"][best]
cal = {"sin calibrar": p0, f"temperatura (T={T:.2f})": apply_temperature(p0, T), "isotonica": iso.transform(p0)}
calres = {}
for k_, pp in cal.items():
    calres[k_] = {"LogLoss": float(log_loss(yt, np.clip(pp, 1e-6, 1), labels=[0, 1, 2])), "Brier": float(np.mean(np.sum((pp - np.eye(3)[yt]) ** 2, 1))), "ECE_atras": ece(yt == 2, pp[:, 2]), "ECE_adel": ece(yt == 0, pp[:, 0]), "F1_macro_argmax": float(f1_score(yt, pp.argmax(1), average="macro"))}
    P(f"  {k_:24s} {calres[k_]}")
# fiabilidad para la figura
rel = {}
for k_, pp in cal.items():
    edges = np.linspace(0, 1, 11); idx = np.clip(np.digitize(pp[:, 2], edges[1:-1]), 0, 9); rel[k_] = [(float(pp[idx == b, 2].mean()), float((yt[idx == b] == 2).mean()), int((idx == b).sum())) for b in range(10) if (idx == b).any()]
costres = {}
pc = cal["isotonica"] if calres["isotonica"]["LogLoss"] < calres[f"temperatura (T={T:.2f})"]["LogLoss"] else cal[f"temperatura (T={T:.2f})"]
P("  decision por costos (probabilidades calibradas elegidas por logloss), costo medio por muestra; costos: perder un atraso = r, falsa alarma = 1, adelanto no detectado = 2")
for r_ in (2, 5, 10):
    C = cost_matrix(c_miss_late=r_); row = {"argmax sin calibrar": expected_cost(yt, p0.argmax(1), C), "argmax calibrado": expected_cost(yt, pc.argmax(1), C), "Bayes (min. costo esperado)": expected_cost(yt, bayes_decision(pc, C), C),
                                          "siempre 'a tiempo'": expected_cost(yt, np.ones(len(yt), int), C)}
    pb = bayes_decision(pc, C); row["recall_atras_bayes"] = float(((pb == 2) & (yt == 2)).sum() / (yt == 2).sum()); row["prec_atras_bayes"] = float(((pb == 2) & (yt == 2)).sum() / max((pb == 2).sum(), 1)); costres[r_] = row; P(f"   r={r_}: {({k_: round(v_, 3) for k_, v_ in row.items()})}")

# ---------- 6. estadistica por dias (F1 macro) y desgloses ----------
def cm_by_day(dates, y, p):
    dts = pd.to_datetime(dates); out = []
    for dd in np.unique(dts):
        m = dts == dd; out.append(confusion_matrix(y[m], p[m], labels=[0, 1, 2]))
    return np.array(out)
def f1m(cm):
    tp = np.diag(cm); pr = tp / np.maximum(cm.sum(0), 1); rc = tp / np.maximum(cm.sum(1), 1); return float(np.mean(2 * pr * rc / np.maximum(pr + rc, 1e-9)))
preds_for = {n: proba["limpio"][n].argmax(1) for n in cand}; preds_for["Ordinal acumulativo (LightGBM)"] = proba["limpio"]["Ordinal acumulativo (LightGBM)"].argmax(1)
cms = {n: cm_by_day(d_.date.values, yt, p) for n, p in preds_for.items()}; rng = np.random.default_rng(SEED); nd = len(next(iter(cms.values()))); idx = rng.integers(0, nd, (3000, nd))
bs = {n: np.array([f1m(c[i].sum(0)) for i in idx]) for n, c in cms.items()}; ic = {n: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for n, v in bs.items()}
pvals = {n: float(max(2 * min((bs[best] - bs[n] <= 0).mean(), (bs[best] - bs[n] >= 0).mean()), 1 / 3000)) for n in bs if n != best}; padj = holm(pvals)
P("\nIC 95% del F1 macro (bootstrap por dias):", {n: [round(x, 4) for x in v] for n, v in ic.items()}); P("Diferencia vs mejor (p, p_Holm):", {n: (round(pvals[n], 4), round(padj[n], 4)) for n in pvals})
pb_ = proba["limpio"][best].argmax(1); dd = d_.assign(ok=(pb_ == yt), late=(yt == 2), predlate=(pb_ == 2))
brk = {"horizonte": {int(h): round(float(f1_score(yt[d_.h.values == h], pb_[d_.h.values == h], average="macro")), 3) for h in sorted(d_.h.unique())}}
cmn = confusion_matrix(yt, pb_, labels=[0, 1, 2], normalize="true"); P("Matriz de confusion (por fila) del mejor:", np.round(cmn, 3).tolist())

out = {"variables": FEATS, "tuning": TUNED, "escalas": {n: [list(map(float, s[0])), float(s[1])] for n, s in SCALES.items()}, "tablas": {sn: tabs[sn].reset_index().rename(columns={"index": "Modelo"}).to_dict("records") for sn in tabs},
       "mejor": best, "calibracion": calres, "fiabilidad": rel, "costos": {str(k_): v_ for k_, v_ in costres.items()}, "ic_f1": ic, "p_vs_mejor": pvals, "p_holm": padj, "confusion_mejor": cmn.tolist(),
       "tiempos": {n: list(map(float, v)) for n, v in timing.items()}, "temperatura": T, "pesos": {str(k_): v_ for k_, v_ in R["pesos"].items()}, "variables_eval": R["variables"], "horizonte_f1": brk["horizonte"]}
json.dump(out, open(f"{OUT}/clasificacion_final.json", "w"), indent=1, default=str)
joblib.dump({"models": models, "best": best, "iso": iso, "T": T, "feats": FEATS, "scales": SCALES}, f"{DATA}/modelos_clf.joblib")
pd.DataFrame({"trip": d_.trip.values, "k": d_.k.values, "h": d_.h.values, "date": d_.date.values, "y": d_.y.values, "c": yt, "p_adel": pc[:, 0], "p_atiempo": pc[:, 1], "p_atras": pc[:, 2], "pred": pb_}).to_parquet(f"{DATA}/pred_test_clf.parquet")
P("CLASIFICACION OK")
