"""Tarea A, fase 2: ajuste de hiperparametros (Optuna, <= 9 min por modelo, folds F1 y F2) y evaluacion FINAL unica en S4 (test limpio y completo).
Incluye: estadistica por dias, intervalos por cuantiles (con conformalizacion), analisis por segmento, tiempos de entrenamiento e inferencia."""
import _bootstrap  # noqa: F401  (agrega src/ al path)
import json, time, sys
import numpy as np, pandas as pd, optuna
from puntualidad.config import *
from puntualidad.splits import FOLDS, FINAL, split
from puntualidad.modelos import *
optuna.logging.set_verbosity(optuna.logging.WARNING)

S = pd.read_parquet(f"{DATA}/samples.parquet")
F1 = json.load(open(f"{OUT}/regresion_fase1.json")); FEATS = F1["variables_finales"]; BEST_LOSS = F1["mejor_perdida"]
FD = {n: split(S, a, b) for n, (a, b) in FOLDS.items()}; VAL = {n: v[~v.y_outlier] for n, (t, v) in FD.items()}
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else BUDGET_S                       # segundos por modelo
log = open(f"{OUT}/regresion_fase2.log", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
P("variables finales:", len(FEATS), FEATS, "| perdida base:", BEST_LOSS, "| presupuesto por modelo (s):", BUDGET)
LOSS_LGB = {"L2 (MSE)": "regression", "L1 (MAE)": "regression_l1", "Huber a=60": "huber", "Huber a=150": "huber", "Fair": "fair"}

def sub_trips(df, frac, seed=SEED):
    if frac >= 1: return df
    tr = df.trip.unique(); keep = np.random.default_rng(seed).choice(tr, int(len(tr) * frac), replace=False); return df[df.trip.isin(keep)]

SPACE = {
    "Ridge": (1.0, lambda t: {"alpha": t.suggest_float("alpha", 1e-2, 1e4, log=True)}),
    "Random Forest": (0.5, lambda t: {"n": t.suggest_int("n", 100, 250), "depth": t.suggest_int("depth", 8, 30), "leaf": t.suggest_int("leaf", 5, 100), "mf": t.suggest_float("mf", 0.3, 1.0)}),
    "Extra Trees": (0.5, lambda t: {"n": t.suggest_int("n", 100, 250), "depth": t.suggest_int("depth", 8, 30), "leaf": t.suggest_int("leaf", 5, 100), "mf": t.suggest_float("mf", 0.3, 1.0)}),
    "HistGB": (1.0, lambda t: {"loss": t.suggest_categorical("loss", ["squared_error", "absolute_error"]), "lr": t.suggest_float("lr", 0.02, 0.2, log=True), "n": t.suggest_int("n", 200, 700), "leaves": t.suggest_int("leaves", 15, 255),
                               "mcs": t.suggest_int("mcs", 20, 200), "l2": t.suggest_float("l2", 1e-3, 10, log=True)}),
    "LightGBM": (1.0, lambda t: {"objective": t.suggest_categorical("objective", ["regression", "regression_l1", "huber"]), "alpha": t.suggest_float("alpha", 40, 200), "lr": t.suggest_float("lr", 0.01, 0.15, log=True), "n": t.suggest_int("n", 200, 800),
                                 "leaves": t.suggest_int("leaves", 15, 255), "mcs": t.suggest_int("mcs", 20, 300), "subsample": t.suggest_float("subsample", 0.5, 1.0), "colsample": t.suggest_float("colsample", 0.4, 1.0),
                                 "l2": t.suggest_float("l2", 1e-3, 30, log=True), "l1": t.suggest_float("l1", 1e-3, 5, log=True)}),
    "XGBoost": (1.0, lambda t: {"objective": t.suggest_categorical("objective", ["reg:squarederror", "reg:absoluteerror", "reg:pseudohubererror"]), "lr": t.suggest_float("lr", 0.02, 0.15, log=True), "n": t.suggest_int("n", 200, 700),
                                "depth": t.suggest_int("depth", 4, 12), "mcw": t.suggest_int("mcw", 1, 100), "subsample": t.suggest_float("subsample", 0.5, 1.0), "colsample": t.suggest_float("colsample", 0.4, 1.0), "l2": t.suggest_float("l2", 1e-3, 30, log=True)}),
    "CatBoost": (0.6, lambda t: {"loss": t.suggest_categorical("loss", ["RMSE", "MAE", "Huber:delta=100"]), "lr": t.suggest_float("lr", 0.03, 0.2, log=True), "n": t.suggest_int("n", 300, 900), "depth": t.suggest_int("depth", 4, 10), "l2": t.suggest_float("l2", 1, 20)}),
    "MLP": (0.2, lambda t: {"hl": {"a": (128, 64), "b": (64, 32), "c": (256, 128, 64), "d": (64,)}[t.suggest_categorical("arch", ["a", "b", "c", "d"])], "alpha": t.suggest_float("alpha", 1e-6, 1e-2, log=True),
                            "lr": t.suggest_float("lr", 3e-4, 3e-3, log=True), "bs": t.suggest_categorical("bs", [256, 512, 1024]), "epochs": 15}),
}

def tune(name):
    frac, sample = SPACE[name]; t0 = time.time(); trials = []
    tr_sub = {f: sub_trips(FD[f][0], frac) for f in FD}
    def obj(trial):
        p = sample(trial); tt = trial.suggest_categorical("tt", TT_TUNE); maes = []
        for f in FD:
            m = Shifted(name, p, FEATS, tt).fit(tr_sub[f]); maes.append(np.mean(np.abs(m.predict(VAL[f]) - VAL[f].y.values)))
        return float(np.mean(maes))
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=8))
    st.optimize(obj, timeout=BUDGET, n_trials=60, gc_after_trial=True)
    bp = dict(st.best_params); tt = bp.pop("tt")
    if name == "MLP": bp = {"hl": {"a": (128, 64), "b": (64, 32), "c": (256, 128, 64), "d": (64,)}[bp.pop("arch")], **bp, "epochs": 15}
    return bp, tt, st.best_value, len(st.trials), time.time() - t0

TUNED = {}
for name in ["Ridge", "Random Forest", "Extra Trees", "HistGB", "LightGBM", "XGBoost", "CatBoost", "MLP"]:
    bp, tt, bv, nt, el = tune(name); TUNED[name] = {"params": bp, "tt": tt, "val_MAE_medio": bv, "n_trials": nt, "tiempo_tuning_s": el, "sub_train_frac": SPACE[name][0]}
    P(f"[tuning] {name:14s} mejor MAE validacion {bv:.2f} | {nt} configuraciones en {el:.0f}s | | objetivo={tt} | {bp}")
json.dump(TUNED, open(f"{OUT}/regresion_tuning.json", "w"), indent=1, default=str)

# ================= EVALUACION FINAL (S4, una sola vez) =================
P("\n===== EVALUACION FINAL EN S4 =====")
tr, te = split(S, *FINAL); sets = {"limpio": te[~te.y_outlier], "completo": te}
P(f"train {len(tr):,} (S1-S3, sin atipicos) | test completo {len(te):,} | test limpio {len(sets['limpio']):,} | atipicos {int(te.y_outlier.sum())}")
preds = {k: {} for k in sets}; rows = []; models = {}
# baselines (ajustados con S1-S3)
def hist_e2(trn, tst):
    k = ["target_pt", "slot", "sunday"]; a, b = trn.copy(), tst.copy()
    for d_ in (a, b): d_["slot"] = (d_.dep_hour // 2).astype(int)
    m = a.groupby(k).y.mean(); return b.set_index(k).index.map(m).fillna(a.y.mean()).values
for sn, d_ in sets.items():
    preds[sn]["Media historica (E2)"] = hist_e2(tr, d_); preds[sn]["Persistencia"] = d_.d_k.values
    preds[sn]["Persistencia + delta historico"] = (d_.d_k + d_.hist_delta.fillna(0)).values
    preds[sn]["Ultimo retraso conocido en destino"] = d_.last_d_target.fillna(d_.hist_d_j).fillna(d_.d_k).values
tim = {n: (0.0, 0.0) for n in preds["limpio"]}
for name, info in TUNED.items():
    t0 = time.time(); m = Shifted(name, info["params"], FEATS, info["tt"]).fit(tr); tfit = time.time() - t0
    t1 = time.time(); pr = {sn: m.predict(d_) for sn, d_ in sets.items()}; tpred = (time.time() - t1) / (len(te) + len(sets["limpio"]))
    for sn in sets: preds[sn][name] = pr[sn]
    tim[name] = (tfit, tpred * 1e6); models[name] = m; P(f"  {name:14s} entrenado en {tfit:.1f}s | inferencia {tpred*1e6:.1f} us/muestra | MAE limpio {np.mean(np.abs(pr['limpio'] - sets['limpio'].y.values)):.1f}")
tabs = {}
for sn, d_ in sets.items():
    tb = []
    for n, p in preds[sn].items():
        mt = reg_metrics(d_.y.values, p); sums, cnts = day_table(d_.date.values, np.abs(d_.y.values - p)); bs = day_bootstrap(sums, cnts)
        tb.append({"Modelo": n, **mt, "IC95_MAE_dias": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "t_entren_s": tim[n][0], "t_pred_us": tim[n][1]})
    tabs[sn] = pd.DataFrame(tb).sort_values("MAE").reset_index(drop=True)
    P(f"\n--- Test {sn} (n={len(d_):,}) ---"); P(tabs[sn][["Modelo", "MAE", "RMSE", "R2", "MedAE", "Sesgo", "p60", "p120", "IC95_MAE_dias", "t_entren_s", "t_pred_us"]].round(2).to_string())
best = tabs["limpio"].Modelo.iloc[0]; P("\nMEJOR MODELO (test limpio):", best)
# comparaciones pareadas vs mejor (bootstrap por dias + Holm)
d_ = sets["limpio"]; sb, cb = day_table(d_.date.values, np.abs(d_.y.values - preds["limpio"][best])); comps = {}
for n in preds["limpio"]:
    if n == best: continue
    sa, _ = day_table(d_.date.values, np.abs(d_.y.values - preds["limpio"][n])); comps[n] = paired_day_bootstrap(sa, sb, cb)
adj = holm({n: c[3] for n, c in comps.items()})
P("\nDiferencia de MAE (modelo - mejor), IC95 por dias, p y p ajustado (Holm):")
for n, c in comps.items(): P(f"  {n:36s} {c[0]:+7.1f}  [{c[1]:+.1f}, {c[2]:+.1f}]  p={c[3]:.4f}  p_holm={adj[n]:.4f}")
# desgloses del mejor
p = preds["limpio"][best]; dd = d_.assign(err=np.abs(d_.y.values - p), pred=p)
brk = {"horizonte": dd.groupby("h").err.mean(), "punto_objetivo": dd.groupby("target_pt").err.mean(), "franja_salida_h": dd.groupby(dd.dep_hour.astype(int) // 2 * 2).err.mean(),
       "dia_semana": dd.groupby("dow").err.mean(), "vehiculo": dd.groupby("vid").err.mean(), "n_vuelta": dd.groupby("lap").err.mean()}
for k_, v_ in brk.items(): P(f"MAE por {k_}:", v_.round(0).to_dict() if len(v_) < 30 else f"min {v_.min():.0f} / mediana {v_.median():.0f} / max {v_.max():.0f}")
# tramo del punto objetivo (agrupado) y errores por MAE(h) para todos los modelos
mae_h = {n: pd.Series(np.abs(d_.y.values - pp)).groupby(d_.h.values).mean().round(1).to_dict() for n, pp in preds["limpio"].items()}

# ================= intervalos por cuantiles (LightGBM) con conformalizacion =================
P("\n===== Intervalos de prediccion (cuantiles 5 % y 95 %, nominal 90 %) =====")
best_lgb = TUNED["LightGBM"]["params"]; qp = {k_: v_ for k_, v_ in best_lgb.items() if k_ not in ("objective", "alpha")}
def qfit(trn, q): return lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=qp.get("n", 500), learning_rate=qp.get("lr", 0.05), num_leaves=qp.get("leaves", 63), min_child_samples=qp.get("mcs", 50),
                                           subsample=qp.get("subsample", 0.8), subsample_freq=1, colsample_bytree=qp.get("colsample", 0.8), reg_lambda=qp.get("l2", 1.0), n_jobs=NJ, random_state=SEED, verbose=-1).fit(XY(trn, FEATS), trn.y.values)
# (a) cuantiles crudos, entrenados con S1-S3
lo_m, hi_m = qfit(tr, 0.05), qfit(tr, 0.95); lo, hi = lo_m.predict(XY(d_, FEATS)), hi_m.predict(XY(d_, FEATS)); y = d_.y.values
cov_raw = float(np.mean((y >= lo) & (y <= hi))); P(f"  cuantiles crudos: cobertura {cov_raw*100:.1f}% | ancho medio {np.mean(hi-lo):.0f}s")
# (b) CQR: entrenar con S1-S2, calibrar con S3, aplicar a S4 (no se usa S4 para calibrar)
tr12, va3 = split(S, ["S1", "S2"], ["S3"]); va3 = va3[~va3.y_outlier]
lo2, hi2 = qfit(tr12, 0.05), qfit(tr12, 0.95); sc = np.maximum(lo2.predict(XY(va3, FEATS)) - va3.y.values, va3.y.values - hi2.predict(XY(va3, FEATS)))
qhat = float(np.quantile(sc, np.ceil((len(sc) + 1) * 0.9) / len(sc))); lo_c, hi_c = lo2.predict(XY(d_, FEATS)) - qhat, hi2.predict(XY(d_, FEATS)) + qhat
cov_cqr = float(np.mean((y >= lo_c) & (y <= hi_c))); P(f"  CQR (calibrado en S3): cobertura {cov_cqr*100:.1f}% | ancho medio {np.mean(hi_c-lo_c):.0f}s | ajuste q={qhat:.1f}s")
cov_h = {int(h): float(np.mean(((y >= lo_c) & (y <= hi_c))[d_.h.values == h])) for h in [1, 4, 8, 12, 17]}; P("  cobertura CQR por horizonte:", {k_: round(v_, 3) for k_, v_ in cov_h.items()})
P("  cobertura por punto objetivo:", {int(j): round(float(np.mean(((y >= lo_c) & (y <= hi_c))[d_.target_pt.values == j])), 2) for j in range(2, 18, 3)})

# ================= guardado =================
out = {"tuning": TUNED, "tablas": {sn: tabs[sn].to_dict("records") for sn in tabs}, "mejor": best, "comparaciones_vs_mejor": {n: {"dif": c[0], "ic": [c[1], c[2]], "p": c[3], "p_holm": adj[n]} for n, c in comps.items()},
       "mae_horizonte": mae_h, "desgloses": {k_: v_.round(1).to_dict() for k_, v_ in brk.items()}, "cuantiles": {"cobertura_cruda": cov_raw, "cobertura_cqr": cov_cqr, "ancho_cqr": float(np.mean(hi_c - lo_c)), "qhat": qhat, "cobertura_cqr_por_h": cov_h},
       "variables": FEATS, "n_train": len(tr), "n_test_limpio": len(sets["limpio"]), "n_test_completo": len(te)}
json.dump(out, open(f"{OUT}/regresion_final.json", "w"), indent=1, default=str)
pd.concat([d_[["trip", "k", "h", "date", "y", "target_pt", "d_k"]].reset_index(drop=True).assign(**{n: preds["limpio"][n] for n in preds["limpio"]}, lo=lo_c, hi=hi_c)]).to_parquet(f"{DATA}/pred_test_reg.parquet")
import joblib; joblib.dump(models[best], f"{DATA}/modelo_reg_{best.replace(' ', '_')}.joblib"); joblib.dump(models, f"{DATA}/modelos_reg.joblib")
P("FASE 2 OK")
