"""Exporta a app/public/data las predicciones PRECALCULADAS de los modelos finales para la semana de prueba (S4), la ruta, los regimenes y los metadatos.
Las predicciones de cada muestra (vuelta, k, h) usan solo informacion disponible en el instante del paso por k (verificado por 05_split_y_chequeos.py).
Salida: meta.json, route.json, regimes.json y day-<fecha>.json (uno por dia de S4)."""
import _bootstrap  # noqa: F401  (agrega src/ al path)
import json, os, joblib, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
from puntualidad.config import *
from puntualidad.splits import FINAL, split
from puntualidad.modelos import XY
from puntualidad.modelos_clf import apply_temperature, CL
warnings.filterwarnings("ignore")
APP = os.path.join(APP_ROOT, "public", "data"); os.makedirs(APP, exist_ok=True)

S = pd.read_parquet(f"{DATA}/samples_reg.parquet"); trips = pd.read_parquet(f"{DATA}/trips.parquet"); A = dict(np.load(f"{DATA}/arrays.npz"))
RT = json.load(open(f"{OUT}/regresion_tuning.json")); RFIN = json.load(open(f"{OUT}/regresion_final.json")); CF = json.load(open(f"{OUT}/clasificacion_final.json")); CL_ = json.load(open(f"{OUT}/clustering.json"))
models = joblib.load(f"{DATA}/modelos_reg.joblib"); reg = models[RFIN["mejor"]]; clf = joblib.load(f"{DATA}/modelos_clf.joblib")
tr, te = split(S, *FINAL); te = te[~te.y_outlier].reset_index(drop=True)

# ---- regresion + intervalos CQR (mismo procedimiento que 07_regresion_fase2.py: cuantiles con S1-S2, calibracion en S3) ----
feats = reg.feats; qp = {k: v for k, v in RT["LightGBM"]["params"].items() if k not in ("objective", "alpha")}
def qfit(trn, q): return lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=qp.get("n", 500), learning_rate=qp.get("lr", 0.05), num_leaves=qp.get("leaves", 63), min_child_samples=qp.get("mcs", 50),
                                           subsample=qp.get("subsample", 0.8), subsample_freq=1, colsample_bytree=qp.get("colsample", 0.8), reg_lambda=qp.get("l2", 1.0), n_jobs=10, random_state=SEED, verbose=-1).fit(XY(trn, feats), trn.y.values)
tr12, va3 = split(S, ["S1", "S2"], ["S3"]); va3 = va3[~va3.y_outlier]
lo_m, hi_m = qfit(tr12, 0.05), qfit(tr12, 0.95); sc = np.maximum(lo_m.predict(XY(va3, feats)) - va3.y.values, va3.y.values - hi_m.predict(XY(va3, feats)))
qhat = float(np.quantile(sc, np.ceil((len(sc) + 1) * 0.9) / len(sc)))
te["yhat"] = reg.predict(te); te["lo"] = lo_m.predict(XY(te, feats)) - qhat; te["hi"] = hi_m.predict(XY(te, feats)) + qhat
te["lo"] = np.minimum(te.lo, te.yhat); te["hi"] = np.maximum(te.hi, te.yhat)
# ---- clasificacion calibrada ----
cf = clf["feats"]; best = clf["best"]; pr = clf["models"][best].predict_proba(XY(te, cf)); cal = CF["calibracion"]; tkey = [k for k in cal if k.startswith("temperatura")][0]
P_ = clf["iso"].transform(pr) if cal["isotonica"]["LogLoss"] < cal[tkey]["LogLoss"] else apply_temperature(pr, clf["T"])
te["p0"], te["p1"], te["p2"] = P_[:, 0], P_[:, 1], P_[:, 2]
te["hist"] = te.hist_d_j

# ---- ruta ----
loc = pd.read_csv(f"{DATA}/puntos_control.csv", index_col=0)
stations = [{"k": int(k), "lat": float(r.lat), "lon": float(r.lon), "sched_offset_min": float(r.hora_prog_offset_min)} for k, r in loc.iterrows()]
pg = pd.read_parquet(f"{DATA}/pings_seg_cong.parquet"); good = pg[pg.trip >= 0]
cnt = good.groupby("trip").seg.nunique(); rep = cnt[cnt == 17].index; sizes = good[good.trip.isin(rep)].groupby("trip").size(); ref = int(sizes.sort_values().index[len(sizes) // 2])
rp = good[good.trip == ref].sort_values("sec"); step = max(1, len(rp) // 700)
polyline = [[round(float(a), 5), round(float(b), 5)] for a, b in zip(rp.latitude.values[::step], rp.longitude.values[::step])]
segs = []
for k in range(17):
    s_ = rp[rp.seg == k]; segs.append([[round(float(a), 5), round(float(b), 5)] for a, b in zip(s_.latitude.values, s_.longitude.values)] or [[stations[k]["lat"], stations[k]["lon"]], [stations[k + 1]["lat"], stations[k + 1]["lon"]]])
# unir el final de cada tramo con el inicio del siguiente para que la linea sea continua
for k in range(16): segs[k].append(segs[k + 1][0])
json.dump({"stations": stations, "polyline": polyline, "segments": segs}, open(f"{APP}/route.json", "w"))

# ---- regimenes ----
ct = pd.read_parquet(f"{DATA}/cong_tabla.parquet"); ct = ct[ct.n >= 50]
hi = [[[None] * 3 for _ in range(24)] for _ in range(17)]; rk = [[[None] * 3 for _ in range(24)] for _ in range(17)]
for r in ct.itertuples(): hi[int(r.seg)][int(r.hour)][int(r.dt)] = round(float(r.hi), 3); rk[int(r.seg)][int(r.hour)][int(r.dt)] = round(float(r.rank), 3)
json.dump({"frac_congestionado": hi, "rango": rk}, open(f"{APP}/regimes.json", "w"))

# ---- dias de S4 ----
ptr = pg[(pg.trip >= 0) & pg.in_service].copy(); ptr["t"] = ptr.sec
tmap = trips.set_index("trip"); days = sorted(te.date.dt.strftime("%Y-%m-%d").unique()); thr = 1.0 / (1.0 + 5.0)    # umbral de alerta con costo 5:1 (perder atraso vs falsa alarma)
for dstr in days:
    tt = te[te.date == dstr]; out = []
    for tid, g in tt.groupby("trip"):
        row = tmap.loc[tid]; sched = A["sched"][tid]; real = A["real"][tid]
        pp = ptr[ptr.trip == tid].sort_values("t"); pp = pp.iloc[::2]
        fcs = []
        for k, gk in g.groupby("k"):
            gk = gk.sort_values("h")
            fcs.append({"k": int(k), "t": int(real[k]), "targets": [{"j": int(r.target_pt), "yhat": round(float(r.yhat)), "lo": round(float(r.lo)), "hi": round(float(r.hi)), "p": [round(float(r.p0), 3), round(float(r.p1), 3), round(float(r.p2), 3)],
                                                                 "persist": round(float(r.d_k)), "hist": None if np.isnan(r.hist) else round(float(r.hist))} for r in gk.itertuples()]})
        out.append({"id": int(tid), "vid": int(row.vid), "lap": int(row.lap), "sched": [int(x) for x in sched], "real": [None if np.isnan(x) else int(x) for x in real],
                    "pings": [[int(a), round(float(b), 5), round(float(c), 5), int(d)] for a, b, c, d in zip(pp.t.values, pp.latitude.values, pp.longitude.values, pp.speed.values)], "forecasts": fcs})
    dw = pd.Timestamp(dstr).dayofweek; json.dump({"date": dstr, "daytype": 2 if dw == 6 else 1 if dw == 5 else 0, "trips": out}, open(f"{APP}/day-{dstr}.json", "w"), separators=(",", ":"))
    print(dstr, len(out), "vueltas", round(os.path.getsize(f"{APP}/day-{dstr}.json") / 1e6, 2), "MB")

mt = RFIN["tablas"]["limpio"]; mae = {r["Modelo"]: r["MAE"] for r in mt}; f1m = {r["Modelo"]: r["F1_macro"] for r in CF["tablas"]["limpio"]}
meta = {"generado": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "modelo_regresion": RFIN["mejor"], "modelo_clasificacion": best, "variables_regresion": len(feats), "k_regimenes": int(CL_["k_sel"]),
        "nombres_regimenes": ["congestionado", "intermedio-lento", "intermedio-fluido", "fluido"][: int(CL_["k_sel"])], "umbral_adelantado_s": EARLY, "umbral_atraso_s": LATE, "umbral_alerta_p": round(thr, 3), "dias": days,
        "metricas_test": {"mae_modelo": mae[RFIN["mejor"]], "mae_persistencia": mae.get("Persistencia", float("nan")), "mae_historica": mae.get("Media historica (E2)", float("nan")), "f1_macro": f1m.get(best, float("nan"))}}
json.dump(meta, open(f"{APP}/meta.json", "w"), indent=1); print("EXPORTACION OK ->", APP)
