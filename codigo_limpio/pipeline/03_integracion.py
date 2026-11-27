"""Integracion Times + Monitoring (OE1): ubica los 18 puntos de control, asigna cada ping GPS a un tramo de una vuelta
y construye la tabla vuelta x tramo. Tambien produce el EDA integrado (mapa, velocidad por tramo/hora, relacion con el retraso)."""
import _bootstrap  # noqa: F401  (agrega src/ al path)
import io, json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from puntualidad.config import *
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
buf = io.StringIO()
def P(*a):
    print(*a); print(*a, file=buf)

trips = pd.read_parquet(f"{DATA}/trips.parquet"); A = np.load(f"{DATA}/arrays.npz")
sched, real, d_cln = A["sched"], A["real"], A["d_cln"]; n = len(trips)
pg = pd.read_parquet(f"{DATA}/pings.parquet")
D0 = pd.Timestamp("2025-01-01")
pg["day"] = (pg.date - D0).dt.days.astype(np.int64)
pg["key"] = pg.vid.astype(np.int64) * 10**9 + pg.day * 10**6 + pg.sec
pg = pg.sort_values("key").reset_index(drop=True)
keys = pg.key.values
trips["day"] = (trips.date - D0).dt.days.astype(np.int64)

# ---- 1. ubicar los 18 puntos de control: ping mas cercano en el tiempo a cada paso observado ----
rows = []
for k in range(K):
    ok = ~np.isnan(real[:, k]) & ~np.isnan(d_cln[:, k])
    ii = np.where(ok)[0]
    q = trips.vid.values[ii].astype(np.int64) * 10**9 + trips.day.values[ii] * 10**6 + real[ii, k].astype(np.int64)
    p = np.searchsorted(keys, q); p = np.clip(p, 1, len(keys) - 1)
    pick = np.where(np.abs(keys[p] - q) < np.abs(keys[p - 1] - q), p, p - 1)
    dtm = np.abs(keys[pick] - q)
    good = dtm <= 30
    r = pg.iloc[pick[good]]
    rows.append(pd.DataFrame({"k": k, "lat": r.latitude.values, "lon": r.longitude.values, "spd": r.speed.values, "brg": r.bearing.values}))
cp = pd.concat(rows)
loc = cp.groupby("k").agg(lat=("lat", "median"), lon=("lon", "median"), velocidad_mediana=("spd", "median"), rumbo_mediano=("brg", "median"), n_pasos=("lat", "size"))
loc["dispersion_m"] = [np.median(haversine(g.lat.values, g.lon.values, loc.lat[k], loc.lon[k])) for k, g in cp.groupby("k")]
loc["hora_prog_offset_min"] = (np.median(sched, axis=0) - np.median(sched[:, 0])) / 60
loc["dist_al_anterior_m"] = [np.nan] + [haversine(loc.lat[k - 1], loc.lon[k - 1], loc.lat[k], loc.lon[k]) for k in range(1, K)]
loc["maps"] = [f"https://www.google.com/maps?q={a:.6f},{b:.6f}" for a, b in zip(loc.lat, loc.lon)]
loc.round(6).to_csv(f"{DATA}/puntos_control.csv"); loc.round(6).to_csv(f"{OUT}/puntos_control.csv")
P("=== Puntos de control (mediana de posiciones de pasos emparejados <=30 s) ===")
P(loc.drop(columns="maps").round(5).to_string())

# ---- 2. asignar pings a tramos de cada vuelta (tiempo entre pasos consecutivos; pasos faltantes interpolados) ----
filled = np.zeros_like(sched, dtype=float); imputed = np.isnan(d_cln)
for i in range(n):
    di = d_cln[i]; ok = ~np.isnan(di)
    dd = np.interp(np.arange(K), np.where(ok)[0], di[ok])
    filled[i] = np.maximum.accumulate(sched[i] + dd)
seg = np.full(len(pg), -1, np.int16); trip = np.full(len(pg), -1, np.int32); seg_interp = np.zeros(len(pg), bool)
for i in range(n):
    lo_k = trips.vid.values[i] * 10**9 + trips.day.values[i] * 10**6
    a, b = np.searchsorted(keys, [lo_k, lo_k + 10**6])
    secs = keys[a:b] - lo_k
    if len(secs) == 0: continue
    pos = np.searchsorted(secs, filled[i], side="left")
    for k in range(K - 1):
        s0, s1 = a + pos[k], a + pos[k + 1]
        if s1 > s0:
            seg[s0:s1] = k; trip[s0:s1] = i; seg_interp[s0:s1] = imputed[i, k] or imputed[i, k + 1]
pg["seg"] = seg; pg["trip"] = trip; pg["seg_interp"] = seg_interp
P(f"\npings asignados a un tramo de vuelta: {(seg >= 0).mean()*100:.1f}% (de ellos con extremo de tramo interpolado: {seg_interp[seg >= 0].mean()*100:.1f}%)")
P("pings sin tramo: lap=0:", f"{(~pg.in_service[seg < 0]).mean()*100:.1f}% de los no asignados son fuera de servicio")
pg.drop(columns=["key"]).to_parquet(f"{DATA}/pings_seg.parquet")

# ---- 3. tabla vuelta x tramo ----
a = pg[(pg.seg >= 0)].copy()
a = a[a.speed <= 80]
a["hour"] = a.sec // 3600
g = a.groupby(["trip", "seg"])
ls = g.agg(n=("speed", "size"), v_mean=("speed", "mean"), v_med=("speed", "median"), v_std=("speed", "std"), v_p10=("speed", lambda x: x.quantile(.1)),
           f_stop=("speed", lambda x: (x < 3).mean()), f_slow=("speed", lambda x: (x < 10).mean()), t0=("sec", "min"), hour=("hour", "first"), interp=("seg_interp", "max")).reset_index()
ls = ls.merge(trips[["trip", "week", "dow", "vid", "date"]], on="trip")
ls["daytype"] = np.where(ls.dow == 6, "dom", np.where(ls.dow == 5, "sab", "lab"))
ls["dd"] = [np.nan if (np.isnan(d_cln[t_, s_]) or np.isnan(d_cln[t_, s_ + 1])) else d_cln[t_, s_ + 1] - d_cln[t_, s_] for t_, s_ in zip(ls.trip, ls.seg)]
ls.to_parquet(f"{DATA}/lapseg.parquet")
P(f"\nvuelta x tramo con >=1 ping: {len(ls)} | con >=5 pings: {(ls.n >= 5).sum()}")
u = ls[(ls.n >= 5) & (ls.week != "NA")].copy()
u["v_rel"] = u.v_mean / u.groupby("seg").v_mean.transform("median")
P("\n=== EDA integrado ===")
tot = a.speed.var()
for f in ["seg", "hour", "vid"]:
    P(f"R2 velocidad ~ {f}: {1 - ((a.speed - a.groupby(f).speed.transform('mean'))**2).mean() / tot:.3f}")
a["dow"] = pd.to_datetime(a.date).dt.dayofweek; a["daytype"] = np.where(a.dow == 6, "dom", np.where(a.dow == 5, "sab", "lab"))
gm = a.groupby(["seg", "hour", "daytype"]).speed.transform("mean"); P(f"R2 velocidad ~ seg*hora*tipo dia: {1 - ((a.speed - gm)**2).mean() / tot:.3f}")
P("velocidad media por tramo:", a.groupby("seg").speed.mean().round(1).to_dict())
P("fraccion lenta (<10km/h) por tramo:", a.groupby("seg").speed.apply(lambda x: (x < 10).mean()).round(3).to_dict())
P("tiempo real vs programado por tramo (mediana, min):", {int(k): (round(np.nanmedian(np.diff(real, axis=1)[:, k]) / 60, 1), round(np.median(np.diff(sched, axis=1)[:, k]) / 60, 1)) for k in range(17)})
hm = a[a.hour.between(5, 20)].pivot_table(index="seg", columns="hour", values="speed", aggfunc="mean")
P("v_rel (velocidad relativa al tramo) por hora:", u.groupby("hour").v_rel.mean().round(3).to_dict())
P("v_rel por tipo de dia:", u.groupby("daytype").v_rel.mean().round(3).to_dict())
from scipy.stats import spearmanr
x = u.dropna(subset=["dd"])
P("Spearman con el aumento de retraso en el tramo (dd):", {c: round(spearmanr(x[c], x.dd)[0], 3) for c in ["v_rel", "v_mean", "f_slow", "f_stop", "v_std"]})
# dd depende del tramo (largo): version intra-tramo
x["dd_c"] = x.dd - x.groupby("seg").dd.transform("median"); x["v_c"] = x.v_mean - x.groupby("seg").v_mean.transform("median")
P("Spearman intra-tramo (centrado por tramo): v_mean vs dd:", round(spearmanr(x.v_c, x.dd_c)[0], 3), "| f_slow vs dd:", round(spearmanr(x.f_slow - x.groupby("seg").f_slow.transform("median"), x.dd_c)[0], 3))
open(f"{OUT}/eda_integrado.txt", "w", encoding="utf-8").write(buf.getvalue())

# ---- figuras ----
fig, ax = plt.subplots(1, 2, figsize=(17, 7))
s = pg[pg.in_service].sample(min(250000, int(pg.in_service.sum())), random_state=0)
sc = ax[0].scatter(s.longitude, s.latitude, s=.3, c=s.speed, cmap="viridis", alpha=.35)
ax[0].plot(loc.lon, loc.lat, "r-", lw=.8, alpha=.5)
for k in loc.index: ax[0].annotate(str(k), (loc.lon[k], loc.lat[k]), color="red", fontsize=11, fontweight="bold")
ax[0].set_xlim(-72.0, -71.84); ax[0].set_ylim(-13.565, -13.51); ax[0].set_title("Pings GPS (color = velocidad) y 18 puntos de control"); plt.colorbar(sc, ax=ax[0], label="km/h")
im = ax[1].imshow(hm.values, aspect="auto", cmap="RdYlGn", extent=[hm.columns.min() - .5, hm.columns.max() + .5, hm.index.max() + .5, hm.index.min() - .5])
ax[1].set_title("Velocidad media (km/h): tramo x hora"); ax[1].set_xlabel("hora"); ax[1].set_ylabel("tramo (k -> k+1)"); plt.colorbar(im, ax=ax[1])
plt.tight_layout(); plt.savefig(f"{FIG}/eda_05_mapa_puntos_y_velocidad_tramo_hora.png", dpi=110); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
ax[0].boxplot([a.speed[a.seg == k] for k in range(17)], showfliers=False); ax[0].set_title("velocidad GPS por tramo"); ax[0].set_xticklabels(range(17))
hh = u.groupby("hour").v_rel.mean(); ax[1].plot(hh.index, hh.values, "o-"); ax[1].axhline(1, c="k", lw=.5); ax[1].set_title("velocidad relativa al tramo (v_rel) por hora")
xb = x.copy(); xb["bin"] = pd.qcut(xb.v_c, 10, duplicates="drop"); gg = xb.groupby("bin").dd_c.mean(); ax[2].plot(range(len(gg)), gg.values, "o-"); ax[2].set_title("aumento de retraso (centrado) por decil de velocidad (centrada)"); ax[2].set_xlabel("decil de velocidad: lento -> rapido")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_06_velocidad_vs_retraso.png", dpi=110); plt.close()
