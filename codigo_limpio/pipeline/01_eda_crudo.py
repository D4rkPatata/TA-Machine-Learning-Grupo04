"""EDA de los datos crudos (Times.csv y Monitoring.csv). Genera figuras en analisis/figuras y un resumen en resultados/eda_crudo.txt."""
import _bootstrap  # noqa: F401  (agrega src/ al path)
import sys, io, warnings, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from puntualidad.config import *
warnings.filterwarnings("ignore")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
buf = io.StringIO()
def P(*a, **k):
    print(*a, **k); print(*a, **k, file=buf)

t, sched, real = load_times_raw()
n = len(t)
t["date"] = pd.to_datetime(t.date); t["dow"] = t.date.dt.dayofweek; t["vid"] = t.vehicle_id_id.astype(int)
t["week"] = week_of(t.date).values
miss = real == 0
d = real - sched; d = np.where(d > 43200, d - 86400, d); d = np.where(d < -43200, d + 86400, d)
d = np.where(miss, np.nan, d.astype(float))
t["dep"] = sched[:, 0]; t["dep_h"] = t.dep // 3600

P("=== TIMES: estructura ===")
P("filas", n, "| nulos", int(t.isna().sum().sum()), "| id duplicados", int(t.id.duplicated().sum()),
  "| (date,lap,vehicle) duplicados", int(t.duplicated(["date", "lap", "vehicle_id_id"]).sum()))
P("fechas", t.date.min().date(), t.date.max().date(), "dias", t.date.nunique(), "| vehiculos", t.vid.nunique())
P("vueltas por semana", t.groupby("week").size().to_dict())
P("vueltas por dow", t.groupby("dow").size().to_dict())
P("lap dist", t.lap.value_counts().sort_index().to_dict())
P("vueltas por vehiculo", t.groupby("vid").size().describe().round(1).to_dict())

# horario programado
P("\n=== Horario programado ===")
dur = sched[:, -1] - sched[:, 0]
tpl = pd.Series([tuple(r - r[0]) for r in sched])
P("plantillas distintas (offsets)", tpl.nunique()); P(tpl.value_counts().head(6).values.tolist(), "vueltas en las 6 mas comunes")
P("duracion programada (min) valores:", pd.Series(dur / 60).round(0).value_counts().head(8).to_dict())
mono_s = (np.diff(sched, axis=1) >= 0).all(1)
real_m = np.where(miss, np.nan, real.astype(float))
dr = np.diff(real_m, axis=1); mono_r = ~(np.nanmin(np.where(np.isnan(dr), 0, dr), axis=1) < -600)
P("horario programado no monotono:", int((~mono_s).sum()), "| tiempos reales con retroceso > 10 min:", int((~mono_r).sum()))
P("hora de salida (h) -> vueltas:", t.groupby("dep_h").size().to_dict())
hw = []
for (dt_, k), g in t.assign(dep_=sched[:, 0]).groupby(["date", "vid"]): pass
t["dep_s"] = sched[:, 0]
sd = t.sort_values(["date", "dep_s"]); gaps = sd.groupby("date").dep_s.diff().dropna() / 60
P("separacion entre salidas programadas consecutivas (min):", gaps.describe(percentiles=[.1, .5, .9]).round(1).to_dict())

# faltantes
P("\n=== Faltantes (hora real 00:00:00) ===")
P("pasos faltantes", int(miss.sum()), f"({miss.mean()*100:.1f}%)")
P("por punto %", (miss.mean(0) * 100).round(1).tolist())
P("por semana %", {w: round(miss[t.week.values == w].mean() * 100, 1) for w in ["S1", "S2", "S3", "S4"]})
P("por dow %", {int(k): round(miss[t.dow.values == k].mean() * 100, 1) for k in range(7)})
mv = pd.Series(miss.mean(1) * 100, index=t.vid).groupby(level=0).mean().sort_values()
P("por vehiculo % (min,mediana,max)", mv.min().round(1), mv.median().round(1), mv.max().round(1), "| peores:", mv.tail(4).round(0).to_dict())
fully = miss.all(1); P("vueltas 100% vacias", int(fully.sum()), "| con >= 9 faltantes", int((miss.sum(1) >= 9).sum()))
tmp = pd.DataFrame({"fully": fully, "vid": t.vid, "date": t.date}); P("vueltas vacias por vehiculo", tmp[tmp.fully].vid.value_counts().head(5).to_dict())
P("faltante consecutivo (bloques): vueltas donde los faltantes son contiguos al final:", int(((miss[:, -1]) & (miss[:, -2])).sum()))
# MCAR? faltante vs hora de salida
P("faltante por hora de salida %", {int(h): round(miss[t.dep_h.values == h].mean() * 100, 1) for h in sorted(t.dep_h.unique())})
# faltante vs retraso del punto anterior (MNAR?)
prev_d = np.roll(d, 1, axis=1); prev_d[:, 0] = np.nan
mm = miss[:, 1:].ravel(); pdv = prev_d[:, 1:].ravel(); ok = ~np.isnan(pdv)
P("retraso medio previo cuando el siguiente falta vs no falta:", round(np.nanmean(pdv[mm & ok]), 0), round(np.nanmean(pdv[~mm & ok]), 0))

# retraso
P("\n=== Retraso (s) ===")
av = np.abs(d)
P("n observados", int((~np.isnan(d)).sum()), "| |d|>3600:", int((av > 3600).sum()), "| |d|>1800:", int((av > 1800).sum()), "| |d|>600:", int((av > 600).sum()))
q = np.nanpercentile(d, [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9]); P("percentiles 0.1/1/5/25/50/75/95/99/99.9:", q.round(0).tolist())
P("por punto: media/mediana/p5/p95/std (sin atipicos >3600)")
dc = np.where(av > OUTLIER_S, np.nan, d)
P(pd.DataFrame({"media": np.nanmean(dc, 0), "med": np.nanmedian(dc, 0), "p5": np.nanpercentile(dc, 5, 0), "p95": np.nanpercentile(dc, 95, 0), "std": np.nanstd(dc, 0)}).round(0).T.to_string())
# atipicos
oi, oj = np.where(av > OUTLIER_S)
o = pd.DataFrame({"i": oi, "k": oj, "d": d[oi, oj]}); o["vid"] = t.vid.values[o.i]; o["date"] = t.date.values[o.i]; o["dep_h"] = t.dep_h.values[o.i]
P("atipicos |d|>3600: vueltas afectadas", o.i.nunique(), "| por vehiculo:", o.vid.value_counts().head(6).to_dict(), "| por fecha:", o.date.dt.strftime("%m-%d").value_counts().head(5).to_dict())
P("signo de atipicos (+ atraso / - adelanto):", int((o.d > 0).sum()), int((o.d < 0).sum()), "| por punto:", o.k.value_counts().sort_index().to_dict())
P("atipicos por vuelta: puntos consecutivos con |d|>3600 (mediana):", o.groupby("i").size().median())
vt = pd.DataFrame({"vid": t.vid, "dm": np.nanmean(dc, 1)}).groupby("vid").dm.agg(["mean", "count"]).sort_values("mean")
P("vehiculos con mayor retraso medio (sin atipicos):", vt.tail(5).round(0).to_dict("index"))
P("vehiculos con menor retraso medio:", vt.head(3).round(0).to_dict("index"))
cls = classify(dc[~np.isnan(dc)]); P("clases (adel/a tiempo/atras):", (np.bincount(cls) / len(cls)).round(3).tolist())
P("clases por semana:", {w: (np.bincount(classify(dc[t.week.values == w][~np.isnan(dc[t.week.values == w])]), minlength=3) / np.isfinite(dc[t.week.values == w]).sum()).round(3).tolist() for w in ["S1", "S2", "S3", "S4"]})
# deriva semanal (covariate shift)
P("retraso medio por semana y punto (k=0,5,10,17):")
P(pd.DataFrame({w: np.nanmean(dc[t.week.values == w], 0)[[0, 5, 10, 17]] for w in ["S1", "S2", "S3", "S4"]}, index=[0, 5, 10, 17]).round(0).to_string())
# factores
P("\neta^2 (varianza del retraso explicada por factor, sobre pasos observados sin atipicos):")
flat = pd.DataFrame({"d": dc.ravel(), "k": np.tile(np.arange(K), n), "vid": np.repeat(t.vid.values, K), "dow": np.repeat(t.dow.values, K),
                     "dep_h": np.repeat(t.dep_h.values, K), "lap": np.repeat(t.lap.values, K), "date": np.repeat(t.date.values, K)}).dropna()
var = flat.d.var()
for f in ["k", "vid", "dow", "dep_h", "lap", "date"]:
    P(f"  {f:6s} {1 - ((flat.d - flat.groupby(f).d.transform('mean'))**2).mean() / var:.3f}")
gm = flat.groupby(["k", "dep_h"]).d.transform("mean"); P(f"  k*dep_h {1 - ((flat.d - gm)**2).mean() / var:.3f}")
gm = flat.groupby(["k", "dep_h", "dow"]).d.transform("mean"); P(f"  k*dep_h*dow {1 - ((flat.d - gm)**2).mean() / var:.3f}")
# correlacion entre puntos
C = pd.DataFrame(dc).corr(); P("corr puntos consecutivos:", [round(C.iloc[i, i + 1], 2) for i in range(17)]); P("corr punto0-punto17:", round(C.iloc[0, 17], 3))
# autocorrelacion entre buses consecutivos en el mismo punto (base de la variable 'bus anterior')
res = {}
for k in (2, 8, 12, 16):
    tt = pd.DataFrame({"date": t.date, "real": real_m[:, k], "d": dc[:, k]}).dropna().sort_values(["date", "real"])
    tt["prev_d"] = tt.groupby("date").d.shift(1); tt["gap"] = tt.groupby("date").real.diff() / 60
    ok = tt.dropna(); res[k] = (round(ok.d.corr(ok.prev_d), 3), round(ok[ok.gap < 15].d.corr(ok[ok.gap < 15].prev_d), 3), round(ok.gap.median(), 1))
P("corr retraso del bus anterior (cualquier vehiculo) en el mismo punto [todos, gap<15min, mediana gap min]:", res)

# ===== Monitoring =====
m = load_monitoring_raw()
P("\n=== MONITORING ===")
P("filas", len(m), "| nulos", int(m.isna().sum().sum()), "| id dup", int(m.id.duplicated().sum()))
key = ["date", "time", "vehicle_id_id", "latitude", "longitude"]
P("duplicados exactos (fecha,hora,vehiculo,posicion):", int(m.duplicated(key).sum()), "| (fecha,hora,vehiculo) con posicion distinta:", int(m.duplicated(["date", "time", "vehicle_id_id"]).sum() - m.duplicated(key).sum()))
P(m[["latitude", "longitude", "speed", "bearing", "lap"]].describe(percentiles=[.001, .01, .5, .99, .999]).round(3).T.to_string())
P("speed==0: %", round((m.speed == 0).mean() * 100, 2), "| speed>70:", int((m.speed > 70).sum()), "| speed>100:", int((m.speed > 100).sum()))
box = m.latitude.between(-13.60, -13.45) & m.longitude.between(-72.05, -71.80)
P("pings fuera de la caja de la ciudad:", int((~box).sum()), f"({(~box).mean()*100:.2f}%)", "| por vehiculo:", m[~box].vehicle_id_id.value_counts().head(4).to_dict())
P("lap=0 (fuera de servicio):", int((m.lap == 0).sum()), "| velocidad media lap0 vs resto:", round(m[m.lap == 0].speed.mean(), 1), round(m[m.lap > 0].speed.mean(), 1))
m = m.sort_values(["vehicle_id_id", "ts"]).reset_index(drop=True)
same = (m.vehicle_id_id.values[1:] == m.vehicle_id_id.values[:-1])
dts = np.where(same, m.ts.diff().dt.total_seconds().values[1:], np.nan)
P("intervalo entre pings (s): ", pd.Series(dts).describe(percentiles=[.01, .05, .5, .95, .99]).round(1).to_dict())
P("huecos >5 min:", int((dts > 300).sum()), "| >30 min:", int((dts > 1800).sum()), "| >2 h:", int((dts > 7200).sum()))
dist = haversine(m.latitude.values[:-1], m.longitude.values[:-1], m.latitude.values[1:], m.longitude.values[1:])
with np.errstate(divide="ignore", invalid="ignore"): imp = np.where(same & (dts > 0), dist / dts * 3.6, np.nan)
P("velocidad implicita km/h p50/p95/p99/p99.9:", np.nanpercentile(imp, [50, 95, 99, 99.9]).round(1).tolist(), "| saltos >150 km/h:", int((imp > 150).sum()))
ok = same & (dts < 60) & (imp < 150) & np.isfinite(imp); P("corr(velocidad reportada, implicita) con dt<60s:", round(np.corrcoef(m.speed.values[1:][ok], imp[ok])[0, 1], 3), "| media implicita vs reportada:", round(imp[ok].mean(), 1), round(m.speed.values[1:][ok].mean(), 1))
m["hour"] = m.ts.dt.hour; m["dow"] = m.ts.dt.dayofweek
P("pings por hora:", m.groupby("hour").size().to_dict())
P("velocidad media por hora:", m.groupby("hour").speed.mean().round(1).to_dict())
P("pings por fecha (min/mediana/max):", m.groupby("date").size().agg(["min", "median", "max"]).tolist(), "| 01-ene:", int((m.date == "2025-01-01").sum()))
P("vehiculos activos por dia (mediana):", m.groupby("date").vehicle_id_id.nunique().median())
P("direccion (rumbo) -> velocidad media por octante:", m.groupby(m.bearing // 45).speed.mean().round(1).to_dict())
# vueltas Times vs Monitoring
P("lap de Monitoring vs Times: vueltas Monitoring (veh,fecha,lap>0):", m[m.lap > 0].groupby(["vehicle_id_id", "date", "lap"]).ngroups, "| Times:", n)
mk = set(map(tuple, m[m.lap > 0][["vehicle_id_id", "date", "lap"]].drop_duplicates().values)); tk = set(zip(t.vid, t.date.dt.strftime("%Y-%m-%d"), t.lap))
P("llaves (vehiculo,fecha,lap) de Times presentes en Monitoring:", round(len(tk & mk) / len(tk) * 100, 1), "%")

# ===== Figuras =====
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
ax[0].boxplot([dc[~np.isnan(dc[:, k]), k] for k in range(K)], showfliers=False); ax[0].axhspan(EARLY, LATE, color="g", alpha=.12)
ax[0].set_xticklabels(range(K)); ax[0].set_xlabel("punto de control k"); ax[0].set_ylabel("retraso (s)"); ax[0].set_title("Retraso por punto (sin atipicos); franja verde = a tiempo")
ax[1].bar(range(K), miss.mean(0) * 100); ax[1].set_title("% de pasos sin registro por punto"); ax[1].set_xlabel("punto de control")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_01_retraso_faltantes_por_punto.png", dpi=110); plt.close()

fig, ax = plt.subplots(2, 3, figsize=(17, 8))
g = flat.groupby("dep_h").d; ax[0, 0].errorbar(g.mean().index, g.mean(), yerr=g.std() / 2, fmt="o-"); ax[0, 0].set_title("retraso medio por hora de salida"); ax[0, 0].axhline(0, c="k", lw=.5)
g = flat.groupby("dow").d; ax[0, 1].bar(g.mean().index, g.mean()); ax[0, 1].set_title("retraso medio por dia (0=lun)")
g = flat.groupby("lap").d; ax[0, 2].bar(g.mean().index, g.mean()); ax[0, 2].set_title("retraso medio por numero de vuelta")
g = flat.groupby("vid").d.mean().sort_values(); ax[1, 0].bar(range(len(g)), g.values); ax[1, 0].set_title("retraso medio por vehiculo (ordenado)")
im = ax[1, 1].imshow(C.values, cmap="RdBu_r", vmin=-1, vmax=1); ax[1, 1].set_title("correlacion del retraso entre puntos"); plt.colorbar(im, ax=ax[1, 1])
ax[1, 2].hist(flat.d.clip(-1500, 2500), bins=100); ax[1, 2].set_title("distribucion del retraso (recortado)")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_02_retraso_factores.png", dpi=110); plt.close()

fig, ax = plt.subplots(1, 4, figsize=(20, 4))
ax[0].hist(m.speed, bins=np.arange(0, 110, 1)); ax[0].set_title("velocidad GPS (km/h)")
ax[1].bar(m.groupby("hour").size().index, m.groupby("hour").size()); ax[1].set_title("pings por hora")
dd_ = m.groupby("date").size(); ax[2].plot(pd.to_datetime(dd_.index), dd_.values, "o-"); ax[2].set_title("pings por dia"); ax[2].tick_params(axis="x", rotation=45)
ax[3].hist(np.clip(dts[~np.isnan(dts)], 0, 200), bins=100); ax[3].set_title("intervalo entre pings (s, recortado)")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_03_gps_basico.png", dpi=110); plt.close()

mm_ = pd.DataFrame(miss, columns=range(K)); mm_["dow"] = t.dow.values
fig, ax = plt.subplots(figsize=(9, 4)); im = ax.imshow(mm_.groupby("dow").mean().values * 100, aspect="auto", cmap="Reds"); plt.colorbar(im); ax.set_title("% faltantes: dia de semana x punto"); ax.set_xlabel("punto"); ax.set_ylabel("dow")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_04_faltantes_dow_punto.png", dpi=110); plt.close()
open(f"{OUT}/eda_crudo.txt", "w", encoding="utf-8").write(buf.getvalue())
