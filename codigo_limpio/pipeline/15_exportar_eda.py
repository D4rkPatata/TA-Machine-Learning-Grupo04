"""Exporta a app/public los datos para la pestana de exploracion: series para graficos interactivos (eda.json), los textos de conclusiones (markdown de analisis/) y las figuras."""
import _bootstrap  # noqa: F401  (agrega src/ al path)
import json, os, shutil, warnings
import numpy as np, pandas as pd
from puntualidad.config import *
warnings.filterwarnings("ignore")
APP = os.path.join(APP_ROOT, "public"); os.makedirs(f"{APP}/data", exist_ok=True); os.makedirs(f"{APP}/img", exist_ok=True); os.makedirs(f"{APP}/content", exist_ok=True)
r = lambda x, d=1: None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)

trips = pd.read_parquet(f"{DATA}/trips.parquet"); A = np.load(f"{DATA}/arrays.npz"); d = A["d_cln"]; real = A["real"]; sched = A["sched"]
miss = np.isnan(real); wk = trips.week.values; dep_h = (sched[:, 0] // 3600).astype(int); dow = trips.dow.values
out = {}
out["retraso_por_punto"] = {"k": list(range(K)), "media": [r(np.nanmean(d[:, k])) for k in range(K)], "mediana": [r(np.nanmedian(d[:, k])) for k in range(K)],
                            "p5": [r(np.nanpercentile(d[:, k], 5)) for k in range(K)], "p95": [r(np.nanpercentile(d[:, k], 95)) for k in range(K)], "std": [r(np.nanstd(d[:, k])) for k in range(K)]}
out["faltantes_por_punto"] = [r(miss[:, k].mean() * 100) for k in range(K)]
hs = sorted(set(dep_h)); out["por_hora_salida"] = {"hora": [int(h) for h in hs], "faltantes_pct": [r(miss[dep_h == h].mean() * 100) for h in hs], "retraso_medio": [r(np.nanmean(d[dep_h == h])) for h in hs], "vueltas": [int((dep_h == h).sum()) for h in hs]}
out["por_dia_semana"] = {"dow": list(range(7)), "retraso_medio": [r(np.nanmean(d[dow == k])) for k in range(7)], "vueltas": [int((dow == k).sum()) for k in range(7)]}
cls = {}
for w in ["S1", "S2", "S3", "S4"]:
    x = d[wk == w]; x = x[~np.isnan(x)]; c = classify(x); cls[w] = [r(v * 100) for v in np.bincount(c, minlength=3) / len(c)]
out["clases_por_semana"] = cls
x = d[~np.isnan(d)]; h, e = np.histogram(np.clip(x, -1500, 2500), bins=60); out["hist_retraso"] = {"centros": [r((e[i] + e[i + 1]) / 2, 0) for i in range(len(h))], "n": [int(v) for v in h]}
# lo que explica el retraso (eta^2)
flat = pd.DataFrame({"d": d.ravel(), "k": np.tile(np.arange(K), len(trips)), "vid": np.repeat(trips.vid.values, K), "dow": np.repeat(dow, K), "dep_h": np.repeat(dep_h, K), "lap": np.repeat(trips.lap.values, K)}).dropna(); v = flat.d.var()
eta = lambda cols: 1 - ((flat.d - flat.groupby(cols).d.transform("mean")) ** 2).mean() / v
out["eta2"] = {"Vehiculo": r(eta("vid"), 3), "Dia de la semana": r(eta("dow"), 3), "Punto de control": r(eta("k"), 3), "Numero de vuelta": r(eta("lap"), 3), "Hora de salida": r(eta("dep_h"), 3), "Punto x hora x dia": r(eta(["k", "dep_h", "dow"]), 3)}
C = pd.DataFrame(d).corr().values; out["correlacion_puntos"] = [[r(c, 2) for c in row] for row in C]
# GPS
pg = pd.read_parquet(f"{DATA}/pings_seg.parquet"); a = pg[(pg.seg >= 0) & pg.in_service & (pg.speed <= 80)].copy(); a["hour"] = a.sec // 3600
out["velocidad_por_tramo"] = {"seg": list(range(17)), "media": [r(a[a.seg == s].speed.mean()) for s in range(17)], "frac_lenta": [r((a[a.seg == s].speed < 10).mean() * 100) for s in range(17)]}
hm = a[a.hour.between(5, 20)].pivot_table(index="seg", columns="hour", values="speed", aggfunc="mean"); out["heatmap_velocidad"] = {"horas": [int(c) for c in hm.columns], "tramos": [int(i) for i in hm.index], "z": [[r(v) for v in row] for row in hm.values]}
ls = pd.read_parquet(f"{DATA}/lapseg.parquet"); ls = ls[(ls.n >= 5) & (ls.week != "NA")].copy(); ls["v_rel"] = ls.v_mean / ls.groupby("seg").v_mean.transform("median")
g = ls.groupby("hour").v_rel.mean(); out["vrel_por_hora"] = {"hora": [int(i) for i in g.index], "v_rel": [r(x, 3) for x in g.values]}
pp = pd.read_csv(f"{DATA}/puntos_control.csv", index_col=0); out["puntos"] = [{"k": int(k), "lat": float(x.lat), "lon": float(x.lon), "dispersion_m": r(x.dispersion_m, 0)} for k, x in pp.iterrows()]
cj = json.load(open(f"{OUT}/clustering.json")); out["clustering"] = {"k": cj["k_sel"], "perfil": cj["perfil"], "validacion": cj["validacion_externa"]}
out["limpieza"] = json.load(open(f"{OUT}/limpieza.json"))
json.dump(out, open(f"{APP}/data/eda.json", "w"), separators=(",", ":"))
# contenidos y figuras
# textos para la app: se quitan las referencias a entregables anteriores del curso (el lector de la app no las conoce)
REEMPL = [("**no estaba en el E2**", "**no se usaba en el enfoque básico de partida**"),
          ("El E2 tenía 624,132 porque eliminaba los atípicos y no corregía el horario desordenado.", "Un enfoque básico (que elimina los atípicos y no corrige el horario desordenado) tendría 624,132."),
          ("**base_E2** (réplica del E2)", "**base** (variables de partida)"), ("Las 14 variables del Entregable 2.", "Las 14 variables más básicas."),
          ("(igual que el E2, para poder comparar)", "(criterio simple y comparable)"), ("(sigue el plan del Entregable 1)", ""), (" (como pedía el E1)", ""), ("**Variables (E1):**", "**Variables:**"), (", tal como en el E1;", ";"), (" (OE1)", ""), (" (hallazgo nuevo)", ""), (' El E1 mencionaba "148 vueltas con horario desordenado" y el E2 las usó sin corregir.', ""), ("Eran la mayor parte de los \"atípicos\" del E2", "Eran la mayor parte de lo que parecían ser \"atípicos\""), ("base del E2", "base"), ("base_E2", "base")]
for f in ["destacados_EDA", "destacados_limpieza", "destacados_feature_engineer", "resultados_clustering"]:
    t = open(os.path.join(ROOT, "..", "analisis", f + ".md"), encoding="utf-8").read()
    for a, b in REEMPL: t = t.replace(a, b)
    open(f"{APP}/content/{f}.md", "w", encoding="utf-8").write(t)
n = 0
for f in sorted(os.listdir(FIG)):
    if f.startswith(("eda_", "clu_")) and f.endswith(".png"): shutil.copy(os.path.join(FIG, f), f"{APP}/img/{f}"); n += 1
print("eda.json:", round(os.path.getsize(f"{APP}/data/eda.json") / 1e3), "KB |", n, "figuras | contenidos copiados")
