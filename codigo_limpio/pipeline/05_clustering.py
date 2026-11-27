"""Tarea F: regimenes de congestion con GPS.
Unidad: celda espacial de 220 m x sentido de marcha (4 sectores de rumbo) x franja de 2 h x tipo de dia (lab/sab/dom), con >= 30 pings.
Variables (E1): mediana, P10, P90, CV de la velocidad y fraccion < 5 km/h. Dos vistas: A = absoluta (E1); B = relativa a la velocidad libre de la celda espacial (P85 de todas sus horas),
que aisla la congestion del tipo de via. Ajuste SOLO con pings del 1 al 12 de enero (periodo de entrenamiento comun a todos los folds).
Algoritmos: K-means, GMM, HDBSCAN y jerarquico (Ward), con y sin PCA. Evaluacion: silhouette, Davies-Bouldin, Calinski-Harabasz, BIC, estabilidad (ARI bootstrap y entre periodos)
y validacion externa (la congestion de un tramo se asocia con mas retraso acumulado en S2-S3, semanas no usadas para ajustar)."""
import _bootstrap  # noqa: F401  (agrega src/ al path)
import json, warnings, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, HDBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from scipy.stats import spearmanr
from puntualidad.config import *
warnings.filterwarnings("ignore")
log = open(f"{OUT}/clustering.log", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()
rng = np.random.default_rng(SEED)
R = {}

pg = pd.read_parquet(f"{DATA}/pings_seg.parquet")
LAT0, LON0 = -13.54, -71.93
def add_cell(df):
    x = (df.longitude.values - LON0) * 111320 * np.cos(np.radians(LAT0)); y = (df.latitude.values - LAT0) * 110574
    df["gx"] = np.floor(x / 220).astype(int); df["gy"] = np.floor(y / 220).astype(int); df["dir"] = (((df.bearing.values + 45) % 360) // 90).astype(int)
    df["band"] = np.clip((df.sec.values // 3600 - 4) // 2, 0, 8).astype(int); dw = pd.DatetimeIndex(df.date).dayofweek
    df["dt"] = np.where(dw == 6, 2, np.where(dw == 5, 1, 0)); return df
use = pg[pg.in_service & (pg.speed <= 80)].copy(); use = add_cell(use)
fit_mask = use.date <= "2025-01-12"; P(f"pings en servicio: {len(use):,} | para ajuste (1-12 ene): {fit_mask.sum():,}")
KEY = ["gx", "gy", "dir", "band", "dt"]

def cell_table(df, min_n=30):
    g = df.groupby(KEY).speed
    t = pd.DataFrame({"n": g.size(), "med": g.median(), "p10": g.quantile(.1), "p90": g.quantile(.9), "mean": g.mean(), "std": g.std(), "f5": g.apply(lambda x: (x < 5).mean())})
    t = t[t.n >= min_n].copy(); t["cv"] = t["std"] / t["mean"].clip(lower=1); return t
def free_flow(df):
    g = df.groupby(["gx", "gy", "dir"]).speed; ref = pd.DataFrame({"ref": g.quantile(.85), "n_ref": g.size()}); return ref[ref.n_ref >= 100]
def views(t, ref):
    t = t.reset_index().merge(ref.reset_index(), on=["gx", "gy", "dir"], how="inner"); t["ref"] = t.ref.clip(lower=5)
    A = t[["med", "p10", "p90", "cv", "f5"]].copy(); A["f5"] = np.sqrt(A.f5)
    B = pd.DataFrame({"med_rel": t.med / t.ref, "p10_rel": t.p10 / t.ref, "p90_rel": t.p90 / t.ref, "cv": t.cv, "f5": np.sqrt(t.f5)})
    return t, A, B
T1 = cell_table(use[fit_mask]); REF = free_flow(use[fit_mask]); T1, VA, VB = views(T1, REF)
P(f"celdas (espacial x sentido x franja x tipo de dia) con >=30 pings: {len(T1):,} | celdas espaciales distintas: {T1.groupby(['gx','gy','dir']).ngroups:,} | con velocidad libre definida: {len(REF):,}")
R["n_celdas"] = len(T1)

def sweep(name, X, ks=range(2, 11)):
    sc = StandardScaler().fit(X); Z = sc.transform(X); idx = rng.choice(len(Z), min(6000, len(Z)), replace=False); rows = []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=SEED).fit(Z); l = km.labels_
        rows.append({"vista": name, "algoritmo": "K-means", "k": k, "silhouette": silhouette_score(Z[idx], l[idx]), "DB": davies_bouldin_score(Z, l), "CH": calinski_harabasz_score(Z, l), "BIC": np.nan, "tam_min_%": np.bincount(l).min() / len(l) * 100})
        gm = GaussianMixture(k, covariance_type="full", random_state=SEED, n_init=2).fit(Z); l = gm.predict(Z)
        if len(set(l)) > 1: rows.append({"vista": name, "algoritmo": "GMM", "k": k, "silhouette": silhouette_score(Z[idx], l[idx]), "DB": davies_bouldin_score(Z, l), "CH": calinski_harabasz_score(Z, l), "BIC": gm.bic(Z), "tam_min_%": np.bincount(l).min() / len(l) * 100})
    for mcs in (30, 60, 120, 250):
        l = HDBSCAN(min_cluster_size=mcs).fit(Z).labels_; kk = len(set(l)) - (1 if -1 in l else 0); ok = l >= 0
        if kk >= 2 and ok.sum() > 100: rows.append({"vista": name, "algoritmo": f"HDBSCAN(mcs={mcs})", "k": kk, "silhouette": silhouette_score(Z[ok][:6000], l[ok][:6000]), "DB": davies_bouldin_score(Z[ok], l[ok]), "CH": calinski_harabasz_score(Z[ok], l[ok]), "BIC": np.nan, "tam_min_%": (~ok).mean() * 100})
    for k in (3, 4, 5, 6):
        l = AgglomerativeClustering(k, linkage="ward").fit(Z[idx]).labels_; rows.append({"vista": name, "algoritmo": "Ward", "k": k, "silhouette": silhouette_score(Z[idx], l), "DB": davies_bouldin_score(Z[idx], l), "CH": calinski_harabasz_score(Z[idx], l), "BIC": np.nan, "tam_min_%": np.bincount(l).min() / len(l) * 100})
    pc = PCA(n_components=0.95).fit(Z); Zp = pc.transform(Z)
    for k in range(2, 9):
        l = KMeans(k, n_init=10, random_state=SEED).fit(Zp).labels_; rows.append({"vista": name, "algoritmo": f"K-means+PCA({Zp.shape[1]})", "k": k, "silhouette": silhouette_score(Zp[idx], l[idx]), "DB": davies_bouldin_score(Zp, l), "CH": calinski_harabasz_score(Zp, l), "BIC": np.nan, "tam_min_%": np.bincount(l).min() / len(l) * 100})
    return pd.DataFrame(rows), sc, Z
SW = {}
for nm, X in {"A_absoluta": VA, "B_relativa": VB}.items():
    t0 = time.time(); df, sc, Z = sweep(nm, X); SW[nm] = (df, sc, Z); P(f"\n=== Vista {nm} ({len(X):,} celdas, {time.time()-t0:.0f}s) ===")
    P(df.round(3).to_string(index=False))
allsw = pd.concat([v[0] for v in SW.values()]); allsw.round(4).to_csv(f"{OUT}/clustering_barrido.csv", index=False)

# ---------- estabilidad (ARI bootstrap y entre periodos) ----------
def boot_ari(Z, k, B=15):
    out = []
    for b in range(B):
        i1 = rng.choice(len(Z), int(.8 * len(Z)), replace=False); i2 = rng.choice(len(Z), int(.8 * len(Z)), replace=False)
        m1 = KMeans(k, n_init=5, random_state=b).fit(Z[i1]); m2 = KMeans(k, n_init=5, random_state=b + 100).fit(Z[i2]); out.append(adjusted_rand_score(m1.predict(Z), m2.predict(Z)))
    return float(np.mean(out)), float(np.std(out))
P("\n=== Estabilidad (K-means): ARI entre ajustes bootstrap (80 %) ===")
stab = {}
for nm in SW:
    Z = SW[nm][2]
    for k in range(2, 9): stab[(nm, k)] = boot_ari(Z, k); P(f"  {nm} k={k}: ARI {stab[(nm, k)][0]:.3f} +- {stab[(nm, k)][1]:.3f}")
R["estabilidad_bootstrap"] = {f"{a}|{k}": v for (a, k), v in stab.items()}
# entre periodos: cluster 13-26 ene por separado y comparar con el modelo del 1-12 ene en las celdas comunes
P("\n=== Estabilidad entre periodos (celdas presentes en ambos) ===")
T2 = cell_table(use[(use.date >= "2025-01-13") & (use.date <= "2025-01-26")]); REF2 = free_flow(use[(use.date >= "2025-01-13") & (use.date <= "2025-01-26")]); T2, VA2, VB2 = views(T2, REF2)
tp = {}
for nm, (V1, V2) in {"A_absoluta": (VA, VA2), "B_relativa": (VB, VB2)}.items():
    sc1 = SW[nm][1]
    for k in (3, 4, 5):
        m1 = KMeans(k, n_init=10, random_state=SEED).fit(sc1.transform(V1)); sc2 = StandardScaler().fit(V2); m2 = KMeans(k, n_init=10, random_state=SEED).fit(sc2.transform(V2))
        l1 = pd.Series(m1.labels_, index=pd.MultiIndex.from_frame(T1[KEY])); l2 = pd.Series(m2.labels_, index=pd.MultiIndex.from_frame(T2[KEY])); com = l1.index.intersection(l2.index)
        a1 = m1.predict(sc1.transform(V2)); a1 = pd.Series(a1, index=pd.MultiIndex.from_frame(T2[KEY]))
        tp[(nm, k)] = (adjusted_rand_score(l1.loc[com], l2.loc[com]), adjusted_rand_score(a1.loc[com], l2.loc[com]), len(com)); P(f"  {nm} k={k}: ARI(ajuste 1-12 vs ajuste 13-26)={tp[(nm,k)][0]:.3f} | ARI(modelo 1-12 aplicado vs ajuste 13-26)={tp[(nm,k)][1]:.3f} | celdas comunes {len(com):,}")
R["estabilidad_periodos"] = {f"{a}|{k}": v for (a, k), v in tp.items()}

# ---------- eleccion ----------
sub = allsw[(allsw.algoritmo.isin(["K-means", "GMM"])) & (allsw.k.between(3, 6))].copy()
sub["ARI"] = [stab.get((r.vista, r.k), (np.nan,))[0] if r.algoritmo == "K-means" else np.nan for r in sub.itertuples()]
P("\nCandidatos K-means/GMM k=3..6:"); P(sub.round(3).to_string(index=False))
VIEW, K_SEL = "B_relativa", None
cand = sub[(sub.vista == VIEW) & (sub.algoritmo == "K-means")].copy(); cand["score"] = (cand.silhouette - cand.silhouette.mean()) / cand.silhouette.std() - (cand.DB - cand.DB.mean()) / cand.DB.std() + (cand.ARI - cand.ARI.mean()) / max(cand.ARI.std(), 1e-6)
K_SEL = int(cand.sort_values("score", ascending=False).k.iloc[0]); P(f"\nSeleccion: vista {VIEW}, K-means, k={K_SEL} (puntaje compuesto silhouette - DB + estabilidad)")
sc, Z = SW[VIEW][1], SW[VIEW][2]; km = KMeans(K_SEL, n_init=20, random_state=SEED).fit(Z)
T1["cluster"] = km.labels_; order = T1.groupby("cluster").apply(lambda g: (g.med / g.ref).median()).sort_values().index.tolist()    # 0 = mas congestionado
rank = {c: r for r, c in enumerate(order)}; T1["regimen"] = T1.cluster.map(rank)
names = {0: "congestionado", K_SEL - 1: "fluido"}; [names.setdefault(r, "intermedio" if K_SEL == 3 else f"intermedio {r}") for r in range(K_SEL)]
prof = T1.groupby("regimen").agg(celdas=("n", "size"), pings=("n", "sum"), vel_mediana=("med", "median"), vel_rel=("med", lambda s: float((s / T1.loc[s.index, "ref"]).median())), p10=("p10", "median"), p90=("p90", "median"), cv=("cv", "median"), f_lento5=("f5", "mean"))
prof["nombre"] = [names[r] for r in prof.index]; P("\nPerfil de los regimenes (0 = mas congestionado):"); P(prof.round(3).to_string())
P("\ndistribucion de regimen por franja (filas = franja 2 h desde las 4 h) y tipo de dia:")
byband = pd.crosstab(T1.band, T1.regimen, normalize="index").round(3); P(byband.to_string()); bydt = pd.crosstab(T1.dt, T1.regimen, normalize="index").round(3); P(bydt.to_string())
R.update({"k_sel": K_SEL, "vista": VIEW, "perfil": prof.reset_index().to_dict("records"), "por_franja": byband.to_dict(), "por_tipo_dia": bydt.to_dict()})

# ---------- mapa de regimen -> pings ----------
mp = T1[KEY + ["regimen"]]; mp.to_parquet(f"{DATA}/regimen_mapa.parquet")
use = use.merge(mp, on=KEY, how="left"); P(f"\npings con regimen asignado: {use.regimen.notna().mean()*100:.1f}% (cobertura de celdas con >=30 pings en el periodo de ajuste)")
cong = pg.merge(use[["vid", "date", "sec", "regimen"]], on=["vid", "date", "sec"], how="left")
cong["cong_rank"] = cong.regimen / (K_SEL - 1); cong["cong_hi"] = (cong.regimen == 0).astype(float).where(cong.regimen.notna()); cong["cong_lo"] = (cong.regimen == K_SEL - 1).astype(float).where(cong.regimen.notna())
cong.drop(columns=["regimen"]).to_parquet(f"{DATA}/pings_seg_cong.parquet")
# tabla tramo x hora x tipo de dia (solo periodo de ajuste) con la fraccion de pings congestionados
c1 = cong[(cong.in_service) & (cong.seg >= 0) & (cong.date <= "2025-01-12")].copy(); c1["hour"] = c1.sec // 3600; dw = pd.DatetimeIndex(c1.date).dayofweek; c1["dt"] = np.where(dw == 6, 2, np.where(dw == 5, 1, 0))
ct = c1.groupby(["seg", "hour", "dt"]).agg(hi=("cong_hi", "mean"), rank=("cong_rank", "mean"), n=("cong_hi", "count")).reset_index(); ct.to_parquet(f"{DATA}/cong_tabla.parquet")
P("fraccion de pings en regimen congestionado por tramo (periodo de ajuste):", c1.groupby("seg").cong_hi.mean().round(3).to_dict())

# ---------- validacion externa (S2-S3, no usadas para ajustar) ----------
ls = pd.read_parquet(f"{DATA}/lapseg.parquet"); ev = cong[(cong.seg >= 0) & cong.in_service & (cong.date >= "2025-01-13") & (cong.date <= "2025-01-26") & (cong.speed <= 80)]
agg = ev.groupby(["trip", "seg"]).agg(cong_hi=("cong_hi", "mean"), cong_rank=("cong_rank", "mean"), ncell=("cong_hi", "count")).reset_index()
x = ls.merge(agg, on=["trip", "seg"]); x = x[(x.n >= 5) & (x.ncell >= 5)].dropna(subset=["dd", "cong_rank"]).copy()
x["dd_c"] = x.dd - x.groupby("seg").dd.transform("median"); x["rk_c"] = x.cong_rank - x.groupby("seg").cong_rank.transform("median"); x["hi_c"] = x.cong_hi - x.groupby("seg").cong_hi.transform("median")
x["v_c"] = x.v_mean - x.groupby("seg").v_mean.transform("median")
ext = {"n": len(x), "spearman_rank_vs_dd_centrado": float(spearmanr(x.rk_c, x.dd_c)[0]), "spearman_hi_vs_dd_centrado": float(spearmanr(x.hi_c, x.dd_c)[0]), "spearman_vel_vs_dd_centrado": float(spearmanr(x.v_c, x.dd_c)[0])}
P("\nValidacion externa (S2-S3, centrado por tramo):", ext)
x["q"] = pd.qcut(x.rk_c, 5, duplicates="drop"); gq = x.groupby("q").dd_c.agg(["mean", "count"]); P("aumento de retraso por quintil de congestion (0 = menos congestion...):", gq.round(1).to_dict("index"))
import statsmodels.api as sm
b0 = sm.OLS(x.dd_c, sm.add_constant(x[["v_c"]])).fit().rsquared; b1 = sm.OLS(x.dd_c, sm.add_constant(x[["v_c", "rk_c"]])).fit().rsquared; P(f"R2 del aumento de retraso: solo velocidad {b0:.3f} | velocidad + regimen {b1:.3f} (aporte del regimen {b1-b0:+.4f})")
ext.update({"R2_vel": float(b0), "R2_vel_regimen": float(b1), "quintiles": {str(k_): float(v_["mean"]) for k_, v_ in gq.iterrows()}}); R["validacion_externa"] = ext

# ---------- vista complementaria: vuelta x tramo ----------
lsf = ls[(ls.n >= 5) & (ls.week == "S1")].copy(); lsf["v_rel"] = lsf.v_mean / lsf.groupby("seg").v_mean.transform("median")
Xl = lsf[["v_rel"]].assign(cv=lsf.v_std / lsf.v_mean.clip(lower=1), slow=np.sqrt(lsf.f_slow), stop=np.sqrt(lsf.f_stop)); Zl = StandardScaler().fit_transform(Xl); il = rng.choice(len(Zl), min(8000, len(Zl)), replace=False)
rl = []
for k in range(2, 9):
    l = KMeans(k, n_init=10, random_state=SEED).fit(Zl).labels_; rl.append({"k": k, "silhouette": silhouette_score(Zl[il], l[il]), "DB": davies_bouldin_score(Zl, l), "CH": calinski_harabasz_score(Zl, l)})
P("\nVista complementaria vuelta x tramo (S1) K-means:"); P(pd.DataFrame(rl).round(3).to_string(index=False)); R["vuelta_tramo"] = rl

# ---------- figuras ----------
def centers(df):
    gx, gy = df.gx.values, df.gy.values; lon = LON0 + (gx + .5) * 220 / (111320 * np.cos(np.radians(LAT0))); lat = LAT0 + (gy + .5) * 220 / 110574; return lon, lat
cols = ["#d73027", "#fdae61", "#1a9850", "#4575b4", "#984ea3", "#999999"][:K_SEL] if K_SEL <= 6 else None
fig, ax = plt.subplots(1, 3, figsize=(21, 7))
for a_, (b_, dtv, ttl) in zip(ax, [(1, 0, "07-09 h, laborable"), (7, 0, "17-19 h, laborable"), (1, 2, "07-09 h, domingo")]):
    s_ = T1[(T1.band == b_) & (T1.dt == dtv)]; lo_, la_ = centers(s_)
    a_.scatter(lo_, la_, c=[cols[int(r)] for r in s_.regimen], s=26); a_.set_xlim(-72.0, -71.84); a_.set_ylim(-13.565, -13.51); a_.set_title(f"Regimen de congestion: {ttl}")
from matplotlib.lines import Line2D
ax[0].legend(handles=[Line2D([0], [0], marker="o", color="w", markerfacecolor=cols[r], label=f"{r}: {names[r]}", markersize=9) for r in range(K_SEL)], loc="lower left")
plt.tight_layout(); plt.savefig(f"{FIG}/clu_01_mapa_regimenes.png", dpi=110); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(18, 4.6))
for nm, ls_ in {"A_absoluta": "--", "B_relativa": "-"}.items():
    d_ = allsw[(allsw.vista == nm) & (allsw.algoritmo == "K-means")]; ax[0].plot(d_.k, d_.silhouette, ls_, marker="o", label=nm); ax[1].plot(d_.k, d_.DB, ls_, marker="o", label=nm)
    d2 = allsw[(allsw.vista == nm) & (allsw.algoritmo == "GMM")]; ax[2].plot(d2.k, d2.BIC, ls_, marker="o", label=nm)
ax[0].set_title("silhouette (K-means)"); ax[1].set_title("Davies-Bouldin (K-means)"); ax[2].set_title("BIC (GMM)"); [a_.legend() for a_ in ax]; [a_.set_xlabel("k") for a_ in ax]
plt.tight_layout(); plt.savefig(f"{FIG}/clu_02_seleccion_k.png", dpi=110); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5)); byband.plot(kind="bar", stacked=True, color=cols, ax=ax[0]); ax[0].set_title("composicion de regimen por franja (0 = congestionado)"); ax[0].set_xlabel("franja de 2 h (0 = 4-5 h)")
gq["mean"].plot(kind="bar", ax=ax[1]); ax[1].set_title("aumento de retraso por quintil de congestion del tramo (S2-S3)"); ax[1].set_ylabel("s (centrado por tramo)")
plt.tight_layout(); plt.savefig(f"{FIG}/clu_03_perfil_y_validacion.png", dpi=110); plt.close()
json.dump(R, open(f"{OUT}/clustering.json", "w"), indent=1, default=str); P("CLUSTERING OK")
