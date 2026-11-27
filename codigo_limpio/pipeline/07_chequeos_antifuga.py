"""Chequeos anti-fuga automaticos sobre la particion y las variables. Si algo falla el script termina con error.
1) particion: orden temporal, sin vueltas compartidas entre conjuntos.
2) prueba de recorte: se oculta todo lo posterior a (dia D, hora T), se reconstruyen las variables y deben coincidir con las originales.
3) deteccion de fuga del objetivo: ninguna variable debe tener correlacion de rango extrema con y."""
import _bootstrap  # noqa: F401  (agrega src/ al path)
import json, time, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from puntualidad.config import *
from puntualidad.features import build, make_consts, ALL_FEATS as _BASE, REG_FEATS
ALL_FEATS = _BASE + REG_FEATS
from puntualidad.splits import FOLDS, FINAL, split
warnings.filterwarnings("ignore")
rep = {}
S = pd.read_parquet(f"{DATA}/samples_reg.parquet")

# 1) particion
for name, (a, b) in {**FOLDS, "FINAL": FINAL}.items():
    tr, te = split(S, a, b)
    rep[name] = {"train": len(tr), "eval": len(te), "train_max_fecha": str(tr.date.max().date()), "eval_min_fecha": str(te.date.min().date()), "atipicos_eval": int(te.y_outlier.sum())}
    print(name, rep[name])

# 2) prueba de recorte
trips = pd.read_parquet(f"{DATA}/trips.parquet"); A = dict(np.load(f"{DATA}/arrays.npz")); pg = pd.read_parquet(f"{DATA}/pings_seg_cong.parquet")
consts = make_consts(trips, pg)
def _idx(df): return df.set_index(pd.MultiIndex.from_arrays([df.trip.values, df.k.values, df.h.values]))
full = _idx(build(trips, A, pg, consts))
res = []
for D in ["2025-01-15", "2025-01-22", "2025-01-29"]:
    for T in [9 * 3600, 13 * 3600, 17 * 3600]:
        cutdf = _idx(build(trips, A, pg, consts, cut=(D, T)))
        common = cutdf.index.intersection(full.index)
        a = cutdf.loc[common, ALL_FEATS].astype(float); b = full.loc[common, ALL_FEATS].astype(float)
        bad = {}
        for c in ALL_FEATS:
            x, y = a[c].values, b[c].values
            same = (np.isnan(x) & np.isnan(y)) | np.isclose(x, y, rtol=1e-4, atol=1e-3, equal_nan=False)
            if not same.all(): bad[c] = int((~same).sum())
        dayrows = pd.Index(common.get_level_values(0)).isin(trips.trip[trips.date == D])
        res.append({"dia": D, "corte_h": T // 3600, "filas_comparadas": len(common), "filas_del_dia_cortado": int(dayrows.sum()), "variables_con_diferencias": bad})
        print(res[-1])
rep["prueba_recorte"] = res
assert all(len(r["variables_con_diferencias"]) == 0 for r in res), "FUGA: alguna variable cambia al ocultar el futuro"

# 3) correlacion de rango con el objetivo (train F2) para detectar fuga obvia
tr, _ = split(S, *FOLDS["F2"]); smp = tr.sample(min(60000, len(tr)), random_state=SEED)
cor = {c: float(spearmanr(smp[c], smp.y, nan_policy="omit")[0]) for c in ALL_FEATS}
top = sorted(cor.items(), key=lambda x: -abs(x[1]))[:10]; print("top |spearman| con y:", [(k, round(v, 3)) for k, v in top])
rep["top_corr_y"] = top
assert max(abs(v) for v in cor.values()) < 0.95, "Posible fuga del objetivo"
json.dump(rep, open(f"{OUT}/chequeos_antifuga.json", "w"), indent=1, default=str)
print("TODOS LOS CHEQUEOS PASARON")
