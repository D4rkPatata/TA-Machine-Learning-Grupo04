"""Construye la tabla de muestras (vuelta, k, h) con todas las variables y la guarda en codigo/datos/samples.parquet."""
import _bootstrap  # noqa: F401  (agrega src/ al path)
import time, json
import numpy as np, pandas as pd
from puntualidad.config import *
from puntualidad.features import build, make_consts, ALL_FEATS, FEATURE_GROUPS

t0 = time.time()
trips = pd.read_parquet(f"{DATA}/trips.parquet"); A = dict(np.load(f"{DATA}/arrays.npz"))
pg = pd.read_parquet(f"{DATA}/pings_seg.parquet")
consts = make_consts(trips, pg)
print("segmed (S1):", np.round(consts["segmed"], 1))
S = build(trips, A, pg, consts)
S = S[S.week != "NA"].reset_index(drop=True)
print(f"muestras: {len(S):,} | columnas: {S.shape[1]} | tiempo {time.time()-t0:.0f}s")
print("por semana:", S.week.value_counts().sort_index().to_dict(), "| y atipico:", int(S.y_outlier.sum()))
print("NaN % por variable:")
print((S[ALL_FEATS].isna().mean() * 100).round(1).to_string())
if SUBMUESTRA > 1: S = S[S.trip % SUBMUESTRA == 0].reset_index(drop=True)      # modo rapido
S.to_parquet(f"{DATA}/samples.parquet")
json.dump({"consts": {k: list(map(float, v)) for k, v in consts.items()}}, open(f"{OUT}/consts.json", "w"))
