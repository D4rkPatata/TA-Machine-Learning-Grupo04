"""Agrega las variables de regimen de congestion (resultado del clustering) a la tabla de muestras -> samples_reg.parquet."""
import numpy as np, pandas as pd
from config import *
from features import build, make_consts, ALL_FEATS, REG_FEATS
trips = pd.read_parquet(f"{DATA}/trips.parquet"); A = dict(np.load(f"{DATA}/arrays.npz")); pg = pd.read_parquet(f"{DATA}/pings_seg_cong.parquet")
consts = make_consts(trips, pg); assert "ct_hi" in consts
S = build(trips, A, pg, consts); S = S[S.week != "NA"].reset_index(drop=True)
base = pd.read_parquet(f"{DATA}/samples.parquet")
assert len(base) == len(S) and np.allclose(base[ALL_FEATS].astype(float).fillna(-999).values, S[ALL_FEATS].astype(float).fillna(-999).values, atol=1e-3), "las variables base cambiaron"
print("muestras", len(S), "| NaN % regimen:", (S[REG_FEATS].isna().mean() * 100).round(1).to_dict())
S.to_parquet(f"{DATA}/samples_reg.parquet")
