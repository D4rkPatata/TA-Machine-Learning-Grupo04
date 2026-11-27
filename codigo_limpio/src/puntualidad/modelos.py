"""Utilidades de modelado compartidas por regresion, clasificacion y clustering: preparacion de matrices, constructores de modelos, metricas y estadistica por dia."""
import time, warnings
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, ExtraTreesRegressor, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostRegressor, CatBoostClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from puntualidad.config import *
warnings.filterwarnings("ignore")
NJ = 10


def XY(df, feats):
    return df[feats].astype(np.float32).values


def linear_pre(feats):
    """Imputacion por mediana de train + indicadores de faltante + escalado; 'vid' en one-hot si esta entre las variables."""
    num = [f for f in feats if f != "vid"]
    steps = [("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), [feats.index(f) for f in num])]
    if "vid" in feats: steps.append(("vid", OneHotEncoder(handle_unknown="ignore"), [feats.index("vid")]))
    return ColumnTransformer(steps)


def build_reg(name, p, feats, seed=SEED):
    if name == "Ridge":
        return make_pipeline(linear_pre(feats), Ridge(alpha=p.get("alpha", 10.0)))
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=p.get("n", 200), max_depth=p.get("depth", 18), min_samples_leaf=p.get("leaf", 20), max_features=p.get("mf", 0.5), n_jobs=NJ, random_state=seed)
    if name == "Extra Trees":
        return ExtraTreesRegressor(n_estimators=p.get("n", 200), max_depth=p.get("depth", 20), min_samples_leaf=p.get("leaf", 20), max_features=p.get("mf", 0.7), n_jobs=NJ, random_state=seed)
    if name == "HistGB":
        return HistGradientBoostingRegressor(loss=p.get("loss", "squared_error"), learning_rate=p.get("lr", 0.08), max_iter=p.get("n", 400), max_leaf_nodes=p.get("leaves", 63), min_samples_leaf=p.get("mcs", 50), l2_regularization=p.get("l2", 1.0), random_state=seed)
    if name == "LightGBM":
        return lgb.LGBMRegressor(objective=p.get("objective", "regression"), n_estimators=p.get("n", 500), learning_rate=p.get("lr", 0.05), num_leaves=p.get("leaves", 63), min_child_samples=p.get("mcs", 50),
                                 subsample=p.get("subsample", 0.8), subsample_freq=1, colsample_bytree=p.get("colsample", 0.8), reg_lambda=p.get("l2", 1.0), reg_alpha=p.get("l1", 0.0),
                                 alpha=p.get("alpha", 0.9), n_jobs=NJ, random_state=seed, verbose=-1)
    if name == "XGBoost":
        return xgb.XGBRegressor(objective=p.get("objective", "reg:squarederror"), n_estimators=p.get("n", 500), learning_rate=p.get("lr", 0.05), max_depth=p.get("depth", 8), min_child_weight=p.get("mcw", 20),
                                subsample=p.get("subsample", 0.8), colsample_bytree=p.get("colsample", 0.8), reg_lambda=p.get("l2", 1.0), tree_method="hist", n_jobs=NJ, random_state=seed)
    if name == "CatBoost":
        return CatBoostRegressor(loss_function=p.get("loss", "RMSE"), iterations=p.get("n", 800), learning_rate=p.get("lr", 0.08), depth=p.get("depth", 8), l2_leaf_reg=p.get("l2", 3.0),
                                 thread_count=NJ, random_seed=seed, verbose=0)
    if name == "MLP":
        return make_pipeline(linear_pre(feats), MLPRegressor(hidden_layer_sizes=p.get("hl", (128, 64)), alpha=p.get("alpha", 1e-4), learning_rate_init=p.get("lr", 1e-3), batch_size=p.get("bs", 512),
                                                             max_iter=p.get("epochs", 40), early_stopping=True, n_iter_no_change=5, random_state=seed))
    raise ValueError(name)


def reg_metrics(y, p):
    e = p - y
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))), "R2": float(r2_score(y, p)), "MedAE": float(np.median(np.abs(e))),
            "Sesgo": float(np.mean(e)), "p60": float(np.mean(np.abs(e) <= 60) * 100), "p120": float(np.mean(np.abs(e) <= 120) * 100)}


def fit_predict(name, params, feats, tr, te_list, y_col="y"):
    m = build_reg(name, params, feats)
    t0 = time.time(); m.fit(XY(tr, feats), tr[y_col].values); tfit = time.time() - t0
    t1 = time.time(); preds = [m.predict(XY(te, feats)) for te in te_list]; tpred = (time.time() - t1) / max(sum(len(t) for t in te_list), 1)
    return m, preds, tfit, tpred


# ---------- estadistica por dia (bootstrap por bloques = dias) ----------
def day_table(dates, err):
    df = pd.DataFrame({"d": pd.to_datetime(dates), "e": err})
    g = df.groupby("d").e.agg(["sum", "count"]); return g["sum"].values, g["count"].values


def day_bootstrap(sums, counts, B=2000, seed=SEED):
    rng = np.random.default_rng(seed); n = len(sums); idx = rng.integers(0, n, (B, n))
    return sums[idx].sum(1) / counts[idx].sum(1)


def paired_day_bootstrap(sa, sb, counts, B=5000, seed=SEED):
    """Diferencia de MAE (a - b) remuestreando dias. Devuelve media, IC95 y p (bilateral aprox)."""
    rng = np.random.default_rng(seed); n = len(sa); idx = rng.integers(0, n, (B, n))
    diff = sa[idx].sum(1) / counts[idx].sum(1) - sb[idx].sum(1) / counts[idx].sum(1)
    p = 2 * min((diff <= 0).mean(), (diff >= 0).mean()); return float(diff.mean()), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5)), float(max(p, 1 / B))


def holm(pvals):
    """Correccion de Holm-Bonferroni. pvals: dict nombre->p. Devuelve dict nombre->p ajustado."""
    items = sorted(pvals.items(), key=lambda x: x[1]); m = len(items); out = {}; prev = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p); prev = max(prev, adj); out[k] = prev
    return out


# ---------- transformaciones del objetivo: se predice y - base(x), la base solo usa variables conocidas ----------
TT_KINDS = ["none", "persist_delta", "hist", "ols_h"]      # evaluadas en 06b (gana "none")
TT_TUNE = ["none"]                                          # el ajuste de hiperparametros solo usa el objetivo directo: 06b mostro que las bases empeoran 8-22 s


class Base:
    """Base conocida (solo variables disponibles en t_now). Picklable."""
    def __init__(self, kind, tr):
        from sklearn.linear_model import LinearRegression
        self.kind = kind; self.co = {}
        if kind == "ols_h":
            for h, g in tr.groupby("h"):
                self.co[h] = LinearRegression().fit(np.column_stack([g.d_k.values, g.hist_d_j.fillna(g.d_k).values]), g.y.values)
    def __call__(self, d):
        if self.kind == "none": return np.zeros(len(d))
        if self.kind == "persist_delta": return (d.d_k + d.hist_delta.fillna(0)).values
        if self.kind == "hist": return d.hist_d_j.fillna(d.d_k).values
        out = np.zeros(len(d)); hv = d.h.values
        for h, m in self.co.items():
            mk = hv == h
            if mk.any(): out[mk] = m.predict(np.column_stack([d.d_k.values[mk], d.hist_d_j.fillna(d.d_k).values[mk]]))
        return out


def make_base(kind, tr): return Base(kind, tr)


class Shifted:
    """Regresor que aprende el residuo y - base(x). predict(df) devuelve base + residuo predicho (segundos)."""
    def __init__(self, name, params, feats, kind="none"): self.name, self.params, self.feats, self.kind = name, params, feats, kind
    def fit(self, tr):
        self.base = make_base(self.kind, tr); self.m = build_reg(self.name, self.params, self.feats); self.m.fit(XY(tr, self.feats), tr.y.values - self.base(tr)); return self
    def predict(self, df): return self.m.predict(XY(df, self.feats)) + self.base(df)
