"""Utilidades de clasificacion (tarea B): modelos, pesos de clase, metricas de decision y de probabilidad, calibracion y decision por costos."""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import (f1_score, balanced_accuracy_score, cohen_kappa_score, matthews_corrcoef, log_loss, roc_auc_score, average_precision_score,
                             precision_recall_fscore_support, accuracy_score, confusion_matrix)
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
from puntualidad.modelos import linear_pre, NJ, XY
from puntualidad.config import *
CL = ["Adelantado", "A tiempo", "Atrasado"]


def class_weights(y, power):
    """Peso por muestra: (frecuencia inversa de clase)^power, normalizado a media 1. power=0 sin pesos; 1 = 'balanced'."""
    cnt = np.bincount(y, minlength=3).astype(float); w_c = (len(y) / (3 * np.maximum(cnt, 1))) ** power
    w = w_c[y]; return w / w.mean()


def build_clf(name, p, feats, seed=SEED):
    if name == "Reg. logistica":
        return make_pipeline(linear_pre(feats), LogisticRegression(C=p.get("C", 0.1), max_iter=400))
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=p.get("n", 200), max_depth=p.get("depth", 18), min_samples_leaf=p.get("leaf", 20), max_features=p.get("mf", 0.5), n_jobs=NJ, random_state=seed)
    if name == "Extra Trees":
        return ExtraTreesClassifier(n_estimators=p.get("n", 200), max_depth=p.get("depth", 20), min_samples_leaf=p.get("leaf", 20), max_features=p.get("mf", 0.7), n_jobs=NJ, random_state=seed)
    if name == "HistGB":
        return HistGradientBoostingClassifier(learning_rate=p.get("lr", 0.08), max_iter=p.get("n", 300), max_leaf_nodes=p.get("leaves", 63), min_samples_leaf=p.get("mcs", 50), l2_regularization=p.get("l2", 1.0), random_state=seed)
    if name == "LightGBM":
        return lgb.LGBMClassifier(n_estimators=p.get("n", 400), learning_rate=p.get("lr", 0.06), num_leaves=p.get("leaves", 63), min_child_samples=p.get("mcs", 50), subsample=p.get("subsample", 0.8), subsample_freq=1,
                                  colsample_bytree=p.get("colsample", 0.8), reg_lambda=p.get("l2", 1.0), n_jobs=NJ, random_state=seed, verbose=-1)
    if name == "XGBoost":
        return xgb.XGBClassifier(n_estimators=p.get("n", 400), learning_rate=p.get("lr", 0.06), max_depth=p.get("depth", 8), min_child_weight=p.get("mcw", 10), subsample=p.get("subsample", 0.8),
                                 colsample_bytree=p.get("colsample", 0.8), reg_lambda=p.get("l2", 1.0), tree_method="hist", n_jobs=NJ, random_state=seed)
    if name == "CatBoost":
        return CatBoostClassifier(iterations=p.get("n", 600), learning_rate=p.get("lr", 0.1), depth=p.get("depth", 8), l2_leaf_reg=p.get("l2", 3.0), thread_count=NJ, random_seed=seed, verbose=0)
    if name == "MLP":
        return make_pipeline(linear_pre(feats), MLPClassifier(hidden_layer_sizes=p.get("hl", (128, 64)), alpha=p.get("alpha", 1e-4), learning_rate_init=p.get("lr", 1e-3), batch_size=p.get("bs", 512),
                                                              max_iter=p.get("epochs", 40), early_stopping=True, n_iter_no_change=5, random_state=seed))
    raise ValueError(name)


def fit_clf(m, name, X, y, w):
    if name in ("Reg. logistica",): m.fit(X, y, logisticregression__sample_weight=w)
    elif name == "MLP": m.fit(X, y, mlpclassifier__sample_weight=w)
    else: m.fit(X, y, sample_weight=w)
    return m


def clf_metrics(y, pred, proba=None):
    pr, rc, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    out = {"F1_macro": f1_score(y, pred, average="macro"), "Exactitud": accuracy_score(y, pred), "Exact_balanceada": balanced_accuracy_score(y, pred), "Kappa": cohen_kappa_score(y, pred), "MCC": matthews_corrcoef(y, pred),
           "Recall_adel": rc[0], "Recall_atras": rc[2], "Prec_atras": pr[2], "F1_atras": f[2], "Prec_adel": pr[0], "F1_adel": f[0], "F1_atiempo": f[1]}
    if proba is not None:
        out.update({"LogLoss": log_loss(y, np.clip(proba, 1e-6, 1), labels=[0, 1, 2]), "Brier": float(np.mean(np.sum((proba - np.eye(3)[y]) ** 2, 1))),
                    "AUC_atras": roc_auc_score((y == 2).astype(int), proba[:, 2]), "PR_AUC_atras": average_precision_score((y == 2).astype(int), proba[:, 2]),
                    "AUC_adel": roc_auc_score((y == 0).astype(int), proba[:, 0]), "PR_AUC_adel": average_precision_score((y == 0).astype(int), proba[:, 0]), "ECE_atras": ece(y == 2, proba[:, 2])})
    return {k: float(v) for k, v in out.items()}


def ece(ybin, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1); e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any(): e += m.mean() * abs(ybin[m].mean() - p[m].mean())
    return float(e)


def tune_class_scales(y, proba, grid=np.exp(np.linspace(np.log(0.4), np.log(4), 25))):
    """Pesos multiplicativos por clase (clase 'a tiempo' = 1) que maximizan el F1 macro de la decision argmax(w*p). Se ajustan SOLO en validacion."""
    best, bw = -1, (1.0, 1.0)
    for a in grid:
        for c in grid:
            f = f1_score(y, np.argmax(proba * np.array([a, 1.0, c]), 1), average="macro")
            if f > best: best, bw = f, (a, c)
    return np.array([bw[0], 1.0, bw[1]]), best


def fit_temperature(y, proba):
    lg = np.log(np.clip(proba, 1e-9, 1))
    f = lambda T: log_loss(y, np.exp(lg / T[0]) / np.exp(lg / T[0]).sum(1, keepdims=True), labels=[0, 1, 2])
    return float(minimize(f, [1.0], bounds=[(0.2, 5)]).x[0])


def apply_temperature(proba, T):
    lg = np.log(np.clip(proba, 1e-9, 1)) / T; e = np.exp(lg - lg.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


class IsoCalibrator:
    def fit(self, y, proba):
        self.iso = [IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(proba[:, c], (y == c).astype(float)) for c in range(3)]; return self
    def transform(self, proba):
        q = np.column_stack([self.iso[c].predict(proba[:, c]) for c in range(3)]) + 1e-6; return q / q.sum(1, keepdims=True)


def expected_cost(y, pred, C):
    return float(np.mean(C[y, pred]))


def cost_matrix(c_miss_late=5.0, c_false_alarm=1.0, c_early=2.0):
    """C[real, predicho]. Perder un atraso (real atrasado, predicho no atrasado) = c_miss_late; falsa alarma de atraso = c_false_alarm;
    un adelantado no detectado = c_early; cualquier otro error = 1; acertar = 0."""
    C = np.ones((3, 3)); np.fill_diagonal(C, 0)
    C[2, 0] = C[2, 1] = c_miss_late; C[0, 1] = C[0, 2] = c_early; C[1, 2] = c_false_alarm; C[0, 2] = c_early
    return C


def bayes_decision(proba, C):
    return np.argmin(proba @ C, axis=1)
