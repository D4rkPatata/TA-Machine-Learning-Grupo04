"""Interpretabilidad del modelo final de cada tarea: SHAP (TreeExplainer) + importancia por permutacion como comprobacion cruzada.
Uso: python 09_shap.py reg | clf.  SHAP se usa solo para INTERPRETAR (la seleccion de variables se hizo con la ablacion en validacion)."""
import _bootstrap  # noqa: F401  (agrega src/ al path)
import sys, os, json, joblib, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import shap
from puntualidad.config import *
from puntualidad.features import FEATURE_GROUPS, FEATURE_GROUPS_REG
from puntualidad.splits import FINAL, split
from puntualidad.modelos import XY
from puntualidad.modelos_clf import CL
warnings.filterwarnings("ignore")
task = sys.argv[1]; N = 300 if os.environ.get("PUNTUALIDAD_RAPIDO") else 4000
import os
S = pd.read_parquet(f"{DATA}/samples_reg.parquet") if os.path.exists(f"{DATA}/samples_reg.parquet") else pd.read_parquet(f"{DATA}/samples.parquet")
S["c"] = classify(S.y.values)
tr, te = split(S, *FINAL); te = te[~te.y_outlier]; smp = te.sample(min(N, len(te)), random_state=SEED).reset_index(drop=True)
GROUP = {f: g for g, fs in {**FEATURE_GROUPS, **FEATURE_GROUPS_REG}.items() for f in fs}
out = {}
if task == "reg":
    models = joblib.load(f"{DATA}/modelos_reg.joblib"); info = json.load(open(f"{OUT}/regresion_final.json")); best = info["mejor"]; sh = models[best]; feats = sh.feats; inner = sh.m
    X = pd.DataFrame(XY(smp, feats), columns=feats); base = sh.base(smp)
    sv = shap.TreeExplainer(inner).shap_values(X); ev = float(np.ravel(shap.TreeExplainer(inner).expected_value)[0])
    out["modelo"] = best; out["objetivo"] = sh.kind; out["valor_base_medio_s"] = float(np.mean(base)); out["nota"] = "SHAP explica el residuo y - base; la prediccion final = base + residuo"
    imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False); out["importancia_shap_abs_media_s"] = imp.round(3).to_dict()
    pred = sh.predict(smp); abs_err = np.abs(pred - smp.y.values)
    plt.figure(); shap.summary_plot(sv, X, show=False, max_display=15); plt.tight_layout(); plt.savefig(f"{FIG}/shap_reg_beeswarm.png", dpi=110, bbox_inches="tight"); plt.close()
    plt.figure(); shap.summary_plot(sv, X, plot_type="bar", show=False, max_display=15); plt.tight_layout(); plt.savefig(f"{FIG}/shap_reg_barras.png", dpi=110, bbox_inches="tight"); plt.close()
    top = list(imp.index[:4]); fig, ax = plt.subplots(1, 4, figsize=(20, 4))
    for a, f in zip(ax, top): shap.dependence_plot(f, sv, X, ax=a, show=False)
    plt.tight_layout(); plt.savefig(f"{FIG}/shap_reg_dependencia.png", dpi=110); plt.close()
    # permutacion (MAE) sobre la misma muestra
    rng = np.random.default_rng(SEED); b0 = abs_err.mean(); perm = {}
    for f in feats:
        d = []
        for _ in range(3):
            tmp = smp.copy(); tmp[f] = rng.permutation(tmp[f].values); d.append(np.mean(np.abs(sh.predict(tmp) - smp.y.values)) - b0)
        perm[f] = float(np.mean(d))
    out["permutacion_delta_MAE_s"] = dict(sorted(perm.items(), key=lambda x: -x[1]))
    # importancia por grupo
    gi = {}
    for f, v in imp.items(): gi[GROUP.get(f, "otro")] = gi.get(GROUP.get(f, "otro"), 0) + float(v)
    out["importancia_por_grupo"] = {k: round(v / sum(gi.values()) * 100, 1) for k, v in sorted(gi.items(), key=lambda x: -x[1])}
    # casos locales: mejor acierto, peor error y mediano
    ids = {"acierto (error minimo)": int(np.argmin(abs_err)), "error mediano": int(np.argsort(abs_err)[len(abs_err) // 2]), "peor error": int(np.argmax(abs_err))}
    loc = {}
    for nm, i in ids.items():
        c = pd.Series(sv[i], index=feats).sort_values(key=np.abs, ascending=False).head(6); loc[nm] = {"y_real": float(smp.y.values[i]), "prediccion": float(pred[i]), "base": float(base[i]), "k": int(smp.k[i]), "h": int(smp.h[i]), "aportes_shap_s": c.round(1).to_dict()}
    out["casos_locales"] = loc
else:
    cl = joblib.load(f"{DATA}/modelos_clf.joblib"); best = cl["best"]; feats = cl["feats"]; model = cl["models"][best]
    X = pd.DataFrame(XY(smp, feats), columns=feats); inner = model
    expl = shap.TreeExplainer(inner); sv = expl.shap_values(X)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv          # (n, f, clases)
    if sv.shape[1] == 3 and sv.shape[2] != 3: sv = np.transpose(sv, (1, 0, 2))
    out["modelo"] = best
    for ci, cn in [(2, "Atrasado"), (0, "Adelantado")]:
        s_ = sv[:, :, ci]; imp = pd.Series(np.abs(s_).mean(0), index=feats).sort_values(ascending=False); out[f"importancia_shap_{cn}"] = imp.round(4).to_dict()
        plt.figure(); shap.summary_plot(s_, X, show=False, max_display=15); plt.title(f"SHAP clase {cn}"); plt.tight_layout(); plt.savefig(f"{FIG}/shap_clf_{cn.lower()}_beeswarm.png", dpi=110, bbox_inches="tight"); plt.close()
        if cn == "Atrasado":
            top = list(imp.index[:4]); fig, ax = plt.subplots(1, 4, figsize=(20, 4))
            for a, f in zip(ax, top): shap.dependence_plot(f, s_, X, ax=a, show=False)
            plt.tight_layout(); plt.savefig(f"{FIG}/shap_clf_dependencia_atrasado.png", dpi=110); plt.close()
            gi = {}
            for f, v in imp.items(): gi[GROUP.get(f, "otro")] = gi.get(GROUP.get(f, "otro"), 0) + float(v)
            out["importancia_por_grupo_atrasado"] = {k: round(v / sum(gi.values()) * 100, 1) for k, v in sorted(gi.items(), key=lambda x: -x[1])}
    plt.figure(); shap.summary_plot(np.abs(sv).mean(0).T if False else [sv[:, :, c] for c in range(3)], X, plot_type="bar", class_names=CL, show=False, max_display=12); plt.tight_layout(); plt.savefig(f"{FIG}/shap_clf_barras_clases.png", dpi=110, bbox_inches="tight"); plt.close()
    pr = model.predict_proba(X.values); rng = np.random.default_rng(SEED)
    from sklearn.metrics import f1_score
    b0 = f1_score(smp.c.values, pr.argmax(1), average="macro"); perm = {}
    for f in feats:
        d = []
        for _ in range(3):
            Xp = X.copy(); Xp[f] = rng.permutation(Xp[f].values); d.append(b0 - f1_score(smp.c.values, model.predict_proba(Xp.values).argmax(1), average="macro"))
        perm[f] = float(np.mean(d))
    out["permutacion_delta_F1_macro"] = dict(sorted(perm.items(), key=lambda x: -x[1]))
    pat = pr[:, 2]; ids = {"atraso detectado con alta confianza": int(np.argmax(np.where(smp.c.values == 2, pat, -1))), "atraso no detectado": int(np.argmin(np.where(smp.c.values == 2, pat, 2))), "falsa alarma": int(np.argmax(np.where(smp.c.values != 2, pat, -1)))}
    loc = {}
    for nm, i in ids.items():
        c = pd.Series(sv[i, :, 2], index=feats).sort_values(key=np.abs, ascending=False).head(6); loc[nm] = {"clase_real": CL[int(smp.c.values[i])], "p_atrasado": float(pat[i]), "k": int(smp.k[i]), "h": int(smp.h[i]), "aportes_shap_clase_atrasado": c.round(3).to_dict()}
    out["casos_locales"] = loc
json.dump(out, open(f"{OUT}/shap_{task}.json", "w"), indent=1, default=str); print(json.dumps({k: (v if not isinstance(v, dict) or len(v) < 8 else dict(list(v.items())[:8])) for k, v in out.items()}, indent=1, default=str)[:3500])
