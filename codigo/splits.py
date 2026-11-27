"""Particion temporal congelada. Los modelos NUNCA ven una semana posterior a la que predicen.
  Fold 1: entrenar S1 -> validar S2        (ventana creciente)
  Fold 2: entrenar S1+S2 -> validar S3
  Final : entrenar S1+S2+S3 -> PRUEBA S4   (se abre una sola vez por tarea)
Toda decision (variables, hiperparametros, umbrales, calibracion) usa solo los folds 1 y 2."""
import numpy as np, pandas as pd

FOLDS = {"F1": (["S1"], ["S2"]), "F2": (["S1", "S2"], ["S3"])}
FINAL = (["S1", "S2", "S3"], ["S4"])


def split(df, train_weeks, test_weeks, clean_train=True):
    tr = df[df.week.isin(train_weeks)]; te = df[df.week.isin(test_weeks)]
    if clean_train: tr = tr[~tr.y_outlier]          # el entrenamiento nunca incluye atipicos
    assert tr.date.max() < te.date.min(), "FUGA TEMPORAL: train posterior al conjunto evaluado"
    assert set(tr.trip).isdisjoint(set(te.trip)), "FUGA: una vuelta aparece en train y test"
    return tr, te


def eval_sets(te):
    """Devuelve los dos conjuntos de evaluacion: 'limpio' (sin atipicos de target) y 'completo' (incluye atipicos |retraso|>60 min)."""
    return {"limpio": te[~te.y_outlier], "completo": te}
