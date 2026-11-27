"""Configuracion comun: rutas, constantes y utilidades de lectura. Todos los scripts importan de aqui."""
import os, numpy as np, pandas as pd

SEED = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "ta-ml", "Dataset (2)", "Dataset")
DATA = os.path.join(ROOT, "codigo", "datos")          # artefactos intermedios (parquet); no se versionan
FIG = os.path.join(ROOT, "analisis", "figuras")
OUT = os.path.join(ROOT, "codigo", "resultados")
for d in (DATA, FIG, OUT):
    os.makedirs(d, exist_ok=True)

K = 18                                   # puntos de control por vuelta
EARLY, LATE = -60.0, 300.0               # umbrales de puntualidad (s): adelantado < -60, atrasado > 300
OUTLIER_S = 3600.0                       # |retraso| > 60 min = atipico
# Particion temporal por semanas (misma que el E2 para poder comparar)
SPLITS = {
    "S1": ("2025-01-06", "2025-01-12"),
    "S2": ("2025-01-13", "2025-01-19"),
    "S3": ("2025-01-20", "2025-01-26"),
    "S4": ("2025-01-27", "2025-02-01"),   # prueba: se abre una sola vez por tarea
}


def week_of(date):
    d = pd.to_datetime(date)
    out = pd.Series("NA", index=d.index if hasattr(d, "index") else None, dtype=object)
    for k, (a, b) in SPLITS.items():
        out[(d >= a) & (d <= b)] = k
    return out


def to_sec(arr_str):
    out = []
    for x in arr_str.strip("{}").split(","):
        h, m, s = x.split(":")
        out.append(int(h) * 3600 + int(m) * 60 + int(s))
    return np.array(out, dtype=np.int64)


def load_times_raw():
    t = pd.read_csv(os.path.join(RAW, "Times.csv"))
    sched = np.vstack(t.start_time.map(to_sec))
    real = np.vstack(t.end_time.map(to_sec))
    return t, sched, real


def load_monitoring_raw():
    m = pd.read_csv(os.path.join(RAW, "Monitoring.csv"))
    m["ts"] = pd.to_datetime(m.date + " " + m.time)
    m["sec"] = m.ts.dt.hour * 3600 + m.ts.dt.minute * 60 + m.ts.dt.second
    return m


def haversine(lat1, lon1, lat2, lon2):
    R = 6371000.0
    a1, o1, a2, o2 = map(np.radians, (lat1, lon1, lat2, lon2))
    x = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(x))


def classify(d):
    """0 adelantado, 1 a tiempo, 2 atrasado."""
    return np.digitize(d, [EARLY, LATE + 1e-4])
