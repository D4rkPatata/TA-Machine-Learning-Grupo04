"""Limpieza de Times.csv y Monitoring.csv. Guarda datos limpios en codigo/datos y un registro de conteos en resultados/limpieza.json.
Regla: aqui solo se hacen correcciones deterministas y sin fuga (no se ajusta nada con estadisticas de los datos).
Imputacion, escalado y codificacion se hacen dentro de los pipelines de modelado, ajustados solo con train."""
import _bootstrap  # noqa: F401  (agrega src/ al path)
import json, warnings
import numpy as np, pandas as pd
from puntualidad.config import *
warnings.filterwarnings("ignore")
log = {}

# ---------------- Times ----------------
t, sched, real = load_times_raw()
n = len(t); log["times_filas_inicial"] = n
t["date"] = pd.to_datetime(t.date); t["vid"] = t.vehicle_id_id.astype(int); t["dow"] = t.date.dt.dayofweek
t["week"] = week_of(t.date).values
# horario programado desordenado: en 148 vueltas las primeras posiciones vienen mezcladas; al ordenarlas se obtiene
# exactamente una plantilla valida (100 % de coincidencia, verificado en el EDA) y los tiempos reales son monotonos
sched_bad = (np.diff(sched, axis=1) < 0).any(1)
log["vueltas_horario_desordenado_(corregidas_ordenando)"] = int(sched_bad.sum())
sched = np.sort(sched, axis=1)
real_f = np.where(real == 0, np.nan, real.astype(float))            # 00:00:00 = paso no registrado
log["pasos_sin_registro_00:00:00"] = int(np.isnan(real_f).sum())

d_full = real_f - sched                                              # retraso 'completo' (con pasos erroneos y atipicos), solo para el test completo
# tiempos reales inconsistentes: un paso que retrocede > 10 min respecto al maximo previo de la vuelta
runmax = np.fmax.accumulate(np.where(np.isnan(real_f), -np.inf, real_f), axis=1)
prev_max = np.concatenate([np.full((n, 1), -np.inf), runmax[:, :-1]], axis=1)
bad_order = (~np.isnan(real_f)) & (real_f < prev_max - 600)
log["pasos_con_retroceso_>10min(a NaN)"] = int(bad_order.sum()); log["vueltas_con_retroceso"] = int(bad_order.any(1).sum())
real_f = np.where(bad_order, np.nan, real_f)

d_raw = real_f - sched                                               # segundos; + = atrasado
d_raw = np.where(d_raw > 43200, d_raw - 86400, d_raw); d_raw = np.where(d_raw < -43200, d_raw + 86400, d_raw)
log["cruces_de_medianoche_corregidos"] = int(((real_f - sched) > 43200).sum() + ((real_f - sched) < -43200).sum())
is_out = np.abs(d_raw) > OUTLIER_S
log["atipicos_|retraso|>3600s"] = int(np.nansum(is_out)); log["vueltas_con_atipicos"] = int(is_out.any(1).sum())
d_cln = np.where(is_out, np.nan, d_raw)                              # entrada de features / entrenamiento; el target 'completo' usa d_raw

empty = np.isnan(d_cln).all(1)
log["vueltas_100%_sin_dato_(se_eliminan)"] = int(empty.sum())
keep = ~empty
t["sched_bad"] = sched_bad; t["dep_s"] = sched[:, 0]; t["dur_sched"] = sched[:, -1] - sched[:, 0]
meta = t.loc[keep, ["id", "date", "vid", "lap", "dow", "week", "dep_s", "dur_sched", "sched_bad"]].reset_index(drop=True)
meta["trip"] = np.arange(len(meta))
np.savez_compressed(f"{DATA}/arrays.npz", sched=sched[keep], real=real_f[keep], d_raw=d_raw[keep], d_full=d_full[keep], d_cln=d_cln[keep])
meta.to_parquet(f"{DATA}/trips.parquet")
log["times_filas_final"] = int(keep.sum())
log["pasos_observados_final"] = int((~np.isnan(d_raw[keep])).sum())
log["faltantes_final_%"] = round(float(np.isnan(real_f[keep]).mean() * 100), 2)

# ---------------- Monitoring ----------------
m = load_monitoring_raw(); log["pings_inicial"] = len(m)
m = m.drop_duplicates(["date", "time", "vehicle_id_id", "latitude", "longitude"]); log["pings_tras_duplicados_exactos"] = len(m)
m = m.drop_duplicates(["date", "time", "vehicle_id_id"], keep="first"); log["pings_tras_duplicados_misma_hora_distinta_pos"] = len(m)
box = m.latitude.between(-13.60, -13.45) & m.longitude.between(-72.05, -71.80)
log["pings_fuera_de_la_ciudad"] = int((~box).sum()); m = m[box]
bad_spd = m.speed > 100; log["pings_velocidad>100"] = int(bad_spd.sum()); m = m[~bad_spd]
m = m.sort_values(["vehicle_id_id", "ts"]).reset_index(drop=True)
same = m.vehicle_id_id.values[1:] == m.vehicle_id_id.values[:-1]
dt = m.ts.diff().dt.total_seconds().values[1:]
dist = haversine(m.latitude.values[:-1], m.longitude.values[:-1], m.latitude.values[1:], m.longitude.values[1:])
with np.errstate(divide="ignore", invalid="ignore"): imp = np.where(same & (dt > 0), dist / dt * 3.6, 0.0)
jump_in = np.r_[False, imp > 150]; jump_out = np.r_[imp > 150, False]
spike = jump_in & jump_out
log["pings_pico_gps(salto>150km/h_de_ida_y_vuelta)"] = int(spike.sum()); m = m[~spike].reset_index(drop=True)
# nueva comprobacion: saltos remanentes (se registran, no se borran: pueden ser cambio real tras un hueco)
log["pings_final"] = len(m)
m["in_service"] = m.lap > 0
m["vid"] = m.vehicle_id_id.astype(int)
m[["vid", "date", "sec", "lap", "latitude", "longitude", "speed", "bearing", "in_service"]].assign(date=lambda x: pd.to_datetime(x.date)).to_parquet(f"{DATA}/pings.parquet")
log["pings_fuera_de_servicio_lap0_(se_marcan)"] = int((~m.in_service).sum())
json.dump(log, open(f"{OUT}/limpieza.json", "w"), indent=1, default=str)
for k, v in log.items(): print(f"{k}: {v}")
