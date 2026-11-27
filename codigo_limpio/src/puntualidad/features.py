"""Construccion de muestras (vuelta, k, h) y variables sin fuga.
Principio: la variable de la muestra (i, k, h) solo usa informacion disponible en el instante t_now = hora real de paso de la vuelta i por el punto k.
  - horario programado (conocido de antemano)
  - pasos ya observados de la propia vuelta (puntos <= k)
  - pasos de OTROS buses que ocurrieron antes de t_now (sistema de seguimiento en tiempo real)
  - pings GPS del propio bus con hora <= t_now
  - historia de dias ANTERIORES (acumulados 'solo pasado', excluyen el propio dia)
La funcion build() acepta un recorte (cut) para la prueba anti-fuga: se oculta todo lo posterior a (dia D, hora T) y las variables no deben cambiar."""
import numpy as np, pandas as pd
from puntualidad.config import *

FEATURE_GROUPS = {
    "base_E2": ["k", "h", "target_pt", "d_k", "d_prev", "d_mean", "d_std", "seg_dev", "sched_gap_min", "dep_hour", "dow", "sunday", "lap", "vid"],
    "calendario": ["is_sat", "sched_elapsed_min", "sched_time_j", "tpl_dur", "route_dist_km", "gap_to_prev_dep_min"],
    "lap_hist": ["d_first", "d_max", "d_min", "n_obs", "n_missing_before", "gap_prev", "trend_per_cp", "d_k_missing_prev"],
    "hist_pasado": ["hist_d_j", "hist_d_k", "hist_std_j", "hist_delta", "dk_minus_histk", "hist_n_j"],
    "bus_anterior": ["lead_d_k", "lead_gap_k", "lead2_d_k", "mean5_d_k", "last_d_target", "age_target", "mean3_d_target", "n_last_target"],
    "gps": ["gps_n5", "gps_v5", "gps_slow5", "gps_stop5", "gps_v15", "gps_slow15", "gps_stale", "v_rel_last_seg", "v_rel_lap", "gps_n_lap"],
    "exp_velocidad": ["exp_speed_rem", "exp_slow_rem", "exp_speed_min_rem", "exp_speed_next"],
}
FEATURE_GROUPS_REG = {"regimen": ["reg_rank5", "reg_hi5", "reg_hi_next", "reg_hi_rem", "reg_hi_max_rem", "reg_rank_rem"]}   # requieren el clustering (10_clustering.py)
ALL_FEATS = [f for g in FEATURE_GROUPS.values() for f in g]
REG_FEATS = FEATURE_GROUPS_REG["regimen"]
META = ["trip", "k", "h", "date", "week", "y", "y_outlier"]


def _prefix(a):
    return np.concatenate([[0.0], np.cumsum(a, dtype=np.float64)])


def make_consts(trips, pg):
    """Constantes espaciales fijas (mediana de velocidad por tramo en la semana S1, que es train en todos los folds)."""
    s1 = pg[(pg.seg >= 0) & pg.in_service & (pg.speed <= 80) & (pg.date >= SPLITS["S1"][0]) & (pg.date <= SPLITS["S1"][1])]
    segmed = s1.groupby("seg").speed.median().reindex(range(K - 1)).values
    loc = pd.read_csv(f"{DATA}/puntos_control.csv", index_col=0)
    cumdist = np.nancumsum(loc.dist_al_anterior_m.values) / 1000.0
    c = {"segmed": segmed, "cumdist_km": cumdist}
    import os
    if os.path.exists(f"{DATA}/cong_tabla.parquet"):
        ct = pd.read_parquet(f"{DATA}/cong_tabla.parquet"); ct = ct[ct.n >= 50]
        hi = np.full((K - 1, 24, 3), np.nan); rk = np.full((K - 1, 24, 3), np.nan)
        hi[ct.seg.values.astype(int), ct.hour.values.astype(int), ct.dt.values.astype(int)] = ct.hi.values; rk[ct.seg.values.astype(int), ct.hour.values.astype(int), ct.dt.values.astype(int)] = ct["rank"].values
        c["ct_hi"], c["ct_rk"] = hi, rk
    return c


def build(trips, A, pg, consts, cut=None, min_hist=20, min_hist_speed=100):
    """trips: DataFrame (trip,date,vid,dow,lap,dep_s,dur_sched,week). A: dict de arrays. pg: pings con seg/trip. cut=(fecha_ts, T_seg)."""
    D0 = pd.Timestamp("2025-01-01")
    trips = trips.copy(); trips["day"] = (trips.date - D0).dt.days.astype(np.int64)
    sched = A["sched"].astype(np.float64); real = A["real"].copy(); d = A["d_cln"].copy(); d_raw = A["d_raw"].copy()
    pg = pg
    if cut is not None:
        Dd = (pd.Timestamp(cut[0]) - D0).days; T = cut[1]
        keep = (trips.day < Dd) | ((trips.day == Dd) & (trips.dep_s <= T))
        keep = keep.values
        # pasos posteriores al corte -> NaN (solo afecta el dia D)
        late = (trips.day.values == Dd)[:, None] & (real > T)
        real = np.where(late, np.nan, real); d = np.where(late, np.nan, d); d_raw = np.where(late, np.nan, d_raw)
        trips, sched, real, d, d_raw = trips[keep].reset_index(drop=True), sched[keep], real[keep], d[keep], d_raw[keep]
        pday = (pg.date - D0).dt.days.values
        pg = pg[(pday < Dd) | ((pday == Dd) & (pg.sec.values <= T))]
    n = len(trips); day = trips.day.values; vid = trips.vid.values.astype(np.int64)
    dow = trips.dow.values; daytype = np.where(dow == 6, 2, np.where(dow == 5, 1, 0))
    dep_h = sched[:, 0] / 3600.0; slot = np.clip(((sched[:, 0] // 3600) - 4) // 2, 0, 8).astype(int)
    ND = 40
    segmed, cumdist = consts["segmed"], consts["cumdist_km"]

    # ---- historia 'solo pasado' del retraso: celdas (punto, franja, tipo de dia) x dia, acumulado exclusivo ----
    S = np.zeros((K, 9, 3, ND)); C = np.zeros_like(S); Q = np.zeros_like(S)
    ii, jj = np.where(~np.isnan(d))
    np.add.at(S, (jj, slot[ii], daytype[ii], day[ii]), d[ii, jj]); np.add.at(C, (jj, slot[ii], daytype[ii], day[ii]), 1.0); np.add.at(Q, (jj, slot[ii], daytype[ii], day[ii]), d[ii, jj] ** 2)
    S, C, Q = [np.cumsum(x, axis=-1) - x for x in (S, C, Q)]
    def hist_lookup(j, mask):
        s_, c_, q_ = S[j, slot, daytype, day], C[j, slot, daytype, day], Q[j, slot, daytype, day]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(c_ >= min_hist, s_ / c_, np.nan); var = np.where(c_ >= min_hist, q_ / c_ - (s_ / c_) ** 2, np.nan)
        return mean, np.sqrt(np.clip(var, 0, None)), c_

    # ---- velocidad esperada por tramo 'solo pasado' (tramo, hora, tipo de dia) x dia ----
    use = pg[(pg.seg >= 0) & pg.in_service & (pg.speed <= 80)]
    uday = (use.date - D0).dt.days.values; uhour = np.clip(use.sec.values // 3600, 0, 23).astype(int)
    udt = np.where(pd.DatetimeIndex(use.date).dayofweek == 6, 2, np.where(pd.DatetimeIndex(use.date).dayofweek == 5, 1, 0))
    SS = np.zeros((K - 1, 24, 3, ND)); SC = np.zeros_like(SS); SL = np.zeros_like(SS)
    np.add.at(SS, (use.seg.values, uhour, udt, uday), use.speed.values); np.add.at(SC, (use.seg.values, uhour, udt, uday), 1.0); np.add.at(SL, (use.seg.values, uhour, udt, uday), (use.speed.values < 10).astype(float))
    SS, SC, SL = [np.cumsum(x, axis=-1) - x for x in (SS, SC, SL)]
    E_sp = np.full((n, K - 1), np.nan); E_sl = np.full((n, K - 1), np.nan)
    for s in range(K - 1):
        hr = np.clip((sched[:, s] // 3600).astype(int), 0, 23)
        c_ = SC[s, hr, daytype, day]; ok = c_ >= min_hist_speed
        E_sp[:, s] = np.where(ok, SS[s, hr, daytype, day] / np.where(c_ > 0, c_, 1), np.nan); E_sl[:, s] = np.where(ok, SL[s, hr, daytype, day] / np.where(c_ > 0, c_, 1), np.nan)

    # ---- pasos de todos los buses ordenados por (dia, hora real) para cada punto: bus anterior / ultimo retraso conocido ----
    PK = {}
    for j in range(K):
        ok = ~np.isnan(d[:, j]); keyj = day[ok] * 100000.0 + real[ok, j]
        o = np.argsort(keyj, kind="stable"); PK[j] = (keyj[o], d[ok, j][o], real[ok, j][o], _prefix(d[ok, j][o]))
    def lookup_prev(j, t_now, dayv, nlast):
        keys, vals, times, pre = PK[j]
        q = dayv * 100000.0 + t_now
        pos = np.searchsorted(keys, q, side="left"); first = np.searchsorted(keys, dayv * 100000.0, side="left")
        cnt = np.minimum(nlast, pos - first)
        last = np.where(cnt >= 1, vals[np.clip(pos - 1, 0, len(vals) - 1)], np.nan)
        age = np.where(cnt >= 1, t_now - times[np.clip(pos - 1, 0, len(vals) - 1)], np.nan)
        second = np.where(cnt >= 2, vals[np.clip(pos - 2, 0, len(vals) - 1)], np.nan)
        meann = np.where(cnt >= 1, (pre[pos] - pre[np.clip(pos - cnt, 0, len(vals))]) / np.maximum(cnt, 1), np.nan)
        return last, age, second, meann, cnt

    # ---- pings en servicio con prefijos ----
    sv = pg[pg.in_service].copy(); sv["day"] = (sv.date - D0).dt.days.astype(np.int64)
    sv["key"] = sv.vid.astype(np.int64) * 10**9 + sv.day * 10**6 + sv.sec; sv = sv.sort_values("key")
    pkey = sv.key.values; psec = sv.sec.values.astype(float); spd = sv.speed.values.astype(float)
    sm = np.where(sv.seg.values >= 0, segmed[np.clip(sv.seg.values, 0, K - 2)], np.nan)
    ratio = np.where(np.isnan(sm) | (sv.seg.values < 0), 0.0, spd / np.where(sm > 0, sm, 1)); rvalid = ((sv.seg.values >= 0) & ~np.isnan(sm)).astype(float)
    has_reg = ("cong_rank" in sv.columns) and ("ct_hi" in consts)
    if has_reg:
        crk = sv.cong_rank.values.astype(float); chi = sv.cong_hi.values.astype(float)
        P_cr, P_ch, P_cn = _prefix(np.nan_to_num(crk)), _prefix(np.nan_to_num(chi)), _prefix((~np.isnan(crk)).astype(float))
        E_hi = np.full((n, K - 1), np.nan); E_rk = np.full((n, K - 1), np.nan)
        for s_ in range(K - 1):
            hr_ = np.clip((sched[:, s_] // 3600).astype(int), 0, 23); E_hi[:, s_] = consts["ct_hi"][s_, hr_, daytype]; E_rk[:, s_] = consts["ct_rk"][s_, hr_, daytype]
    P_spd, P_slow, P_stop, P_rat, P_rv = _prefix(spd), _prefix((spd < 10).astype(float)), _prefix((spd < 3).astype(float)), _prefix(ratio), _prefix(rvalid)
    base = vid * 10**9 + day * 10**6

    # ---- filled (tiempos de paso con faltantes interpolados; solo se usa para ventanas GPS) ----
    filled = np.zeros_like(sched)
    for i in range(n):
        di = d[i]; ok = ~np.isnan(di)
        filled[i] = np.maximum.accumulate(sched[i] + (np.interp(np.arange(K), np.where(ok)[0], di[ok]) if ok.any() else 0))

    ffidx = np.full((n, K), -1)
    for j in range(K):
        ffidx[:, j] = np.where(~np.isnan(d[:, j]), j, ffidx[:, j - 1] if j > 0 else -1)
    prevdep = np.full(n, np.nan)
    o = np.lexsort((sched[:, 0], day)); sd = sched[o, 0]; sdy = day[o]
    pdv = np.r_[np.nan, np.diff(sd)] / 60.0; pdv[np.r_[True, sdy[1:] != sdy[:-1]]] = np.nan; prevdep[o] = pdv

    frames = []
    for k in range(K - 1):
        ok_in = ~np.isnan(d[:, k]); idx = np.where(ok_in)[0]
        if len(idx) == 0: continue
        t_now = real[idx, k]; dk = d[idx, k]; dayk = day[idx].astype(float)
        past = d[idx, :k + 1]
        pk = ffidx[idx, k - 1] if k > 0 else np.full(len(idx), -1)
        dprev = np.where(pk >= 0, d[idx, np.clip(pk, 0, K - 1)], np.nan)
        gap_prev = np.where(pk >= 0, k - pk, np.nan)
        with np.errstate(all="ignore"):
            d_mean, d_std = np.nanmean(past, axis=1), np.nanstd(past, axis=1)
            d_max, d_min = np.nanmax(past, axis=1), np.nanmin(past, axis=1)
        d_first = np.array([r[~np.isnan(r)][0] for r in past])
        n_obs = (~np.isnan(past)).sum(1)
        lead, lage, lead2, mean5, _ = lookup_prev(k, t_now, dayk, 5)
        # GPS en el instante t_now
        bk = base[idx]; hi = np.searchsorted(pkey, bk + t_now, side="right")
        def win(lo_t):
            lo = np.searchsorted(pkey, bk + lo_t, side="left"); nn = hi - lo
            return lo, nn
        lo5, n5 = win(t_now - 300); lo15, n15 = win(t_now - 900)
        with np.errstate(all="ignore"):
            v5 = np.where(n5 > 0, (P_spd[hi] - P_spd[lo5]) / n5, np.nan); sl5 = np.where(n5 > 0, (P_slow[hi] - P_slow[lo5]) / n5, np.nan); st5 = np.where(n5 > 0, (P_stop[hi] - P_stop[lo5]) / n5, np.nan)
            v15 = np.where(n15 > 0, (P_spd[hi] - P_spd[lo15]) / n15, np.nan); sl15 = np.where(n15 > 0, (P_slow[hi] - P_slow[lo15]) / n15, np.nan)
            last_t = np.where(hi > 0, psec[np.clip(hi - 1, 0, len(psec) - 1)], np.nan); same_day = (hi > 0) & (pkey[np.clip(hi - 1, 0, len(pkey) - 1)] >= bk)
            stale = np.where(same_day, t_now - last_t, np.nan)
            tprev = filled[idx, k - 1] if k > 0 else filled[idx, 0]
            lo_s, n_s = win(tprev); lo_l, n_l = win(filled[idx, 0])
            vr_seg = np.where((P_rv[hi] - P_rv[lo_s]) > 0, (P_rat[hi] - P_rat[lo_s]) / np.maximum(P_rv[hi] - P_rv[lo_s], 1), np.nan)
            vr_lap = np.where((P_rv[hi] - P_rv[lo_l]) > 0, (P_rat[hi] - P_rat[lo_l]) / np.maximum(P_rv[hi] - P_rv[lo_l], 1), np.nan)
        hist_k, _, _ = hist_lookup(k, None); hist_k = hist_k[idx]
        if has_reg:
            cn5 = P_cn[hi] - P_cn[lo5]
            with np.errstate(all="ignore"):
                r_rank5 = np.where(cn5 > 0, (P_cr[hi] - P_cr[lo5]) / cn5, np.nan); r_hi5 = np.where(cn5 > 0, (P_ch[hi] - P_ch[lo5]) / cn5, np.nan)
                Eh = E_hi[idx, k:]; Er = E_rk[idx, k:]; cn_h = np.cumsum(~np.isnan(Eh), axis=1)
                cs_h = np.cumsum(np.nan_to_num(Eh), axis=1); cs_r = np.cumsum(np.nan_to_num(Er), axis=1); cmx_h = np.fmax.accumulate(np.where(np.isnan(Eh), -np.inf, Eh), axis=1)
        sl_ = slice(None)
        # expectativas de velocidad (hacia delante) por vuelta
        Es = E_sp[idx, k:]; El = E_sl[idx, k:]
        with np.errstate(all="ignore"):
            cs_s = np.cumsum(np.nan_to_num(Es), axis=1); cs_n = np.cumsum(~np.isnan(Es), axis=1)
            cs_l = np.cumsum(np.nan_to_num(El), axis=1); cmin = np.fmin.accumulate(np.where(np.isnan(Es), np.inf, Es), axis=1)
        for h in range(1, K - k):
            j = k + h
            y = d_raw[idx, j]; m = ~np.isnan(y)
            if not m.any(): continue
            r = idx[m]; ii_ = np.where(m)[0]
            hist_j, hstd_j, hn_j = hist_lookup(j, None)
            lastT, ageT, _, mean3T, cntT = lookup_prev(j, t_now[ii_], dayk[ii_], 3)
            with np.errstate(all="ignore"):
                nvalid = cs_n[ii_, h - 1]
                e_speed = np.where(nvalid > 0, cs_s[ii_, h - 1] / np.maximum(nvalid, 1), np.nan)
                e_slow = np.where(nvalid > 0, cs_l[ii_, h - 1] / np.maximum(nvalid, 1), np.nan)
                e_min = np.where(np.isinf(cmin[ii_, h - 1]), np.nan, cmin[ii_, h - 1])
            if has_reg:
                with np.errstate(all="ignore"):
                    nv_ = cn_h[ii_, h - 1]; rg = {"reg_rank5": r_rank5[ii_], "reg_hi5": r_hi5[ii_], "reg_hi_next": E_hi[r, k], "reg_hi_rem": np.where(nv_ > 0, cs_h[ii_, h - 1] / np.maximum(nv_, 1), np.nan),
                                                  "reg_hi_max_rem": np.where(np.isinf(cmx_h[ii_, h - 1]), np.nan, cmx_h[ii_, h - 1]), "reg_rank_rem": np.where(nv_ > 0, cs_r[ii_, h - 1] / np.maximum(nv_, 1), np.nan)}
            else: rg = {}
            f = pd.DataFrame({
                "trip": trips.trip.values[r], "k": k, "h": h, "date": trips.date.values[r], "week": trips.week.values[r], "y": y[m], "y_outlier": (np.abs(y[m]) > OUTLIER_S),
                "target_pt": j, "d_k": dk[ii_], "d_prev": dprev[ii_], "d_mean": d_mean[ii_], "d_std": d_std[ii_], "seg_dev": np.where(np.isnan(dprev[ii_]), np.nan, dk[ii_] - dprev[ii_]),
                "sched_gap_min": (sched[r, j] - sched[r, k]) / 60, "dep_hour": dep_h[r], "dow": dow[r], "sunday": (dow[r] == 6).astype(int), "lap": trips.lap.values[r], "vid": vid[r],
                "is_sat": (dow[r] == 5).astype(int), "sched_elapsed_min": (sched[r, k] - sched[r, 0]) / 60, "sched_time_j": sched[r, j] / 3600, "tpl_dur": trips.dur_sched.values[r] / 60,
                "route_dist_km": cumdist[j] - cumdist[k], "gap_to_prev_dep_min": prevdep[r],
                "d_first": d_first[ii_], "d_max": d_max[ii_], "d_min": d_min[ii_], "n_obs": n_obs[ii_], "n_missing_before": k + 1 - n_obs[ii_], "gap_prev": gap_prev[ii_],
                "trend_per_cp": np.where(np.isnan(dprev[ii_]), np.nan, (dk[ii_] - dprev[ii_]) / np.maximum(gap_prev[ii_], 1)), "d_k_missing_prev": (np.isnan(d[r, k - 1]) if k > 0 else np.zeros(len(r), bool)).astype(int),
                "hist_d_j": hist_j[r], "hist_d_k": hist_k[ii_], "hist_std_j": hstd_j[r], "hist_delta": hist_j[r] - hist_k[ii_], "dk_minus_histk": dk[ii_] - hist_k[ii_], "hist_n_j": hn_j[r],
                "lead_d_k": lead[ii_], "lead_gap_k": lage[ii_], "lead2_d_k": lead2[ii_], "mean5_d_k": mean5[ii_], "last_d_target": lastT, "age_target": ageT, "mean3_d_target": mean3T, "n_last_target": cntT,
                "gps_n5": n5[ii_], "gps_v5": v5[ii_], "gps_slow5": sl5[ii_], "gps_stop5": st5[ii_], "gps_v15": v15[ii_], "gps_slow15": sl15[ii_], "gps_stale": stale[ii_],
                "v_rel_last_seg": vr_seg[ii_], "v_rel_lap": vr_lap[ii_], "gps_n_lap": (hi - np.searchsorted(pkey, bk + filled[idx, 0], side="left"))[ii_],
                "exp_speed_rem": e_speed, "exp_slow_rem": e_slow, "exp_speed_min_rem": e_min, "exp_speed_next": E_sp[r, k], **rg,
            })
            frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    for c in out.columns:
        if out[c].dtype == np.float64: out[c] = out[c].astype(np.float32)
    return out
