import type { BusState, DayData, EvalEvent, Forecast, Trip } from '../types';
import { interpolatePing } from '../utils/geo';

/** Ultima estacion cuya hora real ya ocurrio en el instante t. */
export function lastStation(trip: Trip, t: number): number {
  let k = -1;
  for (let i = 0; i < trip.real.length; i++) { const r = trip.real[i]; if (r !== null && r <= t) k = i; }
  return k;
}
/** Ultimo pronostico emitido hasta el instante t (se emite cuando el bus pasa por la estacion k). */
export function latestForecast(trip: Trip, t: number): Forecast | null {
  let best: Forecast | null = null;
  for (const f of trip.forecasts) if (f.t <= t && (!best || f.t >= best.t)) best = f;
  return best;
}
export function tripWindow(trip: Trip): [number, number] {
  const times = [trip.pings[0]?.[0], trip.pings[trip.pings.length - 1]?.[0], ...trip.real.filter((x): x is number => x !== null)].filter((x): x is number => x !== undefined);
  return [Math.min(...times), Math.max(...times)];
}
export function dayWindow(day: DayData): [number, number] {
  const w = day.trips.map(tripWindow); return [Math.min(...w.map(x => x[0])), Math.max(...w.map(x => x[1]))];
}
/** Estado de los buses activos en el instante t. */
export function busesAt(day: DayData, t: number): BusState[] {
  const out: BusState[] = [];
  for (const trip of day.trips) {
    const p = interpolatePing(trip.pings, t); if (!p) continue;
    const lastK = lastStation(trip, t); const forecast = latestForecast(trip, t);
    const rl = lastK >= 0 && trip.real[lastK] !== null ? (trip.real[lastK] as number) - trip.sched[lastK] : null;
    let pLate: number | null = null;
    if (forecast) { const nxt = forecast.targets.find(x => x.j === Math.min(lastK + 1, 17)) ?? forecast.targets[0]; pLate = nxt ? nxt.p[2] : null; }
    out.push({ trip, lat: p.lat, lon: p.lon, speed: p.speed, lastK, forecast, currentDelay: rl, pLate });
  }
  return out;
}
/** Todos los eventos de evaluacion del dia, ordenados por tiempo. */
export function buildEvalEvents(day: DayData): EvalEvent[] {
  const ev: EvalEvent[] = [];
  for (const trip of day.trips) for (const f of trip.forecasts) for (const tg of f.targets) {
    const r = trip.real[tg.j]; if (r === null || r === undefined) continue;
    ev.push({ t: r, trip: trip.id, k: f.k, j: tg.j, yhat: tg.yhat, lo: tg.lo, hi: tg.hi, p: tg.p, persist: tg.persist, hist: tg.hist, real: r - trip.sched[tg.j] });
  }
  return ev.sort((a, b) => a.t - b.t);
}
