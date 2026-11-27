import type { EvalEvent } from '../types';
import { EARLY_S, LATE_S } from '../config';

export interface Stats { n: number; mae: number; maePersist: number; maeHist: number; coverage: number; accuracy: number; lateRecall: number | null; latePrecision: number | null }
const cls = (d: number) => (d < EARLY_S ? 0 : d > LATE_S ? 2 : 1);

/** Estadisticas acumuladas del error (prediccion vs real) hasta un instante t. Se precalculan sumas acumuladas: consultar es O(log n). */
export class Evaluator {
  private cum: { n: number; ae: number; aeP: number; aeH: number; nH: number; cov: number; ok: number; tpL: number; fnL: number; fpL: number }[] = [];
  constructor(public events: EvalEvent[]) {
    let c = { n: 0, ae: 0, aeP: 0, aeH: 0, nH: 0, cov: 0, ok: 0, tpL: 0, fnL: 0, fpL: 0 };
    this.cum.push({ ...c });
    for (const e of events) {
      c = { ...c, n: c.n + 1, ae: c.ae + Math.abs(e.yhat - e.real), aeP: c.aeP + Math.abs(e.persist - e.real),
        aeH: c.aeH + (e.hist === null ? 0 : Math.abs(e.hist - e.real)), nH: c.nH + (e.hist === null ? 0 : 1), cov: c.cov + (e.real >= e.lo && e.real <= e.hi ? 1 : 0) };
      const pred = e.p.indexOf(Math.max(...e.p)); const real = cls(e.real);
      c.ok += pred === real ? 1 : 0; c.tpL += pred === 2 && real === 2 ? 1 : 0; c.fnL += pred !== 2 && real === 2 ? 1 : 0; c.fpL += pred === 2 && real !== 2 ? 1 : 0;
      this.cum.push({ ...c });
    }
  }
  /** numero de eventos con t <= instante */
  countUpTo(t: number): number { let lo = 0, hi = this.events.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (this.events[mid].t <= t) lo = mid + 1; else hi = mid; } return lo; }
  statsAt(t: number): Stats {
    const c = this.cum[this.countUpTo(t)];
    if (c.n === 0) return { n: 0, mae: 0, maePersist: 0, maeHist: 0, coverage: 0, accuracy: 0, lateRecall: null, latePrecision: null };
    return { n: c.n, mae: c.ae / c.n, maePersist: c.aeP / c.n, maeHist: c.nH ? c.aeH / c.nH : NaN, coverage: c.cov / c.n, accuracy: c.ok / c.n,
      lateRecall: c.tpL + c.fnL ? c.tpL / (c.tpL + c.fnL) : null, latePrecision: c.tpL + c.fpL ? c.tpL / (c.tpL + c.fpL) : null };
  }
  recent(t: number, n = 8): EvalEvent[] { const i = this.countUpTo(t); return this.events.slice(Math.max(0, i - n), i).reverse(); }
  /** serie del MAE acumulado (para el grafico), muestreada cada `step` eventos */
  series(step = 25): { t: number; mae: number; persist: number }[] {
    const out = []; for (let i = step; i < this.cum.length; i += step) out.push({ t: this.events[i - 1].t, mae: this.cum[i].ae / this.cum[i].n, persist: this.cum[i].aeP / this.cum[i].n }); return out;
  }
}
