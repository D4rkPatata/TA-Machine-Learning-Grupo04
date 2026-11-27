import type { BusState, Meta } from '../types';
import { hhmm, pct } from '../utils/format';

/** Alertas: buses para los que algun punto futuro tiene probabilidad de atraso por encima del umbral elegido con la matriz de costos. */
export function renderAlerts(el: HTMLElement, buses: BusState[], meta: Meta, t: number) {
  const al = buses.map(b => { const worst = b.forecast?.targets.reduce((m, x) => (x.p[2] > m.p[2] ? x : m)); return worst && worst.p[2] >= meta.umbral_alerta_p ? { b, worst } : null; })
    .filter((x): x is NonNullable<typeof x> => x !== null).sort((a, c) => c.worst.p[2] - a.worst.p[2]).slice(0, 6);
  el.innerHTML = `<h2>Alertas de posible atraso (${hhmm(t)})</h2><p class="small muted">Se avisa cuando la probabilidad de llegar con más de 5 min de atraso a algún punto supera el ${pct(meta.umbral_alerta_p)}. Es un umbral bajo a propósito: perder un atraso «cuesta» más que una falsa alarma.</p>` +
    (al.length ? '<ul>' + al.map(a => `<li class="alert">Bus ${a.b.trip.vid}: ${pct(a.worst.p[2])} de probabilidad de atraso en el punto ${a.worst.j} (se espera ${(a.worst.yhat / 60).toFixed(1)} min)</li>`).join('') + '</ul>' : '<p class="muted">Sin alertas en este momento.</p>');
}
