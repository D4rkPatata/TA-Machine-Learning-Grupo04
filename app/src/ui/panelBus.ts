import type { BusState } from '../types';
import { delayWords, hhmm, pct, secToMinSigned } from '../utils/format';

/** Panel del bus seleccionado: lo que el modelo anuncio al pasar por el ultimo punto de control y, cuando el bus llega, lo que paso de verdad. */
export function renderBusPanel(el: HTMLElement, b: BusState | null, t: number) {
  if (!b) { el.innerHTML = '<h2>Bus seleccionado</h2><p class="muted">Haz clic en un círculo de color del mapa para ver qué predice el modelo para ese bus.</p>'; return; }
  const f = b.forecast; const trip = b.trip;
  const rows = (f?.targets ?? []).map(tg => {
    const r = trip.real[tg.j]; const known = r !== null && r <= t; const real = known ? (r as number) - trip.sched[tg.j] : null;
    const err = real === null ? '' : `${(Math.abs(tg.yhat - real) / 60).toFixed(1)} min`;
    const inside = real !== null ? (real >= tg.lo && real <= tg.hi ? 'ok' : 'out') : '';
    return `<tr class="${real !== null ? 'done' : ''}"><td>${tg.j}</td><td>${hhmm(trip.sched[tg.j])}</td><td><b>${secToMinSigned(tg.yhat)}</b></td><td class="muted">${(tg.lo / 60).toFixed(1)} a ${(tg.hi / 60).toFixed(1)}</td>
      <td><div class="pbar" title="adelantado ${pct(tg.p[0])} · a tiempo ${pct(tg.p[1])} · atrasado ${pct(tg.p[2])}"><span class="e" style="width:${tg.p[0] * 100}%"></span><span class="o" style="width:${tg.p[1] * 100}%"></span><span class="l" style="width:${tg.p[2] * 100}%"></span></div><span class="small">${pct(tg.p[2])} atraso</span></td>
      <td class="${inside}">${real === null ? '—' : secToMinSigned(real)}</td><td>${err}</td></tr>`;
  }).join('');
  const now = b.currentDelay === null ? 'todavía no registra su primer punto de control' : `va <b>${delayWords(b.currentDelay)}</b> (medido en el punto ${b.lastK})`;
  el.innerHTML = `<h2>Bus ${trip.vid} · vuelta ${trip.lap}</h2>
    <p>Ahora ${now} y se mueve a ${b.speed.toFixed(0)} km/h.</p>
    <p class="small muted">Cada vez que el bus pasa por un punto de control, el modelo predice cómo llegará a los siguientes. Abajo está esa predicción y, a medida que el bus llega, el resultado real.</p>
    <table><thead><tr><th title="Número del punto de control (0 = salida, 17 = llegada)">Punto</th><th title="Hora a la que debía llegar">Hora prog.</th><th title="Retraso que el modelo espera. + atrasado, − adelantado">Retraso predicho</th><th title="Rango en el que el retraso real caerá el 90 % de las veces (minutos)">Rango probable (min)</th><th title="Probabilidad de cada categoría: azul adelantado, verde a tiempo, rojo atrasado">Riesgo</th><th title="Retraso real, aparece cuando el bus llega al punto">Real</th><th title="Diferencia entre lo predicho y lo real">Error</th></tr></thead><tbody>${rows || '<tr><td colspan="7" class="muted">Este bus aún no tiene predicción (se emite al pasar por el primer punto).</td></tr>'}</tbody></table>
    <p class="small muted">En «Real»: <span class="okc">verde</span> = cayó dentro del rango probable, <span class="outc">rojo</span> = cayó fuera. Barra de riesgo: <span style="color:#2b8cbe">azul</span> adelantado · <span style="color:#2ca25f">verde</span> a tiempo · <span style="color:#de2d26">rojo</span> atrasado.</p>`;
}
