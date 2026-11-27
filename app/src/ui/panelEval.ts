import { Chart } from 'chart.js/auto';
import type { Evaluator } from '../sim/evaluator';
import { hhmm, secToMinSigned } from '../utils/format';

/** Panel de evaluacion en vivo: error acumulado del modelo vs una regla simple, cobertura del rango y ultimas llegadas. */
export class EvalPanel {
  private chart: Chart | null = null; private lastN = -1;
  constructor(private el: HTMLElement) {
    this.el.innerHTML = `<h2>¿Qué tan bien acierta el modelo?</h2><p class="small muted">Compara cada predicción con lo que realmente pasó, acumulado hasta la hora simulada.</p><div id="eval-stats"></div><canvas id="eval-chart" height="150"></canvas><div id="eval-recent"></div>`;
  }
  setEvaluator(ev: Evaluator) {
    this.lastN = -1; const s = ev.series(20); this.chart?.destroy();
    this.chart = new Chart(this.el.querySelector('#eval-chart') as HTMLCanvasElement, { type: 'line', options: { animation: false, parsing: false, scales: { x: { type: 'linear', ticks: { callback: v => hhmm(Number(v)) }, title: { display: true, text: 'Hora del día' } }, y: { title: { display: true, text: 'Error promedio acumulado (segundos)' } } }, plugins: { legend: { position: 'bottom' } } },
      data: { datasets: [{ label: 'Modelo', data: s.map(p => ({ x: p.t, y: p.mae })), borderColor: '#2ca25f', pointRadius: 0 }, { label: 'Regla simple: repetir el retraso actual', data: s.map(p => ({ x: p.t, y: p.persist })), borderColor: '#de2d26', pointRadius: 0 }] } });
  }
  update(ev: Evaluator, t: number) {
    const n = ev.countUpTo(t); if (n === this.lastN) return; this.lastN = n; const st = ev.statsAt(t);
    (this.el.querySelector('#eval-stats') as HTMLElement).innerHTML = st.n === 0 ? '<p class="muted">Aún no hay predicciones comprobadas: avanza la simulación.</p>' :
      `<ul class="kv"><li>Predicciones comprobadas: <b>${st.n}</b></li>
       <li>Error promedio del modelo: <b>${st.mae.toFixed(0)} s</b> <span class="muted">(regla simple: ${st.maePersist.toFixed(0)} s${isNaN(st.maeHist) ? '' : '; promedio histórico: ' + st.maeHist.toFixed(0) + ' s'})</span></li>
       <li>El retraso real cae dentro del rango anunciado: <b>${(st.coverage * 100).toFixed(0)}%</b> <span class="muted">(debería rondar el 90 %)</span></li>
       <li>Acierta la categoría (adelantado / a tiempo / atrasado): <b>${(st.accuracy * 100).toFixed(0)}%</b></li>
       <li>De los atrasos reales, los avisó: <b>${st.lateRecall === null ? '—' : (st.lateRecall * 100).toFixed(0) + '%'}</b></li></ul>`;
    (this.el.querySelector('#eval-recent') as HTMLElement).innerHTML = '<h3>Últimas llegadas comprobadas</h3><ul>' + ev.recent(t, 6).map(e => `<li>${hhmm(e.t)} · punto ${e.j}: predicho ${secToMinSigned(e.yhat)}, real ${secToMinSigned(e.real)} <span class="muted">(error ${(Math.abs(e.yhat - e.real) / 60).toFixed(1)} min)</span></li>`).join('') + '</ul>';
  }
}
