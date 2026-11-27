import './styles/app.css';
import { loadBaseMap, loadDay, loadMeta, loadRegimes, loadRoute } from './data/loader';
import { SimClock } from './sim/clock';
import { busesAt, buildEvalEvents, dayWindow } from './sim/engine';
import { Evaluator } from './sim/evaluator';
import { MapView } from './ui/map';
import { mountControls } from './ui/controls';
import { renderBusPanel } from './ui/panelBus';
import { EvalPanel } from './ui/panelEval';
import { renderAlerts } from './ui/alerts';
import { mountEda } from './views/eda';
import type { DayData } from './types';

const $ = (id: string) => document.getElementById(id)!;
let pauseSim: () => void = () => {};

/** Pestanas: simulador / exploracion de datos. La exploracion se carga la primera vez que se abre y no depende de los modelos. */
function setupTabs() {
  let edaLoaded = false; const viewSim = $('view-sim'), viewEda = $('view-eda'), simCtl = $('sim-controls');
  document.querySelectorAll<HTMLButtonElement>('#tabs button').forEach(b => b.addEventListener('click', async () => {
    const v = b.dataset.view; document.querySelectorAll('#tabs button').forEach(x => x.classList.toggle('active', x === b));
    viewSim.hidden = v !== 'sim'; simCtl.hidden = v !== 'sim'; viewEda.hidden = v !== 'eda';
    if (v === 'sim') { setTimeout(() => window.dispatchEvent(new Event('resize')), 50); } else pauseSim();
    if (v === 'eda' && !edaLoaded) {
      edaLoaded = true; viewEda.innerHTML = '<p class="muted" style="padding:1rem">Cargando…</p>';
      try { await mountEda(viewEda); } catch (e) { viewEda.innerHTML = `<pre style="padding:1rem;color:#b00">${(e as Error).message}</pre>`; }
    }
  }));
}

async function startSimulator() {
  const [meta, route, regimes, base] = await Promise.all([loadMeta(), loadRoute(), loadRegimes(), loadBaseMap()]);
  let day: DayData = await loadDay(meta.dias[0]); let clock = new SimClock(...dayWindow(day)); let evaluator = new Evaluator(buildEvalEvents(day)); let selected: number | null = null;
  pauseSim = () => clock.pause();
  const q = new URLSearchParams(location.search); const hora = q.get('hora');           // enlace de demostracion: ?hora=10:30&bus=1
  if (hora) { const [hh, mm] = hora.split(':').map(Number); clock.seek(hh * 3600 + mm * 60); }
  const evalPanel = new EvalPanel($('panel-eval')); evalPanel.setEvaluator(evaluator);
  const map = new MapView($('map'), route, regimes, meta, base, id => { selected = id; });
  const controls = mountControls($('sim-controls'), $('timeline'), clock, meta.dias, {
    onDay: async date => { day = await loadDay(date); clock = new SimClock(...dayWindow(day)); evaluator = new Evaluator(buildEvalEvents(day)); evalPanel.setEvaluator(evaluator); selected = null; controls.reset(clock); },
    onRegimes: on => map.setRegimeLayer(on) });
  let prev = performance.now();
  const frame = (now: number) => {
    clock.tick((now - prev) / 1000); prev = now;
    const buses = busesAt(day, clock.t);
    if (q.get('bus') && selected === null && buses.length) { selected = buses.find(b => b.forecast)?.trip.id ?? null; }
    map.paintRegimes(clock.t, day.daytype); map.updateBuses(buses, selected);
    renderBusPanel($('panel-bus'), buses.find(b => b.trip.id === selected) ?? null, clock.t);
    evalPanel.update(evaluator, clock.t); renderAlerts($('panel-alerts'), buses, meta, clock.t); controls.update(clock.t);
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

setupTabs();
if (location.hash.startsWith('#eda')) document.querySelector<HTMLButtonElement>('#tabs button[data-view="eda"]')?.click();   // enlace directo a la exploracion
startSimulator().catch(e => { $('view-sim').innerHTML = `<div style="padding:2rem"><h2>Simulador sin datos todavía</h2><pre style="color:#b00;white-space:pre-wrap">${(e as Error).message}</pre><p>La pestaña «Exploración de datos» funciona sin los modelos.</p></div>`; });
