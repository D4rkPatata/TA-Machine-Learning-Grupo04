import type { SimClock } from '../sim/clock';
import { SPEEDS } from '../config';
import { hhmmss } from '../utils/format';

export interface ControlHandlers { onDay: (date: string) => void; onRegimes: (on: boolean) => void }
const WEEKDAY = ['domingo', 'lunes', 'martes', 'miércoles', 'jueves', 'viernes', 'sábado'];
const dayLabel = (d: string) => `${d} (${WEEKDAY[new Date(d + 'T12:00:00').getDay()]})`;
/** Barra superior (dia, play/pausa, velocidad, congestion) y linea de tiempo inferior. */
export function mountControls(top: HTMLElement, bottom: HTMLElement, clock: SimClock, days: string[], h: ControlHandlers) {
  top.innerHTML = `
    <label title="Día de la semana de prueba que se reproduce">Día <select id="sel-day">${days.map(d => `<option value="${d}">${dayLabel(d)}</option>`).join('')}</select></label>
    <button id="btn-play" title="Inicia o pausa la reproducción del día">▶ Play</button>
    <label title="Cuántos segundos simulados pasan por cada segundo real">Velocidad <select id="sel-speed">${SPEEDS.map(s => `<option value="${s}" ${s === clock.speed ? 'selected' : ''}>${s}× (${s >= 60 ? s / 60 + ' min' : s + ' s'} por segundo)</option>`).join('')}</select></label>
    <label title="Pinta cada tramo de la ruta según qué tan congestionado suele estar a esta hora"><input type="checkbox" id="chk-reg" checked /> Mostrar congestión habitual del tramo</label>
    <button id="btn-help" title="Explica cada elemento de la pantalla">? Guía</button>
    <span id="clock-label" title="Hora simulada del día">--:--:--</span>`;
  bottom.innerHTML = `<input id="slider" type="range" min="${clock.start}" max="${clock.end}" step="1" value="${clock.t}" title="Arrastra para saltar a otra hora del día" />`;
  const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
  $('btn-play').onclick = () => { clock.toggle(); refresh(); };
  $<HTMLSelectElement>('sel-speed').onchange = e => clock.setSpeed(Number((e.target as HTMLSelectElement).value));
  $<HTMLSelectElement>('sel-day').onchange = e => h.onDay((e.target as HTMLSelectElement).value);
  $<HTMLInputElement>('chk-reg').onchange = e => h.onRegimes((e.target as HTMLInputElement).checked);
  $<HTMLInputElement>('slider').oninput = e => clock.seek(Number((e.target as HTMLInputElement).value));
  $('btn-help').onclick = () => document.getElementById('guide')?.toggleAttribute('hidden');
  const refresh = () => { $('btn-play').textContent = clock.playing ? '⏸ Pausa' : '▶ Play'; };
  return { update(t: number) { $('clock-label').textContent = hhmmss(t); ($('slider') as HTMLInputElement).value = String(Math.floor(t)); refresh(); },
           reset(c: SimClock) { const s = $('slider') as HTMLInputElement; s.min = String(c.start); s.max = String(c.end); s.value = String(c.t); } };
}
