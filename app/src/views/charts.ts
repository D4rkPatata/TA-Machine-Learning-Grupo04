import { Chart, type ChartConfiguration } from 'chart.js/auto';

/** Crea una tarjeta con titulo, grafico y una frase de lectura. Devuelve el canvas. */
export function card(parent: HTMLElement, title: string, caption: string, wide = false): HTMLCanvasElement {
  const d = document.createElement('div'); d.className = 'card' + (wide ? ' wide' : '');
  d.innerHTML = `<h3>${title}</h3><div class="chartbox"><canvas></canvas></div><p class="caption">${caption}</p>`; parent.appendChild(d); return d.querySelector('canvas')!;
}
export function draw(canvas: HTMLCanvasElement, cfg: ChartConfiguration) { return new Chart(canvas, { ...cfg, options: { responsive: true, maintainAspectRatio: false, animation: false, ...(cfg.options ?? {}) } }); }

/** Mapa de calor simple en HTML (filas x columnas). */
export function heatmap(parent: HTMLElement, title: string, caption: string, z: (number | null)[][], rows: string[], cols: string[], lo: number, hi: number, reverse = false) {
  const d = document.createElement('div'); d.className = 'card wide';
  const color = (v: number | null) => { if (v === null) return '#eee'; let f = Math.max(0, Math.min(1, (v - lo) / (hi - lo))); if (reverse) f = 1 - f; const r = Math.round(215 - 190 * f), g = Math.round(48 + 110 * f), b = Math.round(39 + 40 * f); return `rgb(${r},${g},${b})`; };
  d.innerHTML = `<h3>${title}</h3><div class="heat"><table><thead><tr><th></th>${cols.map(c => `<th>${c}</th>`).join('')}</tr></thead><tbody>` +
    z.map((row, i) => `<tr><th>${rows[i]}</th>${row.map(v => `<td style="background:${color(v)}" title="${v ?? ''}">${v === null ? '' : Math.abs(v) >= 10 ? Math.round(v) : v.toFixed(1)}</td>`).join('')}</tr>`).join('') + `</tbody></table></div><p class="caption">${caption}</p>`;
  parent.appendChild(d);
}
