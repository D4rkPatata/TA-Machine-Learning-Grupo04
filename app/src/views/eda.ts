import { marked } from 'marked';
import { DATA_BASE } from '../config';
import type { EdaData } from './edaTypes';
import { card, draw, heatmap } from './charts';

const BASE = import.meta.env.BASE_URL;
const FIGS: { file: string; title: string; text: string }[] = [
  { file: 'eda_01_retraso_faltantes_por_punto.png', title: 'Retraso y faltantes por punto', text: 'El retraso crece a lo largo de la ruta y el punto 16 pierde el 27 % de los registros.' },
  { file: 'eda_02_retraso_factores.png', title: 'Factores del retraso', text: 'Hora de salida, vuelta y día pesan; el vehículo casi no.' },
  { file: 'eda_03_gps_basico.png', title: 'Datos GPS', text: 'Velocidad, pings por hora y por día, e intervalo entre pings.' },
  { file: 'eda_04_faltantes_dow_punto.png', title: 'Faltantes por día y punto', text: 'Los faltantes se concentran en pocos puntos de control.' },
  { file: 'eda_05_mapa_puntos_y_velocidad_tramo_hora.png', title: 'Mapa de los 18 puntos y velocidad por tramo × hora', text: 'La velocidad cambia mucho por tramo y poco por hora.' },
  { file: 'eda_06_velocidad_vs_retraso.png', title: 'Velocidad vs retraso', text: 'En cada tramo, ir más lento se asocia con acumular más retraso.' },
];
const SUBTABS = [['concl', 'Conclusiones'], ['graf', 'Gráficos'], ['limp', 'Limpieza'], ['vars', 'Variables'], ['clu', 'Clustering']] as const;

async function md(name: string): Promise<string> { const r = await fetch(`${BASE}content/${name}.md`); if (!r.ok) return `<p class="muted">No se encontró ${name}.md</p>`; return marked.parse(await r.text(), { async: false }) as string; }
const article = (html: string) => { const d = document.createElement('article'); d.className = 'md'; d.innerHTML = html; return d; };

export async function mountEda(root: HTMLElement) {
  const eda: EdaData = await (await fetch(`${DATA_BASE}/eda.json`)).json();
  root.innerHTML = `<p class="caption" style="max-width:1000px">Aquí se resume lo que encontramos en los datos antes de modelar: <b>Conclusiones</b> (lo más importante), <b>Gráficos</b> (interactivos), <b>Limpieza</b> (qué estaba mal en los datos y cómo se corrigió), <b>Variables</b> (qué información le damos al modelo) y <b>Clustering</b> (los 4 tipos de congestión).</p><nav class="subtabs">${SUBTABS.map(([id, t], i) => `<button data-sub="${id}" class="${i === 0 ? 'active' : ''}">${t}</button>`).join('')}</nav><div id="eda-body" class="eda-body"></div>`;
  const body = root.querySelector('#eda-body') as HTMLElement; const cache = new Map<string, HTMLElement>();
  const build: Record<string, () => Promise<HTMLElement>> = {
    concl: async () => article(await md('destacados_EDA')),
    limp: async () => article(await md('destacados_limpieza')),
    vars: async () => article(await md('destacados_feature_engineer')),
    clu: async () => article(await md('resultados_clustering') + ['clu_01_mapa_regimenes', 'clu_02_seleccion_k', 'clu_03_perfil_y_validacion'].map(f => `<figure><img src="${BASE}img/${f}.png" alt="${f}"/></figure>`).join('')),
    graf: async () => graficos(eda),
  };
  const show = async (id: string) => {
    root.querySelectorAll('.subtabs button').forEach(b => b.classList.toggle('active', (b as HTMLElement).dataset.sub === id));
    if (!cache.has(id)) cache.set(id, await build[id]()); body.replaceChildren(cache.get(id)!); body.scrollTop = 0;
  };
  root.querySelectorAll('.subtabs button').forEach(b => b.addEventListener('click', () => show((b as HTMLElement).dataset.sub!)));
  const init = location.hash.split(':')[1]; await show(init && build[init] ? init : 'concl');
}

function graficos(e: EdaData): HTMLElement {
  const g = document.createElement('div'); g.className = 'grid';
  const r = e.retraso_por_punto;
  draw(card(g, 'Retraso por punto de control', 'Los buses salen adelantados y se atrasan a lo largo de la vuelta; la dispersión se cuadruplica hacia el final.', true), { type: 'line', data: { labels: r.k.map(String), datasets: [
    { label: 'Media', data: r.media, borderColor: '#2b6cb0', tension: .2 }, { label: 'Mediana', data: r.mediana, borderColor: '#38a169', tension: .2 },
    { label: 'P5', data: r.p5, borderColor: '#a0aec0', borderDash: [4, 4], pointRadius: 0 }, { label: 'P95', data: r.p95, borderColor: '#a0aec0', borderDash: [4, 4], pointRadius: 0 }] },
    options: { scales: { y: { title: { display: true, text: 's' } }, x: { title: { display: true, text: 'punto de control' } } } } });
  draw(card(g, 'Pasos sin registro por punto', 'El 9.1 % de los pasos falta; el punto 16 llega al 27 %.'), { type: 'bar', data: { labels: e.faltantes_por_punto.map((_, i) => String(i)), datasets: [{ label: '% faltante', data: e.faltantes_por_punto, backgroundColor: '#dd6b20' }] } });
  const h = e.por_hora_salida;
  draw(card(g, 'Hora de salida: retraso medio y faltantes', 'Las salidas de la tarde se atrasan más y casi la mitad de las de las 20 h no registra sus pasos (faltantes no aleatorios).', true), { type: 'bar', data: { labels: h.hora.map(String), datasets: [
    { type: 'bar', label: 'Retraso medio (s)', data: h.retraso_medio, backgroundColor: '#3182ce', yAxisID: 'y' }, { type: 'line', label: '% faltantes', data: h.faltantes_pct, borderColor: '#e53e3e', yAxisID: 'y1' }] },
    options: { scales: { y: { position: 'left', title: { display: true, text: 's' } }, y1: { position: 'right', grid: { drawOnChartArea: false }, title: { display: true, text: '%' } } } } });
  const cs = e.clases_por_semana; const wk = Object.keys(cs);
  draw(card(g, 'Clases de puntualidad por semana', 'La proporción de adelantados / a tiempo / atrasados es estable entre semanas.'), { type: 'bar', data: { labels: wk, datasets: [
    { label: 'Adelantado', data: wk.map(w => cs[w][0]), backgroundColor: '#2b8cbe' }, { label: 'A tiempo', data: wk.map(w => cs[w][1]), backgroundColor: '#2ca25f' }, { label: 'Atrasado', data: wk.map(w => cs[w][2]), backgroundColor: '#de2d26' }] },
    options: { scales: { x: { stacked: true }, y: { stacked: true, max: 100 } } } });
  draw(card(g, 'Distribución del retraso', 'Centrada cerca de cero con cola larga hacia los atrasos (recortada a −25 a +42 min).'), { type: 'bar', data: { labels: e.hist_retraso.centros.map(String), datasets: [{ label: 'pasos', data: e.hist_retraso.n, backgroundColor: '#805ad5' }] }, options: { plugins: { legend: { display: false } }, scales: { x: { ticks: { maxTicksLimit: 10 } } } } });
  const eta = Object.entries(e.eta2).sort((a, b) => a[1] - b[1]);
  draw(card(g, '¿Qué explica el retraso? (varianza explicada)', 'Punto × hora de salida × día explica el 71 %; el vehículo menos del 1 %.'), { type: 'bar', data: { labels: eta.map(x => x[0]), datasets: [{ label: 'η²', data: eta.map(x => x[1]), backgroundColor: '#319795' }] }, options: { indexAxis: 'y', plugins: { legend: { display: false } } } });
  const v = e.velocidad_por_tramo;
  draw(card(g, 'Velocidad por tramo', 'Casi toda la variación de velocidad es espacial: hay tramos lentos (4, 7, 10, 11, 13) y rápidos (0, 2, 14, 15).'), { type: 'bar', data: { labels: v.seg.map(String), datasets: [
    { type: 'bar', label: 'Velocidad media (km/h)', data: v.media, backgroundColor: '#38a169', yAxisID: 'y' }, { type: 'line', label: '% de pings < 10 km/h', data: v.frac_lenta, borderColor: '#e53e3e', yAxisID: 'y1' }] },
    options: { scales: { y: { position: 'left' }, y1: { position: 'right', grid: { drawOnChartArea: false } } } } });
  draw(card(g, 'Velocidad relativa al tramo, por hora', 'Más rápida de madrugada y ~6 % más lenta entre las 18 y 19 h: la congestión temporal es débil.'), { type: 'line', data: { labels: e.vrel_por_hora.hora.map(String), datasets: [{ label: 'v_rel', data: e.vrel_por_hora.v_rel, borderColor: '#d69e2e', tension: .2 }] }, options: { plugins: { legend: { display: false } } } });
  const hm = e.heatmap_velocidad; heatmap(g, 'Velocidad media (km/h): tramo × hora', 'Las filas (tramos) se parecen entre sí a lo largo del día: el tramo manda, la hora casi no.', hm.z, hm.tramos.map(String), hm.horas.map(String), 17, 36);
  heatmap(g, 'Correlación del retraso entre puntos de control', 'Muy alta entre puntos vecinos; el retraso del inicio no predice el del final.', e.correlacion_puntos, e.retraso_por_punto.k.map(String), e.retraso_por_punto.k.map(String), -0.2, 1, true);
  const gal = document.createElement('section'); gal.className = 'gallery wide'; gal.innerHTML = '<h3>Figuras del análisis</h3>' + FIGS.map(f => `<figure><img src="${BASE}img/${f.file}" alt="${f.title}" loading="lazy"/><figcaption><b>${f.title}.</b> ${f.text}</figcaption></figure>`).join(''); g.appendChild(gal);
  return g;
}
