export const hhmmss = (s: number) => { const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = Math.floor(s % 60); return [h, m, x].map(v => String(v).padStart(2, '0')).join(':'); };
export const hhmm = (s: number) => hhmmss(s).slice(0, 5);
export const secToMinSigned = (s: number) => `${s >= 0 ? '+' : '−'}${(Math.abs(s) / 60).toFixed(1)} min`;
/** Retraso en palabras: "2.3 min atrasado", "1.0 min adelantado" o "a tiempo". */
export const delayWords = (s: number) => Math.abs(s) < 30 ? 'a tiempo' : `${(Math.abs(s) / 60).toFixed(1)} min ${s > 0 ? 'atrasado' : 'adelantado'}`;
export const pct = (p: number, d = 0) => `${(p * 100).toFixed(d)}%`;
