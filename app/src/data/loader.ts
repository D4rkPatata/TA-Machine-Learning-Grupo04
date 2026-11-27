import { DATA_BASE } from '../config';
import type { DayData, Meta, RegimeTable, RouteData } from '../types';

async function getJson<T>(name: string): Promise<T> {
  const r = await fetch(`${DATA_BASE}/${name}`); if (!r.ok) throw new Error(`No se pudo cargar ${name} (${r.status}). Ejecuta codigo/13_exportar_app.py`); return r.json() as Promise<T>;
}
export const loadMeta = () => getJson<Meta>('meta.json');
export const loadRoute = () => getJson<RouteData>('route.json');
export const loadRegimes = () => getJson<RegimeTable>('regimes.json');
export const loadDay = (date: string) => getJson<DayData>(`day-${date}.json`);
export const loadBaseMap = async () => (await fetch(`${import.meta.env.BASE_URL}img/mapa_base.json`)).json() as Promise<{ south: number; north: number; west: number; east: number }>;
