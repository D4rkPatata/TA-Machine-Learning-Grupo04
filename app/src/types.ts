/** Contrato de datos entre el pipeline de Python (codigo/13_exportar_app.py) y la app. Todos los tiempos en segundos desde las 00:00 del dia. */
export interface Meta {
  generado: string;
  modelo_regresion: string;
  modelo_clasificacion: string;
  variables_regresion: number;
  k_regimenes: number;
  nombres_regimenes: string[];
  umbral_adelantado_s: number;   // -60
  umbral_atraso_s: number;       // 300
  umbral_alerta_p: number;       // probabilidad de atraso a partir de la cual se alerta (decision por costos)
  dias: string[];                // dias disponibles (semana de prueba S4)
  metricas_test: { mae_modelo: number; mae_persistencia: number; mae_historica: number; f1_macro: number };
}
export interface Station { k: number; lat: number; lon: number; sched_offset_min: number }
export interface RouteData {
  stations: Station[];
  polyline: [number, number][];
  segments: [number, number][][];          // 17 tramos (k -> k+1) para colorear por regimen
}
export interface RegimeTable {
  /** frac_congestionado[seg][hora][tipo_dia]: fraccion de pings en el regimen congestionado (null = sin dato) */
  frac_congestionado: (number | null)[][][];
  /** rango medio normalizado 0 (congestionado) .. 1 (fluido) */
  rango: (number | null)[][][];
}
export interface Target {
  j: number;
  yhat: number;                 // retraso predicho (s)
  lo: number; hi: number;       // intervalo de prediccion conformalizado (s)
  p: [number, number, number];  // P(adelantado), P(a tiempo), P(atrasado), calibradas
  persist: number;              // baseline persistencia
  hist: number | null;          // baseline media historica
}
export interface Forecast { k: number; t: number; targets: Target[] }
export interface Trip {
  id: number; vid: number; lap: number;
  sched: number[];                           // 18 horas programadas
  real: (number | null)[];                   // 18 horas reales (null = paso no registrado)
  pings: [number, number, number, number][]; // [t, lat, lon, velocidad]
  forecasts: Forecast[];                     // una por cada estacion k observada
}
export interface DayData { date: string; daytype: 0 | 1 | 2; trips: Trip[] }

/** Evento de evaluacion: ocurre cuando el bus llega a la estacion j y se conoce el retraso real. */
export interface EvalEvent {
  t: number; trip: number; k: number; j: number;
  yhat: number; lo: number; hi: number; p: [number, number, number];
  persist: number; hist: number | null; real: number;
}
export interface BusState {
  trip: Trip; lat: number; lon: number; speed: number;
  lastK: number;                   // ultima estacion pasada (-1 si aun no sale)
  forecast: Forecast | null;       // ultimo pronostico emitido
  currentDelay: number | null;     // retraso en la ultima estacion pasada
  pLate: number | null;            // P(atraso) para la proxima estacion
}
