export interface EdaData {
  retraso_por_punto: { k: number[]; media: number[]; mediana: number[]; p5: number[]; p95: number[]; std: number[] };
  faltantes_por_punto: number[];
  por_hora_salida: { hora: number[]; faltantes_pct: number[]; retraso_medio: number[]; vueltas: number[] };
  por_dia_semana: { dow: number[]; retraso_medio: number[]; vueltas: number[] };
  clases_por_semana: Record<string, number[]>;
  hist_retraso: { centros: number[]; n: number[] };
  eta2: Record<string, number>;
  correlacion_puntos: (number | null)[][];
  velocidad_por_tramo: { seg: number[]; media: number[]; frac_lenta: number[] };
  heatmap_velocidad: { horas: number[]; tramos: number[]; z: (number | null)[][] };
  vrel_por_hora: { hora: number[]; v_rel: number[] };
  puntos: { k: number; lat: number; lon: number; dispersion_m: number }[];
  clustering: { k: number; perfil: Record<string, number | string>[]; validacion: Record<string, number | Record<string, number>> };
  limpieza: Record<string, number | string>;
}
