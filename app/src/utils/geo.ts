/** Interpolacion lineal de posicion en una lista de pings ordenados por tiempo. */
export function interpolatePing(pings: [number, number, number, number][], t: number): { lat: number; lon: number; speed: number } | null {
  if (!pings.length || t < pings[0][0] || t > pings[pings.length - 1][0]) return null;
  let lo = 0, hi = pings.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (pings[mid][0] <= t) lo = mid; else hi = mid; }
  const a = pings[lo], b = pings[hi]; const span = b[0] - a[0];
  // si el hueco entre pings es grande (>3 min) no se interpola: el bus se queda en el ultimo punto conocido
  if (span <= 0 || span > 180) return { lat: a[1], lon: a[2], speed: a[3] };
  const f = (t - a[0]) / span; return { lat: a[1] + (b[1] - a[1]) * f, lon: a[2] + (b[2] - a[2]) * f, speed: a[3] + (b[3] - a[3]) * f };
}
