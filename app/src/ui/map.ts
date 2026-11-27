import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import type { BusState, Meta, RegimeTable, RouteData } from '../types';
import { COLORS } from '../config';

interface BaseMap { south: number; north: number; west: number; east: number }
/** Mapa Leaflet con una UNICA imagen de fondo (public/img/mapa_base.jpg, generada una vez con scripts/make_basemap.py): carga rapido y no depende de servidores de mosaicos.
 *  Dibuja la ruta coloreada por congestion, los puntos de control y los buses coloreados por riesgo de atraso. */
export class MapView {
  private map: L.Map; private segLayers: L.Polyline[] = []; private busMarkers = new Map<number, L.CircleMarker>();
  private showRegimes = true; private lastHourKey = '';
  constructor(el: HTMLElement, route: RouteData, private regimes: RegimeTable, private meta: Meta, base: BaseMap, private onSelect: (tripId: number) => void) {
    const bounds = L.latLngBounds([base.south, base.west], [base.north, base.east]);
    this.map = L.map(el, { zoomControl: true, minZoom: 11, maxZoom: 16, maxBounds: bounds.pad(0.05), maxBoundsViscosity: 0.9 });
    L.imageOverlay(`${import.meta.env.BASE_URL}img/mapa_base.jpg`, bounds).addTo(this.map);
    this.map.attributionControl.addAttribution('Mapa &copy; colaboradores de OpenStreetMap');
    this.segLayers = route.segments.map(seg => L.polyline(seg, { color: '#888', weight: 6, opacity: 0.9 }).addTo(this.map));
    for (const s of route.stations) L.circleMarker([s.lat, s.lon], { radius: 6, color: '#222', weight: 2, fillColor: '#fff', fillOpacity: 1 })
      .bindTooltip(`Punto de control ${s.k}${s.k === 0 ? ' (salida)' : s.k === route.stations.length - 1 ? ' (llegada)' : ''}`).addTo(this.map);
    this.map.fitBounds(L.latLngBounds(route.polyline as L.LatLngExpression[]).pad(0.05));
  }
  setRegimeLayer(on: boolean) { this.showRegimes = on; this.lastHourKey = ''; }
  /** Colorea cada tramo segun la fraccion de lecturas GPS congestionadas que suele haber a esa hora y tipo de dia. */
  paintRegimes(t: number, daytype: number) {
    const hour = Math.min(23, Math.floor(t / 3600)); const key = `${hour}-${daytype}-${this.showRegimes}`; if (key === this.lastHourKey) return; this.lastHourKey = key;
    this.segLayers.forEach((layer, seg) => {
      const f = this.regimes.frac_congestionado[seg]?.[hour]?.[daytype] ?? null;
      let color = '#888'; if (this.showRegimes && f !== null) color = f > 0.30 ? COLORS.regimes[0] : f > 0.15 ? COLORS.regimes[1] : f > 0.05 ? COLORS.regimes[2] : COLORS.regimes[3];
      layer.setStyle({ color });
    });
  }
  private busColor(b: BusState) { if (b.pLate === null) return COLORS.unknown; return b.pLate >= this.meta.umbral_alerta_p ? COLORS.late : b.pLate >= this.meta.umbral_alerta_p / 2 ? '#fdae61' : COLORS.ontime; }
  updateBuses(buses: BusState[], selected: number | null) {
    const alive = new Set<number>();
    for (const b of buses) {
      alive.add(b.trip.id); let m = this.busMarkers.get(b.trip.id);
      if (!m) { m = L.circleMarker([b.lat, b.lon], { radius: 8, weight: 2, color: '#000', fillOpacity: 1 }).addTo(this.map); m.on('click', () => this.onSelect(b.trip.id)); m.bindTooltip(`Bus ${b.trip.vid} · vuelta ${b.trip.lap} (clic para ver su detalle)`); this.busMarkers.set(b.trip.id, m); }
      m.setLatLng([b.lat, b.lon]); m.setStyle({ fillColor: this.busColor(b), weight: selected === b.trip.id ? 4 : 2, radius: selected === b.trip.id ? 11 : 8 });
      if (selected === b.trip.id) m.bringToFront();
    }
    for (const [id, m] of this.busMarkers) if (!alive.has(id)) { m.remove(); this.busMarkers.delete(id); }
  }
}
