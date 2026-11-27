import { describe, expect, it } from 'vitest';
import { SimClock } from '../src/sim/clock';
import { buildEvalEvents, busesAt, lastStation } from '../src/sim/engine';
import { Evaluator } from '../src/sim/evaluator';
import type { DayData, Trip } from '../src/types';

const trip: Trip = { id: 1, vid: 7, lap: 1, sched: [100, 200, 300], real: [110, 230, null], pings: [[100, 0, 0, 10], [200, 1, 1, 20], [300, 2, 2, 30]],
  forecasts: [{ k: 0, t: 110, targets: [{ j: 1, yhat: 25, lo: 0, hi: 50, p: [0.1, 0.8, 0.1], persist: 10, hist: 20 }, { j: 2, yhat: 400, lo: 300, hi: 500, p: [0, 0.1, 0.9], persist: 10, hist: null }] }] };
const day: DayData = { date: '2025-01-27', daytype: 0, trips: [trip] };

describe('motor', () => {
  it('estacion y posicion', () => { expect(lastStation(trip, 150)).toBe(0); expect(lastStation(trip, 230)).toBe(1); const b = busesAt(day, 150)[0]; expect(b.lat).toBeCloseTo(0.5); expect(b.forecast?.k).toBe(0); expect(b.pLate).toBeCloseTo(0.1); });
  it('sin buses fuera de ventana', () => { expect(busesAt(day, 50)).toHaveLength(0); });
  it('eventos solo con real conocido (la estacion 2 no tiene hora real)', () => { const ev = buildEvalEvents(day); expect(ev).toHaveLength(1); expect(ev[0].real).toBe(30); });
  it('evaluador: error acumulado en el tiempo', () => { const e = new Evaluator(buildEvalEvents(day)); expect(e.statsAt(100).n).toBe(0); const s = e.statsAt(300); expect(s.n).toBe(1); expect(s.mae).toBe(5); expect(s.maePersist).toBe(20); expect(s.coverage).toBe(1); });
});
describe('reloj', () => { it('avanza segun velocidad y se detiene al final', () => { const c = new SimClock(0, 100); c.setSpeed(60); c.play(); c.tick(1); expect(c.t).toBe(60); c.tick(5); expect(c.t).toBe(100); expect(c.playing).toBe(false); }); });
