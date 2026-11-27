/** Reloj simulado (no es tiempo real): avanza `speed` segundos simulados por cada segundo real. */
export class SimClock {
  t: number; playing = false; speed = 60;
  private listeners: ((t: number) => void)[] = [];
  constructor(public start: number, public end: number) { this.t = start; }
  onChange(fn: (t: number) => void) { this.listeners.push(fn); }
  private emit() { this.listeners.forEach(fn => fn(this.t)); }
  tick(dtRealSeconds: number) {
    if (!this.playing) return;
    this.t = Math.min(this.end, this.t + dtRealSeconds * this.speed);
    if (this.t >= this.end) this.playing = false;
    this.emit();
  }
  play() { if (this.t >= this.end) this.t = this.start; this.playing = true; }
  pause() { this.playing = false; }
  toggle() { this.playing ? this.pause() : this.play(); }
  seek(t: number) { this.t = Math.max(this.start, Math.min(this.end, t)); this.emit(); }
  setSpeed(s: number) { this.speed = s; }
}
