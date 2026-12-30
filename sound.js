// 音乐和音效：全部现场合成，不下载音频文件。界面代码在 index.html

const TAU = 2 * Math.PI, MUSIC = .42;                       // MUSIC：音乐音量
const make = (rate, sec, f) => Float32Array.from({ length: Math.round(rate * sec) }, (_, i) => f(i / rate));
/** 若干个衰减的正弦波叠加：[频率, 音量, 衰减秒数] */
const ring = (t, parts) => parts.reduce((s, [f, a, d]) => s + a * Math.exp(-t / d) * Math.sin(TAU * f * t), 0);
const noise = () => Math.random() * 2 - 1;

const clack = t => t < 0 ? 0 : ring(t, [[190, .7, .03], [870, .5, .018], [1630, .35, .011], [2750, .2, .006]]) + .5 * noise() * Math.exp(-t / .0025);
const drum = t => t < 0 ? 0 : 1.1 * Math.exp(-t / .2) * Math.sin(TAU * (68 * t + 4.2 * (1 - Math.exp(-t / .035)))) + .3 * noise() * Math.exp(-t / .008);

export const EFFECTS = {
  move: r => make(r, .25, t => .8 * clack(t)),
  capture: r => make(r, .4, t => .8 * clack(t) + .9 * clack((t - .055) * .8) + .7 * ring(Math.max(0, t - .055), [[95, 1, .07]])),
  // 将军：咚咚两声鼓，加一声小锣
  check: r => make(r, 1.5, t => .8 * drum(t) + drum(t - .2)
    + (t < .2 ? 0 : .3 * ring(t - .2, [[523, .5, .5], [787, .45, .4], [1130, .35, .3], [1571, .25, .2], [2212, .15, .12]]))),
};

const SOFT = .25;                                             // 越大音色越闷、衰减越快

/** 拨弦（类似古筝）：一小段噪声在“弦”里来回反射，逐渐变柔 */
export function pluck(rate, freq, sec = 3.2) {
  const n = Math.round(rate * sec), out = new Float32Array(n), period = rate / freq, len = Math.floor(period - SOFT), frac = period - SOFT - len;
  const line = Float32Array.from({ length: len }, noise);
  for (let k = 0; k < 3; k++) for (let i = 0; i < len; i++) line[i] = (line[i] + line[(i + 1) % len]) / 2;   // 起音不要太尖
  const keep = Math.pow(.001, 1 / (freq * (2.5 + 700 / freq)));
  let last = 0, ax = 0, ay = 0;
  const c = (1 - frac) / (1 + frac);                          // 微调音高，否则高音会走音
  for (let i = 0; i < n; i++) {
    const x = line[i % len], avg = keep * ((1 - SOFT) * x + SOFT * last);
    last = x;
    ay = c * (avg - ay) + ax;
    ax = avg;
    line[i % len] = ay;
    out[i] = x * Math.min(1, (n - i) / (rate * .3));
  }
  let peak = 0;
  for (const x of out) peak = Math.max(peak, Math.abs(x));
  return out.map(x => x / peak);
}

// 自编的五声音阶小曲。每个乐句 16 拍：[第几拍, 音]，音为简谱 1 2 3 5 6，加 10 高八度，减 10 低八度
const PHRASES = [
  [[0, 3], [2, 5], [3, 6], [4, 5], [8, 3], [9, 2], [10, 1], [11, 2], [12, 3]],
  [[0, 5], [1, 6], [2, 11], [3, 6], [4, 5], [5, 3], [6, 5], [8, 2], [9, 3], [10, 5], [11, 3], [12, 2]],
  [[0, 6], [2, 11], [3, 6], [4, 5], [5, 6], [6, 3], [8, 5], [9, 3], [10, 2], [11, 1], [12, 2], [14, 3]],
  [[0, 3], [1, 2], [2, 1], [3, -4], [4, 1], [6, 2], [7, 3], [8, 2], [9, 1], [10, -4], [11, -5], [12, 1]],
];
const BASS = [[1, 5, 1, 6], [1, 5, 2, 5], [6, 3, 1, 5], [1, 6, 2, 1]];
const STEP = { 1: 0, 2: 2, 3: 4, 5: 7, 6: 9 }, BEAT = .72;
/** 简谱音 -> 频率，1 = D4 */
export const pitch = n => {
  const oct = n > 10 ? 1 : n < 0 ? -1 : 0;
  return 293.66 * 2 ** ((STEP[n - 10 * oct] + 12 * oct) / 12);
};

export class Sound {
  constructor(prefs) {
    this.music = prefs.music ?? true;
    this.effects = prefs.effects ?? true;
    this.cache = {};
    // 浏览器规定：用户点过页面之后才能出声
    const unlock = () => this.start();
    addEventListener('click', unlock);
    addEventListener('keydown', unlock);
    document.addEventListener('visibilitychange', () => {     // 切到后台时安静
      if (!this.ctx) return;
      if (document.hidden) this.ctx.suspend(); else this.ctx.resume();
    });
  }

  start() {
    if (this.ctx) { if (this.ctx.state !== 'running' && !document.hidden) this.ctx.resume(); return; }
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    const c = this.ctx = new Ctx();
    c.resume();
    this.fx = c.createGain();
    this.fx.gain.value = .45;
    this.fx.connect(c.destination);
    // 音乐：直达声 + 一点回响
    this.bus = c.createGain();
    this.bus.gain.value = this.music ? MUSIC : 0;
    const echo = c.createConvolver(), wet = c.createGain(), tail = c.createBuffer(2, c.sampleRate * 2, c.sampleRate);
    for (let ch = 0; ch < 2; ch++) tail.copyToChannel(make(c.sampleRate, 2, t => noise() * Math.exp(-t / .45)), ch);
    echo.buffer = tail;
    wet.gain.value = .5;
    this.bus.connect(c.destination);
    this.bus.connect(echo).connect(wet).connect(c.destination);
    this.at = c.currentTime + .3;
    this.phrase = 0;
    setInterval(() => this.compose(), 700);
    this.compose();
  }

  buffer(key, render) {
    if (!this.cache[key]) {
      const data = render(this.ctx.sampleRate);
      this.cache[key] = this.ctx.createBuffer(1, data.length, this.ctx.sampleRate);
      this.cache[key].copyToChannel(data, 0);
    }
    return this.cache[key];
  }

  sound(buffer, when, volume, out) {
    const src = this.ctx.createBufferSource(), g = this.ctx.createGain();
    src.buffer = buffer;
    g.gain.value = volume;
    src.connect(g).connect(out);
    src.start(Math.max(when, this.ctx.currentTime));
  }

  note(n, when, volume) { this.sound(this.buffer(`n${n}`, r => pluck(r, pitch(n))), when, volume, this.bus); }

  /** 快奏完时接上下一句。每遍略有不同，四句之后停一会儿 */
  compose() {
    if (!this.music || this.ctx.state !== 'running') return;
    const now = this.ctx.currentTime;
    if (this.at < now) this.at = now + .2;
    if (this.at - now > 3) return;
    const k = this.phrase++ % PHRASES.length, high = Math.random() < .25;
    for (const [beat, n] of PHRASES[k]) {
      const t = this.at + beat * BEAT + Math.random() * .025, m = high && n > 0 && n < 10 ? n + 10 : n;
      this.note(m, t, (beat % 4 ? .6 : .8) * (high ? .7 : 1));
      if (beat % 4 === 0 && Math.random() < .3 && n > 0 && n < 10) this.note(n + 10, t + .09, .25);
    }
    BASS[k].forEach((n, i) => this.note(n - 10, this.at + i * 4 * BEAT, .55));
    this.at += (16 + (k === PHRASES.length - 1 ? 6 : 0)) * BEAT;
  }

  play(name, delay = 0) {
    if (!this.effects || this.ctx?.state !== 'running') return;
    this.sound(this.buffer(name, EFFECTS[name]), this.ctx.currentTime + delay, 1, this.fx);
  }

  /** 终局的一串音：赢往上走，输往下走 */
  finish(outcome, delay) {
    if (!this.effects || this.ctx?.state !== 'running') return;
    const tune = { win: [1, 3, 5, 11, 13, 15], lose: [6, 5, 3, 2, 1, -4], draw: [3, 5, 3] }[outcome];
    tune.forEach((n, i) => this.sound(this.buffer(`n${n}`, r => pluck(r, pitch(n))),
      this.ctx.currentTime + delay + i * (outcome === 'win' ? .13 : .24), .6, this.fx));
  }

  set(kind, on) {
    this[kind] = on;
    if (kind !== 'music' || !this.ctx) return;
    this.bus.gain.setTargetAtTime(on ? MUSIC : 0, this.ctx.currentTime, .15);
    if (on) this.compose();
  }
}
