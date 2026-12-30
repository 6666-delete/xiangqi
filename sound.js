// 音效现场合成；背景音乐播放 music.mp3（出处见 index.html 页脚）。界面代码在 index.html

import { HOME, MIRRORS } from './ai.js';

const TAU = 2 * Math.PI, MUSIC = .4;                        // MUSIC：音乐音量 0..1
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

const STEP = { 1: 0, 2: 2, 3: 4, 5: 7, 6: 9 };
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
    this.ready = false;                                       // AI 加载完再下载音乐，不抢网速
    // 浏览器规定：用户点过页面之后才能出声
    const unlock = () => this.start();
    addEventListener('click', unlock);
    addEventListener('keydown', unlock);
    document.addEventListener('visibilitychange', () => {     // 切到后台时安静
      if (this.ctx) document.hidden ? this.ctx.suspend() : this.ctx.resume();
      this.tune();
    });
  }

  start() {
    this.touched = true;
    this.tune();
    if (this.ctx) { if (this.ctx.state !== 'running' && !document.hidden) this.ctx.resume(); return; }
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    const c = this.ctx = new Ctx();
    c.resume();
    this.fx = c.createGain();
    this.fx.gain.value = .45;
    this.fx.connect(c.destination);
  }

  /** 按当前状态播放或暂停背景音乐 */
  tune() {
    const on = this.music && this.touched && this.ready && !document.hidden;
    if (on && !this.song) {
      const from = [HOME, ...MIRRORS];                        // 一个节点下不动就换下一个
      this.song = new Audio(`${from.shift()}music.mp3`);
      this.song.onerror = () => { if (from.length) { this.song.src = `${from.shift()}music.mp3`; this.tune(); } };
      this.song.loop = true;
      this.song.volume = MUSIC;
    }
    if (on) this.song.play().catch(() => {}); else this.song?.pause();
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
    this.tune();
  }
}
