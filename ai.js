// AI：C++ 引擎 (engine.wasm) + 神经网络 (TensorFlow.js)。界面代码在 index.html
const N_MOVES = 2086, PLANES = 18, BATCH = 8;

// 走法编号表，顺序与训练时一致；走法记作 起点*90+终点，点 = 行*9+列（红方在 0-4 行）
function moveTable() {
  const t = new Int16Array(8100).fill(-1);
  let n = 0;
  const add = (r, c, y, x) => { t[(r * 9 + c) * 90 + y * 9 + x] = n++; };
  const kn = [[-2, -1], [-1, -2], [-2, 1], [1, -2], [2, -1], [-1, 2], [2, 1], [1, 2]];
  for (let r = 0; r < 10; r++) for (let c = 0; c < 9; c++) {
    for (let y = 0; y < 10; y++) if (y !== r) add(r, c, y, c);
    for (let x = 0; x < 9; x++) if (x !== c) add(r, c, r, x);
    for (const [a, b] of kn) if (r + a >= 0 && r + a < 10 && c + b >= 0 && c + b < 9) add(r, c, r + a, c + b);
  }
  const diag = '0314 1403 0514 1405 2314 1423 2514 1425 9384 8493 9584 8495 7384 8473 7584 8475 ' +
    '2002 0220 2042 4220 0224 2402 4224 2442 2406 0624 2446 4624 0628 2806 4628 2846 ' +
    '7052 5270 7092 9270 5274 7452 9274 7492 7456 5674 7496 9674 5678 7856 9678 7896';
  for (const s of diag.split(' ')) add(...[...s].map(Number));
  return t;
}

// 让出主线程，使页面能刷新和响应点击（MessageChannel 比 setTimeout 延迟更小）
const pause = () => new Promise(done => {
  const { port1, port2 } = new MessageChannel();
  port1.onmessage = () => { port1.close(); done(); };
  port2.postMessage(0);
});

async function download(url, total, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} 下载失败 (${res.status})`);
  if (!res.body) return res.arrayBuffer();
  const reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress(Math.min(1, got / total));
  }
  const out = new Uint8Array(got);
  let p = 0;
  for (const x of parts) { out.set(x, p); p += x.length; }
  return out.buffer;
}

/** 若干行 base64 文本 -> 二进制（用于不便提供 .bin 文件的网站） */
function decodeRows(rows) {
  const parts = rows.map(r => Uint8Array.from(atob(r), c => c.charCodeAt(0)));
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out.buffer;
}

function halfToFloat(buf) {
  const h = new Uint16Array(buf), f = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) {
    const s = h[i] & 0x8000 ? -1 : 1, e = (h[i] >> 10) & 31, m = h[i] & 1023;
    f[i] = e === 0 ? s * m * 2 ** -24 : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return f;
}

class Net {
  async load(onProgress) {
    const info = await (await fetch('model.json')).json();
    let raw = await download(info.file, info.bytes, onProgress);
    if (info.file.endsWith('.json')) raw = decodeRows(JSON.parse(new TextDecoder().decode(raw)));
    const data = halfToFloat(raw);
    let best = null;
    for (const name of ['webgl', 'wasm']) {
      if (best && best.ms < 150) break;                      // 显卡已经够快，不必再试 CPU
      try {
        if (name === 'wasm') tf.wasm.setWasmPaths('lib/');
        const ms = await this.start(name, info, data);
        if (ms !== null && (!best || ms < best.ms)) best = { name, ms };
      } catch (e) { console.warn(`${name} 不可用`, e); }
    }
    if (best) {
      if (tf.getBackend() !== best.name) await this.start(best.name, info, data);
      return best.name;
    }
    throw new Error('这个浏览器无法运行神经网络，请换用新版 Chrome、Edge 或 Safari');
  }

  /** 切换到某种计算方式，返回算一批局面的毫秒数；不可用则返回 null */
  async start(name, info, data) {
    if (!await tf.setBackend(name)) return null;
    await tf.ready();
    if (this.w) this.w.forEach(t => t.dispose());
    this.build(info, data);
    const zero = new Float32Array(BATCH * 90 * PLANES);
    const { value } = await this.run(zero);                  // 第一次较慢，只用来检查结果是否正常
    if (!value.every(Number.isFinite)) return null;
    const t = performance.now();
    await this.run(zero);
    return performance.now() - t;
  }

  build(info, data) {
    let p = 0;
    this.blocks = info.blocks;
    this.w = info.shapes.map(shape => {
      const n = shape.reduce((a, b) => a * b, 1);
      return tf.tensor(data.subarray(p, p += n), shape);
    });
  }

  async run(planes) {
    const [logits, value] = tf.tidy(() => {
      let i = 0;
      const w = this.w;
      const conv = x => tf.add(tf.conv2d(x, w[i++], 1, 'same'), w[i++]);
      const dense = x => tf.add(tf.matMul(x, w[i++]), w[i++]);
      let x = tf.relu(conv(tf.tensor4d(planes, [BATCH, 10, 9, PLANES])));
      for (let b = 0; b < this.blocks; b++) x = tf.relu(tf.add(x, conv(tf.relu(conv(x)))));
      const pol = dense(tf.relu(conv(x)).reshape([BATCH, -1]));
      const val = tf.tanh(dense(tf.relu(dense(tf.relu(conv(x)).reshape([BATCH, -1])))));
      return [pol, val];
    });
    const out = await Promise.all([logits.data(), value.data()]);
    logits.dispose();
    value.dispose();
    return { logits: out[0], value: out[1] };
  }
}

export class AI {
  /** onProgress(0..1)；返回实际使用的计算方式 */
  async load(onProgress) {
    const stub = { fd_close: () => 0, fd_seek: () => 0, fd_write: () => 0 };
    const bytes = await (await fetch('engine.wasm')).arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, { wasi_snapshot_preview1: stub });
    this.c = instance.exports;
    this.c._initialize();
    const table = this.c.malloc(16200);
    new Int16Array(this.c.memory.buffer, table, 8100).set(moveTable());
    this.c.init_tables(table);
    this.pPlanes = this.c.malloc(BATCH * 90 * PLANES * 4);
    this.pLogits = this.c.malloc(BATCH * N_MOVES * 4);
    this.pValue = this.c.malloc(BATCH * 4);
    this.pMoves = this.c.malloc(512);
    this.pCount = this.c.malloc(512);
    this.pQ = this.c.malloc(8);
    this.net = new Net();
    this.backend = await this.net.load(onProgress);
    this.setup(true);
    return this.backend;
  }

  /** tactics：是否打开战术眼 */
  setup(tactics) {
    if (this.h) this.c.eng_free(this.h);
    const seed = BigInt(Math.floor(Math.random() * 2 ** 52));
    this.h = this.c.eng_create(1, BATCH, 0, 120, 1000, 0, 0, 0, 0, 2.0, 0.25, 0, 0.3, 0.3, 0.25,
      tactics ? 0.15 : 0, tactics ? 0.3 : 0, seed);
  }

  reset() { this.c.eng_reset(this.h, 0); }
  side() { return this.c.eng_side(this.h, 0); }              // 1 红走，-1 黑走
  inCheck() { return !!this.c.eng_check(this.h, 0); }
  /** 返回 2 未结束；1 红胜，-1 黑胜，0 和 */
  play(move) { return this.c.eng_play(this.h, 0, move); }

  board() {
    this.c.eng_board(this.h, 0, this.pMoves);
    return [...new Int8Array(this.c.memory.buffer, this.pMoves, 90)];
  }

  legal() {
    const n = this.c.eng_legal(this.h, 0, this.pMoves);
    return [...new Int32Array(this.c.memory.buffer, this.pMoves, n)];
  }

  root() {
    const n = this.c.eng_root(this.h, 0, this.pMoves, this.pCount, this.pQ), m = this.c.memory.buffer;
    const moves = [...new Int32Array(m, this.pMoves, n)], counts = [...new Int32Array(m, this.pCount, n)];
    return { moves, counts, q: new Float32Array(m, this.pQ, 1)[0] };
  }

  /** 搜索 visits 次，或到 maxMs 毫秒为止。cancelled() 为真时中止并返回 null */
  async search(visits, maxMs, cancelled = () => false, onStep = () => {}) {
    const t0 = performance.now();
    this.c.eng_target(this.h, 0, visits);
    for (;;) {
      const n = this.c.eng_collect(this.h, this.pPlanes, BATCH);
      if (!n) break;
      // 复制一份输入：等待显卡期间 wasm 内存可能扩容
      const x = new Float32Array(this.c.memory.buffer, this.pPlanes, BATCH * 90 * PLANES).slice();
      const { logits, value } = await this.net.run(x);
      new Float32Array(this.c.memory.buffer, this.pLogits, BATCH * N_MOVES).set(logits);
      new Float32Array(this.c.memory.buffer, this.pValue, BATCH).set(value);
      this.c.eng_apply(this.h, this.pLogits, this.pValue);
      if (cancelled()) { this.c.eng_target(this.h, 0, 0); return null; }
      const r = this.root(), done = r.counts.reduce((a, b) => a + b, 0);
      onStep(done / visits);
      await pause();
      if (cancelled()) { this.c.eng_target(this.h, 0, 0); return null; }
      if (performance.now() - t0 > maxMs && done > 0) break;
    }
    this.c.eng_target(this.h, 0, 0);
    return this.root();
  }
}
