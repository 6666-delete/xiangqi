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

const wait = ms => new Promise(done => setTimeout(done, ms));

/** 下载一个文件。网络断开或 15 秒没有新数据就重来，最多 12 次 */
async function download(url, { valid = () => true, onBytes = () => {} } = {}) {
  for (let tries = 1; ; tries++) {
    const stop = new AbortController();
    let got = 0, timer;
    const alive = () => { clearTimeout(timer); timer = setTimeout(() => stop.abort(), 15000); };
    try {
      alive();
      // 重试时绕过浏览器缓存，以免反复拿到损坏的内容
      const res = await fetch(url, { signal: stop.signal, cache: tries > 1 ? 'reload' : 'default' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const parts = [];
      if (res.body) {
        const reader = res.body.getReader();
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          alive();
          parts.push(value);
          got += value.length;
          onBytes(value.length);
        }
      } else parts.push(new Uint8Array(await res.arrayBuffer()));
      const out = new Uint8Array(await new Blob(parts).arrayBuffer());
      if (!valid(out)) throw new Error('内容不完整');
      return out;
    } catch (e) {
      onBytes(-got);
      if (tries >= 12) throw new Error(`网络不稳定，${url.split('?')[0]} 没有下载成功`);
      await wait(Math.min(5000, 400 * tries));
    } finally { clearTimeout(timer); }
  }
}

/** 加载脚本，失败时重试 */
async function script(src) {
  for (let tries = 1; ; tries++) {
    const el = document.createElement('script');
    el.src = tries > 1 ? `${src}?t=${tries}` : src;
    const ok = await new Promise(done => { el.onload = () => done(true); el.onerror = () => done(false); document.head.append(el); });
    if (ok) return;
    el.remove();
    if (tries >= 8) throw new Error(`网络不稳定，${src} 没有下载成功`);
    await wait(500 * tries);
  }
}

/** 把下好的模型小块存在浏览器里，刷新或下次打开不必重下。浏览器不支持时什么都不存 */
async function openStore() {
  const ask = req => new Promise((ok, no) => { req.onsuccess = () => ok(req.result); req.onerror = req.onblocked = () => no(req.error); });
  try {
    const req = indexedDB.open('xiangqi', 1);
    req.onupgradeneeded = () => req.result.createObjectStore('model');
    const db = await ask(req), box = mode => db.transaction('model', mode).objectStore('model');
    return {
      get: k => ask(box('readonly').get(k)).catch(() => undefined),
      put: (k, v) => ask(box('readwrite').put(v, k)).catch(() => {}),
      async prune(version) {                                  // 删掉旧版模型
        const keys = await ask(box('readonly').getAllKeys()).catch(() => []);
        for (const k of keys) if (!k.startsWith(version)) ask(box('readwrite').delete(k)).catch(() => {});
      },
    };
  } catch { return { get: async () => undefined, put: async () => {}, prune: async () => {} }; }
}

function checksum(bytes) {                                    // FNV-1a，与 export_web.py 一致
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) h = Math.imul(h ^ bytes[i], 0x01000193);
  return h >>> 0;
}

async function downloadModel(info, onProgress) {
  const store = await openStore(), out = new Uint8Array(info.bytes);
  let got = 0, next = 0;
  const onBytes = n => { got += n; onProgress(Math.min(1, got / info.bytes)); };
  const worker = async () => {
    while (next < info.sums.length) {
      const i = next++, key = `${info.version}-${i}`, size = Math.min(info.chunk, info.bytes - i * info.chunk);
      const valid = b => b.length === size && checksum(b) === info.sums[i];
      let part = await store.get(key);
      if (part && valid(part)) onBytes(size);
      else {
        part = await download(`model/${String(i).padStart(2, '0')}.bin?v=${info.version}`, { valid, onBytes });
        store.put(key, part);
      }
      out.set(part, i * info.chunk);
    }
  };
  await Promise.all([worker(), worker(), worker(), worker()]);
  store.prune(info.version);
  return out.buffer;
}

/** 还原权重：矩阵按输出通道存为 8 位整数加一个比例，偏置为 32 位小数 */
function unpack(buf, shapes) {
  let at = 0;
  const floats = n => { const a = new Float32Array(buf.slice(at, at + 4 * n)); at += 4 * n; return a; };
  return shapes.map(shape => {
    const n = shape.reduce((a, b) => a * b, 1), c = shape[shape.length - 1];
    if (shape.length === 1) return floats(n);
    const scale = floats(c), q = new Int8Array(buf, at, n), w = new Float32Array(n);
    at += n;
    for (let i = 0; i < n; i++) w[i] = q[i] * scale[i % c];
    return w;
  });
}

class Net {
  async load(onProgress) {
    const info = JSON.parse(new TextDecoder().decode(await download('model.json')));
    const [raw] = await Promise.all([
      downloadModel(info, onProgress),
      script('lib/tf.min.js').then(() => script('lib/tf-backend-wasm.min.js')),
    ]);
    const data = unpack(raw, info.shapes);
    let best = null;
    for (const name of ['webgl', 'wasm']) {
      if (best && best.ms < 150) break;                      // 显卡已经够快，不必再试 CPU
      try {
        if (name === 'wasm') {
          const f = 'tfjs-backend-wasm', simd = await download(`lib/${f}-simd.wasm`);
          tf.wasm.setWasmPaths({
            [`${f}-simd.wasm`]: URL.createObjectURL(new Blob([simd], { type: 'application/wasm' })),
            [`${f}.wasm`]: `lib/${f}.wasm`, [`${f}-threaded-simd.wasm`]: `lib/${f}-simd.wasm`,
          });
        }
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
    this.blocks = info.blocks;
    this.w = info.shapes.map((shape, i) => tf.tensor(data[i], shape));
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
    const bytes = await download('engine.wasm');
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
