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

// 放在 GitHub Pages 上时，同一份文件也能从 jsDelivr 的几个节点取到。国内各地快慢不同，同时用，谁快谁多下
export const HOME = new URL('.', location.href).href;
export const MIRRORS = location.hostname.endsWith('.github.io')
  ? ['fastly', 'gcore', 'cdn'].map(n =>
    `https://${n}.jsdelivr.net/gh/${location.hostname.split('.')[0]}/${location.pathname.split('/')[1]}@main/`)
  : [];

/** 下载一次。12 秒没有新数据、内容不对或被取消都算失败 */
async function fetchOnce(url, { valid = () => true, onBytes = () => {}, signal, fresh = false } = {}) {
  const stop = new AbortController(), abort = () => stop.abort();
  let timer, got = 0;
  const alive = () => { clearTimeout(timer); timer = setTimeout(abort, 12000); };
  if (signal?.aborted) abort();
  signal?.addEventListener('abort', abort);
  try {
    alive();
    const res = await fetch(url, { signal: stop.signal, cache: fresh ? 'reload' : 'default' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const parts = [];
    if (res.body) {
      const reader = res.body.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        alive();
        parts.push(value);
        onBytes(got += value.length);
      }
    } else parts.push(new Uint8Array(await res.arrayBuffer()));
    const out = new Uint8Array(await new Blob(parts).arrayBuffer());
    if (!valid(out)) throw new Error('内容不完整');
    return out;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', abort);
  }
}

/** 下载一个文件，失败自动重试。给了 mirrors 时，2.5 秒还没下完就再从下一个节点同时下，取最先完成的 */
async function download(path, mirrors = []) {
  const stop = new AbortController(), bases = [HOME, ...mirrors];
  const from = async (base, k) => {
    await wait(2500 * k);
    for (let tries = 0; ; tries++) {
      try { return await fetchOnce(base + path, { signal: stop.signal, fresh: tries > 0 }); } catch (e) {
        if (stop.signal.aborted || tries >= 11) throw e;
        await wait(Math.min(5000, 400 * (tries + 1)));
      }
    }
  };
  try { return await Promise.any(bases.map(from)); } catch { throw new Error(`网络不稳定，${path} 没有下载成功`); } finally { stop.abort(); }
}

const parseJSON = bytes => JSON.parse(new TextDecoder().decode(bytes));
const blobURL = (bytes, type) => URL.createObjectURL(new Blob([bytes], { type }));

async function script(path) {
  const el = document.createElement('script');
  el.src = blobURL(await download(path, MIRRORS), 'text/javascript');
  await new Promise((ok, no) => { el.onload = ok; el.onerror = () => no(new Error(`${path} 无法运行`)); document.head.append(el); });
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
  const store = await openStore(), out = new Uint8Array(info.bytes), n = info.sums.length;
  const size = i => Math.min(info.chunk, info.bytes - i * info.chunk);
  const valid = i => b => b.length === size(i) && checksum(b) === info.sums[i];
  const seen = new Array(n).fill(0), copies = new Array(n).fill(0), stops = seen.map(() => new AbortController());
  const have = new Set();
  let bad = 0;                                               // 网站自己的文件完整下载了，但内容对不上
  let todo = [], active = Date.now(), failed = false;
  const progress = (i, bytes) => {
    if (failed) return;                                      // 已经报错，别让进度文字盖住错误提示
    active = Date.now();
    seen[i] = Math.max(seen[i], Math.min(bytes, size(i)));
    onProgress(seen.reduce((a, b) => a + b, 0) / info.bytes);
  };
  const accept = (i, part) => { have.add(i); out.set(part, i * info.chunk); progress(i, size(i)); };

  for (let i = 0; i < n; i++) {
    const part = await store.get(`${info.version}-${i}`);
    if (part && valid(i)(part)) accept(i, part); else todo.push(i);
  }

  // 每个节点两条线路，从同一份清单领任务，快的节点自然领得多
  const worker = async (base, mirror) => {
    for (let fails = 0; have.size < n && !failed;) {
      if (Date.now() - active > 90000) throw new Error('网络不稳定，模型没有下载成功');
      let i = todo.shift();
      // 清单领完后，帮忙重下别人还没下完的，免得最后被一条慢线路拖住
      if (i === undefined) i = copies.findIndex((c, k) => c === 1 && !have.has(k));
      if (i < 0) { await wait(100); continue; }
      copies[i]++;
      try {
        const part = await fetchOnce(`${base}model/${info.version}_${String(i).padStart(2, '0')}.bin`,
          { valid: valid(i), onBytes: b => progress(i, b), signal: stops[i].signal, fresh: fails > 0 });
        fails = 0;
        if (have.has(i)) continue;
        accept(i, part);
        stops[i].abort();
        store.put(`${info.version}-${i}`, part);
      } catch (e) {
        if (have.has(i)) continue;
        if (--copies[i] === 0) todo.unshift(i);
        if (mirror && ++fails >= 3) return;                   // 这个节点不好用，不再用它
        if (!mirror) {
          fails++;
          if (e.message === '内容不完整' && ++bad >= 10) throw new Error('网站上的模型文件和 model.json 不配套，需要网站作者重新上传');
        }
        await wait(Math.min(5000, 400 * fails));
      }
    }
  };
  // 节点上的缓存可能还是旧版模型，版本一致才用
  const mirror = async base => {
    try { if (parseJSON(await fetchOnce(`${base}model.json`)).version !== info.version) return; } catch { return; }
    await Promise.all([worker(base, true), worker(base, true)]);
  };
  if (todo.length) MIRRORS.forEach(mirror);
  const own = MIRRORS.length ? 2 : 4;
  try { await Promise.all(Array.from({ length: own }, () => worker(HOME, false))); } catch (e) {
    failed = true;
    stops.forEach(x => x.abort());
    throw e;
  }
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
    const info = parseJSON(await download('model.json'));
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
          const f = 'tfjs-backend-wasm', simd = await download(`lib/${f}-simd.wasm`, MIRRORS);
          tf.wasm.setWasmPaths({
            [`${f}-simd.wasm`]: blobURL(simd, 'application/wasm'),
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
    this.v2 = info.arch === 'v2';
    this.moves?.dispose();
    const order = new Int32Array(N_MOVES);      // 走法编号 -> 起点*90+终点
    moveTable().forEach((id, move) => { if (id >= 0) order[id] = move; });
    this.moves = tf.tensor1d(order, 'int32');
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
      let pol;
      if (this.v2) {                            // 给“起点”和“终点”配对打分
        const flat = x.reshape([BATCH * 90, -1]), side = () => dense(flat).reshape([BATCH, 90, -1]);
        const from = side(), to = side();
        const score = tf.div(tf.matMul(from, to, false, true), Math.sqrt(from.shape[2]));
        pol = tf.add(tf.gather(score.reshape([BATCH, 8100]), this.moves, 1), w[i++]);
      } else pol = dense(tf.relu(conv(x)).reshape([BATCH, -1]));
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
    this.net = new Net();
    const [bytes, backend] = await Promise.all([download('engine.wasm'), this.net.load(onProgress)]);
    this.backend = backend;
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
