// 棋谱：保存在浏览器里，也能存成文件（PGN）或从文件读入。界面代码在 index.html

const KEY = 'xiangqi-games-v1', COLS = 'ABCDEFGHI';
export const OUTCOME = { 1: '红胜', '-1': '黑胜', 0: '和棋', 2: '未下完' };
const PGN_RESULT = { 1: '1-0', '-1': '0-1', 0: '1/2-1/2', 2: '*' };

export function listGames() {
  try { return JSON.parse(localStorage.getItem(KEY)) || []; } catch { return []; }
}
/** 写不进去（空间满或浏览器禁止）时返回 false */
function write(list) {
  try { localStorage.setItem(KEY, JSON.stringify(list)); return true; } catch { return false; }
}
/** 存一局。id 相同则更新原来那条 */
export function saveGame(game) { return write([game, ...listGames().filter(g => g.id !== game.id)]); }
export function deleteGame(id) { return write(listGames().filter(g => g.id !== id)); }

export const today = () => { const d = new Date(), p = n => String(n).padStart(2, '0'); return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`; };

const iccs = m => [Math.floor(m / 90), m % 90].map(s => COLS[8 - s % 9] + Math.floor(s / 9)).join('-');

/** 通用的象棋 PGN 格式，其他象棋软件也能打开 */
export function toPGN(g) {
  const tag = (k, v) => `[${k} "${String(v).replace(/["\\]/g, '')}"]\n`;
  let s = tag('Game', 'Chinese Chess') + tag('Event', '象棋 AI 对弈') + tag('Date', g.date.replaceAll('-', '.'))
    + tag('Red', g.red) + tag('Black', g.black) + tag('Result', PGN_RESULT[g.result]) + tag('Format', 'ICCS') + '\n';
  for (let i = 0; i < g.moves.length; i += 2) s += `${i / 2 + 1}. ${g.moves.slice(i, i + 2).map(iccs).join(' ')}\n`;
  return s + PGN_RESULT[g.result] + '\n';
}

/** 不同写法统一成一种，便于比较：車→车、相→象、二→2 …… */
export function plain(text) {
  const from = '車俥硨馬傌砲包仕相帥帅將将卒進後二三四五六七八九一１２３４５６７８９', to = '车车车马马炮炮士象王王王王兵进后234567891123456789';
  return [...text].map(c => { const i = from.indexOf(c); return i < 0 ? c : to[i]; }).join('');
}
const PIECE = { R: '车', N: '马', H: '马', B: '象', E: '象', A: '士', K: '王', C: '炮', P: '兵' };
const WAY = { '.': '平', '=': '平', '+': '进', '-': '退' };

/** 读棋谱文件：返回 { red, black, date, result, tokens }，tokens 里是坐标走法（数字）或统一写法的中文着法 */
export function parseFile(buffer) {
  let text;
  try { text = new TextDecoder('utf-8', { fatal: true }).decode(buffer); } catch { text = new TextDecoder('gb18030').decode(buffer); }
  const tags = {};
  text = text.replace(/^\s*\[(\w+)\s+"([^"]*)"\s*\]/gm, (_, k, v) => { tags[k.toLowerCase()] ??= v.trim(); return ''; });
  if (tags.fen && !/^rnbakabnr\/9\/1c5c1\/p1p1p1p1p\/9\/9\/P1P1P1P1P\/1C5C1\/9\/RNBAKABNR/.test(tags.fen)) throw new Error('这是残局或让子棋谱，目前只支持从开局开始的棋谱');
  text = text.replace(/\{[^}]*\}|;.*$/gm, ' ');
  let tokens = (text.match(/\b[A-I]\d-?[A-I]\d\b/gi) || []).map(t => {
    const [a, b] = t.toUpperCase().replace('-', '').match(/../g).map(q => +q[1] * 9 + 8 - COLS.indexOf(q[0]));
    return a * 90 + b;
  });
  if (!tokens.length) tokens = plain(text).match(/(?:[前中后][车马象士炮兵]|[1-5][兵]|[车马象士王炮兵][1-9])[进退平][1-9]/g) || [];
  if (!tokens.length) tokens = (text.match(/\b[RNHBEAKCP][1-9+\-.][.=+\-][1-9]/gi) || []).map(t => {
    const p = PIECE[t[0].toUpperCase()], x = t[1];
    return (x === '+' ? '前' + p : x === '-' ? '后' + p : x === '.' ? '中' + p : p + x) + WAY[t[2]] + t[3];
  });
  if (!tokens.length) throw new Error('没有在文件里找到象棋着法');
  const r = tags.result || text.match(/1-0|0-1|1\/2-1\/2/)?.[0];
  return { red: tags.red || '红方', black: tags.black || '黑方', date: (tags.date || '').replaceAll('.', '-').replace(/[-?]+$/, ''),
    result: { '1-0': 1, '0-1': -1, '1/2-1/2': 0 }[r] ?? 2, tokens };
}
