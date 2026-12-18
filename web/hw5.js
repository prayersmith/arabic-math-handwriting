/* HW5: قراءة المعادلة المكتوبة بالقلم ببنيتها (كسر، أس، جذر).
   محلل البنية الهندسي (StructEngine) يحدد المواضع، والنموذج الموحد (v5) يقرأ كل جزء.
   المخرج: tokens (رموز مع بدائلها وضرباتها) وtree (شجرة) وtext (نص خطي بـ ^ و/ و√). */
(function (root) {
  'use strict';
  const OPS = '=+−×÷<>≤≥≠±';
  function make(HW, SE, ortNS, session, vocab) {
    const key = p => p[0].toFixed(6) + ',' + p[1].toFixed(6);
    async function lab(st, ids) { // يقرأ الضربات ids معاً ويعيد لكل حرف رقم الضربة التي قُرئ منها
      ids = ids.slice().sort((a, b) => a - b); if (!ids.length) return [];
      const S = ids.map(i => st[i]); const P = HW.prep(S);
      const first = new Map(); S.forEach((s, k) => first.set(key(s[0]), ids[k]));
      const pl = []; for (const s of P) { const l = first.has(key(s[0])) ? first.get(key(s[0])) : ids[0]; for (let j = 0; j < s.length; j++) pl.push(l); }
      const enc = HW.encode(P);
      const out = await session.run({ ink: new ortNS.Tensor('float32', enc.data, [1, enc.T, 3]) }); const L = out.logits;
      const sy = HW.post(HW.decode(L.data, L.dims[1], L.dims[2], vocab, 5), enc.xs); const n = enc.xs.length;
      return sy.map(s => { const i = Math.min(2 * s.t, n - 1); const j = enc.T >= pl.length ? i : Math.round(i * (pl.length - 1) / Math.max(n - 1, 1));
        return { ch: s.ch, conf: s.conf, alts: s.alts, x: enc.xs[i], sid: pl[Math.min(j, pl.length - 1)] }; });
    }
    const simple = n => n.type === 'sym' || (n.type === 'seq' && n.items.every(simple));
    function strokesOf(n) { const o = []; const c = k => { if (!k) return; if (k.type === 'sym') { o.push(...k.strokes); return; } if (k.type === 'frac' || k.type === 'root') { o.push(...k.strokes); return; } (k.items || []).forEach(c); c(k.base); (k.sup || []).forEach(c); (k.sub || []).forEach(c); }; c(n); return o; }
    function pieces(node, out, noInline) {
      if (node.type === 'seq') { for (const it of node.items) pieces(it, out, noInline); return out; }
      const addRun = ids => { const l = out[out.length - 1]; if (l && l.run) l.run.push(...ids); else out.push({ run: ids.slice() }); };
      if (node.type === 'sym') { addRun(node.strokes); return out; }
      if (node.type === 'script') { pieces(node.base, out, noInline); if (node.sup && node.sup.length) out.push({ sup: node.sup });
        if (node.sub && node.sub.length) { const ids = []; node.sub.forEach(k => ids.push(...strokesOf(k))); addRun(ids); } return out; }
      if (!noInline && node.type === 'root' && !node.index && simple(node.body)) { addRun(node.strokes); return out; }
      out.push({ node }); return out;
    }
    async function readSeq(node, st, toks, noInline) {
      const pcs = pieces(node, [], noInline); const items = [];
      const runs = pcs.filter(p => p.run); let ctx = null;
      if (runs.length > 1) { const all = []; runs.forEach(r => all.push(...r.run)); ctx = await lab(st, all); }
      const push = chars => { for (const c of chars) { toks.push({ ch: c.ch, conf: c.conf, alts: c.alts, strokes: [c.sid] }); items.push({ t: 'sym', i: toks.length - 1 }); } };
      for (let k = 0; k < pcs.length; k++) { const p = pcs[k];
        if (p.run) { const set = new Set(p.run); const inC = ctx ? ctx.filter(c => set.has(c.sid)) : [];
          push(ctx && p.run.length <= 3 && inC.length ? inC : await lab(st, p.run)); }
        else if (p.sup) { const sid = []; p.sup.forEach(n => sid.push(...strokesOf(n))); const sset = new Set(sid); let supItems = null;
          const prev = pcs[k - 1];
          if (prev && prev.run) { const a = await lab(st, prev.run), b = await lab(st, prev.run.concat(sid));
            const pa = a.map(c => c.ch).join(''), pb = b.map(c => c.ch).join('');
            if (pb.length > pa.length && pb.startsWith(pa)) { const extra = b.slice(a.length); const before = toks.length; push(extra); supItems = items.splice(items.length - extra.length, extra.length); } }
          if (!supItems) { supItems = []; for (const n of p.sup) supItems.push(...(await readSeq(n, st, toks, noInline)).items); }
          // علامة الدرجة ° والشرطة ′ مرتفعتان بطبيعتهما: ليستا أساً، تبقيان رمزين عاديين بعد العدد
          if (supItems.length && supItems.every(k => k.t === 'sym' && '°′'.includes(toks[k.i].ch))) { items.push(...supItems); continue; }
          const base = items.pop() || { t: 'seq', items: [] };
          items.push({ t: 'sup', base, sup: { t: 'seq', items: supItems } }); }
        else { const n = p.node;
          if (n.type === 'frac') items.push({ t: 'frac', num: await readSeq(n.num, st, toks, noInline), den: await readSeq(n.den, st, toks, noInline) });
          else if (n.type === 'root') items.push({ t: 'root', body: await readSeq(n.body, st, toks, noInline) });
          else items.push(...(await readSeq(n, st, toks, noInline)).items); } }
      return fold({ t: 'seq', items }, toks);
    }
    function fold(seq, toks) { // √ قرأه النموذج داخل السطر: ما بعده حتى أول علامة عملية يصير تحت الجذر
      const items = seq.items;
      for (let i = 0; i < items.length; i++) { const it = items[i];
        if (it.t === 'sym' && toks[it.i].ch === '√') { let j = i + 1; while (j < items.length && !(items[j].t === 'sym' && OPS.includes(toks[items[j].i].ch))) j++;
          if (j > i + 1) { const body = items.splice(i + 1, j - i - 1); items[i] = { t: 'root', body: { t: 'seq', items: body }, sign: it.i }; } } }
      return seq; }
    function text(n, toks) { if (!n) return ''; switch (n.t) {
      case 'seq': return n.items.map(k => text(k, toks)).join('');
      case 'sym': return toks[n.i].ch;
      case 'frac': return text(n.num, toks) + '/' + text(n.den, toks);
      case 'root': return '√' + text(n.body, toks);
      case 'sup': return text(n.base, toks) + '^' + text(n.sup, toks); } return ''; }
    const hasRoot = n => n && (n.type === 'root' || (n.items || []).some(hasRoot) || ['base', 'num', 'den', 'body'].some(k => hasRoot(n[k])) || (n.sup || []).some(hasRoot));
    const outRoot = n => n && (n.t === 'root' || (n.items || []).some(outRoot) || ['base', 'num', 'den', 'body', 'sup'].some(k => outRoot(n[k])));
    function med(a) { a = a.slice().sort((x, y) => x - y); return a.length ? a[a.length >> 1] : 0; }
    function validate(seq) { // أس حقيقي = مرفوع فوق منتصف السطر كله وأصغر من رموزه، لا بالنسبة لجاره وحده
      if (!seq || seq.type !== 'seq') return;
      const syms = []; const col = n => { if (n.type === 'sym') syms.push(n.bbox); else if (n.type === 'script') col(n.base); };
      seq.items.forEach(col);
      const mx = Math.max(0, ...syms.map(b => b.h)); const big = syms.filter(b => b.h >= 0.4 * mx);
      const cy = med(big.map(b => b.cy)), h = med(big.map(b => b.h));
      const out = [];
      for (const it of seq.items) {
        if (it.type === 'script' && it.sup && it.sup.length) {
          const sb = it.sup.map(k => k.bbox); const y1 = Math.max(...sb.map(b => b.y1)), hh = Math.max(...sb.map(b => b.y1)) - Math.min(...sb.map(b => b.y0));
          const ok = y1 < cy - 0.1 * h && hh < 0.95 * h;
          if (!ok) { out.push(it.base); it.sup.forEach(k => out.push(k)); if (it.sub) it.sub.forEach(k => out.push(k)); continue; }
        }
        out.push(it);
      }
      seq.items = out;
      for (const it of seq.items) { if (it.type === 'frac') { validate(it.num); validate(it.den); } if (it.type === 'root') validate(it.body); if (it.type === 'script') (it.sup || []).forEach(validate); }
    }
    async function read(strokes) {
      const st = strokes.map(s => s.map(p => [p[0], p[1]]));
      const g = SE.analyze(st, {}); validate(g);
      const structured = n => n && ((n.type === 'frac') || (n.type === 'root' && (n.index || !simple(n.body))) || (n.type === 'script' && n.sup && n.sup.length) || (n.items || []).some(structured) || ['base', 'num', 'den', 'body'].some(k => structured(n[k])));
      if (!structured(g)) { // سطر بلا بنية: يقرؤه النموذج كاملاً كما في الصفحة (√ داخله يصير جذراً)
        const toks = []; const c = await lab(st, st.map((_, i) => i)); const items = c.map(x => { toks.push({ ch: x.ch, conf: x.conf, alts: x.alts, strokes: [x.sid] }); return { t: 'sym', i: toks.length - 1 }; });
        const tree = fold({ t: 'seq', items }, toks); return { tokens: toks, tree, text: text(tree, toks) }; }
      let toks = []; let tree = await readSeq(g, st, toks, false);
      if (hasRoot(g) && !outRoot(tree)) { const t2 = []; const tr2 = await readSeq(g, st, t2, true); toks = t2; tree = tr2; }
      return { tokens: toks, tree, text: text(tree, toks) };
    }
    return { read, text };
  }
  const API = { make };
  if (typeof module !== 'undefined' && module.exports) module.exports = API; else root.HW5 = API;
})(typeof self !== 'undefined' ? self : this);
