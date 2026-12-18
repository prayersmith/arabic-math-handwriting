/* محلل بنية المعادلة المكتوبة بالقلم — قواعد هندسية (كسر، أس/دليل، جذر). opt.groupFn اختياري لتجميع الضربات في رموز. */
(function (root) {
  'use strict';
  function mkInfo(pts, id) {
    let x0 = 1e18, y0 = 1e18, x1 = -1e18, y1 = -1e18, len = 0;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (p[0] < x0) x0 = p[0]; if (p[0] > x1) x1 = p[0];
      if (p[1] < y0) y0 = p[1]; if (p[1] > y1) y1 = p[1];
      if (i) len += Math.hypot(p[0] - pts[i - 1][0], p[1] - pts[i - 1][1]);
    }
    const w = x1 - x0, h = y1 - y0;
    const chord = pts.length > 1 ? Math.hypot(pts[pts.length - 1][0] - pts[0][0], pts[pts.length - 1][1] - pts[0][1]) : 0;
    return { id, pts, x0, y0, x1, y1, w, h, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, len, chord };
  }
  function bboxOf(items) {
    let x0 = 1e18, y0 = 1e18, x1 = -1e18, y1 = -1e18;
    for (const s of items) { x0 = Math.min(x0, s.x0); y0 = Math.min(y0, s.y0); x1 = Math.max(x1, s.x1); y1 = Math.max(y1, s.y1); }
    return { x0, y0, x1, y1, w: x1 - x0, h: y1 - y0, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 };
  }
  function median(a) { if (!a.length) return 0; const b = a.slice().sort((p, q) => p - q); return b[b.length >> 1]; }
  function isBar(s) {
    if (s.pts.length < 2) return false;
    const ww = Math.max(s.w, 1e-9);
    return s.h / ww < 0.3 && s.w > 0 && s.len / ww < 1.25;
  }
  function rootInfo(s) {
    if (s.pts.length < 6 || s.w <= 0 || s.h <= 0) return null;
    if (s.h / s.w < 0.18 || s.w / s.h > 8 || s.w < 0.6 * s.h) return null; // القوس وحرف س ضيقان؛ علامة الجذر تمتد فوق ما تحتها
    const topLim = s.y0 + 0.25 * s.h;
    let tx0 = 1e18, tx1 = -1e18;
    for (const p of s.pts) if (p[1] <= topLim) { tx0 = Math.min(tx0, p[0]); tx1 = Math.max(tx1, p[0]); }
    if (tx1 - tx0 < 0.5 * s.w) return null;
    let low = 0; for (let i = 1; i < s.pts.length; i++) if (s.pts[i][1] > s.pts[low][1]) low = i;
    const lp = s.pts[low];
    if (lp[1] < s.y0 + 0.6 * s.h) return null;
    const rel = (lp[0] - s.x0) / s.w;
    let side = null;
    if (rel < 0.4) side = 'left'; else if (rel > 0.6) side = 'right';
    if (!side) return null;
    const first = s.pts[0], last = s.pts[s.pts.length - 1];
    const farEnd = side === 'left' ? Math.max(first[0], last[0]) : Math.min(first[0], last[0]);
    const farY = side === 'left' ? (first[0] > last[0] ? first[1] : last[1]) : (first[0] < last[0] ? first[1] : last[1]);
    if (Math.abs(farEnd - (side === 'left' ? s.x1 : s.x0)) > 0.25 * s.w) return null;
    if (farY > s.y0 + 0.35 * s.h) return null;
    return { side, topY: s.y0, bx0: tx0, bx1: tx1 };
  }
  /* يُسقط الشواذّ الطويلة جداً (أقواس المجموعات { }) من حساب المرجع: ارتفاعها أكثر من ضعفين ونصف الوسيط، ما دام الباقي ٥ رموز فأكثر */
  function trimTall(hs) {
    const core = hs.filter(h => h >= 8).sort((a, b) => a - b);
    if (core.length < 7) return hs;
    const med = core[core.length >> 1], keep = hs.filter(h => h <= 2.5 * med);
    return hs.length - keep.length <= 3 && keep.filter(h => h >= 8).length >= 5 ? keep : hs;
  }
  /* خطوط رأسية رفيعة أطول من ضعف وسيط بقية الرموز (| القيمة المطلقة) لا تدخل في مرجع الارتفاع */
  function heightsNoBars(bs) {
    const rest = bs.filter(b => b.h >= 8 && b.w > 0.2 * b.h).map(b => b.h).sort((a, b) => a - b);
    if (rest.length < 3) return bs.map(b => b.h);
    const med = rest[rest.length >> 1];
    const encl = b => b.x0 !== undefined && b.h > 1.3 * med && b.w > 0.8 * b.h && bs.filter(o => o !== b && o.cx > b.x0 && o.cx < b.x1 && o.cy > b.y0 && o.cy < b.y1).length >= 1; /* علامة جذر كبيرة تحيط بما تحتها */
    return bs.filter(b => !(b.w <= 0.2 * b.h && b.h > 1.8 * med) && !encl(b)).map(b => b.h);
  }
  function refHeight(items) {
    const hs = trimTall(heightsNoBars(items.filter(s => !s.bar)).filter(h => h > 0));
    if (!hs.length) { const b = items.map(s => s.w).filter(w => w > 0); return median(b) || 1; }
    const mx = Math.max.apply(null, hs);
    const big = hs.filter(h => h >= 0.4 * mx);
    return median(big) || mx;
  }
  function segDist(p, a, b) {
    const dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy;
    let t = l2 ? ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2 : 0; t = Math.max(0, Math.min(1, t));
    return Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
  }
  function strokeDist(a, b) {
    let best = 1e18;
    const one = (A, B) => { for (const p of A.pts) for (let i = 0; i + 1 < B.pts.length; i++) { const d = segDist(p, B.pts[i], B.pts[i + 1]); if (d < best) best = d; } if (B.pts.length === 1) for (const p of A.pts) best = Math.min(best, Math.hypot(p[0] - B.pts[0][0], p[1] - B.pts[0][1])); };
    one(a, b); one(b, a); return best;
  }
  function dotLike(s, ref) { return s.w < 0.3 * ref && s.h < 0.3 * ref; }

  function analyzeLevel(items, opt, depth) {
    if (!items.length) return { type: 'seq', items: [], bbox: null };
    if (depth > 8) return flatSeq(items, opt, depth);
    const ref = refHeight(items);
    const claimed = new Set();
    const nodes = [];
    const cands = [];
    for (const s of items) {
      if (s.root) cands.push({ kind: 'root', s });
      else if (s.bar) cands.push({ kind: 'frac', s });
    }
    cands.sort((a, b) => b.s.w - a.s.w);
    for (const c of cands) {
      const s = c.s;
      if (claimed.has(s)) continue;
      if (c.kind === 'frac') {
        const mg = Math.min(0.15 * s.w, 1.2 * ref), lo = s.x0 - mg, hi = s.x1 + mg;
        const reach = Math.max(3 * ref, 0.7 * s.w);
        const above = [], below = [];
        for (const m of items) {
          if (m === s || claimed.has(m)) continue;
          if (m.cx < lo || m.cx > hi) continue;
          if (m.cy < s.cy - 0.2 * Math.max(m.h, 0.2 * ref) && m.y1 <= s.cy + 0.25 * Math.max(m.h, 0.2 * ref) && s.cy - m.y1 <= reach) above.push(m);
          else if (m.cy > s.cy + 0.2 * Math.max(m.h, 0.2 * ref) && m.y0 >= s.cy - 0.25 * Math.max(m.h, 0.2 * ref) && m.y0 - s.cy <= reach) below.push(m);
        }
        if (!above.length || !below.length) continue;
        if (s.w < 2 * ref && above.every(m => dotLike(m, ref)) && below.every(m => dotLike(m, ref))) continue;
        if (above.length === 1 && below.length === 0) continue;
        above.concat(below).forEach(m => claimed.add(m)); claimed.add(s);
        const num = analyzeLevel(above, opt, depth + 1), den = analyzeLevel(below, opt, depth + 1);
        const all = above.concat(below, [s]);
        nodes.push({ type: 'frac', num, den, bar: s, bbox: bboxOf(all), strokes: all.map(q => q.id) });
      } else {
        const ri = s.root;
        const left = ri.side === 'left';
        const body = [], idxs = [];
        for (const m of items) {
          if (m === s || claimed.has(m)) continue;
          const tol = (!m.bar && m.w >= 0.8 * ref && s.w >= 3 * ref) ? Math.min(0.2 * m.w, 0.3 * ref) : 0;
          const inside = m.cx >= s.x0 - tol && m.cx <= s.x1 + tol && m.cy > s.y0 + 0.15 * s.h && m.cy < s.y1 + 0.3 * m.h;
          if (inside) { body.push(m); continue; }
          const nearX = left ? (m.cx >= s.x0 - 1.4 * ref && m.cx <= s.x0 + 0.25 * s.w) : (m.cx <= s.x1 + 1.4 * ref && m.cx >= s.x1 - 0.25 * s.w);
          if (nearX && m.cy < s.y0 + 0.4 * s.h && m.h < 0.65 * ref && m.h < 0.6 * s.h) idxs.push(m);
        }
        if (!body.length) continue;
        body.concat(idxs).forEach(m => claimed.add(m)); claimed.add(s);
        const all = body.concat(idxs, [s]);
        nodes.push({
          type: 'root', body: analyzeLevel(body, opt, depth + 1),
          index: idxs.length ? analyzeLevel(idxs, opt, depth + 1) : null,
          sign: s, bbox: bboxOf(all), strokes: all.map(q => q.id)
        });
      }
    }
    const rest = items.filter(s => !claimed.has(s));
    const syms = (opt.groupFn || groupSymbols)(rest, ref);
    for (const g of syms) nodes.push({ type: 'sym', bbox: bboxOf(g), strokes: g.map(q => q.id) });
    return buildSeq(nodes, ref, opt);
  }
  function flatSeq(items, opt) {
    const ref = refHeight(items);
    const syms = (opt.groupFn || groupSymbols)(items, ref).map(g => ({ type: 'sym', bbox: bboxOf(g), strokes: g.map(q => q.id) }));
    return buildSeq(syms, ref, opt);
  }
  function groupSymbols(items, ref) {
    const n = items.length, par = items.map((_, i) => i);
    const find = i => par[i] === i ? i : (par[i] = find(par[i]));
    const uni = (a, b) => { a = find(a); b = find(b); if (a !== b) par[a] = b; };
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const a = items[i], b = items[j];
      const ix = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0), iy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
      const small = a.w * a.h < b.w * b.h ? a : b, big = small === a ? b : a;
      if (ix > 0 && iy > 0) {
        const area = Math.max(small.w * small.h, 1e-12);
        if ((ix * iy) / area >= 0.5) { uni(i, j); continue; }
      }
      // + : خط أفقي طويل يقطعه خط رأسي قصير (ولو بعيداً عن منتصفه) — لا يُقرأ − ثم ١
      {
        const straightV = v => { const p = v.pts; if (!p || p.length < 3) return false; const a = p[0], b = p[p.length - 1], L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; let mx = 0; for (const q of p) mx = Math.max(mx, Math.abs((b[0] - a[0]) * (a[1] - q[1]) - (a[0] - q[0]) * (b[1] - a[1])) / L); return mx <= 0.12 * v.h; };
    const hamza = (v, m) => !v.bar && straightV(v) && !m.bar && v.w <= 0.3 * v.h && v.h >= 0.6 * ref && m.h <= 0.8 * v.h && m.h >= 0.15 * ref && m.w <= 0.8 * ref && Math.abs(m.cx - v.cx) <= 0.9 * ref && m.y1 <= v.y0 + 0.25 * v.h && v.y0 - m.y1 <= 0.5 * ref; /* همزة فوق ألف: أ */
    const plus = (hb, v) => hb.bar && hb.w <= 2.6 * ref && v.w <= 0.3 * v.h && v.h >= 0.5 * ref && v.h <= 1.4 * ref && v.cx >= hb.x0 + 0.15 * hb.w && v.cx <= hb.x1 - 0.15 * hb.w && hb.cy - v.y0 >= 0.25 * v.h && v.y1 - hb.cy >= 0.25 * v.h;
        if (plus(a, b) || plus(b, a)) { uni(i, j); continue; }
      if (hamza(a, b) || hamza(b, a)) { uni(i, j); continue; }
      { /* نقطة تحت قوس ضحل عريض (ب ت ن ي): نقطتها منه لا رمز مستقل */
        const dotUnder = (d, bw) => !d.bar && !bw.bar && d.w <= 0.35 * ref && d.h <= 0.35 * ref && bw.w >= 0.6 * ref && bw.h <= 0.9 * ref && bw.w >= 1.2 * bw.h && d.cx >= bw.x0 && d.cx <= bw.x1 && d.y0 >= bw.cy && d.y0 - bw.y1 <= 0.6 * ref && d.y0 - bw.y1 >= -0.1 * ref;
        if (dotUnder(a, b) || dotUnder(b, a)) { uni(i, j); continue; }
      }
      }
      if (!((a.bar && a.w > 1.6 * ref) || (b.bar && b.w > 1.6 * ref)) && strokeDist(a, b) < 0.07 * ref) { uni(i, j); continue; }
      const bigScale = Math.max(big.w, big.h);
      if (small.w < 0.5 * bigScale && small.h < 0.5 * bigScale && small.w < 0.4 * Math.max(big.h, 0.5 * ref) && small.h < 0.4 * Math.max(big.h, 0.5 * ref) && big.h > 0.15 * ref && small.w * small.h < 0.12 * big.w * big.h + 1e-12) {
        const gap = small.cy < big.cy ? big.y0 - small.y1 : small.y0 - big.y1;
        if (small.cx >= big.x0 - 0.2 * big.w && small.cx <= big.x1 + 0.2 * big.w && gap > 0 && gap < 0.9 * big.h + 0.3 * small.h) { uni(i, j); continue; }
      }
      // ≥ و≤: علامة > أو < يعلوها خط أفقي تقريباً أسفلها ويتداخل معها أفقياً
      {
        const flat = q => q.w >= 0.3 * ref && q.h <= 0.7 * q.w, chev = q => q.h >= 0.35 * ref && q.w >= 0.2 * ref && q.h > 0.6 * q.w && !q.bar;
        const ge = (c, f) => chev(c) && flat(f) && f.cy >= c.cy + 0.25 * c.h && f.w >= 0.6 * c.w && f.w <= 1.6 * c.w && (Math.min(c.x1, f.x1) - Math.max(c.x0, f.x0)) >= 0.5 * Math.min(c.w, f.w) && f.y0 >= c.cy - 0.1 * c.h;
        if (ge(a, b) || ge(b, a)) { uni(i, j); continue; }
      }
      // أ / إ: همزة صغيرة فوق ألف طويلة ضيقة وفي منتصفها أفقياً (الهمزة ليست أسّاً: الأسّ يقع إلى يمين الألف)
      {
        const alef = q => q.h >= 0.5 * ref && q.w <= 0.3 * q.h && !q.bar, ham = q => q.w <= 0.6 * ref && q.h <= 0.6 * ref && q.w > 0.15 * ref;
        const ah = (al, hm) => alef(al) && ham(hm) && hm.y1 <= al.y0 + 0.15 * al.h && al.y0 - hm.y1 <= 0.3 * ref && Math.abs(hm.cx - al.cx) <= 0.2 * ref;
        if (ah(a, b) || ah(b, a)) { uni(i, j); continue; }
      }
      // نقطتان صغيرتان مرصوصتان رأسياً بلا شريط بينهما: النقطتان ( : ) رمز واحد
      if (!a.bar && !b.bar && dotLike(a, ref) && dotLike(b, ref) && Math.abs(a.cx - b.cx) <= 0.3 * ref) {
        const vg = Math.max(a.y0, b.y0) - Math.min(a.y1, b.y1);
        if (vg >= 0.1 * ref && vg <= 0.9 * ref && !items.some(m => m.bar && m.cx >= Math.min(a.x0, b.x0) - 0.2 * ref && m.cx <= Math.max(a.x1, b.x1) + 0.2 * ref)) { uni(i, j); continue; }
      }
      if (a.bar && b.bar) {
        const ov = ix / Math.max(Math.min(a.w, b.w), 1e-9);
        const gap = Math.max(a.y0, b.y0) - Math.min(a.y1, b.y1);
        if (ov >= 0.6 && gap < 0.8 * Math.max(a.w, b.w, 0.5 * ref) && gap < 1.2 * ref) { uni(i, j); continue; }
      }
      if ((a.bar && dotLike(b, ref)) || (b.bar && dotLike(a, ref))) {
        const bar = a.bar ? a : b, dot = a.bar ? b : a;
        const gap = Math.abs(dot.cy - bar.cy);
        if (dot.cx >= bar.x0 && dot.cx <= bar.x1 && gap < 0.7 * ref && bar.w < 2 * ref) { uni(i, j); continue; }
      }
    }
    // π وما شابهها: شريط عريض تتدلى منه ضربة أو ضربتان طويلتان بلا شيء فوقه
    items.forEach((bar, bi) => {
      if (!bar.bar || bar.w < 1.0 * ref || bar.w > 2.5 * ref) return;
      if (items.some(m => m !== bar && m.cx >= bar.x0 && m.cx <= bar.x1 && m.y1 < bar.cy)) return;
      const hang = [];
      items.forEach((m, mi) => { if (m !== bar && m.cx >= bar.x0 - 0.1 * bar.w && m.cx <= bar.x1 + 0.1 * bar.w && m.y0 >= bar.y0 - 0.25 * ref && m.h > 0.5 * ref && m.y0 < bar.cy + 0.3 * ref && strokeDist(bar, m) < 0.12 * ref) hang.push(mi); });
      if (hang.length >= 1 && hang.length <= 2) hang.forEach(mi => uni(bi, mi));
    });
    const groups = {};
    items.forEach((s, i) => { (groups[find(i)] = groups[find(i)] || []).push(s); });
    return Object.values(groups);
  }
  function buildSeq(nodes, ref, opt) {
    const rtl = opt.dir !== 'ltr';
    const hgap = (p, q) => Math.max(q.bbox.x0 - p.bbox.x1, p.bbox.x0 - q.bbox.x1);
    const role = new Map(), baseOf = new Map();
    for (const n of nodes) {
      const nb = n.bbox; if (!(nb.h > 0.25 * ref)) continue;
      let best = null, bestGap = 1e18, bestRole = null;
      for (const b of nodes) {
        if (b === n) continue;
        const bb = b.bbox;
        if (b.type !== 'frac' && bb.w <= 0.2 * bb.h && bb.h >= 1.6 * ref) continue; // الخط الرأسي الطويل | (قيمة مطلقة) ليس أساساً لأسّ
        if (!(nb.h < 0.8 * bb.h || (nb.cy < bb.y0 && nb.w < 0.5 * bb.w && nb.h < 1.3 * Math.max(bb.h, 0.25 * bb.w)) || (nb.y1 < bb.y0 + 0.25 * bb.h && nb.h < 1.1 * bb.h && nb.w < 1.3 * bb.w))) continue; // الأساس المسطّح (س) ارتفاعه قليل
        if (!(nb.w < 1.2 * Math.max(bb.w, 0.6 * bb.h))) continue;
        const g = hgap(n, b);
        if (rtl ? nb.x0 >= bb.x1 : nb.x1 <= bb.x0) continue; // الأسّ/الدليل في نهاية الأساس: ما يسبق الأساس معامل لا أسّ
        if (g > 1.2 * ref || (g < -0.9 * Math.max(nb.w, 0.3 * ref) && !(nb.cy < bb.y0 && nb.y1 < bb.y0 + 0.3 * bb.h))) continue; // أسّ فوق منتصف الأساس
        let r = null;
        if (nb.cy < bb.y0 + 0.4 * bb.h && nb.y1 < bb.cy + 0.15 * bb.h) r = 'sup';
        else if (nb.cy > bb.cy + 0.35 * bb.h && nb.y0 > bb.cy - 0.05 * bb.h && nb.y1 > bb.y1 + 0.1 * bb.h) r = 'sub';
        if (r === 'sub' && !(nb.h < 0.62 * bb.h)) r = null; /* الدليل أصغر بوضوح من أساسه */
        if (!r) continue;
        if (b.type === 'frac' && !(r === 'sup' && nb.y1 < bb.y0 + 0.15 * bb.h)) continue; // رمز بجانب كسر ليس أسّاً له
        const pref = rtl ? (bb.cx > nb.cx ? 0 : 1e-6) : (bb.cx < nb.cx ? 0 : 1e-6);
        if (g + pref < bestGap) { bestGap = g + pref; best = b; bestRole = r; }
      }
      if (best) { role.set(n, bestRole); baseOf.set(n, best); }
    }
    for (const [n, b] of Array.from(baseOf)) if (role.has(b)) { role.delete(n); baseOf.delete(n); }
    let changed = true, guard = 0;
    while (changed && guard++ < 5) {
      changed = false;
      for (const m of nodes) {
        if (role.has(m) || !(m.bbox.h > 0.3 * ref)) continue;
        for (const [sNode, b] of baseOf) {
          if (baseOf.get(m) === b) continue;
          const sb = sNode.bbox, mb = m.bbox;
          if (m === b) continue;
          const rr = role.get(sNode), bbx = b.bbox;
          const vOk = rr === 'sup' ? (mb.cy < bbx.y0 + 0.5 * bbx.h && mb.y1 < bbx.cy + 0.2 * bbx.h) : (mb.cy > bbx.cy + 0.15 * bbx.h && mb.y1 > bbx.y1 - 0.05 * bbx.h);
          if (vOk && mb.w < 1.2 * Math.max(bbx.w, 0.6 * bbx.h) && hgap(m, sNode) < 0.9 * ref && Math.abs(mb.cy - sb.cy) < 0.6 * Math.max(sb.h, mb.h) && mb.h < 0.8 * bbx.h && mb.h > 0.35 * sb.h) {
            role.set(m, role.get(sNode)); baseOf.set(m, b); changed = true; break;
          }
        }
      }
    }
    const bases = nodes.filter(n => !role.has(n));
    for (const [n, b] of baseOf) { b.scripts = b.scripts || { sup: [], sub: [] }; b.scripts[role.get(n)].push(n); }
    const xs = (p, q) => rtl ? q.bbox.cx - p.bbox.cx : p.bbox.cx - q.bbox.cx;
    const out = bases.slice().sort(xs);
    const items = out.map(n => {
      if (n.scripts) {
        n.scripts.sup.sort(xs); n.scripts.sub.sort(xs);
        return { type: 'script', base: stripScripts(n), sup: n.scripts.sup, sub: n.scripts.sub, bbox: bboxOf([n.bbox].concat(n.scripts.sup.concat(n.scripts.sub).map(k => k.bbox))) };
      }
      return n;
    });
    return { type: 'seq', items, bbox: items.length ? bboxOf(items.map(i => i.bbox)) : null };
  }
  function stripScripts(n) { const c = Object.assign({}, n); delete c.scripts; return c; }
  function analyze(strokes, opt) {
    opt = opt || {};
    const infos = [];
    strokes.forEach((pts, i) => { if (pts && pts.length) infos.push(mkInfo(pts, i)); });
    for (const s of infos) { s.bar = isBar(s); s.root = s.bar ? null : rootInfo(s); }
    /* نقرة بنقطة واحدة ملاصقة لخط أفقي بلا نقطة مقابلة ليست نقطة ÷ بل لمسة عابرة: تُهمل */
    {
      const rf = refHeight(infos), gone = new Set();
      const flat = q => q.h <= 0.3 * q.w && q.w >= 0.5 * rf;
      infos.filter(q => q.w === 0 && q.h === 0).forEach(d => infos.forEach(b => {
        if (b === d || !(b.bar || flat(b)) || d.cx < b.x0 || d.cx > b.x1 || Math.abs(d.cy - b.cy) >= 0.7 * rf || b.w >= 2 * rf) return;
        const opp = infos.some(o => o !== d && o !== b && o.w < 0.3 * rf && o.h < 0.3 * rf && o.cx >= b.x0 && o.cx <= b.x1 && (o.cy - b.cy) * (d.cy - b.cy) < 0);
        if (!opp) gone.add(d);
      }));
      /* نقرة وحيدة النقطة داخل صندوق رمز كبير (مثل < أو >) لمسة عابرة لا تنتمي إليه */
      infos.filter(q => q.w === 0 && q.h === 0).forEach(d => {
        if (infos.some(b => b !== d && !b.bar && b.w >= 0.7 * rf && b.h >= 0.7 * rf && b.pts.length >= 20 && d.cx > b.x0 && d.cx < b.x1 && d.cy > b.y0 && d.cy < b.y1)) gone.add(d);
      });
      for (let i = infos.length - 1; i >= 0; i--) if (gone.has(infos[i])) infos.splice(i, 1);
    }
    return analyzeLevel(infos, opt, 0);
  }
  const API = { analyze, groupSymbols, _trimTall: trimTall, _heightsNoBars: heightsNoBars, _isBar: isBar, _rootInfo: rootInfo, _mkInfo: mkInfo };
  if (typeof module !== 'undefined' && module.exports) module.exports = API; else root.StructEngine = API;
})(typeof self !== 'undefined' ? self : this);
