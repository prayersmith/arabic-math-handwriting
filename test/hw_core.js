// نواة التعرف: ترميز الضربات كما في دفتر التدريب، وفك CTC مع بدائل لكل رمز
(function (root) {
  function encode(strokes, maxlen) {
    maxlen = maxlen || 1024;
    let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
    for (const s of strokes) for (const p of s) {
      if (p[0] < xmin) xmin = p[0]; if (p[0] > xmax) xmax = p[0];
      if (p[1] < ymin) ymin = p[1]; if (p[1] > ymax) ymax = p[1];
    }
    const h = Math.max(ymax - ymin, (xmax - xmin) * 0.1, 1e-6);
    const out = [], xs = []; let px = null, py = null;
    for (const s of strokes) for (let i = 0; i < s.length; i++) {
      const x = (s[i][0] - xmin) / h, y = (s[i][1] - ymin) / h;
      out.push(px === null ? 0 : x - px, px === null ? 0 : y - py, i === s.length - 1 ? 1 : 0);
      xs.push(s[i][0]); px = x; py = y;
    }
    let T = out.length / 3;
    if (T > maxlen) {
      const o = [], ox = [];
      for (let k = 0; k < maxlen; k++) {
        const j = Math.trunc(k * (T - 1) / (maxlen - 1)); o.push(out[3 * j], out[3 * j + 1], out[3 * j + 2]); ox.push(xs[j]);
      }
      return { data: Float32Array.from(o), T: maxlen, xs: ox };
    }
    return { data: Float32Array.from(out), T, xs };
  }
  // logits: Float32Array [T', V]; vocab: قائمة الرموز (الفهرس 0 = فراغ CTC)
  function decode(logits, Tp, V, vocab, k) {
    k = k || 4; const res = []; let prev = 0, cur = null;
    for (let t = 0; t < Tp; t++) {
      const row = logits.subarray(t * V, (t + 1) * V);
      let m = -Infinity; for (let v = 0; v < V; v++) if (row[v] > m) m = row[v];
      let z = 0; const p = new Float64Array(V);
      for (let v = 0; v < V; v++) { p[v] = Math.exp(row[v] - m); z += p[v]; }
      let best = 0; for (let v = 1; v < V; v++) if (p[v] > p[best]) best = v;
      if (best !== 0 && best !== prev) { cur = { t, prob: p[best] / z, probs: p, z }; res.push(cur); }
      else if (best !== 0 && best === prev && cur && p[best] / z > cur.prob) { cur.t = t; cur.prob = p[best] / z; cur.probs = p; cur.z = z; }
      prev = best;
    }
    return res.map(r => {
      const idx = []; for (let v = 1; v < V; v++) idx.push(v);
      idx.sort((a, b) => r.probs[b] - r.probs[a]);
      return { ch: vocab[idx[0] - 1], conf: r.prob, t: r.t,
               alts: idx.slice(0, k).map(v => ({ ch: vocab[v - 1], p: r.probs[v] / r.z })) };
    });
  }
  // الأعداد متعددة الخانات تُقرأ من اليسار إلى اليمين أياً كان ترتيب كتابتها:
  // نرتّب كل سلسلة أرقام متتالية بحسب موضعها الأفقي على اللوحة.
  const DIG = '٠١٢٣٤٥٦٧٨٩0123456789';
  function fixDigits(syms, xs) {
    const xAt = s => xs[Math.min(2 * s.t, xs.length - 1)];
    const out = syms.slice(); let i = 0;
    while (i < out.length) {
      if (!DIG.includes(out[i].ch)) { i++; continue; }
      let j = i; while (j < out.length && DIG.includes(out[j].ch)) j++;
      if (j - i > 1 && j - i <= 4) { const run = out.slice(i, j).sort((a, b) => xAt(a) - xAt(b)); out.splice(i, j - i, ...run); }
      i = j;
    }
    return out;
  }
  // تخفيف النقاط بالمسافة: أقلام الأجهزة السريعة تسجّل نقاطاً أكثف بكثير من بيانات التدريب
  function resample(st, frac) {
    frac = frac || 0.02;
    let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
    for (const s of st) for (const p of s) { if (p[0] < xmin) xmin = p[0]; if (p[0] > xmax) xmax = p[0]; if (p[1] < ymin) ymin = p[1]; if (p[1] > ymax) ymax = p[1]; }
    const step = Math.max(ymax - ymin, (xmax - xmin) * 0.1, 1e-6) * frac;
    return st.map(s => { const o = [s[0]]; let acc = 0;
      for (let i = 1; i < s.length; i++) { acc += Math.hypot(s[i][0] - s[i - 1][0], s[i][1] - s[i - 1][1]); if (acc >= step) { o.push(s[i]); acc = 0; } }
      if (o[o.length - 1] !== s[s.length - 1]) o.push(s[s.length - 1]); return o; });
  }

  // ضربة معزولة صغيرة بعيدة عن المعادلة (لمسة غير مقصودة) تُهمل
  function bbox(pts) { let a = [Infinity, Infinity, -Infinity, -Infinity];
    for (const p of pts) { if (p[0] < a[0]) a[0] = p[0]; if (p[1] < a[1]) a[1] = p[1]; if (p[0] > a[2]) a[2] = p[0]; if (p[1] > a[3]) a[3] = p[1]; } return a; }
  function dropStray(st) {
    if (st.length < 3) return st;
    const keep = st.filter((s, i) => {
      const B = bbox(st.filter((_, j) => j !== i).flat()), H = Math.max(B[3] - B[1], 1e-6), b = bbox(s);
      const dx = Math.max(B[0] - b[2], b[0] - B[2], 0), dy = Math.max(B[1] - b[3], b[1] - B[3], 0);
      return !(Math.hypot(dx, dy) > 0.6 * H && Math.max(b[2] - b[0], b[3] - b[1]) < 0.4 * H);
    });
    return keep.length ? keep : st;
  }
  // الضربات القصيرة جداً (صفر كنقطة) تُكمَّل إلى عدد أدنى من النقاط كي لا تضيع
  function minPoints(st, K) {
    K = K || 10;
    return st.map(s => {
      if (s.length >= K) return s;
      if (s.length === 1) s = [s[0], [s[0][0] + 1e-3, s[0][1] + 1e-3]];
      const o = []; for (let k = 0; k < K; k++) { const u = k * (s.length - 1) / (K - 1), i = Math.min(Math.floor(u), s.length - 2), f = u - i;
        o.push([s[i][0] + f * (s[i + 1][0] - s[i][0]), s[i][1] + f * (s[i + 1][1] - s[i][1])]); }
      return o;
    });
  }
  // تهيئة الضربات قبل النموذج: نفس الخطوات في كل الصفحات وفي تجهيز بيانات التدريب
  function prep(st) { return minPoints(resample(dropStray(st.map(s => s.map(p => [p[0], p[1]]))), 0.02), 10); }
  // «ا» بجوار رقم (وليست بعد ∠) هي ١
  function alefToOne(syms) {
    return syms.map((s, i) => { if (s.ch !== 'ا') return s; const p = syms[i - 1], n = syms[i + 1];
      if (p && p.ch === '∠') return s; if ((p && DIG.includes(p.ch)) || (n && DIG.includes(n.ch))) return Object.assign({}, s, { ch: '١' }); return s; });
  }
  function post(syms, xs) { return fixDigits(alefToOne(syms), xs); }
  root.HW = { encode, decode, fixDigits, resample, dropStray, minPoints, prep, alefToOne, post };
})(typeof window !== 'undefined' ? window : globalThis);
