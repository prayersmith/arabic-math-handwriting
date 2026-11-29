const KEY = 'mt-7Qx9-hw2026';
const SHEET_ID = '15zVMljEEd61eADJ3NjuM0XVEfZsOEH6m6P9TZiRee6k';
function cpOf(sym){ return Array.from(String(sym)).map(function(c){ return 'U+' + c.codePointAt(0).toString(16).toUpperCase().padStart(4,'0'); }).join(' '); }
function doPost(e) {
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const raw = e.postData.contents;
    if (!raw || raw.length > 300000) return out({ok:false});
    const s = JSON.parse(raw);
    if (s.key !== KEY || !s.id || !s.sym) return out({ok:false});
    const verr = validateSample_(s) || rateLimited_(s.writer);
    if (verr) return out({ok:false, error:verr});
    const sh = SpreadsheetApp.openById(SHEET_ID).getSheets()[0];
    const ids = sh.getRange(1,1,Math.max(sh.getLastRow(),1),1).getValues().flat();
    if (ids.indexOf(s.id) === -1) {
      sh.appendRow([s.id,'',s.writer,s.role,s.hand,s.dev,s.pen,s.cssPx,s.ts,JSON.stringify(s.strokes),cpOf(s.sym)]);
      const c = sh.getRange(sh.getLastRow(),2); c.setNumberFormat('@'); c.setValue(String(s.sym));
      CacheService.getScriptCache().remove('stats');
    }
    return out({ok:true});
  } catch (err) { return out({ok:false}); }
  finally { lock.releaseLock(); }
}
function doGet(e) {
  if (!(e && e.parameter && e.parameter.stats)) return out({ok:true});
  const cache = CacheService.getScriptCache();
  const hit = cache.get('stats');
  if (hit) return ContentService.createTextOutput(hit).setMimeType(ContentService.MimeType.JSON);
  const sh = SpreadsheetApp.openById(SHEET_ID).getSheets()[0];
  const n = sh.getLastRow();
  const perSym = {}; const writers = {}; let total = 0;
  if (n >= 2) {
    const vals = sh.getRange(2,2,n-1,10).getValues();
    vals.forEach(function(r){
      if (!r[0] && !r[9]) return;
      let sym = String(r[0]);
      const cp = String(r[9] || '');
      if (cp) { try { sym = cp.split(' ').map(function(x){ return String.fromCodePoint(parseInt(x.slice(2),16)); }).join(''); } catch(err){} }
      perSym[sym] = (perSym[sym] || 0) + 1; writers[r[1]] = 1; total++;
    });
  }
  const txt = JSON.stringify({ok:true,total:total,writers:Object.keys(writers).length,perSym:perSym});
  cache.put('stats', txt, 60);
  return ContentService.createTextOutput(txt).setMimeType(ContentService.MimeType.JSON);
}
function out(o){ return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON); }

/* ---- Added: server-side validation and rate limiting ---- */
const MAX_STROKES = 80, MAX_POINTS = 8000, MAX_BODY = 200000;
const PER_WRITER_PER_HOUR = 400, GLOBAL_PER_MINUTE = 400;
const ALLOWED = new Set(
  ('٠١٢٣٤٥٦٧٨٩ + − × ÷ = < > ≤ ≥ ≠ ± ( ) / % ، . : ∞ √ ' +
   'س ص ع ف ل ك ن م ه و ي ا ب ج د ر ز ح ط ق ث ت خ ذ ش ض ظ غ ء ة ى ؤ ئ ' +
   '∠ ∥ ⊥ ∴ ∵ ∈ ∉ ⊂ ∪ ∩ π θ Δ → ⇒ ⇔ ° ′ ∑ ∫').split(/\s+|(?=[٠-٩])/).filter(Boolean)
);
function validateSample_(s) {
  if (!s || typeof s !== 'object') return 'bad payload';
  const isTxt = typeof s.sym === 'string' && s.sym.indexOf('TXT:') === 0 && s.sym.length > 6 && s.sym.length <= 130 && !/[\u0000-\u001f<>]/.test(s.sym);
  if (typeof s.sym !== 'string' || !(ALLOWED.has(s.sym) || isTxt)) return 'unknown symbol';
  if (typeof s.writer !== 'string' || !/^[a-z0-9]{4,12}$/.test(s.writer)) return 'bad writer';
  if (typeof s.id !== 'string' || !/^[A-Za-z0-9-]{4,40}$/.test(s.id)) return 'bad id';
  if (typeof s.role !== 'string' || !/^[a-z]{1,20}$/.test(s.role)) return 'bad role';
  if (s.hand !== 'r' && s.hand !== 'l') return 'bad hand';
  if (['pen', 'touch', 'mouse', 'unknown'].indexOf(s.dev) < 0) return 'bad device';
  if (typeof s.pen !== 'boolean') return 'bad pen';
  if (typeof s.cssPx !== 'number' || typeof s.ts !== 'number') return 'bad numbers';
  const maxS = isTxt ? 300 : MAX_STROKES, maxP = isTxt ? 20000 : MAX_POINTS;
  if (!Array.isArray(s.strokes) || s.strokes.length < 1 || s.strokes.length > maxS) return 'bad strokes';
  let pts = 0;
  for (const st of s.strokes) {
    if (!Array.isArray(st) || st.length < 1) return 'bad stroke';
    pts += st.length;
    if (pts > maxP) return 'too many points';
    for (const p of st) {
      if (!Array.isArray(p) || p.length < 3) return 'bad point';
      if (!(p[0] > -1 && p[0] < 2 && p[1] > -1 && p[1] < 2)) return 'point out of range';
    }
  }
  if (JSON.stringify(s.strokes).length > (isTxt ? 45000 : MAX_BODY)) return 'too large';
  return null;
}
// Call only while holding the script lock (doPost already does).
function rateLimited_(writer) {
  const c = CacheService.getScriptCache();
  const bump = function (key, ttl, limit) {
    const n = Number(c.get(key) || 0) + 1;
    c.put(key, String(n), ttl);
    return n > limit;
  };
  if (bump('w:' + writer, 3600, PER_WRITER_PER_HOUR)) return 'writer rate limit';
  if (bump('g:' + Math.floor(Date.now() / 60000), 120, GLOBAL_PER_MINUTE)) return 'global rate limit';
  return null;
}
