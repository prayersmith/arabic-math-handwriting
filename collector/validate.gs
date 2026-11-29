/**
 * Server-side checks for the handwriting collector (Google Apps Script).
 *
 * A public web page cannot keep a secret: the KEY in index.html is visible to everyone,
 * so it only stops casual noise. These checks limit what a bad actor can do:
 * malformed payloads, huge payloads, unknown symbols, flooding and duplicates.
 *
 * Integrate in doPost(e) BEFORE writing a row:
 *   const s = JSON.parse(e.postData.contents);
 *   const err = validateSample_(s) || rateLimited_(s.writer);
 *   if (err) return json_({ok:false, error:err});
 * (json_ = your existing JSON response helper)
 */
const MAX_BODY = 60000;       // characters of strokes JSON
const MAX_STROKES = 12;
const MAX_POINTS = 2500;
const PER_WRITER_PER_HOUR = 400;
const GLOBAL_PER_MINUTE = 120;

const ALLOWED = new Set(
  ('٠١٢٣٤٥٦٧٨٩ + − × ÷ = < > ≤ ≥ ≠ ± ( ) / % ، . : ∞ √ ' +
   'س ص ع ف ل ك ن م ه و ي ا ب ج د ر ز ح ط ق ث ت خ ذ ش ض ظ غ ء ة ى ؤ ئ ' +
   '∠ ∥ ⊥ ∴ ∵ ∈ ∉ ⊂ ∪ ∩ π θ Δ → ⇒ ⇔ ° ′ ∑ ∫').split(/\s+|(?=[٠-٩])/).filter(Boolean)
);

function validateSample_(s) {
  if (!s || typeof s !== 'object') return 'bad payload';
  if (typeof s.sym !== 'string' || !ALLOWED.has(s.sym)) return 'unknown symbol';
  if (typeof s.writer !== 'string' || !/^[a-z0-9]{4,12}$/.test(s.writer)) return 'bad writer';
  if (typeof s.id !== 'string' || s.id.length > 40) return 'bad id';
  if (!Array.isArray(s.strokes) || s.strokes.length < 1 || s.strokes.length > MAX_STROKES) return 'bad strokes';
  let pts = 0;
  for (const st of s.strokes) {
    if (!Array.isArray(st) || st.length < 1) return 'bad stroke';
    pts += st.length;
    if (pts > MAX_POINTS) return 'too many points';
    for (const p of st) {
      if (!Array.isArray(p) || p.length < 3) return 'bad point';
      if (!(p[0] > -0.1 && p[0] < 1.1 && p[1] > -0.1 && p[1] < 1.1)) return 'point out of range';
    }
  }
  if (JSON.stringify(s.strokes).length > MAX_BODY) return 'too large';
  if (!['pen', 'touch', 'mouse', 'unknown'].includes(s.dev)) return 'bad device';
  return null;
}

function rateLimited_(writer) {
  const lock = LockService.getScriptLock();
  lock.waitLock(5000);
  try {
    const c = CacheService.getScriptCache();
    const bump = (key, ttl, limit) => {
      const n = Number(c.get(key) || 0) + 1;
      c.put(key, String(n), ttl);
      return n > limit;
    };
    if (bump('w:' + writer, 3600, PER_WRITER_PER_HOUR)) return 'writer rate limit';
    if (bump('g:' + Math.floor(Date.now() / 60000), 120, GLOBAL_PER_MINUTE)) return 'global rate limit';
    return null;
  } finally { lock.releaseLock(); }
}

/**
 * Digits: Google Sheets turns the Arabic-Indic digit in the `sym` column into a Latin digit.
 * Before writing, format that column as plain text, and keep sym_cp (code point) as the label:
 *   sheet.getRange('B:B').setNumberFormat('@');
 */
