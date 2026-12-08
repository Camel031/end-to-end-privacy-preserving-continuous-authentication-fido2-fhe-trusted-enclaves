// BB-MAS tablet keystroke vocabulary + dt normalisation, mirrored from
// the Python training pipeline so the browser emits exactly the values
// the trained encoders expect.
//
// The keystroke encoder (configs/bbmas_tablet_keystroke.yaml) uses a key
// embedding with key_vocab_size = 90 (89 keys + a PAD slot at id 0). The
// `key_id` feature is therefore the 1-based index into TABLET_KEYS, NOT
// the ASCII code point used by the Aalto desktop model. The accel
// encoder (configs/bbmas_tablet_accel.yaml) consumes [dt_norm, ax, ay,
// az] where dt_norm = normDt(dt_ms).
//
// Source of truth: src/data/bbmas_tablet_loader.py (TABLET_KEYS,
// TABLET_KEY_TO_ID, _norm_dt). The list below was dumped verbatim from
// that module — note the quirks it must preserve exactly: there is no
// capital 'X' (it falls back to OTHER), space is the named SPACE token
// (a literal ' ' is not a direct key), and id 0 is reserved for PAD.

// 89 keys; their 1-based position is the key_id (index 0 -> id 1).
export const TABLET_KEYS: readonly string[] = [
  "\n", "!", '"', "#", "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".",
  "/", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ";", "=", "?",
  "@",
  "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O",
  "P", "Q", "R", "S", "T", "U", "V", "W", "Y", "Z",
  "\\", "_", "`",
  "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o",
  "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
  "BACKSPACE", "OTHER", "SPACE", "\u{1F602}",
];

// +1 for the PAD slot (id 0). Matches TABLET_KEY_VOCAB_SIZE = 90.
export const TABLET_KEY_VOCAB_SIZE = TABLET_KEYS.length + 1;

const TABLET_KEY_TO_ID: Record<string, number> = (() => {
  const m: Record<string, number> = {};
  TABLET_KEYS.forEach((k, i) => {
    m[k] = i + 1;
  });
  return m;
})();

const SPACE_ID = TABLET_KEY_TO_ID["SPACE"];
const OTHER_ID = TABLET_KEY_TO_ID["OTHER"];

/**
 * Map a typed character to its BB-MAS tablet key_id (1-based), matching
 * TABLET_KEY_TO_ID in the Python loader. A literal space maps to the
 * SPACE token; any character not in the vocabulary (e.g. capital 'X',
 * CJK input, emoji other than the one vocab entry) falls back to OTHER.
 * Never returns 0 (PAD) for a real keystroke.
 */
export function tabletKeyId(char: string): number {
  if (char === " ") return SPACE_ID;
  const id = TABLET_KEY_TO_ID[char];
  return id !== undefined ? id : OTHER_ID;
}

// log1p(1000) — denominator from _LOG_DT_DENOM in the loader.
const LOG_DT_DENOM = Math.log1p(1000.0);

/**
 * Log-scale inter-sample time normalisation, identical to _norm_dt in
 * src/data/bbmas_tablet_loader.py: 0 for non-positive dt, otherwise
 * log1p(dt_ms) / log1p(1000).
 */
export function normDt(dtMs: number): number {
  if (dtMs <= 0.0) return 0.0;
  return Math.log1p(dtMs) / LOG_DT_DENOM;
}
