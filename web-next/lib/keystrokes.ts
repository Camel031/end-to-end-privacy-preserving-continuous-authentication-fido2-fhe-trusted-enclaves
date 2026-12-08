// Browser-side keystroke capture. Produces the same 5-feature vector
// (hold_s, inter_s, press_lat_s, release_lat_s, key_id) that the
// existing /web demo emits and that the Aalto-trained ONNX model
// expects (see web/app.js for the canonical reference).
//
// Two recorders live here:
//   - KeystrokeRecorder: desktop / physical-keyboard capture from real
//     keydown/keyup latencies. key_id defaults to the ASCII code point,
//     matching the Aalto model.
//   - MobileKeystrokeRecorder: soft-keyboard capture from `input`
//     events for the BB-MAS tablet mobile path. Mobile soft keyboards
//     report empty KeyboardEvent.code (IME composition, keyCode 229),
//     so keydown/keyup capture records nothing; we fall back to the
//     `input` event, which fires once per inserted character. This is a
//     degraded signal: real inter-key timing is captured but per-key
//     dwell (hold) is synthesised, because soft keyboards do not expose
//     a per-key down/up separation. key_id uses the tablet vocabulary
//     (tabletKeyId), not the ASCII code point.
//
// We intentionally re-implement instead of importing the legacy file
// so the React lifecycle owns event subscriptions and there is no
// hidden global state.

import { tabletKeyId } from "./tabletKeys";

// Map physical KeyboardEvent.code values to a printable ASCII char,
// mirroring CODE_TO_CHAR_EXTRA in web/app.js. IME composition still
// fires keydown/keyup on the underlying physical key, so the printed
// letter here is the QWERTY-layout char regardless of typed output.
const CODE_TO_CHAR_EXTRA: Record<string, string> = {
  Space: " ",
  Period: ".",
  Comma: ",",
  Semicolon: ";",
  Quote: "'",
  Slash: "/",
  Backslash: "\\",
  Minus: "-",
  Equal: "=",
  BracketLeft: "[",
  BracketRight: "]",
  Backquote: "`",
  IntlBackslash: "\\",
  IntlRo: "/",
  IntlYen: "\\",
};

export function codeToPrintable(code: string | undefined): string | null {
  if (!code) return null;
  if (code.startsWith("Key") && code.length === 4) {
    return code.charAt(3).toLowerCase();
  }
  if (code.startsWith("Digit") && code.length === 6) {
    return code.charAt(5);
  }
  if (code.startsWith("Numpad")) {
    const ch = code.slice(6);
    if (ch.length === 1 && ch >= "0" && ch <= "9") return ch;
    if (ch === "Decimal") return ".";
    if (ch === "Add") return "+";
    if (ch === "Subtract") return "-";
    if (ch === "Multiply") return "*";
    if (ch === "Divide") return "/";
  }
  return CODE_TO_CHAR_EXTRA[code] ?? null;
}

export interface RawKeystroke {
  press_s: number;
  release_s: number;
  letter: string;
}

// Default key_id strategy for the Aalto desktop model: printable ASCII
// code point. The mobile recorder overrides this with tabletKeyId.
const asciiKeyId = (letter: string): number => letter.charCodeAt(0);

/**
 * Convert buffered raw keystrokes into the 5-feature shape the model
 * wants. Returns the latest `windowSize` events (or all if omitted).
 * Empty if the buffer is empty. The `keyId` strategy turns a captured
 * letter into the model's key_id feature.
 */
export function rawToFeatures(
  buffer: RawKeystroke[],
  keyId: (letter: string) => number,
  windowSize?: number,
): number[][] {
  const events =
    typeof windowSize === "number" ? buffer.slice(-windowSize) : buffer.slice();
  if (events.length === 0) return [];
  const features: number[][] = [];
  for (let i = 0; i < events.length; i++) {
    const cur = events[i];
    const prev = i > 0 ? events[i - 1] : null;
    const hold = cur.release_s - cur.press_s;
    const inter = prev !== null ? cur.press_s - prev.press_s : 0;
    const pressLat = prev !== null ? cur.press_s - prev.press_s : 0;
    const releaseLat = prev !== null ? cur.release_s - prev.release_s : 0;
    features.push([hold, inter, pressLat, releaseLat, keyId(cur.letter)]);
  }
  return features;
}

// Shared buffer + subscriber plumbing for both recorders. Duplicating
// this in a base keeps each recorder's ingest path independent without
// a premature abstraction over the (quite different) event sources.
abstract class BaseRecorder {
  protected buffer: RawKeystroke[] = [];
  protected listeners: Set<(count: number) => void> = new Set();
  protected maxBufferSize: number;

  constructor(maxBufferSize: number) {
    this.maxBufferSize = maxBufferSize;
  }

  onCountChange(cb: (count: number) => void): () => void {
    this.listeners.add(cb);
    return () => {
      this.listeners.delete(cb);
    };
  }

  protected notify(): void {
    for (const cb of this.listeners) cb(this.buffer.length);
  }

  protected pushRaw(rk: RawKeystroke): void {
    this.buffer.push(rk);
    if (this.buffer.length > this.maxBufferSize) {
      this.buffer.splice(0, this.buffer.length - this.maxBufferSize);
    }
    this.notify();
  }

  count(): number {
    return this.buffer.length;
  }

  clear(): void {
    this.buffer = [];
    this.notify();
  }
}

export class KeystrokeRecorder extends BaseRecorder {
  private activeKeys = new Map<string, { press_s: number; letter: string }>();
  private keyId: (letter: string) => number;

  constructor(maxBufferSize = 256, keyId: (letter: string) => number = asciiKeyId) {
    super(maxBufferSize);
    this.keyId = keyId;
  }

  handleKeyDown = (e: KeyboardEvent): void => {
    if (e.repeat) return;
    const letter = codeToPrintable(e.code);
    if (letter === null) return;
    if (this.activeKeys.has(e.code)) return;
    this.activeKeys.set(e.code, {
      press_s: performance.now() / 1000,
      letter,
    });
  };

  handleKeyUp = (e: KeyboardEvent): void => {
    const entry = this.activeKeys.get(e.code);
    if (!entry) return;
    this.activeKeys.delete(e.code);
    const release_s = performance.now() / 1000;
    this.pushRaw({ press_s: entry.press_s, release_s, letter: entry.letter });
  };

  toFeatures(windowSize?: number): number[][] {
    return rawToFeatures(this.buffer, this.keyId, windowSize);
  }

  clear(): void {
    super.clear();
    this.activeKeys.clear();
  }
}

// Synthetic per-key dwell for the soft-keyboard path (seconds). Soft
// keyboards do not expose keydown/keyup separation, so hold is a small
// constant plus a tiny deterministic jitter — enough that the hold
// feature column is not bit-identical, while the discriminative signal
// lives entirely in the real inter-key timing and the key sequence.
const SOFT_HOLD_S = 0.08;

export class MobileKeystrokeRecorder extends BaseRecorder {
  constructor(maxBufferSize = 256) {
    super(maxBufferSize);
  }

  // Attach as a native `input` listener on the textarea. Each committed
  // visible character becomes one keystroke; composition intermediates
  // and deletions are ignored so the buffer holds real inserted text.
  handleInput = (e: Event): void => {
    const ie = e as InputEvent;
    const type = ie.inputType ?? "";
    if (!type.startsWith("insert")) return;
    if (type === "insertCompositionText") return;
    const data = ie.data;
    if (data == null || data.length === 0) {
      if (type === "insertLineBreak" || type === "insertParagraph") {
        this.pushChar("\n");
      }
      return;
    }
    // A multi-character insert (autocorrect, IME word commit, paste) is
    // recorded as one keystroke keyed by its first code point.
    const ch = Array.from(data)[0];
    this.pushChar(ch);
  };

  private pushChar(letter: string): void {
    const press_s = performance.now() / 1000;
    const hold = SOFT_HOLD_S + (this.buffer.length % 7) * 0.0015;
    this.pushRaw({ press_s, release_s: press_s + hold, letter });
  }

  getFeatures(windowSize?: number): number[][] {
    return rawToFeatures(this.buffer, tabletKeyId, windowSize);
  }
}
