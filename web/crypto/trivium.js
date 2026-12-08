// Trivium stream cipher (eSTREAM portfolio, ISO/IEC 29192-3).
// Pure JS port of the reference C implementation; byte/bit ordering
// MUST match src/transcipher/trivium.py exactly so a payload produced
// by either side round-trips through the other.
//
// 80-bit key, 80-bit IV, 288-bit internal state, 1152 warm-up rounds.

export const TRIVIUM_KEY_BYTES = 10;
export const TRIVIUM_IV_BYTES = 10;
const STATE_BITS = 288;

function bytesToBitsLSB(data) {
    const out = new Uint8Array(data.length * 8);
    for (let i = 0; i < data.length; i++) {
        for (let j = 0; j < 8; j++) {
            out[i * 8 + j] = (data[i] >> j) & 1;
        }
    }
    return out;
}

function bitsToBytesLSB(bits) {
    if (bits.length % 8 !== 0) {
        throw new Error(`bit count ${bits.length} not multiple of 8`);
    }
    const out = new Uint8Array(bits.length / 8);
    for (let i = 0; i < bits.length; i++) {
        out[i >> 3] |= (bits[i] & 1) << (i & 7);
    }
    return out;
}

export class Trivium {
    constructor(key, iv) {
        if (key.length !== TRIVIUM_KEY_BYTES) {
            throw new Error(`key must be ${TRIVIUM_KEY_BYTES} bytes`);
        }
        if (iv.length !== TRIVIUM_IV_BYTES) {
            throw new Error(`iv must be ${TRIVIUM_IV_BYTES} bytes`);
        }
        const s = new Uint8Array(STATE_BITS);
        const kb = bytesToBitsLSB(key);   // 80 bits
        const ib = bytesToBitsLSB(iv);    // 80 bits
        for (let i = 0; i < 80; i++) s[i] = kb[i];
        for (let i = 0; i < 80; i++) s[93 + i] = ib[i];
        s[285] = 1;
        s[286] = 1;
        s[287] = 1;
        this._s = s;
        // 1152 warm-up rounds.
        for (let r = 0; r < 4 * 288; r++) this._round();
    }

    _round() {
        const s = this._s;
        const t1raw = s[65] ^ s[92];
        const t2raw = s[161] ^ s[176];
        const t3raw = s[242] ^ s[287];
        const z = t1raw ^ t2raw ^ t3raw;
        const t1 = t1raw ^ (s[90] & s[91]) ^ s[170];
        const t2 = t2raw ^ (s[174] & s[175]) ^ s[263];
        const t3 = t3raw ^ (s[285] & s[286]) ^ s[68];
        // Shift right by 1: s[1..] <- s[0..] elements within each
        // register's range.
        // Register A (0..92): copy s[0..91] -> s[1..92], then s[0] = t3.
        for (let i = 92; i > 0; i--) s[i] = s[i - 1];
        s[0] = t3;
        // Register B (93..176): copy s[93..175] -> s[94..176], s[93] = t1.
        for (let i = 176; i > 93; i--) s[i] = s[i - 1];
        s[93] = t1;
        // Register C (177..287): copy s[177..286] -> s[178..287], s[177] = t2.
        for (let i = 287; i > 177; i--) s[i] = s[i - 1];
        s[177] = t2;
        return z;
    }

    keystream(nBytes) {
        const bits = new Uint8Array(nBytes * 8);
        for (let i = 0; i < bits.length; i++) bits[i] = this._round();
        return bitsToBytesLSB(bits);
    }
}

export function triviumEncrypt(key, iv, data) {
    const c = new Trivium(key, iv);
    const ks = c.keystream(data.length);
    const out = new Uint8Array(data.length);
    for (let i = 0; i < data.length; i++) out[i] = data[i] ^ ks[i];
    return out;
}
