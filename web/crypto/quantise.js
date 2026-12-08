// 12-bit linear quantisation for a 128-dim L2-normalised embedding.
// Byte layout MUST match src/transcipher/quantise.py exactly:
//   - 128 coordinates, 12 bits each, little-endian within the bit-stream
//   - 192 byte payload total

export const EMBEDDING_DIM = 128;
export const BITS_PER_COORD = 12;
export const PAYLOAD_BYTES = (EMBEDDING_DIM * BITS_PER_COORD) / 8;  // 192

const RANGE_LO = -1.0;
const RANGE_HI = 1.0;

export function quantiseUint12(embedding) {
    if (embedding.length !== EMBEDDING_DIM) {
        throw new Error(`expected ${EMBEDDING_DIM} dims, got ${embedding.length}`);
    }
    const out = new Uint8Array(PAYLOAD_BYTES);
    for (let i = 0; i < EMBEDDING_DIM; i++) {
        let x = embedding[i];
        if (x < RANGE_LO) x = RANGE_LO;
        if (x > RANGE_HI) x = RANGE_HI;
        const scaled = (x - RANGE_LO) / (RANGE_HI - RANGE_LO);  // [0, 1]
        let v = Math.round(scaled * 4095);
        if (v < 0) v = 0;
        if (v > 4095) v = 4095;
        const bitOff = i * BITS_PER_COORD;
        const byteOff = bitOff >> 3;
        const shift = bitOff & 7;
        out[byteOff]     |= (v << shift) & 0xFF;
        out[byteOff + 1] |= (v >> (8 - shift)) & 0xFF;
        if (shift > 4) {
            out[byteOff + 2] |= (v >> (16 - shift)) & 0xFF;
        }
    }
    return out;
}

export function dequantiseUint12(payload) {
    if (payload.length !== PAYLOAD_BYTES) {
        throw new Error(`payload must be ${PAYLOAD_BYTES} bytes`);
    }
    const out = new Float32Array(EMBEDDING_DIM);
    for (let i = 0; i < EMBEDDING_DIM; i++) {
        const bitOff = i * BITS_PER_COORD;
        const byteOff = bitOff >> 3;
        const shift = bitOff & 7;
        let v = payload[byteOff] >> shift;
        v |= payload[byteOff + 1] << (8 - shift);
        if (shift > 4) {
            v |= payload[byteOff + 2] << (16 - shift);
        }
        v &= 0xFFF;
        const scaled = v / 4095.0;
        out[i] = scaled * (RANGE_HI - RANGE_LO) + RANGE_LO;
    }
    // L2-renormalise.
    let norm = 0.0;
    for (let i = 0; i < EMBEDDING_DIM; i++) norm += out[i] * out[i];
    norm = Math.sqrt(norm);
    if (norm > 1e-12) {
        for (let i = 0; i < EMBEDDING_DIM; i++) out[i] /= norm;
    }
    return out;
}
