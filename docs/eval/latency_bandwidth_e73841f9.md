# Keystroke-path latency and uplink on the Azure deployment

Raw data: `latency_bandwidth_e73841f9.json`. Produced by `scripts/bench_trivium_e2e.py --iters 30` against the live deployment (enclave MRENCLAVE prefix e73841f9, verdict-only secure comparison enabled, trusted authenticator on Standard_DC1s_v3, blind server on Standard_D2s_v3). Probes are synthetic keystroke windows from a fixed seed (42) for a single enrolled user, so these numbers measure cost, not accuracy. The bench client reached the API through an SSH tunnel on the authenticator VM.

## Paths

- Plaintext features (`/authenticate`): the client uploads keystroke features; the enclave runs the encoder and CKKS-encrypts the embedding.
- Transcipher (`/authenticate/trivium`): the client computes the embedding, quantizes it to 12 bits per coordinate and encrypts it with Trivium; the enclave decrypts it and CKKS-encrypts.

## Results (n = 30 per path)

| Path | Uplink per cycle | Client latency, median | Client latency, p95 | Server time, median |
| --- | --- | --- | --- | --- |
| Plaintext features | 1511 B | 466.0 ms | 500.4 ms | 437.6 ms |
| Transcipher | 397 B | 471.1 ms | 500.2 ms | 442.5 ms |

Server-side stage medians as reported by the API:

| Stage | Plaintext features | Transcipher |
| --- | --- | --- |
| Encoder inference (enclave) | 2.9 ms | 0.0 ms (encoder runs on the client) |
| CKKS encrypt (enclave; transcipher path includes Trivium decrypt and dequantization) | 11.9 ms | 24.2 ms |
| Distance stage: homomorphic distance on the blind server plus the two-party comparison relay | 418.9 ms | 413.2 ms |

When this benchmark was run, the API's `fhe_distance_ms` timer covered both the homomorphic distance and the comparison relay; the current code reports the relay separately as `secure_compare_ms`. A later instrumented run (`scripts/relay_measure.py`) split them into about 195 ms and 227 ms; that split is reported in the paper (Table II) and its raw output is not in this repository.

## Observations

- The transcipher path cuts uplink from 1511 B to 397 B per cycle, about 3.8x smaller, and stays under 1 KB.
- Both paths take about the same time end to end (median 466 ms vs 471 ms). The distance stage dominates; Trivium decryption and dequantization in the enclave add little.
