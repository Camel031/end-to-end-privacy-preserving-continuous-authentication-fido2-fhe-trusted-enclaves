# Reproducing the evaluation

The paper reports three kinds of numbers: authentication accuracy on HMOG, agreement between the plaintext pipeline and the protected path, and latency and bandwidth on the Azure deployment. The result files we produced are in `docs/eval/`. Datasets and trained weights are not in this repository.

## Data

No dataset is redistributed here. Each one is obtained from its publishers and is subject to its own license or terms of use.

| Dataset | Used for | Where to get it | Expected location |
|---|---|---|---|
| HMOG (Sitová et al., IEEE TIFS 2016, doi:10.1109/TIFS.2015.2506542) | Four-modal phone encoders and all accuracy numbers in the paper | Request from the dataset authors | `data/hmog/extracted/public_dataset/<subject_id>/` |
| Aalto 136M Keystrokes (Dhakal et al., CHI 2018) | Desktop keystroke encoder in `configs/deploy.yaml` and `configs/local.yaml` | https://userinterfaces.aalto.fi/136Mkeystrokes/ (`python scripts/download_aalto.py`) | `data/aalto/Keystrokes/files/` |
| SU-AIS BB-MAS (Belman et al., IEEE DataPort 2019, doi:10.21227/rpaz-0h66) | Earlier tablet experiments (`src/data/bbmas_*`); not used for the paper's numbers | IEEE DataPort | `data/bbmas/BB-MAS_Dataset/<user>/` |
| CMU Keystroke Dynamics benchmark (Killourhy and Maxion, DSN 2009) | Original prototype config `configs/default.yaml` and loader tests | https://www.cs.cmu.edu/~keystroke/ (`python scripts/download_cmu.py`) | `data/cmu_keystroke/` |
| Edge Hill KMT (Nnamoko et al., Data in Brief 2022) | Keyboard and mouse fusion experiments (`src/data/kmt_loader.py`) | https://data.mendeley.com/datasets/fnf8b85kr6/1 | see the loader docstring |
| SapiMouse and Balabit mouse dynamics | Mouse encoder experiments (`src/data/mouse_loader.py`) | From their publishers | see the loader docstring |

We use the HMOG writing sessions only (keystroke, touch, accelerometer, gyroscope).

The subject split (69 train, 15 validation, 15 test, subject-disjoint, the same cohort sizes as BehaveFormer) is fixed in `docs/eval/hmog_splits.json`.

## 1. Train the encoders

Desktop keystroke encoder (the model that `configs/deploy.yaml` and `configs/local.yaml` load):

```bash
python scripts/download_aalto.py
python scripts/train.py --config configs/aalto_supcon_20000u_T0p05_keyemb.yaml     --run-name aalto_supcon_20000u_T0p05_keyemb_ms_s0 --seed 0
python -m scripts.export_for_deploy --config configs/aalto_supcon_20000u_T0p05_keyemb.yaml     --checkpoint models/aalto_supcon_20000u_T0p05_keyemb_ms_s0/best_model.pt
```

`train.py` writes `best_model.pt` and `transformer_biencoder.onnx` under `models/<run-name>/`; `export_for_deploy` replays the training split and writes `scaler.pkl` next to them after checking ONNX parity. The `_ms_s0` suffix is the naming our multi-seed runner used for seed 0.

HMOG encoders:

```bash
bash scripts/run_hmog.sh          # four solo encoders, seed 0, 30 epochs x 500 steps
```

Each modality gets a Transformer encoder with a 128-d L2-normalized output trained with supervised contrastive loss (`configs/hmog_*.yaml`). The run selects checkpoints by validation loss. Accelerometer and gyroscope inputs are decimated to about 25 Hz and scaled with a 99th-percentile clip; without the clip, walking spikes in the IMU data collapse the embeddings.

## 2. Accuracy

```bash
python scripts/bbmas_tablet_4modal_eer.py --dataset hmog --split val  --out docs/eval/hmog_4modal_eer_val.json
python scripts/bbmas_tablet_4modal_eer.py --dataset hmog --split test --out docs/eval/hmog_4modal_eer_test.json
python scripts/bbmas_tablet_sig_fullboot.py --dataset hmog --out docs/eval/hmog_sig_fullboot.json
python scripts/hmog_nested_cv.py
```

(The `bbmas_tablet_*` names are historical; the scripts were generalized with `--dataset hmog`.)

Protocol: enrollment template = mean of the first 3 sessions; genuine probes are the user's remaining sessions; impostor probes are every session of every other held-out user. The four per-modality embeddings are L2-normalized, concatenated with equal weights and renormalized (512-d), and compared by L2 distance.

| Result | Value | File |
|---|---|---|
| Four-modal EER, equal weights, 30 held-out subjects (val + test pooled) | 3.52%, 95% subject-bootstrap CI [1.33, 5.09] | `hmog_nested_cv.json` (`equal_weight_reference`) |
| Nested 5-fold CV with fold-internal weight selection, same 30 subjects | 3.37% | `hmog_nested_cv.json` (`nested_cv`) |
| Test split only (15 subjects): four-modal vs keystroke only | 2.94% vs 6.99% | `hmog_sig_fullboot.json` |
| Deployed operating point (validation EER threshold, never tuned on test) | tau = 0.3078 | `hmog_4modal_eer_val.json` |

The confidence interval is wide because there are only 30 held-out subjects; treat the point estimate accordingly.

## 3. Protected-path agreement

The EER above is computed on the plaintext host pipeline. To check that the deployed path gives the same decisions, `scripts/replay_fhe_path_hmog.py` sends every held-out test probe through a live deployment and compares the verdict with the host pipeline's verdict for the same enrollment. It needs the HMOG data and the trained models locally, plus a running deployment.

```bash
python scripts/replay_fhe_path_hmog.py --server http://127.0.0.1:8000 \
    --enrol-size 1 --cycle-windows 16 --reset-trust \
    --out docs/eval/fhe_path_replay_hmog.json
```

Conditions: single-session enrollment on both sides (the deployed enclave stores one enrollment session per user), 16 windows per authentication cycle (a full session exceeds the enclave's ONNX memory arena), and `--reset-trust` so the lockout policy does not hide verdicts. The distance-gap fields need `BBMAS_TRANSPARENT_DEMO=1` on the server under test; the verdict agreement does not.

Result (`docs/eval/fhe_path_replay_hmog_summary.json`): 1785 probes (105 genuine, 1680 impostor), 0 errors, verdict agreement 1784/1785 (99.94%). The one disagreement is a genuine probe whose plaintext distance sat 3.5e-4 above tau^2. The largest distance gap between the two paths was 9.5e-3, which comes from CKKS approximation (the paper, Section V, reports that the ONNX encoders match their PyTorch references to about 1.5e-7; `scripts/export_bbmas_tablet_deploy.py --dataset hmog` checks parity when it exports the trained encoders, and `tests/test_onnx_parity.py` checks it on randomly initialized ones). The replay was run only at the deployed operating point, so it does not cover the whole threshold range; an EER measured fully under encryption was not done.

## 4. Latency, bandwidth and throughput

These need the two-VM deployment from `docs/deployment.md`.

```bash
python scripts/bench_trivium_e2e.py --server http://127.0.0.1:8000 --iters 30 \
    --json docs/eval/bench.json --md docs/eval/bench.md
python scripts/relay_measure.py          # splits homomorphic distance vs 2PC relay
python scripts/thr_bench.py              # throughput at concurrency 1/2/4/8
```

Measured on DC1s_v3 + D2s_v3 with the verdict-only comparison enabled. The first two rows come from `docs/eval/latency_bandwidth_e73841f9.md` (raw data in the matching `.json`); the other figures are reported in the paper and their raw output was not kept in this repository.

| Path | Uplink per cycle | Median cycle latency |
|---|---|---|
| Keystroke, plaintext features to the enclave | 1511 B | 466 ms |
| Keystroke, Trivium transcipher (embedding computed on the client) | 397 B | 471 ms |
| Four-modal mobile path (reported in the paper, Section V) | | about 1.56 s, of which the four encoders take about 1.1 s |

The paper's Table II splits the keystroke cycle into homomorphic distance (195 ms) and two-party comparison relay (227 ms), measured with `scripts/relay_measure.py`. The paper also reports throughput saturating at about 2.6 authentications per second at concurrency 2 (`scripts/thr_bench.py`). All three scripts use synthetic probes; they measure cost, not accuracy.
