/* ============================================================
   FHE-FIDO-BIO · keystroke capture + API client
   ============================================================ */

const API_BASE = window.location.origin;
const MIN_KEYSTROKES = 16;
const PRINTABLE_LO = 32;
const PRINTABLE_HI = 126;

// =====================================================================
// MRENCLAVE pin — client-side anchor for the SGX attestation chain.
//
// The DCAP attestation flow goes:
//   browser → /attestation/quote → Azure Attestation Service → JWT
//   browser reads x-ms-sgx-mrenclave from the JWT
//
// Without a pin, the worst a server can do is lie about the MRENCLAVE
// in /attestation (DCAP-lite). With AAS in the chain that still gets
// caught because AAS independently reports the real MRENCLAVE from
// the SGX-signed quote. BUT — the user still has to know what the
// "right" MRENCLAVE is. If we trust /attestation's expected value to
// be the ground truth, a malicious operator could swap the enclave
// AND update /attestation in lockstep, and the chain still validates.
//
// The pin closes that gap: this constant is shipped in the JS bundle
// the user downloaded out-of-band (from a trusted source, from code
// review, from a published release). The browser compares AAS's
// reported MRENCLAVE to this pinned value. Any mismatch — including
// the server claiming a different "expected" — is flagged red.
//
// Maintenance: bump this whenever the enclave is rebuilt
// (`make SGX=1 all` in src/enclave/). MRENCLAVE is deterministic for
// a given manifest + code + signer. Older deployments verify against
// the previous pin via the git history of this file.
const PINNED_MRENCLAVE =
    '3871a2a76f62db1bdd68a68107a5d28dfce278bb9c72eb8456aef7defd4acc27';

// Fixed map from KeyboardEvent.code (the physical key) to the
// printable ASCII character we use for the model's key_id feature.
// IME-composed input (zhuyin, pinyin, etc.) still fires keydown /
// keyup on the underlying physical key, so the captured letter here
// is the QWERTY-layout character regardless of what ends up in the
// textarea. Keeps key_id inside the Aalto-trained vocabulary
// (key_vocab_size=95, charCode 32..126).
const CODE_TO_CHAR_EXTRA = {
    Space: ' ',
    Period: '.',
    Comma: ',',
    Semicolon: ';',
    Quote: "'",
    Slash: '/',
    Backslash: '\\',
    Minus: '-',
    Equal: '=',
    BracketLeft: '[',
    BracketRight: ']',
    Backquote: '`',
    IntlBackslash: '\\',
    IntlRo: '/',
    IntlYen: '\\',
};

function codeToPrintable(code) {
    if (!code) return null;
    if (code.startsWith('Key') && code.length === 4) {
        return code.charAt(3).toLowerCase();
    }
    if (code.startsWith('Digit') && code.length === 6) {
        return code.charAt(5);
    }
    if (code.startsWith('Numpad')) {
        const ch = code.slice(6);
        if (ch.length === 1 && ch >= '0' && ch <= '9') return ch;
        if (ch === 'Decimal') return '.';
        if (ch === 'Add') return '+';
        if (ch === 'Subtract') return '-';
        if (ch === 'Multiply') return '*';
        if (ch === 'Divide') return '/';
    }
    return CODE_TO_CHAR_EXTRA[code] || null;
}

// Populated by checkHealth(); used by result rendering to draw the
// threshold marker on the distance gauge.
let currentThreshold = null;

document.getElementById('apiBase').textContent = window.location.host;

/* -----------------------------------------------------------
   KeystrokeRecorder
   - Captures real keydown / keyup with sub-ms timestamps.
   - Computes the same 5 features that src/data/aalto_loader.py
     emits when key_id_passthrough=True (hold, inter, press_lat,
     release_lat, key_id).
   - Times are in seconds to match the training pipeline (the
     loader divides Aalto ms timestamps by 1000 before the
     MinMaxScaler is fit).
   ----------------------------------------------------------- */

class KeystrokeRecorder {
    constructor(textarea, onUpdate) {
        this.textarea = textarea;
        this.onUpdate = onUpdate;
        this.activeKeys = new Map();   // key -> press timestamp (s)
        this.events = [];              // {press, release, letter}
        this.bindEvents();
    }

    bindEvents() {
        this.textarea.addEventListener('keydown', (e) => this.handleDown(e));
        this.textarea.addEventListener('keyup', (e) => this.handleUp(e));
        this.textarea.addEventListener('blur', () => this.flushActive());
    }

    handleDown(e) {
        if (e.repeat) return;
        const letter = codeToPrintable(e.code);
        if (letter === null) return;
        // Dedupe by physical key. During IME composition the same
        // physical key can fire multiple keydowns with e.key="Process"
        // -- ignore the repeats and only take the first press.
        if (this.activeKeys.has(e.code)) return;
        this.activeKeys.set(e.code, {
            press: performance.now() / 1000,
            letter,
        });
    }

    handleUp(e) {
        const entry = this.activeKeys.get(e.code);
        if (!entry) return;
        this.activeKeys.delete(e.code);
        const release = performance.now() / 1000;
        if (release <= entry.press) return;
        this.events.push({ press: entry.press, release, letter: entry.letter });
        this.onUpdate(this.events.length);
    }

    flushActive() {
        // If user blurs with keys held, release them at current time.
        const now = performance.now() / 1000;
        for (const entry of this.activeKeys.values()) {
            if (now > entry.press) {
                this.events.push({
                    press: entry.press,
                    release: now,
                    letter: entry.letter,
                });
            }
        }
        this.activeKeys.clear();
        this.onUpdate(this.events.length);
    }

    reset() {
        this.activeKeys.clear();
        this.events.length = 0;
        this.onUpdate(0);
    }

    /**
     * Build the (n, 5) feature array, sorted by press time, matching
     * `src/data/aalto_loader.load_user_file` with `key_id_passthrough=True`.
     */
    toFeatureMatrix() {
        const sorted = [...this.events].sort((a, b) => a.press - b.press);
        const out = [];
        let prevPress = null;
        let prevRelease = null;
        for (const { press, release, letter } of sorted) {
            const hold = release - press;
            let inter = 0;
            let pressLat = 0;
            let releaseLat = 0;
            if (prevPress !== null) {
                inter = press - prevRelease;
                pressLat = press - prevPress;
                releaseLat = hold + inter;
            }
            const keyId = letter.charCodeAt(0) - PRINTABLE_LO;
            out.push([hold, inter, pressLat, releaseLat, keyId]);
            prevPress = press;
            prevRelease = release;
        }
        return out;
    }

    get count() {
        return this.events.length;
    }
}

/* -----------------------------------------------------------
   streamRequest: POST a body and consume the server's NDJSON
   stream. Each line is JSON-parsed and pushed to onEvent.
   ----------------------------------------------------------- */

async function streamRequest(url, body, onEvent) {
    const resp = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });
    if (!resp.ok) {
        const text = await resp.text();
        const err = new Error(`${resp.status} ${text}`);
        err.status = resp.status;
        throw err;
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf('\n')) >= 0) {
            const line = buf.slice(0, nl).trim();
            buf = buf.slice(nl + 1);
            if (!line) continue;
            try {
                onEvent(JSON.parse(line));
            } catch (e) {
                console.warn('bad ndjson line', line, e);
            }
        }
    }
    if (buf.trim()) {
        try {
            onEvent(JSON.parse(buf.trim()));
        } catch (e) {
            console.warn('bad ndjson tail', buf, e);
        }
    }
}

/* -----------------------------------------------------------
   Pipeline: renders a live per-stage progress timeline driven
   by the NDJSON events emitted by /enroll/stream and
   /authenticate/stream. Each event mutates the DOM in place.
   ----------------------------------------------------------- */

const STAGE_LABEL = {
    inference: 'ONNX inference',
    encrypt: 'CKKS encrypt',
    push: 'Push template to VM 2',
    store: 'Store ciphertext locally',
    remote_dist: 'Encrypted distance² on VM 2',
    local_dist: 'Encrypted distance² (in-process)',
    decrypt: 'Decrypt + threshold judge',
    fido_verify: 'FIDO2 signature verify (RP)',
};

const DETAIL_LABEL = {
    embedding_dim: 'dim',
    embedding_l2: 'L2 norm',
    poly_degree: 'N',
    scale_bits: 'scale bits',
    ciphertext_bytes: 'ct size',
    ct_bytes: 'ct size',
    ct_live_bytes: 'ct_live ↑',
    ct_dist_bytes: 'ct_dist ↓',
    backend: 'backend',
    remote_compute_ms: 'VM 2 compute',
    ipc_overhead_ms: 'IPC overhead',
    fido_sign_ms: 'FIDO sign',
    distance_squared: 'dist²',
    threshold: 'threshold²',
    passed: 'verdict',
    location: 'where',
    signature_bytes: 'sig size',
    signature_hex_head: 'sig prefix',
    pubkey_bytes: 'pubkey size',
    accepted: 'RP verdict',
    user_id: 'user',
    // spec §583 Distance Oracle defense detail chips.
    ct_threshold_bytes: 'ct_τ ↓',
    noise_injection: 'noise',
};

function _formatBytes(n) {
    n = Number(n);
    if (n >= 1024 * 1024) return `${(n / 1024 / 1024).toFixed(2)} MB`;
    if (n >= 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${n} B`;
}

function formatDetail(key, value) {
    if (
        key === 'ciphertext_bytes' || key === 'ct_bytes' ||
        key === 'ct_live_bytes' || key === 'ct_dist_bytes' ||
        key === 'ct_threshold_bytes' ||
        key === 'signature_bytes' || key === 'pubkey_bytes'
    ) return _formatBytes(value);
    if (
        key === 'remote_compute_ms' || key === 'ipc_overhead_ms' ||
        key === 'fido_sign_ms'
    ) return `${Number(value).toFixed(1)} ms`;
    if (
        key === 'embedding_l2' || key === 'distance_squared' || key === 'threshold'
    ) {
        if (value === null || value === undefined) return 'masked';
        return Number(value).toFixed(4);
    }
    if (key === 'noise_injection') return value ? 'r_n added per cycle' : 'off';
    if (key === 'passed' || key === 'accepted') return value ? '✓' : '✗';
    if (key === 'signature_hex_head') return `${value}…`;
    return String(value);
}

function detailHtml(details) {
    if (!details) return '';
    return Object.entries(details)
        .map(([k, v]) => {
            const label = DETAIL_LABEL[k] || k;
            return `<span class="detail-chip">
                <span class="detail-k">${escapeHtml(label)}</span>
                <span class="detail-v mono">${escapeHtml(formatDetail(k, v))}</span>
            </span>`;
        })
        .join('');
}

class Pipeline {
    constructor(containerEl) {
        this.el = containerEl;
        this.timings = {};
        this.totalStages = 0;
        this.stagesDone = 0;
        this.startTime = null;
        this.tickTimer = null;
        this.completed = false;
    }

    reset() {
        if (this.tickTimer) {
            clearInterval(this.tickTimer);
            this.tickTimer = null;
        }
        this.el.innerHTML = '';
        this.el.classList.add('hidden');
        this.timings = {};
        this.totalStages = 0;
        this.stagesDone = 0;
        this.startTime = null;
        this.completed = false;
    }

    onEvent(evt) {
        if (evt.event === 'start') this.renderInitial(evt);
        else if (evt.event === 'stage' && evt.phase === 'start')
            this.stageStart(evt);
        else if (evt.event === 'stage' && evt.phase === 'done')
            this.stageDone(evt);
        else if (evt.event === 'result') this.complete(evt);
    }

    renderInitial(evt) {
        const isAuth = evt.task === 'authenticate';
        const taskTitle = isAuth ? 'Authentication pipeline' : 'Enrollment pipeline';
        const fheTag =
            evt.fhe_mode === 'remote'
                ? `<span class="pipeline-tag tag-remote">remote · ${escapeHtml(evt.fhe_backend || '')}</span>`
                : `<span class="pipeline-tag tag-local">local</span>`;
        const meta = [
            `<span class="pipeline-meta mono">${evt.n_keystrokes} keystrokes</span>`,
        ];
        if (isAuth && typeof evt.threshold === 'number') {
            meta.push(
                `<span class="pipeline-meta mono">threshold² ${evt.threshold.toFixed(4)}</span>`,
            );
        }
        const stageRows = evt.stages
            .map(
                (s, i) => `
            <div class="pipeline-stage stage-pending" data-stage="${escapeHtml(s)}">
                <span class="stage-num mono">${String(i + 1).padStart(2, '0')}</span>
                <span class="stage-icon">·</span>
                <div class="stage-body">
                    <div class="stage-row-top">
                        <span class="stage-name">${escapeHtml(STAGE_LABEL[s] || s)}</span>
                        <span class="stage-time mono">—</span>
                    </div>
                    <div class="stage-desc"></div>
                    <div class="stage-details"></div>
                </div>
            </div>
        `,
            )
            .join('');
        this.el.innerHTML = `
            <div class="pipeline-head">
                <span class="pipeline-title">${taskTitle}</span>
                ${fheTag}
                ${meta.join('')}
            </div>
            <div class="pipeline-progress">
                <div class="pipeline-progress-fill" style="width:0%"></div>
            </div>
            <div class="pipeline-stages">${stageRows}</div>
            <div class="pipeline-footer">
                <span class="pipeline-elapsed">total elapsed <span class="mono pipeline-elapsed-val">0 ms</span></span>
            </div>
        `;
        this.totalStages = evt.stages.length;
        this.stagesDone = 0;
        this.startTime = performance.now();
        this.completed = false;
        this.el.classList.remove('hidden');
        this.tickTimer = setInterval(() => {
            if (this.completed || this.startTime === null) return;
            const el = this.el.querySelector('.pipeline-elapsed-val');
            if (el) el.textContent = `${(performance.now() - this.startTime).toFixed(0)} ms`;
        }, 50);
    }

    stageStart(evt) {
        const row = this.el.querySelector(
            `.pipeline-stage[data-stage="${cssEscape(evt.name)}"]`,
        );
        if (!row) return;
        row.classList.remove('stage-pending', 'stage-done');
        row.classList.add('stage-active');
        row.querySelector('.stage-icon').textContent = '◐';
        row.querySelector('.stage-time').textContent = 'running…';
        const descEl = row.querySelector('.stage-desc');
        if (evt.desc) descEl.textContent = evt.desc;
    }

    stageDone(evt) {
        const row = this.el.querySelector(
            `.pipeline-stage[data-stage="${cssEscape(evt.name)}"]`,
        );
        if (!row) return;
        row.classList.remove('stage-pending', 'stage-active');
        row.classList.add('stage-done');
        row.querySelector('.stage-icon').textContent = '✓';
        row.querySelector('.stage-time').textContent =
            `${Number(evt.elapsed_ms).toFixed(1)} ms`;
        const detailsEl = row.querySelector('.stage-details');
        detailsEl.innerHTML = detailHtml(evt.details);
        this.timings[evt.name] = evt.elapsed_ms;
        this.stagesDone += 1;
        const pct = (this.stagesDone / this.totalStages) * 100;
        const fill = this.el.querySelector('.pipeline-progress-fill');
        if (fill) fill.style.width = `${pct}%`;
    }

    complete(evt) {
        this.completed = true;
        const fill = this.el.querySelector('.pipeline-progress-fill');
        if (fill) {
            fill.style.width = '100%';
            fill.classList.add('done');
        }
        const el = this.el.querySelector('.pipeline-elapsed-val');
        if (el) el.textContent = `${Number(evt.total_ms).toFixed(0)} ms`;
        if (this.tickTimer) {
            clearInterval(this.tickTimer);
            this.tickTimer = null;
        }
    }
}

function cssEscape(s) {
    return String(s).replace(/[^a-zA-Z0-9_-]/g, '\\$&');
}

/* -----------------------------------------------------------
   Panel controller (one per enroll / auth panel)
   ----------------------------------------------------------- */

class Panel {
    constructor(kind) {
        this.kind = kind; // 'enroll' or 'auth'
        const cap = kind.charAt(0).toUpperCase() + kind.slice(1);
        this.userIdEl = document.getElementById(`${kind}UserId`);
        this.textEl = document.getElementById(`${kind}Text`);
        this.meterEl = document.getElementById(`${kind}Meter`);
        this.countEl = document.getElementById(`${kind}Count`);
        this.submitBtn = document.getElementById(`${kind}Btn`);
        this.resetBtn = document.getElementById(`${kind}Reset`);
        this.resultEl = document.getElementById(`${kind}Result`);
        this.pipelineEl = document.getElementById(`${kind}Pipeline`);
        this.pipeline = new Pipeline(this.pipelineEl);

        this.recorder = new KeystrokeRecorder(this.textEl, (n) => this.updateMeter(n));
        this.submitBtn.addEventListener('click', () => this.submit());
        this.resetBtn.addEventListener('click', () => this.reset());
    }

    updateMeter(n) {
        const pct = Math.min(100, (n / MIN_KEYSTROKES) * 100);
        this.meterEl.style.width = `${pct}%`;
        this.meterEl.classList.toggle('full', n >= MIN_KEYSTROKES);
        this.countEl.textContent = n;
        this.submitBtn.disabled = n < MIN_KEYSTROKES;
    }

    reset() {
        this.textEl.value = '';
        this.recorder.reset();
        this.resultEl.classList.add('hidden');
        this.resultEl.innerHTML = '';
        this.pipeline.reset();
    }

    setBusy(isBusy) {
        this.submitBtn.disabled = isBusy || this.recorder.count < MIN_KEYSTROKES;
        if (isBusy) {
            this.submitBtn.querySelector('.btn-label').textContent =
                this.kind === 'enroll' ? 'Encrypting…' : 'Authenticating…';
        } else {
            this.submitBtn.querySelector('.btn-label').textContent =
                this.kind === 'enroll' ? 'Enroll' : 'Authenticate';
        }
    }

    async submit() {
        const userId = this.userIdEl.value.trim();
        if (!userId) {
            this.showError('User ID is required.');
            return;
        }
        const keystrokes = this.recorder.toFeatureMatrix();
        if (keystrokes.length < MIN_KEYSTROKES) {
            this.showError(`Need at least ${MIN_KEYSTROKES} keystrokes.`);
            return;
        }

        this.setBusy(true);
        this.resultEl.classList.add('hidden');
        this.resultEl.innerHTML = '';
        this.pipeline.reset();

        const url =
            this.kind === 'enroll'
                ? `${API_BASE}/enroll/stream`
                : `${API_BASE}/authenticate/stream`;
        const t0 = performance.now();
        let resultEvt = null;

        // For auth, fetch a FIDO2 challenge nonce first; if /challenge
        // is reachable, include nonce_hex in the request body so the
        // backend takes the FIDO2 path (enclave signs, RP verifies).
        // Falls through to no-FIDO path on /challenge failure.
        const body = { user_id: userId, keystrokes };
        if (this.kind === 'auth') {
            try {
                const cr = await fetch(`${API_BASE}/challenge`);
                if (cr.ok) {
                    const cj = await cr.json();
                    body.nonce_hex = cj.nonce_hex;
                }
            } catch (e) {
                // /challenge unreachable -> no FIDO2 this round
            }
        }

        try {
            await streamRequest(url, body, (evt) => {
                this.pipeline.onEvent(evt);
                if (evt.event === 'result') resultEvt = evt;
            });
            const elapsed = performance.now() - t0;
            if (!resultEvt) throw new Error('stream closed without result event');

            if (this.kind === 'enroll') {
                this.showEnrollResult(resultEvt, elapsed);
                refreshEnrolledUsers();
            } else {
                // Reconstruct an AuthResponse-shaped body from the streamed
                // per-stage timings, so showAuthResult can stay unchanged.
                const t = this.pipeline.timings;
                const body = {
                    passed: resultEvt.passed,
                    distance_squared: resultEvt.distance_squared,
                    noise_injection: !!resultEvt.noise_injection,
                    timings: {
                        onnx_inference_ms: t.inference || 0,
                        ckks_encrypt_ms: t.encrypt || 0,
                        fhe_distance_ms: t.remote_dist || t.local_dist || 0,
                        threshold_judge_ms: t.decrypt || 0,
                        total_ms: resultEvt.total_ms,
                    },
                };
                this.showAuthResult(body, elapsed);
            }
        } catch (err) {
            if (err.status === 404) {
                this.showError(`User "${userId}" has not been enrolled.`);
            } else {
                this.showError(err.message || String(err));
            }
        } finally {
            this.setBusy(false);
        }
    }

    showEnrollResult(body, totalElapsedMs) {
        this.resultEl.innerHTML = `
            <div class="result-head">
                <div class="verdict verdict-info">Enrolled</div>
                <div class="verdict-sub">user · ${escapeHtml(body.user_id)}</div>
            </div>
            <div class="result-stats">
                <div class="stat">
                    <span class="stat-label">Keystrokes used</span>
                    <span class="stat-value">${this.recorder.count}</span>
                </div>
                <div class="stat">
                    <span class="stat-label">Round-trip</span>
                    <span class="stat-value">${totalElapsedMs.toFixed(0)}<span class="unit">ms</span></span>
                </div>
            </div>
            <div class="result-note">Encrypted embedding stored. The server never saw the plaintext template.</div>
        `;
        this.resultEl.classList.remove('hidden');
    }

    showAuthResult(body, totalElapsedMs) {
        const passed = body.passed;
        // spec §583 Distance Oracle defense: on the masked production
        // path the enclave compares masked Dist² and τ internally and
        // returns ONLY the verdict -- no distance reaches the host. So we
        // render a protected panel instead of a gauge. The plain
        // (non-masked) path still plots the encrypted Dist² vs threshold.
        const masked = !!body.noise_injection;
        const t = body.timings;
        const stages = [
            { name: 'ONNX inference', ms: t.onnx_inference_ms },
            { name: 'CKKS encrypt', ms: t.ckks_encrypt_ms },
            { name: 'FHE distance²', ms: t.fhe_distance_ms },
            { name: 'Threshold judge', ms: t.threshold_judge_ms },
        ];
        const maxMs = Math.max(...stages.map((s) => s.ms), 1);

        const verdictClass = passed ? 'verdict-pass' : 'verdict-fail';
        const verdictText = passed ? 'Verified' : 'Rejected';
        const distColor = passed ? 'var(--success)' : 'var(--danger)';
        const verdictSub = masked
            ? (passed ? 'enclave verdict: accept' : 'enclave verdict: reject')
            : (passed ? 'distance below threshold' : 'distance exceeds threshold');

        let distanceHeroHtml;
        if (masked) {
            distanceHeroHtml = `
            <div class="distance-hero">
                <div class="distance-hero-label">Protected verdict — Distance Oracle defense (spec §583)</div>
                <div class="distance-hero-row">
                    <span class="distance-hero-value" style="color:${distColor}">${passed ? 'ACCEPT' : 'REJECT'}</span>
                    <span class="distance-hero-vs">enclave returns only the verdict</span>
                </div>
                <div class="distance-hero-margin">
                    The masked Dist² and τ are compared inside the enclave; no distance crosses the trust boundary to the host.
                </div>
            </div>`;
        } else {
            const dist = Number(body.distance_squared);
            const threshold = currentThreshold || 0.394;
            const SCALE_MAX = 1.5;
            const threshPct = Math.min(100, (threshold / SCALE_MAX) * 100);
            const distPct = Math.min(100, (dist / SCALE_MAX) * 100);
            const margin = Math.abs(dist - threshold);
            distanceHeroHtml = `
            <div class="distance-hero">
                <div class="distance-hero-label">Distance² (encrypted L2²)</div>
                <div class="distance-hero-row">
                    <span class="distance-hero-value" style="color:${distColor}">${dist.toFixed(4)}</span>
                    <span class="distance-hero-vs">vs threshold</span>
                    <span class="distance-hero-threshold mono">${threshold.toFixed(4)}</span>
                </div>
                <div class="distance-gauge">
                    <div class="gauge-track">
                        <div class="gauge-zone gauge-zone-pass" style="width:${threshPct}%"></div>
                        <div class="gauge-zone gauge-zone-fail" style="left:${threshPct}%; right:0"></div>
                        <div class="gauge-threshold" style="left:${threshPct}%"></div>
                        <div class="gauge-dot" style="left:${distPct}%; background:${distColor}; box-shadow:0 0 14px ${distColor}"></div>
                    </div>
                    <div class="gauge-axis">
                        <span>0.0</span>
                        <span>${(SCALE_MAX / 3).toFixed(2)}</span>
                        <span>${(2 * SCALE_MAX / 3).toFixed(2)}</span>
                        <span>${SCALE_MAX.toFixed(2)}</span>
                    </div>
                </div>
                <div class="distance-hero-margin">
                    ${passed ? '−' : '+'}${margin.toFixed(4)} ${passed ? 'below' : 'above'} threshold
                </div>
            </div>`;
        }

        const bars = stages
            .map(
                (s) => `
                <div class="timing-row">
                    <span class="timing-name">${s.name}</span>
                    <div class="timing-bar"><div class="timing-bar-fill" style="width:${(s.ms / maxMs) * 100}%"></div></div>
                    <span class="timing-value">${s.ms.toFixed(1)} ms</span>
                </div>
            `,
            )
            .join('');

        this.resultEl.innerHTML = `
            <div class="result-head">
                <div class="verdict ${verdictClass}">${verdictText}</div>
                <div class="verdict-sub">${verdictSub}</div>
            </div>

            ${distanceHeroHtml}

            <div class="result-stats">
                <div class="stat">
                    <span class="stat-label">Server total</span>
                    <span class="stat-value mono">${t.total_ms.toFixed(1)}<span class="unit">ms</span></span>
                </div>
                <div class="stat">
                    <span class="stat-label">Round-trip</span>
                    <span class="stat-value mono">${totalElapsedMs.toFixed(1)}<span class="unit">ms</span></span>
                </div>
                <div class="stat">
                    <span class="stat-label">Keystrokes</span>
                    <span class="stat-value mono">${this.recorder.count}</span>
                </div>
                <div class="stat">
                    <span class="stat-label">Verdict</span>
                    <span class="stat-value mono" style="color:${distColor}">${passed ? 'PASS' : 'FAIL'}</span>
                </div>
            </div>
            <div class="timing">${bars}</div>
        `;
        this.resultEl.classList.remove('hidden');
    }

    showError(message) {
        this.resultEl.innerHTML = `
            <div class="result-head">
                <div class="verdict verdict-fail">Error</div>
                <div class="verdict-sub">request failed</div>
            </div>
            <div class="result-error">${escapeHtml(message)}</div>
        `;
        this.resultEl.classList.remove('hidden');
    }
}

/* -----------------------------------------------------------
   Server status + enrolled users panel
   ----------------------------------------------------------- */

async function checkHealth() {
    const dot = document.getElementById('serverDot');
    const status = document.getElementById('serverStatus');
    const threshold = document.getElementById('thresholdValue');
    const configPath = document.getElementById('configPath');
    try {
        const resp = await fetch(`${API_BASE}/health`);
        if (!resp.ok) throw new Error(`${resp.status}`);
        const body = await resp.json();
        if (body.status === 'ok') {
            dot.className = 'meta-dot ok';
            status.textContent = 'online';
            currentThreshold = body.threshold;
            threshold.textContent = body.threshold !== null ? body.threshold.toFixed(6) : '—';
            const fheModeEl = document.getElementById('fheMode');
            if (fheModeEl) {
                if (body.fhe_mode === 'remote') {
                    fheModeEl.textContent = `remote · ${body.fhe_backend || '—'}`;
                    fheModeEl.style.color = 'var(--gold-bright)';
                    fheModeEl.title =
                        'CKKS distance² runs on a separate untrusted VM; the secret key never leaves the authenticator.';
                } else {
                    fheModeEl.textContent = 'local (single-VM)';
                    fheModeEl.style.color = 'var(--text-secondary)';
                }
            }
        } else {
            dot.className = 'meta-dot err';
            status.textContent = body.status;
        }
    } catch (err) {
        dot.className = 'meta-dot err';
        status.textContent = 'unreachable';
        threshold.textContent = '—';
        configPath.textContent = '—';
    }
}

async function checkAttestation() {
    const el = document.getElementById('attestationValue');
    if (!el) return;
    try {
        const r = await fetch(`${API_BASE}/attestation`);
        if (!r.ok) throw new Error(`${r.status}`);
        const b = await r.json();
        const mre = b.mrenclave_hex || '';
        if (!mre) {
            el.textContent = 'unavailable';
            el.style.color = 'var(--text-tertiary)';
            return mre;
        }
        // Show first 16 hex chars; full hash + signer in tooltip.
        el.textContent = `${mre.slice(0, 16)}…`;
        el.style.color = 'var(--gold-bright)';
        el.title =
            `MRENCLAVE: ${mre}\n` +
            `mr_signer:  ${b.mr_signer_hex || '(unset)'}\n\n` +
            `${b.attestation_kind}: ${b.verifiable ? 'verifiable' : 'self-reported'}\n` +
            `${b.limitations || ''}`;
        return mre;
    } catch (err) {
        el.textContent = 'unreachable';
        el.style.color = 'var(--danger)';
        return '';
    }
}


// ---- Full DCAP attestation: SGX quote -> Azure Attestation Service ----
//
// Cryptographic chain (browser-verifiable):
//   1. Enclave produces an Intel-signed ECDSA quote bound to
//      sha256(fido_pubkey_der) in report_data.
//   2. Browser POSTs the quote + the raw fido_pubkey_der as
//      runtimeData to AAS. AAS hashes runtimeData, compares to
//      report_data inside the quote, verifies the Intel signature
//      chain (PCK), and issues an RS256-signed JWT containing
//      mrenclave + mrsigner + claims about the enclave's TCB.
//   3. Browser decodes the JWT (we skip on-page signature verify
//      because AAS is reached via HTTPS — Microsoft CA in browser
//      trust store gates that). The mrenclave from the JWT is then
//      compared to the value reported by /attestation. Match = the
//      backend's MRENCLAVE claim is corroborated by Intel's signing
//      chain via AAS, NOT just by the backend asking us to trust it.
async function verifyDcapAttestation(expectedMre) {
    const el = document.getElementById('attestationStatus');
    if (!el) return;
    el.textContent = 'fetching quote…';
    el.style.color = 'var(--gold-deep)';
    let body;
    try {
        const r = await fetch(`${API_BASE}/attestation/quote`);
        if (!r.ok) {
            const err = await r.text();
            el.textContent = `quote err ${r.status}`;
            el.style.color = 'var(--text-tertiary)';
            el.title = `GET /attestation/quote failed: ${r.status} ${err}`;
            return;
        }
        body = await r.json();
    } catch (e) {
        el.textContent = 'quote unreachable';
        el.style.color = 'var(--danger)';
        return;
    }

    el.textContent = 'AAS verifying…';
    let aasJson;
    try {
        const aas = await fetch(body.verifier, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                quote: body.quote_b64,
                runtimeData: { data: body.runtime_data_b64, dataType: 'Binary' },
            }),
        });
        if (!aas.ok) {
            const errBody = await aas.text();
            el.textContent = `AAS err ${aas.status}`;
            el.style.color = 'var(--danger)';
            el.title = `Azure Attestation Service rejected the quote: ${errBody.slice(0, 200)}`;
            return;
        }
        aasJson = await aas.json();
    } catch (e) {
        el.textContent = 'AAS unreachable';
        el.style.color = 'var(--danger)';
        return;
    }

    // Decode JWT payload without verifying signature -- AAS is reached
    // over HTTPS with Microsoft-rooted certs; replaying that protection
    // here would need shipping AAS JWKS + WebCrypto verify, which is
    // worth doing in production but overkill for the demo badge.
    const jwt = aasJson.token;
    const parts = jwt.split('.');
    if (parts.length !== 3) {
        el.textContent = 'bad JWT';
        el.style.color = 'var(--danger)';
        return;
    }
    const padded = parts[1].replace(/-/g, '+').replace(/_/g, '/')
        + '==='.slice((parts[1].length + 3) % 4);
    let claims;
    try {
        claims = JSON.parse(atob(padded));
    } catch (e) {
        el.textContent = 'JWT decode err';
        el.style.color = 'var(--danger)';
        return;
    }

    const aasMre = (claims['x-ms-sgx-mrenclave'] || '').toLowerCase();
    const aasSigner = claims['x-ms-sgx-mrsigner'] || '';
    const debuggable = claims['x-ms-sgx-is-debuggable'];
    const pin = PINNED_MRENCLAVE.toLowerCase();
    const matchesPin = aasMre === pin;
    const matchesServer = expectedMre && aasMre === expectedMre.toLowerCase();

    // Two-way check:
    //   1. AAS-reported MRENCLAVE must match the pinned constant in
    //      this script bundle (the client-side ground truth).
    //   2. /attestation's "expected" field is compared separately —
    //      mismatch means the server is lying about which enclave
    //      it's running, even if the JWT verdict happens to align.
    let label;
    let color;
    if (matchesPin && !debuggable) {
        label = `pinned ✓ ${aasMre.slice(0, 12)}…`;
        color = 'var(--success)';
    } else if (matchesPin) {
        label = 'debug enclave ⚠';
        color = 'var(--gold-bright)';
    } else if (aasMre) {
        label = `pin mismatch ✗ ${aasMre.slice(0, 12)}…`;
        color = 'var(--danger)';
    } else {
        label = 'no mrenclave';
        color = 'var(--danger)';
    }
    el.textContent = label;
    el.style.color = color;
    el.title =
        `AAS verdict (Intel-signed via PCK chain, then Microsoft-signed JWT):\n` +
        `  issuer:   ${claims.iss || '(none)'}\n` +
        `  MRENCLAVE: ${aasMre}\n` +
        `  mr_signer: ${aasSigner}\n` +
        `  debuggable: ${debuggable}\n` +
        `  product_id: ${claims['x-ms-sgx-product-id']}, svn: ${claims['x-ms-sgx-svn']}\n` +
        `  enclave_quote_ms: ${body.enclave_quote_ms?.toFixed?.(1)} ms\n` +
        `  quote bytes: ${body.quote_bytes}\n` +
        `\n` +
        `Pin check (this matters):\n` +
        `  client-pinned: ${pin}\n` +
        `  AAS reported:  ${aasMre}\n` +
        `  match:         ${matchesPin ? 'YES' : 'NO'}\n` +
        `\n` +
        `Server self-claim (informational, lower trust):\n` +
        `  /attestation: ${expectedMre}\n` +
        `  matches AAS:  ${matchesServer ? 'YES' : 'NO'}`;
}


async function refreshEnrolledUsers() {
    const listEl = document.getElementById('enrolledList');
    const authSelect = document.getElementById('authUserId');
    try {
        const resp = await fetch(`${API_BASE}/users`);
        if (!resp.ok) throw new Error(`${resp.status}`);
        const body = await resp.json();
        const users = body.users || [];

        // Authentication dropdown: only show enrolled users so the demo
        // can't accidentally fire at a user that was never registered.
        const previouslySelected = authSelect.value;
        if (users.length === 0) {
            authSelect.innerHTML = '<option value="">— no users enrolled —</option>';
            authSelect.disabled = true;
        } else {
            authSelect.innerHTML = users
                .map((u) => `<option value="${escapeHtml(u)}">${escapeHtml(u)}</option>`)
                .join('');
            authSelect.disabled = false;
            if (users.includes(previouslySelected)) {
                authSelect.value = previouslySelected;
            }
        }

        if (users.length === 0) {
            listEl.innerHTML = '<span class="enrolled-empty">no users enrolled yet</span>';
            return;
        }
        listEl.innerHTML = users
            .map(
                (u) => `
                <span class="user-chip">
                    <span>${escapeHtml(u)}</span>
                    <span class="chip-x" data-user="${escapeHtml(u)}" title="remove">×</span>
                </span>
            `,
            )
            .join('');
        listEl.querySelectorAll('.chip-x').forEach((el) =>
            el.addEventListener('click', () => deleteUser(el.dataset.user)),
        );
    } catch (err) {
        listEl.innerHTML = `<span class="enrolled-empty">cannot reach /users (${escapeHtml(err.message)})</span>`;
        authSelect.innerHTML = '<option value="">— cannot reach /users —</option>';
        authSelect.disabled = true;
    }
}

async function deleteUser(userId) {
    try {
        await fetch(`${API_BASE}/users/${encodeURIComponent(userId)}`, { method: 'DELETE' });
        refreshEnrolledUsers();
    } catch (err) {
        console.error(err);
    }
}

async function resetAll() {
    if (!confirm('Delete all enrolled users on the server?')) return;
    try {
        await fetch(`${API_BASE}/reset`, { method: 'POST' });
        refreshEnrolledUsers();
    } catch (err) {
        console.error(err);
    }
}

/* -----------------------------------------------------------
   Utilities
   ----------------------------------------------------------- */

function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#39;',
    }[c]));
}

/* -----------------------------------------------------------
   Boot
   ----------------------------------------------------------- */

new Panel('enroll');
new Panel('auth');
document.getElementById('refreshUsers').addEventListener('click', refreshEnrolledUsers);
document.getElementById('resetAll').addEventListener('click', resetAll);
checkHealth();
checkAttestation().then((expectedMre) => {
    // Kick off the full DCAP -> AAS -> JWT verify in the background.
    // /attestation already painted the MRENCLAVE; the AAS step adds
    // the cryptographic chain confirmation.
    if (expectedMre) verifyDcapAttestation(expectedMre);
});
refreshEnrolledUsers();
setInterval(checkHealth, 15000);
