import Link from "next/link";

import { AttestationBadge } from "@/components/AttestationBadge";
import { Card } from "@/components/Card";
import { HeroMark } from "@/components/HeroMark";

// Landing page — explains the project at a glance and routes the user
// to /register. Mirrors the visual hierarchy of the existing /web demo
// (Cormorant serif display, JetBrains label, gold accents on dark
// neutrals) so the two sites feel like one product.

export default function Page() {
  return (
    <main className="animate-fade-in">
      <header className="mx-auto max-w-[1180px] border-b border-gold-line pb-14 mb-14">
        <HeroMark />
        <h1 className="display-title text-3xl sm:text-4xl md:text-5xl lg:text-6xl">
          Continuous Behavioural Auth,{" "}
          <em>under Homomorphic Encryption.</em>
        </h1>
        <p className="mt-8 max-w-2xl text-base text-ink-secondary sm:text-lg">
          A privacy-preserving prototype that proves identity from how
          you type — and how you tap, hold, and accelerate — without
          ever exposing the biometric template to the server. Embeddings
          are computed inside a trusted enclave, transmitted under CKKS,
          and compared in ciphertext space against a passkey-anchored
          identity.
        </p>
        <div className="mt-10 flex flex-wrap items-center gap-3">
          <Link href="/register" className="btn btn-primary">
            Get started
            <span aria-hidden="true">→</span>
          </Link>
          <Link href="/login" className="btn btn-ghost">
            I already enrolled
          </Link>
          <AttestationBadge />
        </div>
      </header>

      <section className="mx-auto grid max-w-[1180px] gap-6 sm:grid-cols-2 lg:grid-cols-3">
        <Card>
          <span className="label-mono text-[10px]">01 · Encrypted</span>
          <h3 className="mt-3 font-serif text-2xl text-ink-primary">
            CKKS in ciphertext
          </h3>
          <p className="mt-3 text-sm text-ink-secondary">
            The biometric embedding leaves the device under CKKS
            (poly_degree 16384). The remote FHE server computes squared
            L2 distance against the enrolled template entirely on
            ciphertext — it never sees a plaintext vector.
          </p>
        </Card>
        <Card>
          <span className="label-mono text-[10px]">02 · Attested</span>
          <h3 className="mt-3 font-serif text-2xl text-ink-primary">
            DCAP-rooted enclave
          </h3>
          <p className="mt-3 text-sm text-ink-secondary">
            Decryption and threshold compare happen inside a Gramine-SGX
            enclave. The MRENCLAVE is published at /attestation and
            can be hardware-verified through Intel DCAP via Azure
            Attestation Service.
          </p>
        </Card>
        <Card>
          <span className="label-mono text-[10px]">03 · Passkey</span>
          <h3 className="mt-3 font-serif text-2xl text-ink-primary">
            FIDO2 second factor
          </h3>
          <p className="mt-3 text-sm text-ink-secondary">
            The first factor is your platform passkey (Touch ID,
            Windows Hello, security key). The second factor is
            continuous: every 30 s, your typing rhythm is re-verified
            under FHE while the enclave signs the verdict.
          </p>
        </Card>
      </section>

      <section className="mx-auto mt-16 max-w-[1180px] rounded-lg border border-gold-line bg-bg-elevated/40 p-8 sm:p-10">
        <span className="label-mono text-[10px]">Architecture</span>
        <h3 className="mt-3 font-serif text-2xl text-ink-primary">
          Two trained models, one auth surface
        </h3>
        <div className="mt-6 grid gap-6 sm:grid-cols-2">
          <div>
            <div className="text-xs uppercase tracking-widest text-ink-tertiary">
              Desktop · Keystroke
            </div>
            <div className="mt-1 font-mono text-sm text-gold">
              Aalto 20 000-user SupCon
            </div>
            <p className="mt-2 text-sm text-ink-secondary">
              5 features per event (hold, inter, press_lat,
              release_lat, key_id). Test EER 13.21%.
            </p>
          </div>
          <div>
            <div className="text-xs uppercase tracking-widest text-ink-tertiary">
              Tablet · Multi-modal
            </div>
            <div className="mt-1 font-mono text-sm text-gold">
              BB-MAS 4-modal late fusion
            </div>
            <p className="mt-2 text-sm text-ink-secondary">
              Touch + accelerometer + gyroscope + tap. EER 8.32%.
            </p>
          </div>
        </div>
      </section>

      <footer className="mx-auto mt-16 max-w-[1180px] border-t border-gold-line pt-8 text-xs text-ink-tertiary">
        <div>
          A senior thesis demo for National Taiwan Normal University,
          Department of Computer Science and Information Engineering.
        </div>
      </footer>
    </main>
  );
}
