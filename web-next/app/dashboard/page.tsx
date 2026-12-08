"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { AttestationBadge } from "@/components/AttestationBadge";
import { Button } from "@/components/Button";
import { Card, CardHeader } from "@/components/Card";
import { ContinuousAuthRunner } from "@/components/ContinuousAuth";
import { HeroMark } from "@/components/HeroMark";
import { ImpostorTest } from "@/components/ImpostorTest";
import { LockModal } from "@/components/LockModal";
import { TrustMeter } from "@/components/TrustMeter";
import { getTrust } from "@/lib/api";
import { useSession } from "@/lib/auth-context";
import { useDeviceMotion } from "@/lib/useDeviceMotion";

// Protected dashboard. Two concerns:
//   1. Hard-redirect to /login if no username is in session state.
//   2. Run continuous behavioural auth in the background and surface
//      trust + lock state in the UI.

export default function DashboardPage() {
  const router = useRouter();
  const session = useSession();
  const motion = useDeviceMotion();
  const isMobile = session.modality === "mobile-4modal";
  const [hydrated, setHydrated] = useState(false);

  // Wait one render so localStorage rehydration has run before
  // deciding whether to redirect. Otherwise a refresh shows /login
  // for a frame then back.
  useEffect(() => {
    setHydrated(true);
  }, []);

  useEffect(() => {
    if (hydrated && !session.username) {
      router.replace("/login");
    }
  }, [hydrated, session.username, router]);

  // Poll trust on focus / mount so the meter reflects server state
  // even if the continuous-auth stream hasn't fired yet.
  useEffect(() => {
    if (!session.username) return;
    let cancelled = false;
    async function fetchOnce() {
      try {
        const t = await getTrust(session.username!);
        if (!cancelled) {
          session.setTrust(t.trust_score, t.locked, t.fail_streak);
        }
      } catch {
        // tolerate transient failures
      }
    }
    void fetchOnce();
    const onFocus = () => {
      void fetchOnce();
    };
    window.addEventListener("focus", onFocus);
    return () => {
      cancelled = true;
      window.removeEventListener("focus", onFocus);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session.username]);

  if (!session.username) return null;

  return (
    <main className="mx-auto max-w-[1180px] animate-fade-in">
      <header className="mb-10 flex flex-col gap-6 border-b border-gold-line pb-8 sm:flex-row sm:flex-wrap sm:items-end sm:justify-between">
        <div>
          <HeroMark label="DASHBOARD" />
          <h1 className="display-title text-3xl sm:text-4xl">
            Hello, <em>{session.username}</em>.
          </h1>
          <p className="mt-2 text-sm text-ink-secondary">
            Continuous behavioural auth runs in the background. Trust
            decays on inconsistent rhythm; five consecutive fails will
            lock this session.
          </p>
        </div>
        <div className="flex flex-col items-start gap-3 sm:items-end">
          <AttestationBadge />
          <Button
            variant="ghost"
            onClick={() => {
              session.logout();
              router.push("/");
            }}
          >
            Sign out
          </Button>
        </div>
      </header>

      <div className="grid gap-6 lg:grid-cols-[2fr_1fr]">
        <Card>
          <CardHeader
            num="01"
            title="Live trust score"
            subtitle="EMA over recent /authenticate cycles. Threshold-bound."
          />
          <TrustMeter
            trust={session.trustScore}
            locked={session.locked}
            failStreak={session.failStreak}
          />
          <div className="mt-7 rounded-md border border-gold-line/60 bg-bg-elevated/40 p-4">
            <span className="label-mono text-[10px]">Active modality</span>
            <div className="mt-1 font-serif text-xl text-ink-primary">
              {session.modality === "keystroke"
                ? "Aalto keystroke"
                : "BB-MAS tablet 4-modal"}
            </div>
            <p className="mt-2 text-sm text-ink-secondary">
              Keep typing anywhere on this page so the continuous-auth
              loop can sample your rhythm.
            </p>
          </div>
          {isMobile ? (
            <div className="mt-4 rounded-md border border-gold-line/60 bg-bg-elevated/40 p-4">
              <span className="label-mono text-[10px]">Motion sensor</span>
              {!motion.supported ? (
                <p className="mt-1 text-sm text-danger">
                  Motion sensors unavailable — open this page on a phone over
                  HTTPS so the 4-modal loop can read the accelerometer.
                </p>
              ) : motion.permission === "granted" ? (
                <p className="mt-1 text-sm text-ink-secondary">
                  Capturing motion — {motion.count} samples. Keep the device in
                  hand and type below.
                </p>
              ) : (
                <div className="mt-2 flex flex-wrap items-center gap-3">
                  <Button variant="ghost" onClick={() => void motion.start()}>
                    Enable motion sensor
                  </Button>
                  {motion.permission === "denied" ? (
                    <span className="text-xs text-danger">
                      Access denied — grant motion &amp; orientation, then tap
                      again.
                    </span>
                  ) : (
                    <span className="text-xs text-ink-tertiary">
                      Required for the mobile 4-modal loop.
                    </span>
                  )}
                </div>
              )}
            </div>
          ) : null}
          <ContinuousAuthRunner paused={session.locked} motion={motion} />
        </Card>

        <Card>
          <CardHeader
            num="02"
            title="Session"
            subtitle="What is happening under the hood."
          />
          <dl className="space-y-3 text-sm">
            <div className="flex items-baseline justify-between gap-4">
              <dt className="shrink-0 text-ink-secondary">User</dt>
              <dd className="min-w-0 break-all text-right font-mono text-ink-primary">
                {session.username}
              </dd>
            </div>
            <div className="flex items-baseline justify-between gap-4">
              <dt className="text-ink-secondary">Trust score</dt>
              <dd className="font-mono text-ink-primary">
                {session.trustScore.toFixed(4)}
              </dd>
            </div>
            <div className="flex items-baseline justify-between gap-4">
              <dt className="text-ink-secondary">Fail streak</dt>
              <dd className="font-mono text-ink-primary">
                {session.failStreak}
              </dd>
            </div>
            <div className="flex items-baseline justify-between gap-4">
              <dt className="text-ink-secondary">State</dt>
              <dd>
                {session.locked ? (
                  <span className="chip chip-danger">
                    <span aria-hidden="true">●</span>
                    <span>Locked</span>
                  </span>
                ) : (
                  <span className="chip chip-success">
                    <span aria-hidden="true">●</span>
                    <span>Live</span>
                  </span>
                )}
              </dd>
            </div>
            <div className="flex items-baseline justify-between gap-4">
              <dt className="text-ink-secondary">Re-verify cadence</dt>
              <dd className="font-mono text-ink-primary">30 s</dd>
            </div>
          </dl>
        </Card>
      </div>

      <section className="mt-8">
        <Card>
          <CardHeader
            num="03"
            title="Type freely to feed the loop"
            subtitle="The first verify fires as soon as 16 keystrokes are collected; afterwards the recent 16 are sent to /authenticate/stream every 30 seconds."
          />
          <textarea
            rows={8}
            className="textarea"
            placeholder="Type anything here. The continuous-auth runner samples document-level keystrokes regardless, but this gives you a dedicated surface."
            spellCheck={false}
          />
          <p className="mt-4 text-xs text-ink-tertiary">
            Note: raw keystroke timings never appear in the network tab
            in clear form during the streaming path — the model
            inference and CKKS encryption happen inside the enclave
            worker when configured.
          </p>
        </Card>
      </section>

      <section className="mt-8">
        <Card>
          <CardHeader
            num="04"
            title="Can someone else get in?"
            subtitle="Transparent demo — reveals the encrypted distance for illustration; the production view above shows only the verdict."
          />
          <ImpostorTest motion={motion} />
        </Card>
      </section>

      <footer className="mt-12 text-xs text-ink-tertiary">
        <Link href="/" className="hover:text-ink-secondary">
          ← Project overview
        </Link>
      </footer>

      <LockModal
        open={session.locked}
        onResolved={() => {
          // Trust is reset inside the modal; just allow the runner to
          // resume by virtue of session.locked being false.
        }}
      />
    </main>
  );
}
