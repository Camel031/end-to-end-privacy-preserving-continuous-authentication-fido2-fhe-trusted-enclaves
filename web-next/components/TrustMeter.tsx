"use client";

import { cn } from "@/lib/cn";

// Visual representation of the per-user trust EMA exposed at
// GET /trust/:id and updated live by the continuous-auth stream.
// Color goes green -> gold -> red as trust decays; the numeric
// readout uses JetBrains Mono so changes feel like a gauge.
export function TrustMeter({
  trust,
  locked,
  failStreak,
}: {
  trust: number; // 0..1
  locked: boolean;
  failStreak: number;
}) {
  const pct = Math.max(0, Math.min(1, trust)) * 100;
  const colorClass = locked
    ? "bg-danger"
    : trust > 0.7
      ? "bg-success"
      : trust > 0.4
        ? "bg-gold"
        : "bg-danger";
  const label = locked
    ? "Locked"
    : trust > 0.85
      ? "Trusted"
      : trust > 0.5
        ? "Drifting"
        : "Suspicious";

  return (
    <div className="flex items-center gap-5">
      <div className="flex-1">
        <div className="mb-2 flex items-baseline justify-between">
          <span className="label-mono text-[10px]">Trust</span>
          <span className="font-mono text-sm text-ink-primary">
            {pct.toFixed(1)}%
          </span>
        </div>
        <div className="relative h-1.5 overflow-hidden rounded-full bg-bg-elevated">
          <div
            className={cn(
              "absolute inset-y-0 left-0 transition-[width] duration-500 ease-out",
              colorClass,
            )}
            style={{ width: `${pct}%` }}
          />
        </div>
        <div className="mt-1 flex items-center justify-between text-[11px] text-ink-tertiary">
          <span>{label}</span>
          <span className="font-mono">
            {failStreak > 0 ? `${failStreak} consecutive fails` : "—"}
          </span>
        </div>
      </div>
    </div>
  );
}
