"use client";

import { cn } from "@/lib/cn";

// Graded match confidence for the transparent demo. 0.5 is the decision
// boundary (Dist^2 = tau^2); a tick marks it. Colour by the existing
// trust palette: >0.66 success, 0.5-0.66 gold, <0.5 danger.
export function ConfidenceBar({
  confidence,
  distanceSquared,
  thresholdSquared,
}: {
  confidence: number;
  distanceSquared: number;
  thresholdSquared: number;
}) {
  const pct = Math.max(0, Math.min(1, confidence)) * 100;
  const color =
    confidence >= 0.66 ? "bg-success" : confidence >= 0.5 ? "bg-gold" : "bg-danger";
  return (
    <div className="mt-3">
      <div className="flex items-baseline justify-between">
        <span className="label-mono text-[10px]">Match confidence</span>
        <span className="font-mono text-sm text-ink-primary">
          {(confidence * 100).toFixed(1)}%
        </span>
      </div>
      <div className="relative mt-1 h-2 w-full overflow-hidden rounded-full bg-bg-elevated">
        <div
          className={cn("h-full rounded-full transition-[width] duration-500", color)}
          style={{ width: `${pct}%` }}
        />
        <div className="absolute inset-y-0 left-1/2 w-px bg-ink-tertiary" aria-hidden="true" />
      </div>
      <p className="mt-1 break-words text-xs text-ink-tertiary font-mono">
        Dist² {distanceSquared.toFixed(4)} · τ² {thresholdSquared.toFixed(4)} · boundary at 50%
      </p>
    </div>
  );
}
