"use client";

import type { Modality } from "@/lib/api";

const OPTIONS: { value: Modality; label: string; sub: string }[] = [
  {
    value: "keystroke",
    label: "Keystroke (Aalto)",
    sub: "Typing rhythm · ~13% EER · desktop",
  },
  {
    value: "mobile-4modal",
    label: "BB-MAS 4-modal",
    sub: "Touch + accel + gyro + tap · 8.3% EER · tablet",
  },
];

// Lets the user pick which trained model the backend should use. The
// backend reads this at startup from deploy.yaml so switching at
// runtime is mostly UI-only for now — the dashboard records this in
// session state and the user-facing copy adapts. Wiring a runtime
// model swap is a server change tracked in the gaps list.
export function ModalitySwitcher({
  value,
  onChange,
  disabled,
}: {
  value: Modality;
  onChange: (m: Modality) => void;
  disabled?: boolean;
}) {
  return (
    <div className="grid gap-3 sm:grid-cols-2">
      {OPTIONS.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            disabled={disabled}
            onClick={() => onChange(opt.value)}
            className={
              "group relative rounded-md border px-5 py-4 text-left transition " +
              (active
                ? "border-gold/60 bg-gold/[0.06]"
                : "border-gold-line/60 bg-bg-card hover:border-gold/40")
            }
          >
            <div className="flex items-center justify-between">
              <span
                className={
                  "font-serif text-base " +
                  (active ? "text-ink-primary" : "text-ink-primary/85")
                }
              >
                {opt.label}
              </span>
              <span
                aria-hidden="true"
                className={
                  "h-2 w-2 rounded-full " +
                  (active ? "bg-gold" : "bg-ink-quiet")
                }
              />
            </div>
            <div className="mt-1 text-xs text-ink-secondary">{opt.sub}</div>
          </button>
        );
      })}
    </div>
  );
}
