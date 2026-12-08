// Marketing mark + label used at the top of pages. Mirrors the
// existing /web demo's hero so the two demos visually share an
// identity.
export function HeroMark({ label = "FHE / FIDO / BIO" }: { label?: string }) {
  return (
    <div className="mb-8 flex items-center gap-3">
      <span
        className="animate-soft-pulse text-gold"
        style={{ textShadow: "0 0 12px rgba(244, 213, 115, 0.35)" }}
        aria-hidden="true"
      >
        ◆
      </span>
      <span className="label-mono">{label}</span>
    </div>
  );
}
