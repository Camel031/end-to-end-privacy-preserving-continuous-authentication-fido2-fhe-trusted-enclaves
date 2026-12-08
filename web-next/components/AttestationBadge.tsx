"use client";

import { useEffect, useState } from "react";

import { getAttestation, type AttestationInfo } from "@/lib/api";

// Show the SGX enclave's MRENCLAVE truncated to 16 chars as a chip,
// with a tooltip carrying the full hash. Real DCAP would feed through
// Azure Attestation Service; here we read /attestation (DCAP-lite)
// directly so the demo runs without an Intel-rooted chain.
export function AttestationBadge() {
  const [info, setInfo] = useState<AttestationInfo | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    getAttestation()
      .then((data) => {
        if (!cancelled) setInfo(data);
      })
      .catch((e: unknown) => {
        if (!cancelled) {
          setError(e instanceof Error ? e.message : String(e));
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (error) {
    return <span className="chip chip-danger">Enclave offline</span>;
  }
  if (!info) {
    return <span className="chip">Attestation…</span>;
  }
  const hex = info.mrenclave_hex || "";
  const short = hex ? hex.slice(0, 8) + "…" + hex.slice(-6) : "—";
  const label = info.real_dcap_available ? "DCAP" : "DCAP-lite";
  return (
    <span
      className="chip"
      title={
        hex
          ? `MRENCLAVE ${hex}  (${label})`
          : `No enclave loaded. Reported ${label} attestation kind: ${info.attestation_kind}.`
      }
    >
      <span aria-hidden="true">◇</span>
      <span>MRENCLAVE {short}</span>
    </span>
  );
}
