"use client";

import { useEffect, useRef, useState } from "react";
import type { ChangeEvent } from "react";

import { KeystrokeRecorder } from "@/lib/keystrokes";
import { cn } from "@/lib/cn";

// Re-usable typing area that captures real keydown/keyup latencies
// and exposes a `getFeatures` function via ref-like callbacks. Keeps
// the recorder lifecycle tied to the component so parent pages don't
// have to manage event listeners.

export interface KeystrokePadHandle {
  // Returns the current 5-feature window. `null` if not enough events.
  getFeatures(windowSize?: number): number[][] | null;
  clear(): void;
  count(): number;
}

interface KeystrokePadProps {
  minKeystrokes?: number;
  placeholder?: string;
  rows?: number;
  onCountChange?: (count: number) => void;
  onReady?: (handle: KeystrokePadHandle) => void;
}

export function KeystrokePad({
  minKeystrokes = 16,
  placeholder = "Type a sentence to capture your rhythm…",
  rows = 4,
  onCountChange,
  onReady,
}: KeystrokePadProps) {
  const taRef = useRef<HTMLTextAreaElement>(null);
  const recorderRef = useRef<KeystrokeRecorder | null>(null);
  const [count, setCount] = useState(0);

  // Initialise the recorder once and wire DOM listeners to the
  // textarea. Re-running on prop change is unnecessary; the recorder
  // is stable for the lifetime of the component.
  useEffect(() => {
    const recorder = new KeystrokeRecorder();
    recorderRef.current = recorder;
    const ta = taRef.current;
    if (!ta) return;
    ta.addEventListener("keydown", recorder.handleKeyDown);
    ta.addEventListener("keyup", recorder.handleKeyUp);
    const unsub = recorder.onCountChange((c) => {
      setCount(c);
      onCountChange?.(c);
    });

    if (onReady) {
      onReady({
        getFeatures: (windowSize) => {
          const features = recorder.toFeatures(windowSize);
          return features.length === 0 ? null : features;
        },
        clear: () => {
          recorder.clear();
          if (ta) ta.value = "";
        },
        count: () => recorder.count(),
      });
    }

    return () => {
      ta.removeEventListener("keydown", recorder.handleKeyDown);
      ta.removeEventListener("keyup", recorder.handleKeyUp);
      unsub();
    };
    // onReady / onCountChange identity is parent-controlled; we
    // intentionally bind once on mount and avoid re-subscribing.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const pct = Math.min(100, (count / Math.max(1, minKeystrokes)) * 100);
  const enough = count >= minKeystrokes;

  function handleInput(_e: ChangeEvent<HTMLTextAreaElement>) {
    // Native event is intentionally ignored — capture happens at
    // keydown/keyup. We only let React mirror the textarea value for
    // controlled-input behaviour by setting it from the DOM.
  }

  return (
    <div className="flex flex-col gap-3">
      <textarea
        ref={taRef}
        rows={rows}
        autoComplete="off"
        spellCheck={false}
        onChange={handleInput}
        placeholder={placeholder}
        className="textarea"
        aria-label="Keystroke capture area"
      />
      <div className="flex items-center gap-4">
        <div className="relative h-1 flex-1 overflow-hidden rounded-full bg-bg-elevated">
          <div
            className={cn(
              "absolute inset-y-0 left-0 transition-[width] duration-200",
              enough ? "bg-success" : "bg-gold",
            )}
            style={{ width: `${pct}%` }}
          />
        </div>
        <span className="font-mono text-xs text-ink-secondary">
          {count}
          <span className="text-ink-tertiary"> / {minKeystrokes}</span>
        </span>
      </div>
    </div>
  );
}
