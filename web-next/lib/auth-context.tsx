"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";
import type { ReactNode } from "react";

import type { Modality } from "./api";

// Session state shared across pages: which user is logged in, which
// biometric modality they enrolled with, the current trust score, and
// whether continuous auth has locked the dashboard.
//
// Persistence: a thin layer of localStorage keeps the user-id +
// modality across reloads. Trust score and locked flag live only in
// memory because the server is the source of truth (GET /trust/:id).

interface SessionState {
  username: string | null;
  modality: Modality;
  trustScore: number;
  locked: boolean;
  failStreak: number;
}

interface SessionContextValue extends SessionState {
  login(username: string, modality: Modality): void;
  logout(): void;
  setTrust(score: number, locked: boolean, failStreak: number): void;
  setModality(modality: Modality): void;
}

const SessionContext = createContext<SessionContextValue | null>(null);

const STORAGE_KEY = "fhe-fido-bio:session";

interface StoredSession {
  username: string | null;
  modality: Modality;
}

function loadStored(): StoredSession {
  if (typeof window === "undefined") return { username: null, modality: "keystroke" };
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return { username: null, modality: "keystroke" };
    const parsed = JSON.parse(raw) as Partial<StoredSession>;
    return {
      username:
        typeof parsed.username === "string" ? parsed.username : null,
      modality:
        parsed.modality === "mobile-4modal" ? "mobile-4modal" : "keystroke",
    };
  } catch {
    return { username: null, modality: "keystroke" };
  }
}

export function SessionProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<SessionState>(() => ({
    username: null,
    modality: "keystroke",
    trustScore: 1.0,
    locked: false,
    failStreak: 0,
  }));

  // Hydrate from localStorage on mount only — keeps SSR output
  // deterministic.
  useEffect(() => {
    const stored = loadStored();
    if (stored.username) {
      setState((s) => ({
        ...s,
        username: stored.username,
        modality: stored.modality,
      }));
    }
  }, []);

  const persist = useCallback(
    (next: Pick<SessionState, "username" | "modality">) => {
      if (typeof window === "undefined") return;
      try {
        window.localStorage.setItem(
          STORAGE_KEY,
          JSON.stringify({ username: next.username, modality: next.modality }),
        );
      } catch {
        // Storage may be disabled (private mode); silently no-op.
      }
    },
    [],
  );

  const login = useCallback(
    (username: string, modality: Modality) => {
      setState((s) => {
        const next = { ...s, username, modality, trustScore: 1.0, locked: false, failStreak: 0 };
        persist({ username: next.username, modality: next.modality });
        return next;
      });
    },
    [persist],
  );

  const logout = useCallback(() => {
    setState({
      username: null,
      modality: "keystroke",
      trustScore: 1.0,
      locked: false,
      failStreak: 0,
    });
    if (typeof window !== "undefined") {
      try {
        window.localStorage.removeItem(STORAGE_KEY);
      } catch {
        // ignore
      }
    }
  }, []);

  const setTrust = useCallback(
    (score: number, locked: boolean, failStreak: number) => {
      setState((s) => ({ ...s, trustScore: score, locked, failStreak }));
    },
    [],
  );

  const setModality = useCallback(
    (modality: Modality) => {
      setState((s) => {
        const next = { ...s, modality };
        persist({ username: next.username, modality });
        return next;
      });
    },
    [persist],
  );

  const value = useMemo<SessionContextValue>(
    () => ({
      ...state,
      login,
      logout,
      setTrust,
      setModality,
    }),
    [state, login, logout, setTrust, setModality],
  );

  return (
    <SessionContext.Provider value={value}>{children}</SessionContext.Provider>
  );
}

export function useSession(): SessionContextValue {
  const ctx = useContext(SessionContext);
  if (!ctx) {
    throw new Error("useSession must be used inside <SessionProvider>");
  }
  return ctx;
}
