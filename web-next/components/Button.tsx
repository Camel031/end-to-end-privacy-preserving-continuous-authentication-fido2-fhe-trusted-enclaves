"use client";

import type { ButtonHTMLAttributes, ReactNode } from "react";
import { cn } from "@/lib/cn";

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "ghost";
  loading?: boolean;
  children: ReactNode;
}

// Single styled button. `loading` disables interaction and adds a
// trailing pulse-dot so callers don't have to wire their own busy
// state per mutation.
export function Button({
  variant = "primary",
  loading = false,
  disabled,
  className,
  children,
  ...rest
}: ButtonProps) {
  const cls =
    variant === "primary" ? "btn btn-primary" : "btn btn-ghost";
  return (
    <button
      {...rest}
      disabled={disabled || loading}
      className={cn(cls, className)}
    >
      <span>{children}</span>
      {loading ? (
        <span
          aria-hidden="true"
          className="ml-1 inline-block h-1.5 w-1.5 animate-soft-pulse rounded-full bg-current"
        />
      ) : null}
    </button>
  );
}
