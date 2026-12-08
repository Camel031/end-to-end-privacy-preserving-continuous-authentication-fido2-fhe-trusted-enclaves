import type { ReactNode } from "react";
import { cn } from "@/lib/cn";

export function Card({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("card p-7", className)}>{children}</div>
  );
}

export function CardHeader({
  num,
  title,
  subtitle,
}: {
  num?: string;
  title: string;
  subtitle?: string;
}) {
  return (
    <div className="mb-6 flex items-start gap-4 border-b border-gold-line pb-5">
      {num ? (
        <span className="font-mono text-xs tracking-[0.32em] text-gold">
          {num}
        </span>
      ) : null}
      <div>
        <h2 className="font-serif text-2xl font-medium text-ink-primary">
          {title}
        </h2>
        {subtitle ? (
          <p className="mt-1 text-sm text-ink-secondary">{subtitle}</p>
        ) : null}
      </div>
    </div>
  );
}
