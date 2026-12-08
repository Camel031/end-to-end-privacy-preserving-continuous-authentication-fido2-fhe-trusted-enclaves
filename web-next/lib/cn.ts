import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

// Standard shadcn-style class merger. Combines conditional class
// inputs and resolves conflicting Tailwind utilities to the last one
// wins (e.g. `cn("p-2", isLg && "p-4")` → `p-4`).
export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}
