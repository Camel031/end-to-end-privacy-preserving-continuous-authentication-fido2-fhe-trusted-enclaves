import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        // Deep neutrals — closer to the existing /web demo's
        // black-on-gold aesthetic.
        bg: {
          deepest: "#08080a",
          base: "#0d0d10",
          elevated: "#15151a",
          card: "rgba(22, 22, 27, 0.72)",
          "card-hover": "rgba(28, 28, 34, 0.85)",
        },
        gold: {
          bright: "#f4d573",
          DEFAULT: "#d4af37",
          deep: "#a8881f",
          muted: "#6b5519",
          faint: "rgba(212, 175, 55, 0.08)",
          line: "rgba(212, 175, 55, 0.18)",
          glow: "rgba(244, 213, 115, 0.35)",
        },
        ink: {
          primary: "#ece9e0",
          secondary: "#a8a39a",
          tertiary: "#635f57",
          quiet: "#3d3a35",
        },
        success: {
          DEFAULT: "#88e0a4",
          glow: "rgba(136, 224, 164, 0.25)",
        },
        danger: {
          DEFAULT: "#e07878",
          glow: "rgba(224, 120, 120, 0.25)",
        },
      },
      fontFamily: {
        serif: [
          "Cormorant Garamond",
          "Noto Serif TC",
          "ui-serif",
          "Georgia",
          "serif",
        ],
        sans: [
          "Inter",
          "Noto Sans TC",
          "system-ui",
          "ui-sans-serif",
          "sans-serif",
        ],
        mono: [
          "JetBrains Mono",
          "SF Mono",
          "Consolas",
          "ui-monospace",
          "monospace",
        ],
      },
      borderRadius: {
        sm: "6px",
        md: "10px",
        lg: "16px",
      },
      keyframes: {
        pulse: {
          "0%, 100%": {
            opacity: "0.85",
            textShadow: "0 0 12px rgba(244, 213, 115, 0.35)",
          },
          "50%": {
            opacity: "1",
            textShadow: "0 0 18px rgba(244, 213, 115, 0.35)",
          },
        },
        fadeIn: {
          "0%": { opacity: "0", transform: "translateY(8px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
      },
      animation: {
        "soft-pulse": "pulse 4s ease-in-out infinite",
        "fade-in": "fadeIn 480ms cubic-bezier(0.16, 1, 0.3, 1) both",
      },
    },
  },
  plugins: [],
};

export default config;
