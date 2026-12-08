import type { Metadata } from "next";
import type { ReactNode } from "react";

import { SessionProvider } from "@/lib/auth-context";
import "./globals.css";

export const metadata: Metadata = {
  title: "FHE-FIDO-Bio · Continuous Behavioral Authentication",
  description:
    "Privacy-preserving continuous behavioural authentication under fully homomorphic encryption, FIDO2 passkeys, and a DCAP-attested SGX enclave.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link
          rel="preconnect"
          href="https://fonts.gstatic.com"
          crossOrigin="anonymous"
        />
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@400;500;600;700&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap"
        />
      </head>
      <body>
        <div className="aurora" aria-hidden="true" />
        <div className="grain" aria-hidden="true" />
        <SessionProvider>
          <div className="relative z-[2] mx-auto max-w-[1480px] px-6 py-12 sm:px-12 sm:py-16">
            {children}
          </div>
        </SessionProvider>
      </body>
    </html>
  );
}
