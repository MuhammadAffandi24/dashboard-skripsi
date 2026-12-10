import type { Metadata } from "next";
import { GeistSans } from "geist/font/sans";
import { GeistMono } from "geist/font/mono";
import Sidebar from "@/components/Sidebar";
import "./globals.css";


export const metadata: Metadata = {
  title: { default: "IHSG-TFT Dashboard", template: "%s · IHSG-TFT" },
  description: "Prediksi multi-horizon IHSG dan insight 14 emiten big-cap dengan Temporal Fusion Transformer multimodal.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="id" className={`${GeistSans.variable} ${GeistMono.variable}`}>
      <body className="relative min-h-screen text-text">
        <div className="flex min-h-screen flex-col lg:flex-row">
          <Sidebar />
          <main className="min-w-0 flex-1 overflow-x-hidden px-5 py-8 sm:px-8 lg:px-12 lg:py-10">
            <div className="mx-auto max-w-[1120px]">{children}</div>
          </main>
        </div>
      </body>
    </html>
  );
}
