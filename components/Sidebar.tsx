"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState, useEffect } from "react";
import { NAV } from "@/lib/nav";

function Nav({ onPick }: { onPick?: () => void }) {
  const path = usePathname();
  return (
    <nav className="flex flex-col gap-5">
      {NAV.map((g) => (
        <div key={g.group || "root"}>
          {g.group && <div className="mb-1.5 px-3 text-[11px] font-medium uppercase tracking-[0.08em] text-accent/60">{g.group}</div>}
          <ul className="flex flex-col">
            {g.items.map((it) => {
              const aktif = it.match ? path.startsWith(it.match) : path === it.href;
              return (
                <li key={it.href}>
                  <Link
                    href={it.href}
                    onClick={onPick}
                    className={`block rounded-md px-3 py-1.5 text-[13.5px] transition-colors ${
                      aktif ? "bg-accent/10 text-accent shadow-[inset_2px_0_0_#34d399]" : "text-muted hover:bg-line/40 hover:text-text"
                    }`}
                  >
                    {it.label}
                  </Link>
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </nav>
  );
}

function Brand() {
  return (
    <Link href="/" className="flex items-center gap-2.5 px-3">
      <span className="h-2.5 w-2.5 rounded-sm bg-accent shadow-[0_0_10px_#34d399]" />
      <span className="text-[15px] font-semibold tracking-tight">IHSG-TFT</span>
    </Link>
  );
}

export default function Sidebar() {
  const [buka, setBuka] = useState(false);
  const path = usePathname();
  useEffect(() => setBuka(false), [path]);
  return (
    <>
      <aside className="sticky top-0 hidden h-screen w-[248px] shrink-0 flex-col gap-7 overflow-y-auto border-r border-line bg-[linear-gradient(180deg,rgba(52,211,153,0.07),rgba(9,9,11,0.6)_30%)] px-3 py-6 lg:flex">
        <Brand />
        <Nav />
        <p className="mt-auto px-3 text-[11.5px] leading-relaxed text-subtle">
          Alat bantu analisis hasil penelitian, bukan rekomendasi investasi.
        </p>
      </aside>
      <header className="sticky top-0 z-30 flex items-center justify-between border-b border-line bg-bg/95 px-4 py-3 backdrop-blur lg:hidden">
        <Brand />
        <button onClick={() => setBuka(!buka)} className="rounded-md border border-line px-3 py-1 text-sm text-muted">
          {buka ? "Tutup" : "Menu"}
        </button>
      </header>
      {buka && (
        <div className="fixed inset-0 top-[53px] z-20 overflow-y-auto bg-bg/95 px-3 py-5 backdrop-blur lg:hidden">
          <Nav onPick={() => setBuka(false)} />
        </div>
      )}
    </>
  );
}
