"use client";
import { useEffect, useState } from "react";

export const EMITEN = ["BBCA", "BBRI", "BMRI", "BBNI", "TLKM", "ASII", "DSSA", "BYAN", "BREN", "UNVR", "ICBP", "ANTM", "AMMN", "UNTR"];

/** Emiten terpilih, dibaca dari ?e= di URL dan ditulis kembali saat berubah. */
export function useEmiten(awal = "BBRI"): [string, (e: string) => void] {
  const [e, setE] = useState(awal);
  useEffect(() => {
    const q = new URLSearchParams(window.location.search).get("e");
    if (q && EMITEN.includes(q)) setE(q);
  }, []);
  const set = (x: string) => {
    setE(x);
    const u = new URL(window.location.href);
    u.searchParams.set("e", x);
    window.history.replaceState(null, "", u.toString());
  };
  return [e, set];
}
