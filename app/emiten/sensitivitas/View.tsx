"use client";
import { useState } from "react";
import D from "@/data/emiten_sensitivitas.json";
import { Section, Insight, Note, Legend, DataTable } from "@/components/ui";
import { Batang } from "@/components/charts";
import { REZIM_WARNA, idn } from "@/lib/format";

const SER = [
  { key: "bBull", label: "Bullish", color: REZIM_WARNA.Bullish },
  { key: "bBear", label: "Bearish", color: REZIM_WARNA.Bearish },
  { key: "bCris", label: "Krisis", color: REZIM_WARNA.Crisis },
];
const LBL: Record<string, string> = { Bullish: "Bullish", Bearish: "Bearish", Crisis: "Krisis" };

export default function View() {
  const [turun, setTurun] = useState(5);
  const rows = D.rows;
  const bar = rows.map((r) => ({ e: r.berubah ? `${r.e}*` : r.e, bBull: r.bBull, bBear: r.bBear, bCris: r.bCris }));
  const sim = rows.map((r) => ({ e: r.e, bBull: -turun * r.bBull, bBear: -turun * r.bBear, bCris: -turun * r.bCris }));
  const w = [...sim].sort((a, b) => a.bCris - b.bCris)[0];
  return (
    <>
      <Section title="Beta tiap emiten di tiga kondisi pasar"
        baca="Beta 1 berarti bergerak sama dengan IHSG. Beta 1,5 berarti kalau IHSG naik 1%, emiten rata-rata naik 1,5%. Beta di bawah 1 berarti lebih tenang daripada pasar. Tanda bintang pada kode emiten: beta berbeda signifikan antarrezim (uji Wald 5%).">
        <Legend items={SER.map((s) => ({ label: s.label, color: s.color }))} />
        <Batang data={bar} x="e" h={360} ref1={1} series={SER} />
        <Insight items={D.insight} />
      </Section>
      <Section title="Rincian per emiten">
        <DataTable t={{
          cols: [{ key: "e", label: "Emiten", fmt: "text" }, { key: "s", label: "Sektor", fmt: "text" }, { key: "pk", label: "Paling peka saat", fmt: "text" },
            { key: "tn", label: "Paling tenang saat", fmt: "text" }, { key: "sl", label: "Selisih beta", fmt: "num2" }, { key: "b", label: "Beta berubah", fmt: "yn" },
            { key: "p", label: "p Wald", fmt: "p" }, { key: "r2", label: "IHSG menjelaskan (%)", fmt: "num1" }, { key: "k", label: "Terkunci jangka panjang", fmt: "yn" }],
          rows: rows.map((r) => [r.e, r.sektor, LBL[r.peka], LBL[r.tenang], r.selisih, r.berubah ? "Ya" : "Tidak", r.pWald, r.r2, r.koint]),
        }} />
      </Section>
      <Section title="Bagaimana jika IHSG turun?" baca="Simulasi sederhana: perkiraan perubahan harga emiten bila IHSG turun sebesar angka yang dipilih, memakai beta tiap rezim. Ini bukan ramalan.">
        <label className="mb-6 flex max-w-md items-center gap-4 text-[13px] text-muted">
          IHSG turun
          <input type="range" min={1} max={20} value={turun} onChange={(e) => setTurun(+e.target.value)} className="flex-1 accent-[#34d399]" />
          <span className="num w-10 text-right text-text">{turun}%</span>
        </label>
        <Legend items={SER.map((s) => ({ label: s.label, color: s.color }))} />
        <Batang data={sim} x="e" h={320} series={SER} yFmt={(v) => `${idn(v, 1)}%`} />
        <Note t={`Dengan beta krisis, penurunan IHSG ${turun}% paling berat dirasakan **${w.e}** (sekitar ${idn(w.bCris, 1)}%).`} />
      </Section>
    </>
  );
}
