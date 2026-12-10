"use client";
import { useState } from "react";
import D from "@/data/emiten_berita.json";
import Heatmap, { type Cell } from "@/components/Heatmap";
import { Section, Note, Legend, DataTable } from "@/components/ui";
import { Seg, Pick } from "@/components/controls";
import { Batang } from "@/components/charts";
import { EMITEN } from "@/lib/useEmiten";
import { divergen } from "@/lib/warna";
import { HORIZONS, REZIM_WARNA, bintang, idn } from "@/lib/format";

type Ev = Record<string, { n: number; w: { car: number | null; p: number | null }[] }>;

export default function View() {
  const [jenis, setJenis] = useState<"positif" | "negatif">("positif");
  const [va, setVa] = useState("semua");
  const [H, setH] = useState("semua");
  const ev = (D.event as unknown as Record<string, Ev>)[jenis];
  const lim = Math.max(...Object.values(ev).flatMap((v) => v.w.map((w) => Math.abs(w.car ?? 0))), 1);
  const rows = EMITEN.filter((e) => ev[e]);
  const cells: Cell[][] = rows.map((e) => ev[e].w.map((w) => {
    if (w.car == null || w.p == null) return { bg: "#18181b", text: "–" };
    return {
      text: `${w.car > 0 ? "+" : ""}${idn(w.car, 2)}${bintang(w.p)}`,
      bg: w.p < 0.05 ? divergen(w.car / lim) : divergen((w.car / lim) * 0.35),
      strong: w.p < 0.05, title: `p ${idn(w.p, 3)}`,
    };
  }));
  const bobot = (D.bobot as unknown as Record<string, Record<string, { e: string; Bullish: number; Bearish: number; Crisis: number }[]>>)[va][H];
  return (
    <>
      <Section title="Reaksi harga setelah berita ekstrem"
        baca="CAR adalah return tidak biasa yang terkumpul (dalam %) dibanding return normal emiten. Berita dihitung ekstrem bila skor sentimennya di atas 0,3 atau di bawah -0,3. Bintang berarti signifikan pada 5%; sel pudar berarti tidak signifikan. Jumlah berita (n) yang sedikit membuat hasil kurang andal.">
        <div className="mb-5"><Seg value={jenis} onChange={setJenis} options={[{ v: "positif", l: "Berita positif" }, { v: "negatif", l: "Berita negatif" }]} /></div>
        <Heatmap rows={rows.map((e) => `${e} (n=${ev[e].n})`)} cols={D.wlab} cells={cells} rowW={104} minCol={90} />
        <Note t={(D.insightEvent as Record<string, string>)[jenis]} />
      </Section>
      <Section title="Apakah sentimen emiten ikut menggerakkan IHSG?"
        baca="Uji Granger: apakah sentimen berita emiten hari ini membantu meramal IHSG 1 sampai 5 hari ke depan. Arah dari jumlah koefisien.">
        <DataTable t={{
          cols: [{ key: "e", label: "Emiten", fmt: "text" }, { key: "p", label: "p sentimen ke IHSG", fmt: "p" }, { key: "s", label: "Signifikan", fmt: "yn" },
            { key: "a", label: "Arah", fmt: "text" }, { key: "pb", label: "p IHSG ke sentimen", fmt: "p" }],
          rows: D.granger.map((r) => [r.e, r.p, r.sig ? "Ya" : "Tidak", r.sig ? r.arah : "–", r.pBalik]),
        }} dense />
        <Note t={D.insightGranger} />
      </Section>
      <Section title="Seberapa besar berita tiap emiten diperhatikan model IHSG"
        baca="Bobot dari Variable Selection Network (VSN) di model Early Fusion. Makin besar, makin diperhatikan model.">
        <div className="mb-5 flex flex-wrap gap-6">
          <Pick label="Encoder" value={va} onChange={setVa} options={[{ v: "semua", l: "Rata-rata 4 encoder" }, ...D.varian.map((v) => ({ v, l: v }))]} />
          <Pick label="Horizon" value={H} onChange={setH} options={[{ v: "semua", l: "Rata-rata semua horizon" }, ...HORIZONS.map((h) => ({ v: String(h), l: `H+${h}` }))]} />
        </div>
        <Legend items={[{ label: "Bullish", color: REZIM_WARNA.Bullish }, { label: "Bearish", color: REZIM_WARNA.Bearish }, { label: "Krisis", color: REZIM_WARNA.Crisis }]} />
        <Batang data={bobot} x="e" h={320} yFmt={(v) => idn(v, 3)}
          series={[{ key: "Bullish", label: "Bullish", color: REZIM_WARNA.Bullish }, { key: "Bearish", label: "Bearish", color: REZIM_WARNA.Bearish },
            { key: "Crisis", label: "Krisis", color: REZIM_WARNA.Crisis }]} />
        <Note t={D.insightBobot} warn />
      </Section>
    </>
  );
}
