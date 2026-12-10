"use client";
import { useState } from "react";
import D from "@/data/emiten_keterkaitan.json";
import Heatmap, { type Cell } from "@/components/Heatmap";
import { Section, Note, DataTable } from "@/components/ui";
import { Seg } from "@/components/controls";
import { EMITEN } from "@/lib/useEmiten";
import { divergen, sekuensial } from "@/lib/warna";
import { bintang, idn } from "@/lib/format";

export default function View() {
  const [kor, setKor] = useState<"holm" | "raw">("holm");
  const [mat, setMat] = useState<"korelasi" | "sisa">("sisa");
  const g = D.granger as { p: Record<string, number>; pHolm: Record<string, number>; koef: Record<string, number> };
  const src = kor === "holm" ? g.pHolm : g.p;
  const cells: Cell[][] = EMITEN.map((a) => EMITEN.map((b) => {
    if (a === b) return { bg: "#0f0f11" };
    const p = src[`${a}>${b}`];
    if (p == null) return { bg: "#18181b" };
    const s = Math.min(1, -Math.log10(Math.max(p, 1e-6)) / 4);
    return { bg: sekuensial(s), text: p < 0.05 ? (g.koef[`${a}>${b}`] > 0 ? "+" : "−") + bintang(p) : "", title: `${a} ke ${b}: p ${idn(p, 4)}`, strong: p < 0.05 };
  }));
  const M = (mat === "sisa" ? D.sisa : D.korelasi) as (number | null)[][];
  const kc: Cell[][] = M.map((r, i) => r.map((v, j) => ({ bg: i === j ? "#0f0f11" : divergen((v ?? 0) / (mat === "sisa" ? 0.5 : 1), "#f87171", "#60a5fa"),
    text: i === j || v == null ? "" : idn(v, 2) })));
  return (
    <>
      <Section title="Apakah satu emiten memimpin emiten lain?"
        baca="Uji Granger dengan IHSG sebagai kontrol: apakah return emiten di baris membantu meramal return emiten di kolom 1 sampai 5 hari ke depan, di luar pengaruh IHSG. Sel makin biru berarti bukti makin kuat; tanda + atau − hanya muncul bila signifikan. Karena ada 182 pasangan, p-value dikoreksi Holm.">
        <div className="mb-5"><Seg value={kor} onChange={setKor} options={[{ v: "holm", l: "Setelah koreksi Holm" }, { v: "raw", l: "Tanpa koreksi" }]} /></div>
        <Heatmap rows={EMITEN} cols={EMITEN} cells={cells} rowLabel="dari" colLabel="ke (yang diramal)" small minCol={40} rowW={52} />
        <Note t={D.insightGranger} />
        <div className="mt-8 text-[13px] font-medium">10 pasangan dengan p terkecil (sebelum koreksi)</div>
        <div className="mt-3"><DataTable t={D.top} dense /></div>
      </Section>
      <Section title="Siapa bergerak bersama siapa"
        baca="Korelasi return harian. Pilih 'setelah IHSG dikeluarkan' untuk melihat kemiripan yang tersisa karena faktor sektor atau faktor khusus. Biru berarti searah, merah berlawanan.">
        <div className="mb-5"><Seg value={mat} onChange={setMat} options={[{ v: "sisa", l: "Setelah IHSG dikeluarkan" }, { v: "korelasi", l: "Korelasi apa adanya" }]} /></div>
        <Heatmap rows={EMITEN} cols={EMITEN} cells={kc} small minCol={40} rowW={52} />
        <Note t={D.insightSisa} />
      </Section>
    </>
  );
}
