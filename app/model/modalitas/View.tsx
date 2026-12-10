"use client";
import { useState } from "react";
import D from "@/data/model_modalitas.json";
import { Seg, SPLIT_OPT } from "@/components/controls";
import { Section, Note, DataTable, Legend, Md, type Tabel } from "@/components/ui";
import { Batang } from "@/components/charts";
import { idn } from "@/lib/format";

type S = { abl: { mod: string; baik: number; buruk: number }[]; tabel: Tabel; insightAbl: string;
  perm: { mod: string; sig: number; uji: number; persen: number; detail: string }[]; insightPerm: string };

export default function View() {
  const [split, setSplit] = useState<"holdout" | "val">("holdout");
  const s = (D as unknown as Record<string, S>)[split];
  const abl = s.abl.map((r) => ({ ...r, buruk: -r.buruk }));
  return (
    <>
      <div className="mb-8"><Seg label="Data" value={split} onChange={setSplit} options={SPLIT_OPT} /></div>
      <Section title="1. Efek menambah satu modalitas"
        baca="Model dilatih dua kali, dengan dan tanpa modalitas itu, untuk tiap encoder dan horizon (24 kombinasi). Memperbaiki berarti error turun signifikan; memperburuk berarti error naik signifikan (Diebold-Mariano 5%).">
        <Legend items={[{ label: "Memperbaiki", color: "#34d399" }, { label: "Memperburuk (ke kiri)", color: "#f87171" }]} />
        <Batang data={abl} x="mod" horizontal stacked h={300} yFmt={(v) => idn(Math.abs(v), 0)} ref1={0}
          series={[{ key: "baik", label: "Memperbaiki", color: "#34d399" }, { key: "buruk", label: "Memperburuk", color: "#f87171" }]} />
        <div className="mt-6"><DataTable t={s.tabel} dense /></div>
        <Note t={s.insightAbl} />
      </Section>
      <Section title="2. Apakah model benar-benar memakai modalitas itu?"
        baca="Pada model yang sudah jadi, satu modalitas diacak urutan waktunya. Kalau ramalan jadi signifikan lebih buruk, berarti model memang memakai informasi dari modalitas itu. Kalau hanya sekitar 5% uji yang signifikan, itu setara dengan kebetulan.">
        <Batang data={s.perm} x="mod" horizontal h={280} labels yFmt={(v) => `${idn(v, 0)}%`} ref1={5}
          series={[{ key: "persen", label: "% uji signifikan", color: "#60a5fa" }]} />
        <ul className="mt-5 flex flex-col gap-2">
          {s.perm.filter((r) => r.sig > 0).map((r) => (
            <li key={r.mod} className="text-[13.5px] text-muted"><Md t={`**${r.mod}** (${r.sig} dari ${r.uji} uji) signifikan dipakai pada: ${r.detail}`} /></li>
          ))}
        </ul>
        <Note t={s.insightPerm} warn />
      </Section>
    </>
  );
}
