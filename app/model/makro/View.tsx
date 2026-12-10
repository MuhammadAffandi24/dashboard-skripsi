"use client";
import { useState } from "react";
import D from "@/data/model_makro.json";
import { Chips } from "@/components/controls";
import { Section, Insight, DataTable } from "@/components/ui";
import { idn, fmtP } from "@/lib/format";

export default function View() {
  const [mod, setMod] = useState<string[]>(D.modalitas);
  const rows = D.rows.filter((r) => mod.includes(r.mod));
  const top = rows.slice(0, 20);
  const maxS = Math.max(...top.map((r) => -Math.log10(Math.max(r.p, 1e-8))), 2);
  const garis = -Math.log10(0.05) / maxS * 100;
  return (
    <>
      <div className="mb-8"><Chips label="Modalitas" values={mod} options={D.modalitas} onChange={setMod} /></div>
      <Section title="20 variabel dengan bukti terkuat"
        baca="Uji Granger dengan error standar HAC: apakah variabel membantu meramal return IHSG 1 sampai 5 hari ke depan. Panjang batang adalah kekuatan bukti; garis putus-putus adalah batas p = 0,05. Hijau: kenaikan variabel diikuti IHSG naik. Merah: diikuti IHSG turun. Abu-abu: tidak signifikan.">
        <div className="relative flex flex-col gap-1.5">
          <div className="pointer-events-none absolute bottom-0 top-0 border-l border-dashed border-subtle/60" style={{ left: `calc(220px + (100% - 300px) * ${garis / 100})` }} />
          {top.map((r) => {
            const s = -Math.log10(Math.max(r.p, 1e-8));
            const c = r.p < 0.05 ? (r.koef > 0 ? "#34d399" : "#f87171") : "#3f3f46";
            return (
              <div key={r.var} className="grid grid-cols-[220px_1fr_80px] items-center gap-0 text-[12.5px]">
                <span className="truncate pr-3 text-muted" title={r.var}>{r.nama}</span>
                <div className="h-4 rounded-sm" style={{ width: `${(s / maxS) * 100}%`, background: c }} />
                <span className={`num pl-3 text-right ${r.p < 0.05 ? "text-text" : "text-subtle"}`}>{fmtP(r.p)}</span>
              </div>
            );
          })}
        </div>
        <Insight items={D.insight} />
      </Section>
      <Section title="Tabel lengkap" baca="p IHSG ke X adalah arah sebaliknya: apakah IHSG membantu meramal variabel itu.">
        <DataTable dense t={{
          cols: [{ key: "n", label: "Variabel", fmt: "text" }, { key: "m", label: "Modalitas", fmt: "text" }, { key: "p1", label: "p lag 1", fmt: "p" },
            { key: "p", label: "p lag 1-5", fmt: "p" }, { key: "a", label: "Arah", fmt: "text" }, { key: "pb", label: "p IHSG ke X", fmt: "p" }],
          rows: rows.map((r) => [r.nama, r.mod, r.p1, r.p, r.p < 0.05 ? (r.koef > 0 ? "IHSG ikut naik" : "IHSG turun") : "–", r.pBalik]),
        }} />
        <p className="mt-3 text-[12px] text-subtle">Jumlah variabel: {idn(rows.length, 0)}.</p>
      </Section>
    </>
  );
}
