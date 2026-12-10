"use client";
import { useMemo, useState } from "react";
import Link from "next/link";
import D from "@/data/emiten_peta.json";
import { Stats, Section, Insight } from "@/components/ui";
import { Chips } from "@/components/controls";
import { Sebar } from "@/components/charts";
import { idn } from "@/lib/format";

type Row = (typeof D.rows)[number];

export default function Peta() {
  const sektor = useMemo(() => Array.from(new Set(D.rows.map((r) => r.sektor))).sort(), []);
  const [sel, setSel] = useState<string[]>(sektor);
  const rows: Row[] = D.rows.filter((r) => sel.includes(r.sektor));
  const n = rows.length;
  const stat = [
    { label: "Perlu model sendiri", nilai: `${rows.filter((r) => r.sendiri).length} / ${n}`, ket: "model khusus signifikan lebih akurat dari TopDown" },
    { label: "Lebih akurat dari random walk", nilai: `${rows.filter((r) => r.u2 < 1).length} / ${n}`, ket: "rata-rata 6 horizon" },
    { label: "Beta berubah antarrezim", nilai: `${rows.filter((r) => r.betaBerubah).length} / ${n}`, ket: "uji Wald 5%" },
    { label: "Bereaksi terhadap berita", nilai: `${rows.filter((r) => r.berita !== "–").length} / ${n}`, ket: "event study 5%" },
  ];
  const scatter = rows.map((r) => ({ e: r.e, beta: ((r.bBull ?? 0) + (r.bBear ?? 0) + (r.bCris ?? 0)) / 3, u2: r.u2, c: r.sendiri ? "#34d399" : "#71717a" }));
  return (
    <>
      <div className="mb-6"><Chips label="Sektor" values={sel} options={sektor} onChange={setSel} /></div>
      <Stats items={stat} />
      <Section title="Ringkasan per emiten" baca="Theil U2 di bawah 1 berarti ramalan lebih akurat daripada random walk. Beta di atas 1 berarti emiten bergerak lebih tajam daripada IHSG. Klik kode emiten untuk membuka profilnya.">
        <div className="overflow-x-auto">
          <table className="w-full text-[13px]">
            <thead>
              <tr className="border-b border-line text-left text-subtle">
                {["Emiten", "Sektor", "Pendekatan terbaik", "Theil U2", "Model sendiri", "Beta bullish", "Beta bearish", "Beta krisis", "Beta berubah", "Reaksi berita"].map((h, i) => (
                  <th key={h} className={`whitespace-nowrap py-2 pr-5 font-medium ${i >= 3 && i <= 7 && i !== 4 ? "text-right" : ""}`}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.e} className="border-b border-line/60">
                  <td className="py-2.5 pr-5"><Link href={`/emiten/profil/${r.e}`} className="num font-medium text-text hover:text-accent">{r.e}</Link>
                    <div className="text-[11.5px] text-subtle">{r.nama}</div></td>
                  <td className="pr-5 text-muted">{r.sektor}</td>
                  <td className="pr-5 text-muted">{r.best}</td>
                  <td className={`num pr-5 text-right ${r.u2 < 1 ? "text-accent" : "text-muted"}`}>{idn(r.u2, 4)}</td>
                  <td className={`pr-5 ${r.sendiri ? "text-accent" : "text-subtle"}`}>{r.sendiri ? "Perlu" : "Cukup dari IHSG"}</td>
                  <td className="num pr-5 text-right text-muted">{idn(r.bBull)}</td>
                  <td className="num pr-5 text-right text-muted">{idn(r.bBear)}</td>
                  <td className="num pr-5 text-right text-muted">{idn(r.bCris)}</td>
                  <td className={`pr-5 ${r.betaBerubah ? "text-amber" : "text-subtle"}`}>{r.betaBerubah ? "Ya" : "Tidak"}</td>
                  <td className="pr-5 text-[12.5px] text-muted">{r.berita === "–" ? "tidak signifikan" : r.berita}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>
      <Section title="Akurasi ramalan dibanding kepekaan terhadap pasar"
        baca="Sumbu datar: beta rata-rata tiga rezim. Sumbu tegak: Theil U2 pendekatan terbaik. Titik di bawah garis putus-putus lebih mudah diramal daripada random walk. Hijau = perlu model sendiri.">
        <Sebar data={scatter} xKey="beta" yKey="u2" labelKey="e" colorKey="c" xLabel="Beta rata-rata terhadap IHSG" yLabel="Theil U2" ref1={1} />
        <Insight items={D.insight} />
      </Section>
    </>
  );
}
