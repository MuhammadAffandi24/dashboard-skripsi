"use client";
import { useMemo, useState } from "react";
import D from "@/data/ihsg_perbandingan.json";
import { Seg, Pick, Chips, SPLIT_OPT } from "@/components/controls";
import { Section, Note, Legend } from "@/components/ui";
import { Garis } from "@/components/charts";
import { HORIZONS, SERI, idn } from "@/lib/format";
import { divergen } from "@/lib/warna";

type Row = { model: string; kel: string; v: Record<string, Record<string, number>> };
const MET = [
  { v: "TheilU2", l: "Theil U2 (dibanding random walk)", d: 4 },
  { v: "RMSE", l: "RMSE log-return", d: 5 },
  { v: "MAE", l: "MAE log-return", d: 5 },
  { v: "MAPE harga (%)", l: "MAPE harga (%)", d: 2 },
  { v: "DirAcc_cum", l: "Arah tepat (%)", d: 1 },
];

export default function View() {
  const [split, setSplit] = useState<"holdout" | "val">("holdout");
  const [met, setMet] = useState("TheilU2");
  const all = (D.data as Record<string, Row[]>)[split];
  const kelOpt = useMemo(() => Array.from(new Set(all.map((r) => r.kel))).sort(), [all]);
  const [kel, setKel] = useState<string[]>(kelOpt);
  const naik = met === "DirAcc_cum";
  const dg = MET.find((m) => m.v === met)!.d;
  const rows = all.filter((r) => kel.includes(r.kel)).map((r) => {
    const vals = HORIZONS.map((h) => r.v[met]?.[String(h)]);
    return { m: r.model, kel: r.kel, vals, avg: vals.reduce((s, v) => s + (v ?? 0), 0) / vals.length };
  }).sort((a, b) => (naik ? b.avg - a.avg : a.avg - b.avg));
  const col = (j: number) => { const xs = rows.map((r) => (j < 6 ? r.vals[j] : r.avg)); return [Math.min(...xs), Math.max(...xs)]; };
  const rng = [...HORIZONS.map((_, j) => col(j)), col(6)];
  const tone = (v: number, j: number) => { const [lo, hi] = rng[j]; const t = hi === lo ? 0 : ((v - lo) / (hi - lo)) * 2 - 1; return divergen(naik ? t * 0.7 : -t * 0.7); };
  const [pil, setPil] = useState<string[]>([]);
  const pilihan = pil.length ? pil : [...rows.slice(0, 3).map((r) => r.m), ...["RW", "ARIMA"].filter((m) => rows.some((r) => r.m === m) && !rows.slice(0, 3).some((r) => r.m === m))];
  const colors: Record<string, string> = {}; pilihan.forEach((m, i) => (colors[m] = m === "RW" ? "#a1a1aa" : SERI[i % SERI.length]));
  const line = HORIZONS.map((h) => ({ h: `H+${h}`, ...Object.fromEntries(pilihan.map((m) => [m, all.find((r) => r.model === m)?.v[met]?.[String(h)]])) }));
  return (
    <>
      <div className="mb-6 flex flex-wrap items-end gap-6">
        <Seg label="Data" value={split} onChange={setSplit} options={SPLIT_OPT} />
        <Pick label="Ukuran" value={met} onChange={setMet} options={MET.map((m) => ({ v: m.v, l: m.l }))} />
      </div>
      <div className="mb-8"><Chips label="Kelompok" values={kel} options={kelOpt} onChange={setKel} /></div>
      <Section title="Semua model per horizon"
        baca="Theil U2 di bawah 1 berarti lebih akurat daripada random walk. Untuk RMSE, MAE, dan MAPE makin kecil makin baik; untuk arah tepat makin besar makin baik. Hijau berarti lebih baik di kolom itu, merah lebih buruk.">
        <div className="overflow-x-auto">
          <table className="w-full border-separate border-spacing-[2px] text-[12.5px]">
            <thead><tr className="text-subtle">
              <th className="py-1.5 pr-4 text-left font-medium">Model</th>
              {HORIZONS.map((h) => <th key={h} className="num px-2 text-right font-medium">H+{h}</th>)}
              <th className="num px-2 text-right font-medium">rata-rata</th>
            </tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.m}>
                  <td className="whitespace-nowrap py-1 pr-4 text-muted">{r.m}<span className="ml-2 text-[11px] text-subtle">{r.kel}</span></td>
                  {[...r.vals, r.avg].map((v, j) => (
                    <td key={j} className={`num rounded-[3px] px-2 py-1 text-right ${j === 6 ? "font-semibold text-text" : "text-text/85"}`} style={{ background: tone(v, j) }}>{idn(v, dg)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Note t={`Dengan ukuran ini, model terbaik rata-rata adalah **${rows[0]?.m}**. Selisih antarmodel umumnya kecil (di desimal ketiga atau keempat), jadi lihat halaman Uji statistik untuk tahu selisih mana yang benar-benar signifikan.`} />
      </Section>
      <Section title="Per horizon">
        <div className="mb-5"><Chips label="Model di grafik" values={pilihan} options={rows.map((r) => r.m)} onChange={setPil} colors={colors} /></div>
        <Legend items={pilihan.map((m) => ({ label: m, color: colors[m], dash: m === "RW" }))} />
        <Garis data={line} x="h" h={340} yFmt={(v) => idn(v, dg)} ref1={met === "TheilU2" ? 1 : undefined}
          series={pilihan.map((m) => ({ key: m, label: m, color: colors[m], dash: m === "RW", dot: true, width: 1.8 }))} />
      </Section>
    </>
  );
}
