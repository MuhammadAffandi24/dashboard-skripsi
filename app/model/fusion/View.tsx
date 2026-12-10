"use client";
import { useState } from "react";
import D from "@/data/model_fusion.json";
import M from "@/data/meta.json";
import Heatmap, { type Cell } from "@/components/Heatmap";
import { Seg, Pick, SPLIT_OPT } from "@/components/controls";
import { Section, Note, Legend } from "@/components/ui";
import { Batang } from "@/components/charts";
import { HORIZONS, REZIM_WARNA, idn } from "@/lib/format";
import { divergen, sekuensial } from "@/lib/warna";

const ENC = ["TFT-LSTM", "TFT-BiLSTM", "TFT-GRU", "TFT-BiGRU"];
const FUS = ["EF", "IF", "LF", "CMA", "WF"];
type S = { grid: Record<string, { z: number[][]; insight: string }>; vsEF: { f: string; turun: number; baik: number; buruk: number }[]; insightEF: string;
  wf: Record<string, { mod: string; Bullish?: number; Bearish?: number; Crisis?: number }[]>; nKomb: number };

export default function View() {
  const [split, setSplit] = useState<"holdout" | "val">("holdout");
  const [H, setH] = useState("semua");
  const [enc, setEnc] = useState("TFT-BiGRU");
  const s = (D.split as unknown as Record<string, S>)[split];
  const g = s.grid[H];
  const flat = g.z.flat();
  const lo = Math.min(...flat), hi = Math.max(...flat);
  const cells: Cell[][] = g.z.map((r) => r.map((v) => ({
    text: idn(v, 4), bg: v < 1 ? divergen(0.25 + 0.75 * ((1 - v) / Math.max(1e-9, 1 - lo))) : divergen(-0.25 - 0.75 * ((v - 1) / Math.max(1e-9, hi - 1))), strong: v === lo,
  })));
  const heat = (z: number[][], c: string): Cell[][] => { const f = z.flat(); const a = Math.min(...f), b = Math.max(...f);
    return z.map((r) => r.map((v) => ({ text: idn(v, 2), bg: sekuensial(b === a ? 0.5 : (v - a) / (b - a), c) }))); };
  const desk = M.fusionDesk as Record<string, string>;
  return (
    <>
      <p className="mb-5 max-w-[800px] text-[14px] leading-relaxed text-muted">
        Semua model memakai Temporal Fusion Transformer (TFT). Yang dibedakan dua hal: <b>encoder</b> (LSTM, BiLSTM, GRU, BiGRU) dan <b>cara menggabungkan data</b> (fusion).
        Kelima fusion dalam satu encoder memakai hyperparameter yang sama (hasil tuning encoder itu), jadi perbedaan hasil murni datang dari cara menggabungkan data.
      </p>
      <dl className="mb-10 flex flex-col gap-2.5">
        {FUS.map((k) => (
          <div key={k} className="grid grid-cols-[48px_1fr] text-[13.5px]"><dt className="num font-medium text-accent">{k}</dt><dd className="text-muted">{desk[k]}</dd></div>
        ))}
      </dl>
      <div className="mb-8"><Seg label="Data" value={split} onChange={setSplit} options={SPLIT_OPT} /></div>
      <Section title="4 encoder × 5 fusion" baca="Theil U2. Hijau berarti lebih akurat daripada random walk (di bawah 1), merah kurang akurat. Angka tebal adalah kombinasi terbaik.">
        <div className="mb-5"><Pick label="Horizon" value={H} onChange={setH} options={[{ v: "semua", l: "Rata-rata 6 horizon" }, ...HORIZONS.map((h) => ({ v: String(h), l: `H+${h}` }))]} /></div>
        <Heatmap rows={ENC} cols={FUS} cells={cells} rowW={100} minCol={90} />
        <Note t={g.insight} />
      </Section>
      <Section title="Tiap fusion dibanding Early Fusion" baca={`Per encoder dan horizon (${s.nKomb} kombinasi): berapa kali error turun, berapa kali signifikan lebih baik, dan berapa kali signifikan lebih buruk (Diebold-Mariano 5%).`}>
        <Legend items={[{ label: "Error turun", color: "#60a5fa" }, { label: "Signifikan lebih baik", color: "#34d399" }, { label: "Signifikan lebih buruk", color: "#f87171" }]} />
        <Batang data={s.vsEF} x="f" h={280} yFmt={(v) => idn(v, 0)} labels
          series={[{ key: "turun", label: "Error turun", color: "#60a5fa" }, { key: "baik", label: "Signifikan lebih baik", color: "#34d399" }, { key: "buruk", label: "Signifikan lebih buruk", color: "#f87171" }]} />
        <Note t={s.insightEF} />
      </Section>
      <Section title="Apa yang dilihat tiap fusion">
        <div className="grid gap-10 lg:grid-cols-2">
          <div>
            <div className="mb-1 text-[13px] font-medium">Late Fusion: bobot ramalan tiap modalitas</div>
            <p className="mb-4 text-[12.5px] text-subtle">Bobot Bates-Granger, rata-rata fold.</p>
            <Heatmap rows={D.lf.rows} cols={D.lf.cols} cells={heat(D.lf.z, "#60a5fa")} small rowW={90} minCol={56} />
            <Note t={D.insightLF} />
          </div>
          <div>
            <div className="mb-1 text-[13px] font-medium">Cross-Modal Attention: teks memperhatikan modalitas apa</div>
            <p className="mb-4 text-[12.5px] text-subtle">Teks sebagai query (Q), lima modalitas lain sebagai key dan value.</p>
            <Heatmap rows={D.cma.rows} cols={D.cma.cols} cells={heat(D.cma.z, "#fbbf24")} small rowW={90} minCol={56} />
            <Note t={D.insightCMA} />
          </div>
        </div>
      </Section>
      <Section title="Weighted Fusion: bobot modalitas mengikuti rezim pasar" baca="Bobot α dihitung adaptif dengan attention; rezim pasar menjadi query, sehingga bobot bisa berbeda saat bullish, bearish, dan krisis.">
        <div className="mb-5"><Pick label="Encoder" value={enc} onChange={setEnc} options={Object.keys(s.wf).map((v) => ({ v, l: v }))} /></div>
        <Legend items={[{ label: "Bullish", color: REZIM_WARNA.Bullish }, { label: "Bearish", color: REZIM_WARNA.Bearish }, { label: "Krisis", color: REZIM_WARNA.Crisis }]} />
        <Batang data={s.wf[enc] ?? []} x="mod" h={300} yFmt={(v) => idn(v, 3)}
          series={[{ key: "Bullish", label: "Bullish", color: REZIM_WARNA.Bullish }, { key: "Bearish", label: "Bearish", color: REZIM_WARNA.Bearish }, { key: "Crisis", label: "Krisis", color: REZIM_WARNA.Crisis }]} />
      </Section>
    </>
  );
}
