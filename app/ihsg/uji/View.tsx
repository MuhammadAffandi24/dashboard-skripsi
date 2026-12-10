"use client";
import { useEffect, useState } from "react";
import D from "@/data/ihsg_uji.json";
import Heatmap, { type Cell } from "@/components/Heatmap";
import { Seg, Chips, SPLIT_OPT } from "@/components/controls";
import { Section, Note, DataTable, type Tabel } from "@/components/ui";
import { HORIZONS, H_LABEL, bintang, idn } from "@/lib/format";
import { divergen } from "@/lib/warna";

type U = { cw: { model: string; r: Record<string, number>; p: Record<string, number> }[]; insightCW: string; mcs: { h: number; n: number; rw: boolean; anggota: string[] }[]; insightMCS: string; spa: Tabel };
type DM = Record<string, { dm: Record<string, Record<string, [number, number]>>; models: string[] }>;
const DEF = ["RW", "ARIMA", "BiLSTM", "TFT-BiLSTM-EF", "TFT-BiLSTM-IF", "TFT-BiGRU-LF", "TFT-BiGRU-WF", "TFT-BiGRU-CMA"];

export default function View() {
  const [split, setSplit] = useState<"holdout" | "val">("holdout");
  const u = (D as unknown as Record<string, U>)[split];
  const cw: Cell[][] = u.cw.map((r) => HORIZONS.map((h) => {
    const p = r.p[String(h)], v = r.r[String(h)];
    return { text: idn(v, 4), bg: p < 0.05 ? "#34d39980" : "#18181b", strong: p < 0.05, title: `p CW ${idn(p, 4)}` };
  }));
  const [dm, setDm] = useState<DM | null>(null);
  const [H, setH] = useState(22);
  const [pil, setPil] = useState<string[]>(DEF);
  useEffect(() => { fetch("/data/dm.json").then((r) => r.json()).then(setDm); }, []);
  const dd = dm?.[split];
  const sel = pil.filter((m) => dd?.models.includes(m));
  const dmCells: Cell[][] = sel.map((a) => sel.map((b) => {
    if (a === b || !dd) return { bg: "#0f0f11" };
    const x = dd.dm[String(H)]?.[`${a}|${b}`];
    if (!x) return { bg: "#18181b" };
    return { text: `${idn(x[0], 2)}${bintang(x[1])}`, bg: divergen(-x[0] / 4, "#f87171", "#60a5fa"), strong: x[1] < 0.05 };
  }));
  return (
    <>
      <div className="mb-8"><Seg label="Data" value={split} onChange={setSplit} options={SPLIT_OPT} /></div>
      <Section title="1. Mana yang mengalahkan random walk?"
        baca="Angka adalah perbandingan error model dengan random walk (di bawah 1 berarti lebih kecil). Sel hijau berarti signifikan lebih akurat menurut uji Clark-West 5%.">
        <Heatmap rows={u.cw.map((r) => r.model)} cols={HORIZONS.map((h) => `H+${h}`)} cells={cw} small rowW={130} minCol={70} />
        <Note t={u.insightCW} />
      </Section>
      <Section title="2. Himpunan model terbaik (Model Confidence Set 90%)"
        baca="Di tiap horizon, model yang tidak bisa disingkirkan sebagai yang terbaik. Makin sedikit anggotanya, makin jelas siapa juaranya.">
        <div className="flex flex-col">
          {u.mcs.map((r) => (
            <div key={r.h} className="grid grid-cols-[130px_70px_1fr] gap-4 border-b border-line/60 py-2.5 text-[13px]">
              <span className="text-text">{H_LABEL[r.h]}</span>
              <span className="num text-muted">{r.n} model</span>
              <span className="text-muted">{r.n > 12 ? `${r.anggota.slice(0, 12).join(", ")}, dan ${r.n - 12} lainnya` : r.anggota.join(", ")}
                {!r.rw && <span className="ml-2 text-accent">random walk tersingkir</span>}</span>
            </div>
          ))}
        </div>
        <Note t={u.insightMCS} />
      </Section>
      <Section title="3. Adakah satu saja model yang lebih baik dari random walk? (uji SPA)"
        baca="Uji SPA Hansen menguji semua model sekaligus. p di bawah 0,05 berarti paling tidak ada satu model yang lebih baik dari random walk.">
        <DataTable t={u.spa} dense />
      </Section>
      <Section title="4. Adu dua model (Diebold-Mariano, koreksi Holm)"
        baca="Negatif (biru) berarti model di baris lebih akurat daripada model di kolom. Bintang berarti signifikan setelah koreksi Holm.">
        <div className="mb-5 flex flex-col gap-5">
          <Seg label="Horizon" value={H} onChange={setH} options={HORIZONS.map((h) => ({ v: h, l: `H+${h}` }))} />
          {dd && <Chips label="Model" values={pil} options={dd.models} onChange={setPil} />}
        </div>
        {dd ? <Heatmap rows={sel} cols={sel} cells={dmCells} small rowW={130} minCol={64} /> : <p className="text-[13px] text-subtle">Memuat data...</p>}
      </Section>
    </>
  );
}
