"use client";
import { useState } from "react";
import D from "@/data/model_bobot.json";
import { Seg, Pick } from "@/components/controls";
import { Section, Note, Legend } from "@/components/ui";
import { Batang, Garis } from "@/components/charts";
import { HORIZONS, REZIM_WARNA, SERI, idn } from "@/lib/format";

type V = Record<string, { rows: { mod: string; Bullish: number; Bearish: number; Crisis: number }[]; insight: string }> & { perH: Record<string, number | string>[] };

export default function View() {
  const [va, setVa] = useState(D.varian.includes("TFT-BiLSTM") ? "TFT-BiLSTM" : D.varian[0]);
  const [H, setH] = useState(22);
  const d = (D.data as unknown as Record<string, V>)[va];
  const x = d[String(H)];
  const perH = d.perH as Record<string, number | string>[];
  const mods = perH.map((r) => String(r.mod));
  const col: Record<string, string> = {}; mods.forEach((m, i) => (col[m] = SERI[i % SERI.length]));
  const line = HORIZONS.map((h) => ({ h: `H+${h}`, ...Object.fromEntries(perH.map((r) => [r.mod, r[String(h)]])) }));
  return (
    <>
      <p className="mb-6 max-w-[800px] text-[14px] leading-relaxed text-muted">
        Bobot berasal dari Variable Selection Network (VSN) model Early Fusion pada data uji. Jumlah bobot semua modalitas sama dengan 1.
        Bobot menunjukkan ke mana model melihat, <b>bukan bukti sebab-akibat</b>. Uji yang lebih ketat ada di halaman Modalitas.
      </p>
      <div className="mb-8 flex flex-wrap items-end gap-6">
        <Pick label="Encoder" value={va} onChange={setVa} options={D.varian.map((v) => ({ v, l: v }))} />
        <Seg label="Horizon" value={H} onChange={setH} options={HORIZONS.map((h) => ({ v: h, l: `H+${h}` }))} />
      </div>
      <Section title={`${va}-EF, H+${H}: bobot per rezim`}>
        <Legend items={[{ label: "Bullish", color: REZIM_WARNA.Bullish }, { label: "Bearish", color: REZIM_WARNA.Bearish }, { label: "Krisis", color: REZIM_WARNA.Crisis }]} />
        <Batang data={x.rows} x="mod" horizontal h={320} yFmt={(v) => idn(v, 3)}
          series={[{ key: "Bullish", label: "Bullish", color: REZIM_WARNA.Bullish }, { key: "Bearish", label: "Bearish", color: REZIM_WARNA.Bearish }, { key: "Crisis", label: "Krisis", color: REZIM_WARNA.Crisis }]} />
        <Note t={x.insight} />
      </Section>
      <Section title="Perubahan bobot menurut horizon" baca="Bobot rata-rata tiga rezim di tiap horizon.">
        <Legend items={mods.map((m) => ({ label: m, color: col[m] }))} />
        <Garis data={line} x="h" h={320} yFmt={(v) => idn(v, 2)} series={mods.map((m) => ({ key: m, label: m, color: col[m], dot: true }))} />
      </Section>
    </>
  );
}
