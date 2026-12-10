"use client";
import { useState } from "react";
import D from "@/data/ihsg_prediksi.json";
import Prediksi from "@/components/Prediksi";
import { Seg, Chips } from "@/components/controls";
import { Section, Note } from "@/components/ui";
import { HORIZONS, H_LABEL, SERI, idn } from "@/lib/format";

export default function View() {
  const models = D.models.map((m) => m.m);
  const [H, setH] = useState(1);
  const [pil, setPil] = useState<string[]>(Array.from(new Set([models[0], D.valBest, "ARIMA"])).filter((m) => models.includes(m)));
  const colors: Record<string, string> = { RW: "#a1a1aa" };
  pil.filter((m) => m !== "RW").forEach((m, i) => (colors[m] = SERI[i % SERI.length]));
  const tft = pil.find((m) => m.startsWith("TFT"));
  return (
    <>
      <div className="mb-6"><Seg label="Horizon" value={H} onChange={setH} options={HORIZONS.map((h) => ({ v: h, l: `H+${h}` }))} /></div>
      <div className="mb-8"><Chips label="Model (diurutkan dari yang paling akurat)" values={pil} options={models} onChange={setPil} colors={colors} /></div>
      <Section title={`IHSG aktual dan ramalan ${H_LABEL[H]}`}
        baca={`Setiap titik ramalan dibuat ${H} hari bursa sebelum tanggal di sumbu datar. ${H === 1 ? "Area tipis adalah rentang P10 sampai P90 dari model TFT pertama yang dipilih: 80% kemungkinan IHSG berada di dalamnya." : "Pilih H+1 untuk melihat rentang P10 sampai P90."}`}>
        <Prediksi target="IHSG" H={H} models={pil} colors={colors} satuan="poin" bandModel={tft} />
        {H === 1 && <Note t={D.insightKal} warn />}
      </Section>
      <Section title="Theil U2 semua model" baca="Rata-rata 6 horizon di data uji. Di bawah 1 berarti lebih akurat daripada random walk. Tanda V: model yang dipilih lewat validasi.">
        <div className="grid gap-x-10 sm:grid-cols-2 lg:grid-cols-3">
          {D.models.map((m, i) => (
            <div key={m.m} className="flex items-baseline justify-between border-b border-line/60 py-1.5 text-[13px]">
              <span className="text-muted"><span className="num mr-2 text-subtle">{String(i + 1).padStart(2, "0")}</span>{m.m}{m.m === D.valBest ? " · V" : ""}</span>
              <span className={`num ${m.u2 < 1 ? "text-accent" : "text-muted"}`}>{idn(m.u2, 4)}</span>
            </div>
          ))}
        </div>
      </Section>
    </>
  );
}
