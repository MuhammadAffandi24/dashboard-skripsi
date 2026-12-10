"use client";
import { useEffect, useState } from "react";
import D from "@/data/model_rezim.json";
import { Seg, Chips } from "@/components/controls";
import { Section, Note, DataTable, Legend, type Tabel } from "@/components/ui";
import { Garis } from "@/components/charts";
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip } from "recharts";
import { HORIZONS, H_LABEL, REZIM, REZIM_WARNA, REZIM_LABEL, SERI, idn } from "@/lib/format";

type Hari = { d: string; c: number | null } & Record<string, number | null>;

export default function View() {
  const [H, setH] = useState(22);
  const [hari, setHari] = useState<Hari[] | null>(null);
  useEffect(() => { fetch("/data/rezim_harian.json").then((r) => r.json()).then(setHari); }, []);
  const data = (hari ?? []).map((x) => {
    const r = x[`r${H}`];
    const o: Record<string, unknown> = { d: x.d };
    REZIM.forEach((nm, k) => (o[nm] = r === k ? x.c : null));
    return o;
  });
  const per = D.perH as Record<string, { tabel: Tabel; insight: string }>;
  const [pil, setPil] = useState<string[]>(["TFT-BiLSTM-IF", "TFT-BiGRU-LF", "TFT-BiGRU-CMA", "ARIMA"].filter((m) => D.models.includes(m)));
  const col: Record<string, string> = {}; pil.forEach((m, i) => (col[m] = SERI[i % SERI.length]));
  const perf = D.perf as Record<string, Record<string, Record<string, number>>>;
  return (
    <>
      <div className="mb-8"><Seg label="Rezim untuk horizon" value={H} onChange={setH} options={HORIZONS.map((h) => ({ v: h, l: `H+${h}` }))} /></div>
      <Section title={`IHSG dan rezim pasar, ${H_LABEL[H]}`}
        baca="Rezim dideteksi Gaussian Hidden Markov Model dari VIX dan return IHSG, hanya memakai data sampai hari itu (tidak melihat masa depan). Setiap horizon punya deteksi rezim sendiri.">
        <Legend items={REZIM.map((r) => ({ label: REZIM_LABEL[r], color: REZIM_WARNA[r] }))} />
        {hari ? (
          <div style={{ height: 380 }}>
            <ResponsiveContainer>
              <LineChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
                <CartesianGrid stroke="#1f1f23" vertical={false} />
                <XAxis dataKey="d" stroke="#3f3f46" tickLine={false} minTickGap={60} tickFormatter={(v: string) => v.slice(0, 4)} />
                <YAxis stroke="#3f3f46" tickLine={false} width={56} domain={["auto", "auto"]} tickFormatter={(v) => idn(v, 0)} />
                <Tooltip contentStyle={{ background: "#111113", border: "1px solid #27272a", borderRadius: 8, fontSize: 12 }} formatter={(v: unknown) => idn(v as number, 0)} />
                {REZIM.map((r) => <Line key={r} dataKey={r} name={REZIM_LABEL[r]} stroke={REZIM_WARNA[r]} strokeWidth={1.4} dot={false} connectNulls={false} isAnimationActive={false} />)}
              </LineChart>
            </ResponsiveContainer>
          </div>
        ) : <div className="flex h-[380px] items-center justify-center text-[13px] text-subtle">Memuat data...</div>}
      </Section>
      <Section title="Ciri tiap rezim" baca="Return dan volatilitas ke depan sesuai horizon. Peluang naik adalah persentase hari yang diikuti kenaikan.">
        <DataTable t={per[String(H)].tabel} />
        <Note t={per[String(H)].insight} />
        <div className="mt-8 text-[13px] font-medium">Rezim harian (deteksi H+1), 2015 sampai 2026</div>
        <div className="mt-3"><DataTable t={D.harian} dense /></div>
      </Section>
      <Section title="Apakah keunggulan model tergantung rezim?" baca="Theil U2 tiap model di tiap rezim pada data uji. Di bawah garis putus-putus berarti lebih akurat daripada random walk.">
        <div className="mb-5"><Chips label="Model" values={pil} options={D.models} onChange={setPil} colors={col} /></div>
        <Legend items={pil.map((m) => ({ label: m, color: col[m] }))} />
        <div className="grid gap-6 md:grid-cols-3">
          {REZIM.map((r) => (
            <div key={r}>
              <div className="mb-2 text-[13px] font-medium" style={{ color: REZIM_WARNA[r] }}>{REZIM_LABEL[r]}</div>
              <Garis h={240} x="h" ref1={1} yFmt={(v) => idn(v, 3)}
                data={HORIZONS.map((h) => ({ h: `H+${h}`, ...Object.fromEntries(pil.map((m) => [m, perf[m]?.[r]?.[String(h)]])) }))}
                series={pil.map((m) => ({ key: m, label: m, color: col[m], dot: true }))} />
            </div>
          ))}
        </div>
        <Note t={D.insightGW} />
      </Section>
    </>
  );
}
