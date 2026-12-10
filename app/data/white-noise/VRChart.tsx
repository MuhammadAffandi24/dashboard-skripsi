"use client";
import { useState } from "react";
import { Chips } from "@/components/controls";
import { ResponsiveContainer, ComposedChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine } from "recharts";
import { SERI, idn } from "@/lib/format";
import { Legend } from "@/components/ui";

type V = { v: string; q: number; vr: number; p: number };

export default function VRChart({ vr }: { vr: V[] }) {
  const vars = Array.from(new Set(vr.map((r) => r.v)));
  const qs = Array.from(new Set(vr.map((r) => r.q))).sort((a, b) => a - b);
  const [pil, setPil] = useState<string[]>(["IHSG", "BBCA", "BYAN"]);
  const col: Record<string, string> = {}; pil.forEach((v, i) => (col[v] = v === "IHSG" ? "#fafafa" : SERI[i % SERI.length]));
  const data = qs.map((q) => ({ q: `q=${q}`, ...Object.fromEntries(pil.flatMap((v) => { const r = vr.find((x) => x.v === v && x.q === q); return r ? [[v, r.vr], [`${v}_p`, r.p]] : []; })) }));
  return (
    <>
      <div className="mb-5"><Chips label="Variabel" values={pil} options={vars} onChange={setPil} colors={col} /></div>
      <Legend items={pil.map((v) => ({ label: v, color: col[v] }))} />
      <div style={{ height: 320 }}>
        <ResponsiveContainer>
          <ComposedChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
            <CartesianGrid stroke="#1f1f23" vertical={false} />
            <XAxis dataKey="q" stroke="#3f3f46" tickLine={false} />
            <YAxis stroke="#3f3f46" tickLine={false} width={52} domain={["auto", "auto"]} tickFormatter={(v) => idn(v, 2)} />
            <ReferenceLine y={1} stroke="#52525b" strokeDasharray="4 4" />
            <Tooltip contentStyle={{ background: "#111113", border: "1px solid #27272a", borderRadius: 8, fontSize: 12 }} formatter={(v: unknown) => idn(v as number, 3)} />
            {pil.map((v) => (
              <Line key={v} dataKey={v} stroke={col[v]} strokeWidth={1.6} isAnimationActive={false}
                dot={(p: { cx?: number; cy?: number; payload?: Record<string, number>; index?: number }) => {
                  const sig = (p.payload?.[`${v}_p`] ?? 1) < 0.05;
                  return <circle key={`${v}-${p.index}`} cx={p.cx} cy={p.cy} r={sig ? 4 : 2.5} fill={sig ? col[v] : "#09090b"} stroke={col[v]} strokeWidth={1.2} />;
                }} />
            ))}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}
