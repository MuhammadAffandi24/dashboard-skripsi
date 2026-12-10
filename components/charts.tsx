"use client";
import {
  ResponsiveContainer, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine, Area, ComposedChart,
  BarChart, Bar, ScatterChart, Scatter, LabelList, Cell,
} from "recharts";
import { idn } from "@/lib/format";

const AX = { stroke: "#3f3f46", tickLine: false, axisLine: { stroke: "#27272a" } };
const TT = {
  contentStyle: { background: "#111113", border: "1px solid #27272a", borderRadius: 8, fontSize: 12 },
  labelStyle: { color: "#a1a1aa", marginBottom: 4 },
  itemStyle: { padding: 0 },
};

export type Seri = { key: string; label: string; color: string; dash?: boolean; width?: number; dot?: boolean };

export function Garis({
  data, x, series, h = 360, band, yFmt = (v: number) => idn(v, 0), ref1, xFmt, yDomain,
}: {
  data: Record<string, unknown>[]; x: string; series: Seri[]; h?: number; band?: { lo: string; hi: string; color: string };
  yFmt?: (v: number) => string; ref1?: number; xFmt?: (v: string) => string; yDomain?: [number | string, number | string];
}) {
  return (
    <div style={{ height: h }}>
      <ResponsiveContainer>
        <ComposedChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
          <CartesianGrid stroke="#1f1f23" vertical={false} />
          <XAxis dataKey={x} {...AX} minTickGap={40} tickFormatter={xFmt} />
          <YAxis {...AX} width={64} tickFormatter={yFmt} domain={yDomain ?? ["auto", "auto"]} />
          <Tooltip {...TT} formatter={(v: unknown) => (Array.isArray(v) ? v.map((z) => yFmt(z as number)).join(" – ") : yFmt(v as number))} />
          {band && (
            <Area dataKey={(d: Record<string, number>) => (d[band.lo] == null ? null : [d[band.lo], d[band.hi]])} name="P10 sampai P90"
              stroke="none" fill={band.color} fillOpacity={0.14} isAnimationActive={false} connectNulls />
          )}
          {ref1 !== undefined && <ReferenceLine y={ref1} stroke="#52525b" strokeDasharray="4 4" />}
          {series.map((s) => (
            <Line key={s.key} dataKey={s.key} name={s.label} stroke={s.color} strokeWidth={s.width ?? 1.6} dot={s.dot ? { r: 2.5, fill: s.color } : false}
              strokeDasharray={s.dash ? "4 3" : undefined} isAnimationActive={false} connectNulls />
          ))}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

export function Batang({
  data, x, series, h = 320, horizontal, yFmt = (v: number) => idn(v, 2), ref1, stacked, labels,
}: {
  data: Record<string, unknown>[]; x: string; series: Seri[]; h?: number; horizontal?: boolean; yFmt?: (v: number) => string;
  ref1?: number; stacked?: boolean; labels?: boolean;
}) {
  return (
    <div style={{ height: h }}>
      <ResponsiveContainer>
        <BarChart data={data} stackOffset={stacked ? "sign" : undefined} layout={horizontal ? "vertical" : "horizontal"} margin={{ top: 16, right: 44, bottom: 0, left: 0 }} barGap={2}>
          <CartesianGrid stroke="#1f1f23" vertical={!!horizontal} horizontal={!horizontal} />
          {horizontal && <XAxis type="number" {...AX} tickFormatter={yFmt} />}
          {horizontal && <YAxis type="category" dataKey={x} {...AX} width={128} tick={{ fill: "#a1a1aa", fontSize: 12 }} />}
          {!horizontal && <XAxis dataKey={x} {...AX} interval={0} tick={{ fill: "#a1a1aa", fontSize: 11 }} />}
          {!horizontal && <YAxis {...AX} width={52} tickFormatter={yFmt} />}
          <Tooltip {...TT} cursor={{ fill: "#ffffff08" }} formatter={(v: unknown) => yFmt(v as number)} />
          {ref1 !== undefined && horizontal && <ReferenceLine x={ref1} stroke="#52525b" strokeDasharray="4 4" />}
          {ref1 !== undefined && !horizontal && <ReferenceLine y={ref1} stroke="#52525b" strokeDasharray="4 4" />}
          {series.map((s) => (
            <Bar key={s.key} dataKey={s.key} name={s.label} fill={s.color} radius={2} stackId={stacked ? "a" : undefined} isAnimationActive={false}
              maxBarSize={28}>
              {labels && <LabelList dataKey={s.key} position={horizontal ? "right" : "top"} formatter={(v: unknown) => yFmt(v as number)}
                style={{ fill: "#a1a1aa", fontSize: 11, fontFamily: "var(--font-mono)" }} />}
            </Bar>
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function Sebar({
  data, xKey, yKey, labelKey, colorKey, h = 420, xLabel, yLabel, ref1,
}: {
  data: Record<string, unknown>[]; xKey: string; yKey: string; labelKey: string; colorKey: string; h?: number; xLabel: string; yLabel: string; ref1?: number;
}) {
  return (
    <div style={{ height: h }}>
      <ResponsiveContainer>
        <ScatterChart margin={{ top: 16, right: 24, bottom: 24, left: 8 }}>
          <CartesianGrid stroke="#1f1f23" />
          <XAxis type="number" dataKey={xKey} {...AX} domain={["auto", "auto"]} tickFormatter={(v) => idn(v, 2)}
            label={{ value: xLabel, position: "insideBottom", offset: -14, fill: "#71717a", fontSize: 12 }} />
          <YAxis type="number" dataKey={yKey} {...AX} width={64} domain={["auto", "auto"]} tickFormatter={(v) => idn(v, 3)}
            label={{ value: yLabel, angle: -90, position: "insideLeft", fill: "#71717a", fontSize: 12, dy: 60 }} />
          {ref1 !== undefined && <ReferenceLine y={ref1} stroke="#52525b" strokeDasharray="4 4" />}
          <Tooltip {...TT} formatter={(v: unknown) => idn(v as number, 4)} labelFormatter={() => ""} />
          <Scatter data={data} isAnimationActive={false}>
            {data.map((d, i) => <Cell key={i} fill={d[colorKey] as string} />)}
            <LabelList dataKey={labelKey} position="top" style={{ fill: "#d4d4d8", fontSize: 11, fontFamily: "var(--font-mono)" }} />
          </Scatter>
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
}

export { LineChart };
