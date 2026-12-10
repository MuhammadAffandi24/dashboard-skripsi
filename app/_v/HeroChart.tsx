"use client";
import { useEffect, useState } from "react";
import { Garis } from "@/components/charts";
import { Legend } from "@/components/ui";

type F = { dates: string[]; aktual: (number | null)[]; model: Record<string, { p: (number | null)[] }> };

export default function HeroChart({ model, H }: { model: string; H: number }) {
  const [f, setF] = useState<F | null>(null);
  useEffect(() => { fetch(`/data/pred/IHSG-H${H}.json`).then((r) => r.json()).then(setF); }, [H]);
  if (!f) return <div className="h-[300px]" />;
  const data = f.dates.map((d, i) => ({ d, aktual: f.aktual[i], ramal: f.model[model]?.p[i] }));
  return (
    <>
      <Legend items={[{ label: "IHSG aktual", color: "#fafafa" }, { label: `Ramalan ${model}, ${H} hari bursa sebelumnya`, color: "#34d399" }]} />
      <Garis data={data} x="d" h={300} xFmt={(v: string) => v.slice(0, 7)}
        series={[{ key: "aktual", label: "IHSG aktual", color: "#fafafa", width: 1.6 }, { key: "ramal", label: model, color: "#34d399", width: 1.6 }]} />
    </>
  );
}
