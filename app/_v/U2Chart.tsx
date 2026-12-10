"use client";
import { Batang } from "@/components/charts";
import { idn } from "@/lib/format";

export default function U2Chart({ data }: { data: { model: string; u2: number }[] }) {
  const d = data.map((r) => ({ model: r.model, lebih: (1 - r.u2) * 100 }));
  return (
    <Batang data={d} x="model" horizontal h={320} labels yFmt={(v) => `${idn(v, 2)}%`}
      series={[{ key: "lebih", label: "Lebih akurat dari random walk (%)", color: "#34d399" }]} ref1={0} />
  );
}
