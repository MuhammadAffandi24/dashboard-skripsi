"use client";
import { Batang } from "@/components/charts";
import { Legend } from "@/components/ui";
import { REZIM_WARNA } from "@/lib/format";

export default function BetaChart({ data }: { data: { e: string; bBull: number; bCris: number }[] }) {
  return (
    <>
      <Legend items={[{ label: "Beta saat bullish", color: REZIM_WARNA.Bullish }, { label: "Beta saat krisis", color: REZIM_WARNA.Crisis }]} />
      <Batang data={data} x="e" h={260} ref1={1}
        series={[{ key: "bBull", label: "Bullish", color: REZIM_WARNA.Bullish }, { key: "bCris", label: "Krisis", color: REZIM_WARNA.Crisis }]} />
    </>
  );
}
