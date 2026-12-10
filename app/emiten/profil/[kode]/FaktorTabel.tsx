"use client";
import { useState } from "react";
import { DataTable, type Tabel } from "@/components/ui";
import { Seg } from "@/components/controls";

export default function FaktorTabel({ t }: { t: Tabel }) {
  const [hanya, setHanya] = useState<"semua" | "sig">("semua");
  const idx = t.cols.findIndex((c) => c.key === "Signifikan?");
  const rows = hanya === "sig" ? t.rows.filter((r) => r[idx] === "Ya") : t.rows;
  return (
    <>
      <div className="mb-4"><Seg value={hanya} onChange={setHanya} options={[{ v: "semua", l: "Semua uji" }, { v: "sig", l: "Yang signifikan saja" }]} /></div>
      <DataTable t={{ ...t, rows }} />
    </>
  );
}
