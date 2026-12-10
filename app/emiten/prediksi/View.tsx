"use client";
import { useEffect, useState } from "react";
import M from "@/data/meta.json";
import Peta from "@/data/emiten_peta.json";
import Prediksi from "@/components/Prediksi";
import { Pick, Seg, Chips } from "@/components/controls";
import { Section } from "@/components/ui";
import { useEmiten, EMITEN } from "@/lib/useEmiten";
import { HORIZONS, PEND_WARNA, H_LABEL } from "@/lib/format";

const OPS = ["RW", "HM", "TopDown", "TopDown-Rezim", "Individual", "Global"];
const DESK = M.pendDesk as Record<string, string>;

export default function View() {
  const [e, setE] = useEmiten();
  const [H, setH] = useState(22);
  const best = Peta.rows.find((r) => r.e === e)?.best ?? "Global";
  const [pil, setPil] = useState<string[]>([best, "TopDown"]);
  useEffect(() => setPil(Array.from(new Set([best, "TopDown"]))), [best]);
  return (
    <>
      <div className="mb-8 flex flex-wrap items-end gap-6">
        <Pick label="Emiten" value={e} onChange={setE} options={EMITEN.map((k) => ({ v: k, l: `${k} · ${(M.nama as Record<string, string>)[k]}` }))} />
        <Seg label="Horizon" value={H} onChange={setH} options={HORIZONS.map((h) => ({ v: h, l: `H+${h}` }))} />
      </div>
      <div className="mb-6"><Chips label="Pendekatan" values={pil} options={OPS} onChange={setPil} colors={PEND_WARNA} /></div>
      <Section title={`${e}: harga aktual dan ramalan ${H_LABEL[H]}`}
        baca={`Setiap titik ramalan dibuat ${H} hari bursa sebelum tanggal di sumbu datar, hanya dengan data yang tersedia saat itu.${H === 1 ? " Area tipis adalah rentang P10 sampai P90: 80% kemungkinan harga ada di dalamnya." : ""}`}>
        <Prediksi target={e} H={H} models={pil} colors={PEND_WARNA} satuan="Rp" bandModel={pil.find((m) => m === "Global" || m === "Individual")} />
      </Section>
      <Section title="Arti tiap pendekatan">
        <dl className="grid gap-x-10 gap-y-3 md:grid-cols-2">
          {OPS.map((k) => (
            <div key={k} className="flex gap-3 text-[13.5px]">
              <span className="mt-[7px] h-2 w-2 shrink-0 rounded-full" style={{ background: PEND_WARNA[k] }} />
              <div><dt className="font-medium">{k}</dt><dd className="text-muted">{DESK[k]}</dd></div>
            </div>
          ))}
        </dl>
      </Section>
    </>
  );
}
