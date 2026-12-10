import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import Peta from "./_v/Peta";
export const metadata: Metadata = { title: "Peta 14 emiten" };
export default function Page() {
  return (
    <>
      <Header eyebrow="Emiten" title="Peta 14 emiten big-cap"
        sub="Emiten mana yang ramalannya cukup diturunkan dari IHSG, mana yang perlu model sendiri, dan seberapa peka masing-masing terhadap pasar." />
      <Peta />
      <Disclaimer />
    </>
  );
}
