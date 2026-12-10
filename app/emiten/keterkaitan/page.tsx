import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Keterkaitan antar-emiten" };
export default function Page() {
  return (
    <>
      <Header eyebrow="Emiten" title="Keterkaitan antar-emiten"
        sub="Apakah pergerakan satu emiten bisa dipakai menebak emiten lain, dan seberapa mirip pergerakan mereka setelah pengaruh IHSG dikeluarkan." />
      <View />
      <Disclaimer />
    </>
  );
}
