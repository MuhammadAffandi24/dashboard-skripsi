import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Jalur ramalan 1 tahun" };
export default function Page() {
  return (
    <>
      <Header eyebrow="IHSG" title="Jalur ramalan 1 tahun" sub="Kalau model meramal dari satu tanggal tertentu, seperti apa jalur IHSG 1 sampai 260 hari bursa ke depan menurut model, dan bagaimana kenyataannya." />
      <View />
      <Disclaimer />
    </>
  );
}
