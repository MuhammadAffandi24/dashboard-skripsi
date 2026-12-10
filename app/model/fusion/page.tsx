import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Strategi fusion" };
export default function Page() {
  return (
    <>
      <Header eyebrow="Cara model bekerja" title="Strategi fusion" sub="Data harga, makro, teknikal, sentimen, rezim, dan teks berita bisa digabung dengan lima cara. Cara mana yang paling baik?" />
      <View />
      <Disclaimer />
    </>
  );
}
