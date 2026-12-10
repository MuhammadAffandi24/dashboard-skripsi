import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Uji statistik" };
export default function Page() {
  return (
    <>
      <Header eyebrow="IHSG" title="Uji statistik" sub="Apakah selisih akurasi antarmodel benar-benar nyata, atau hanya kebetulan?" />
      <View />
      <Disclaimer />
    </>
  );
}
