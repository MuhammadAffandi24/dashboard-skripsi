import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Simulasi jual beli saham" };
export default function Page() {
  return (
    <>
      <Header eyebrow="Emiten" title="Simulasi jual beli saham"
        sub="Kalau ramalan tiap emiten dipakai untuk memutuskan kapan membeli dan kapan menjual sahamnya, apakah hasilnya lebih baik daripada membeli lalu menahan saham itu?" />
      <View />
      <Disclaimer />
    </>
  );
}
