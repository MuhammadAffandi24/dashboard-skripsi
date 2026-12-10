import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Perbandingan model" };
export default function Page() {
  return (
    <>
      <Header eyebrow="IHSG" title="Perbandingan model" sub="Model mana yang paling akurat meramal IHSG di tiap horizon: 20 model TFT, RNN biasa, ARIMA, dan pembanding naif." />
      <View />
      <Disclaimer />
    </>
  );
}
