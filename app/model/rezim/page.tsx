import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Rezim pasar" };
export default function Page() {
  return (
    <>
      <Header eyebrow="Cara model bekerja" title="Rezim pasar" sub="Kapan pasar sedang bullish, bearish, atau krisis, seperti apa ciri tiap rezim, dan apakah keunggulan model tergantung rezim." />
      <View />
      <Disclaimer />
    </>
  );
}
