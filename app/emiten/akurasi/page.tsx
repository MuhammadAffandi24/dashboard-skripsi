import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Akurasi 4 pendekatan" };
export default function Page() {
  return (
    <>
      <Header eyebrow="Emiten" title="Akurasi 4 pendekatan"
        sub="Untuk tiap emiten dan horizon, pendekatan mana yang paling akurat, dan apakah selisihnya signifikan." />
      <View />
      <Disclaimer />
    </>
  );
}
