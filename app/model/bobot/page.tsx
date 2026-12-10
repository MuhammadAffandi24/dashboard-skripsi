import type { Metadata } from "next";
import { Header, Disclaimer } from "@/components/ui";
import View from "./View";
export const metadata: Metadata = { title: "Bobot variabel" };
export default function Page() {
  return (
    <>
      <Header eyebrow="Cara model bekerja" title="Bobot variabel" sub="Saat meramal IHSG, model paling memperhatikan jenis data apa, dan apakah perhatiannya bergeser ketika pasar sedang krisis?" />
      <View />
      <Disclaimer />
    </>
  );
}
