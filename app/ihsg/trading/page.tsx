import { redirect } from "next/navigation";
// Halaman lama (simulasi dengan IHSG) diganti oleh /emiten/jual-beli. Folder ini boleh dihapus.
export default function Page() { redirect("/emiten/jual-beli"); }
