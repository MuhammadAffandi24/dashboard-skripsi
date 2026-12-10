import Link from "next/link";
export default function NotFound() {
  return (
    <div className="py-24">
      <h1 className="text-[24px] font-semibold">Halaman tidak ditemukan</h1>
      <Link href="/" className="mt-4 inline-block text-[14px] text-accent hover:underline">Kembali ke ringkasan</Link>
    </div>
  );
}
