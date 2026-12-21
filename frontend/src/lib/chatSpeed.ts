export type Vendor = "amd" | "nvidia" | "intel" | "apple" | "cpu";
export interface Adapter {
  vendor?: string;
  integrated?: boolean | null;
}
const VENDORS = new Set(["amd", "nvidia", "intel", "apple", "cpu"]);

/** The vendor llama.cpp runs on, as the backend decides it (speculation.runtime_vendor):
 * CUDA, ROCm and SYCL name it; Vulkan and Auto use the first discrete GPU. */
export function runtimeVendor(backend: string, adapters: Adapter[]): Vendor {
  if (backend === "CPU") return "cpu";
  if (backend.startsWith("CUDA")) return "nvidia";
  if (backend.startsWith("ROCm")) return "amd";
  if (backend.startsWith("SYCL")) return "intel";
  const known = adapters.filter((a) => a.vendor && VENDORS.has(a.vendor));
  const discrete = known.filter((a) => !a.integrated);
  return ((discrete[0] ?? known[0])?.vendor as Vendor) ?? "cpu";
}
