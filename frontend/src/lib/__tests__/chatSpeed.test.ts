import { test } from "node:test";
import assert from "node:assert/strict";
import { runtimeVendor } from "../chatSpeed.ts";

test("the backend names the vendor, else the first discrete GPU", () => {
  const laptop = [
    { vendor: "intel", integrated: true },
    { vendor: "nvidia", integrated: false },
  ];
  assert.equal(runtimeVendor("CUDA 13.5", []), "nvidia");
  assert.equal(runtimeVendor("ROCm", []), "amd");
  assert.equal(runtimeVendor("CPU", laptop), "cpu");
  assert.equal(runtimeVendor("Vulkan", laptop), "nvidia");
  assert.equal(runtimeVendor("Auto", [{ vendor: "intel", integrated: true }]), "intel");
  assert.equal(runtimeVendor("Auto", []), "cpu");
});
