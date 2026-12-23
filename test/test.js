// Runs every function on the GPU. Arithmetic must match the CPU in all 64 bits;
// mathematical functions are compared with high-precision values and must stay
// below an error limit.
//
// URL parameters:
//   rounds=N   batches of 262144 inputs per operation (default 4)
//   seed=N     random seed (default 1)
//   op=A,B     run only these operations
//   part=I/N   run every N-th operation, starting at I (to split a run)
//   power=low-power | high-performance   adapter preference
//   level=compatibility   test on the reduced limits of older GPUs
//   report=ID  send { running: name } before each operation, and { report } at the
//              end, to the server

import { createRandom, fillInputs, fromBits, operations, roundExact, toBits } from "./cases.js";
import { createMathGenerators, mathOperations } from "./math_cases.js";
import { suites } from "./suites.js";
import { bitLength, decompose } from "../tools/hp.js";
import { literal } from "../f64.js";

const BATCH = 1 << 18;
const params = new URLSearchParams(location.search);
const rounds = Number(params.get("rounds") ?? 4);
const seed = Number(params.get("seed") ?? 1);
const powerPreference = params.get("power") ?? undefined;
const featureLevel = params.get("level") ?? undefined;

/** For run.mjs; does nothing on a page that was opened by hand. */
async function send(message) {
  if (!params.has("report")) return;
  await fetch(`/report?id=${params.get("report")}`, { method: "POST", body: JSON.stringify(message) });
}

const status = document.querySelector("#status");
const tbody = document.querySelector("tbody");
const hex = (b) => "0x" + b.toString(16).padStart(16, "0");

/** Distance of a double from the exact n * 2^e, in units in the last place. */
function ulpError(actual, [n, e], floor) {
  if (!Number.isFinite(actual)) return Object.is(actual, roundExact(n, e)) ? 0 : Infinity;
  const magnitude = Math.max(bitLength(n) - 1 + e, floor ? Math.log2(floor) : -Infinity, -1022);
  const [m, k] = decompose(actual);
  // Everything in units of 2^low; 2^-20 ulp is fine enough.
  const low = Math.min(e, k, magnitude - 52);
  const difference = (n << BigInt(e - low)) - (m << BigInt(k - low));
  return Number(((difference < 0n ? -difference : difference) << 20n) >> BigInt(magnitude - 52 - low)) / 2 ** 20;
}

async function createDevice() {
  if (!navigator.gpu) throw new Error("WebGPU is not available in this browser");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference, featureLevel });
  if (!adapter) throw new Error("No WebGPU adapter");
  const { vendor, architecture, description } = adapter.info;
  const device = await adapter.requestDevice();
  const [browser] = navigator.userAgent.match(/(Firefox|Edg|Chrome|Version)\/\d+/g)?.reverse() ?? ["unknown browser"];
  const gpu = [vendor, architecture, description].filter(Boolean).join(" ") || "GPU not disclosed";
  const limits = device.limits.maxComputeInvocationsPerWorkgroup < 256 ? ", compatibility limits" : "";
  return { device, name: `${gpu} (${browser.replace("Version", "Safari").replace("Edg/", "Edge/")}${limits})` };
}

async function createKernel(device, library, op) {
  const code = `${library}
@group(0) @binding(0) var<storage, read> in_a: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> in_b: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> in_c: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> out: array<vec2<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let a = in_a[id.x];
  let b = in_b[id.x];
  let c = in_c[id.x];
  out[id.x] = ${op.wgsl};
  // Keeps all bindings in the automatic layout for operations with fewer inputs.
  if (id.x == 0xFFFFFFFFu) { out[0] = a + b + c; }
}`;
  const module = device.createShaderModule({ code });
  const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === "error");
  if (errors.length) {
    throw new Error(errors.map((m) => `${op.name}: line ${m.lineNum}: ${m.message}`).join("\n"));
  }
  return device.createComputePipelineAsync({
    layout: "auto", compute: { module, entryPoint: "main" },
  });
}

async function run() {
  const { device, name } = await createDevice();
  const uncaptured = [];
  device.addEventListener("uncapturederror", (e) => uncaptured.push(e.error.message));
  document.querySelector("#adapter").textContent = name;
  const library = (await Promise.all(["f64", "f64_math"].map(
    async (file) => (await fetch(`../${file}.wgsl`)).text()))).join("\n");

  const bytes = BATCH * 8;
  const { STORAGE, COPY_DST, COPY_SRC, MAP_READ } = GPUBufferUsage;
  const inputs = [0, 1, 2].map(() => device.createBuffer({ size: bytes, usage: STORAGE | COPY_DST }));
  const output = device.createBuffer({ size: bytes, usage: STORAGE | COPY_SRC });
  const readback = device.createBuffer({ size: bytes, usage: MAP_READ | COPY_DST });
  const arrays = [0, 1, 2].map(() => new BigUint64Array(BATCH));
  const doubles = arrays.map((x) => new Float64Array(x.buffer));

  const report = { adapter: name, seed, operations: [], uncaptured };

  // Constants and literal() are checked as an extra "operation".
  const constants = {
    F64_ZERO: 0, F64_ONE: 1, F64_INF: Infinity, F64_NAN: NaN, F64_MAX: Number.MAX_VALUE,
    F64_MIN_POSITIVE: 2 ** -1022, F64_EPSILON: Number.EPSILON, F64_PI: Math.PI, F64_E: Math.E,
    [literal(-0.1)]: -0.1, [literal(5e-324)]: 5e-324,
  };
  const names = Object.keys(constants);
  const constantValues = Object.values(constants).map(toBits);
  const constantsOp = {
    name: "constants", inputs: "words",
    wgsl: `array<vec2<u32>, ${names.length}>(${names.join(", ")})[a.x % ${names.length}u]`,
    expect: (a, b, c, bits) => constantValues[Number(bits[0] & 0xffffffffn) % names.length],
  };

  const addResult = (result) => {
    report.operations.push(result);
    const row = tbody.insertRow();
    row.className = result.failures ? "fail" : "pass";
    const error = result.worst === undefined ? "" : `${result.worst.toFixed(4)} ulp`;
    for (const text of [
      result.name, result.count.toLocaleString(), result.failures.toLocaleString(), error, result.samples.join("\n"),
    ]) row.insertCell().textContent = text;
  };

  const only = params.get("op")?.split(",");
  const [part, parts] = (params.get("part") ?? "0/1").split("/").map(Number);
  const all = [...operations, constantsOp, ...mathOperations, ...suites];
  const selected = all.filter((op, i) => (only ? only.includes(op.name) : i % parts === part));
  for (const op of selected) {
    status.textContent = `Running ${op.name}...`;
    await send({ running: op.name });
    const random = createRandom(seed);
    if (op.run) {
      const result = { name: op.name, count: 0, failures: 0, samples: [] };
      const check = (ok, message) => {
        result.count++;
        if (ok) return;
        result.failures++;
        if (result.samples.length < 5) result.samples.push(message());
      };
      try {
        await op.run({ device, random, check });
      } catch (e) {
        check(false, () => String(e.message ?? e));
      }
      addResult(result);
      continue;
    }
    const pipeline = await createKernel(device, library, op);
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [...inputs, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });

    let failures = 0;
    let worst = 0;
    let misrounded = 0;
    const size = op.count ?? BATCH;
    const generators = op.reference && createMathGenerators(random);
    const samples = [];
    for (let round = 0; round < rounds; round++) {
      fillInputs(op.inputs, random, round, ...arrays.map((x) => x.subarray(0, size)), generators);
      inputs.forEach((buffer, i) => device.queue.writeBuffer(buffer, 0, arrays[i]));
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(BATCH / 64);
      pass.end();
      encoder.copyBufferToBuffer(output, 0, readback, 0, bytes);
      device.queue.submit([encoder.finish()]);
      const nudge = setInterval(() => device.queue.submit([]), 1); // see f64_compute.js
      await readback.mapAsync(GPUMapMode.READ);
      clearInterval(nudge);
      const actual = new BigUint64Array(readback.getMappedRange());

      const [a, b, c] = arrays;
      const [da, db, dc] = doubles;
      for (let i = 0; i < size; i++) {
        let expected;
        let ok;
        if (op.reference) {
          const value = op.reference(da[i], db[i]);
          expected = Array.isArray(value) ? toBits(roundExact(...value)) : toBits(value);
          ok = actual[i] === expected || (Number.isNaN(value) && actual[i] === toBits(NaN));
          if (Array.isArray(value)) {
            const error = ulpError(fromBits(actual[i]), value, op.floor?.(da[i]) ?? 0);
            if (error > worst) worst = error;
            if (!ok) misrounded++;
            ok = error <= op.limit;
          }
        } else {
          expected = op.expect(da[i], db[i], dc[i], [a[i], b[i], c[i]]);
          ok = actual[i] === expected;
        }
        if (!ok) {
          failures++;
          if (samples.length < 5) {
            samples.push(`(${[a[i], b[i], c[i]].map(hex).join(", ")}) = ${hex(actual[i])}, expected ${hex(expected)}`);
          }
        }
      }
      readback.unmap();
    }

    const count = rounds * size;
    const accuracy = op.reference ? { worst, misrounded: misrounded / count } : undefined;
    addResult({ name: op.name, count, failures, samples, ...accuracy });
  }

  if (!report.operations.length) throw new Error(`Unknown operation: ${only}`);
  report.passed = !uncaptured.length && report.operations.every((o) => o.failures === 0);
  status.textContent = (report.passed ? "All passed" : "FAILED") +
    (uncaptured.length ? `\n${uncaptured.join("\n")}` : "");
  status.className = report.passed ? "pass" : "fail";
  return report;
}

const report = await run().catch((e) => {
  status.textContent = String(e.message ?? e);
  status.className = "fail";
  return { passed: false, error: String(e.message ?? e) };
});
await send({ report });
