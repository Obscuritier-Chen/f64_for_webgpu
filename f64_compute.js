// Numerical algorithms on arrays of f64, running on the GPU.
//
//   const gpu = await F64Compute.create();
//   const x = gpu.array(new Float64Array([1, 2, 3]));
//   const y = await gpu.map("sin(x) * s + 1.0", { x, s: 2 });
//   await gpu.sum(y);        // number
//   await y.read();          // Float64Array
//
// Matrices are row-major arrays. Methods that produce arrays return new ones;
// call destroy() on arrays that are no longer needed.

import { loadF64 } from "./f64.js";
import { linesShader, MAX_INNER, productShader, TILE_COLUMNS } from "./f64_products.js";
import { BLOCK, GROUP_ROWS, joinShader, resultShader, solveShaders, subtractProductShader } from "./f64_solve.js";

/**
 * Buffers for copies between CPU and GPU. Making and first touching one takes
 * longer than the copy itself, so they are used again.
 */
class StagingPool {
  static #pools = { read: new WeakMap(), write: new WeakMap() };
  #free = []; // oldest first

  /** The pool of a device; kind is "read" or "write". */
  static of(device, kind) {
    const pools = StagingPool.#pools[kind];
    if (!pools.has(device)) pools.set(device, new StagingPool());
    return pools.get(device);
  }

  /** A free buffer of a suitable size, or a new one from create(size). */
  take(bytes, create) {
    const size = Math.max(bytes, 4096);
    const fits = this.#free.filter((b) => b.size >= size && b.size <= 8 * size);
    if (!fits.length) return create(size);
    const best = fits.reduce((a, b) => (b.size < a.size ? b : a));
    this.#free.splice(this.#free.indexOf(best), 1);
    return best;
  }

  give(buffer) {
    this.#free.push(buffer);
    while (this.#free.reduce((sum, b) => sum + b.size, 0) > KEPT_STAGING_BYTES) this.#free.shift().destroy();
  }
}

const KEPT_STAGING_BYTES = 2 ** 28; // for each pool

/** Passes the first `size` bytes of a buffer to `use`, and returns its result. */
async function readBuffer(device, buffer, size, use = (bytes) => bytes.slice(0)) {
  const pool = StagingPool.of(device, "read");
  const staging = pool.take(size, (size) =>
    device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
  device.queue.submit([encoder.finish()]);
  // Firefox looks for finished work only every 100 ms, or when more is submitted.
  const nudge = setInterval(() => device.queue.submit([]), 1);
  try {
    await staging.mapAsync(GPUMapMode.READ, 0, size);
  } finally {
    clearInterval(nudge);
  }
  const result = use(staging.getMappedRange(0, size));
  staging.unmap();
  pool.give(staging);
  return result;
}

function writeBuffer(device, buffer, data) {
  const { byteLength } = data;
  if (byteLength < 2 ** 20) {
    device.queue.writeBuffer(buffer, 0, data);
    return;
  }
  // Free buffers of this pool are mapped, so that this function need not wait.
  const pool = StagingPool.of(device, "write");
  const staging = pool.take(byteLength, (size) => device.createBuffer({
    size, usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC, mappedAtCreation: true,
  }));
  new Float64Array(staging.getMappedRange(0, byteLength)).set(data);
  staging.unmap();
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(staging, 0, buffer, 0, byteLength);
  device.queue.submit([encoder.finish()]);
  // Resolves when the copy is done. Fails only if the device is lost.
  staging.mapAsync(GPUMapMode.WRITE).then(() => pool.give(staging), () => {});
}

/** A buffer of `length` f64 values. */
export class F64Array {
  constructor(device, length) {
    this.device = device;
    this.length = length;
    this.buffer = device.createBuffer({
      size: Math.max(8, length * 8),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
  }

  write(data) {
    writeBuffer(this.device, this.buffer, data instanceof Float64Array ? data : Float64Array.from(data));
    return this;
  }

  /** Copies the first `length` values back to the CPU. */
  async read(length = this.length) {
    return new Float64Array(length === 0 ? 0 : await readBuffer(this.device, this.buffer, length * 8));
  }

  /** Fills an existing Float64Array, which is faster than making a new one. */
  async readInto(target) {
    if (target.length) {
      await readBuffer(this.device, this.buffer, target.length * 8, (bytes) => target.set(new Float64Array(bytes)));
    }
    return target;
  }

  destroy() {
    this.buffer.destroy();
  }
}

// Longest work, in multiply-adds, to submit at once. Windows resets the GPU if
// a submission takes more than about two seconds, even on slow hardware.
const WORK_PER_SUBMIT = 2 ** 27;
const MAX_GROUPS = 65535;

const REDUCTIONS = {
  sum: { identity: 0, combine: "a + b" },
  min: { identity: Infinity, combine: "min(a, b)" },
  max: { identity: -Infinity, combine: "max(a, b)" },
};

const check = (condition, message) => {
  if (!condition) throw new RangeError(message);
};

export class F64Compute {
  #pipelines = new Map();
  #twiddles = new Map();

  /** Uses `device`, or requests one with the largest buffers the GPU allows. */
  static async create({ device, powerPreference = "high-performance" } = {}) {
    if (!device) {
      // Older GPUs may only offer the "compatibility" subset, which is enough.
      const adapter = await navigator.gpu?.requestAdapter({ powerPreference })
        ?? await navigator.gpu?.requestAdapter({ powerPreference, featureLevel: "compatibility" });
      if (!adapter) throw new Error("WebGPU is not available");
      const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits;
      device = await adapter.requestDevice({ requiredLimits: { maxBufferSize, maxStorageBufferBindingSize } });
    }
    return new F64Compute(device, await loadF64());
  }

  constructor(device, library) {
    this.device = device;
    this.library = library;
  }

  /** New array from numbers, or an uninitialized (zero) one from a length. */
  array(data) {
    if (typeof data === "number") return new F64Array(this.device, data);
    return new F64Array(this.device, data.length).write(data);
  }

  /**
   * Pipeline for a shader in the f64 dialect, or, if `plain`, for WGSL that calls
   * the library itself. Cached by source.
   */
  pipeline(code, { plain = false } = {}) {
    let pipeline = this.#pipelines.get(code);
    if (!pipeline) {
      pipeline = this.#createPipeline(plain ? this.library.link(code) : this.library.compile(code));
      this.#pipelines.set(code, pipeline);
      pipeline.catch(() => this.#pipelines.delete(code));
    }
    return pipeline;
  }

  async #createPipeline(code) {
    const module = this.device.createShaderModule({ code });
    const { messages } = await module.getCompilationInfo();
    const errors = messages.filter((m) => m.type === "error");
    if (errors.length) {
      throw new Error(`Shader error:\n${errors.map((m) => `${m.lineNum}:${m.linePos}: ${m.message}`).join("\n")}`);
    }
    return this.device.createComputePipelineAsync({ layout: "auto", compute: { module } });
  }

  /** Bind group of resources for bindings 0, 1, ...; null for those not used. */
  #bind(pipeline, resources) {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: resources.flatMap((r, binding) => (r ? [{ binding, resource: { buffer: r.buffer ?? r } }] : [])),
    });
  }

  #uniform(...values) {
    const data = new Uint32Array(Math.ceil(values.length / 4) * 4);
    data.set(values);
    return this.#buffer(data, GPUBufferUsage.UNIFORM);
  }

  /** Uninitialized (zero) storage for `length` u32 values. */
  #words(length) {
    return this.device.createBuffer({ size: length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  }

  #buffer(data, usage) {
    const buffer = this.device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  }

  /** Records dispatches: [pipeline, resources, [x, y]] and submits them. */
  #submit(steps) {
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    for (const [pipeline, group, groups] of steps) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(...groups);
    }
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  /** Workgroup counts for n groups, spread over two dimensions if needed. */
  #spread(n) {
    const x = Math.min(n, MAX_GROUPS);
    return [x, Math.ceil(n / Math.max(x, 1))];
  }

  /** Runs a shader in the f64 dialect on buffers bound as @binding(0), (1), ... */
  async run(code, resources, groups) {
    const pipeline = await this.pipeline(code);
    this.#submit([[pipeline, this.#bind(pipeline, resources), groups]]);
  }

  // --- Element-wise ---------------------------------------------------------

  /**
   * Evaluates a WGSL expression for every element. `inputs` are arrays of equal
   * length or numbers, by the name used in the expression; `i` is the index.
   */
  async map(expression, inputs, { length, out } = {}) {
    const arrays = Object.entries(inputs).filter(([, v]) => v instanceof F64Array);
    const scalars = Object.entries(inputs).filter(([, v]) => typeof v === "number");
    check(arrays.length + scalars.length === Object.keys(inputs).length, "Inputs must be F64Array or number");
    length ??= arrays[0]?.[1].length;
    check(length !== undefined, "map needs an array input or a length");
    for (const [name, a] of arrays) check(a.length === length, `"${name}" has length ${a.length}, expected ${length}`);
    const result = out ?? this.array(length);
    check(result.length === length, "out has the wrong length");
    check(!arrays.some(([, a]) => a === result), "out cannot be one of the inputs");
    if (length === 0) return result;

    const code = `
struct Parameters { length: u32, ${scalars.map(([name]) => `${name}: f64, `).join("")}}
@group(0) @binding(0) var<uniform> parameters: Parameters;
@group(0) @binding(1) var<storage, read_write> output: array<f64>;
${arrays.map(([name], k) => `@group(0) @binding(${k + 2}) var<storage, read> input_${name}: array<f64>;`).join("\n")}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
  let i = id.x + id.y * groups.x * 64u;
  if (i >= parameters.length) { return; }
${arrays.map(([name]) => `  let ${name} = input_${name}[i];`).join("\n")}
${scalars.map(([name]) => `  let ${name} = parameters.${name};`).join("\n")}
  output[i] = f64(${expression});
}`;
    const words = new Uint32Array(new Float64Array([0, ...scalars.map(([, v]) => v)]).buffer);
    words[0] = length;
    const uniform = this.#uniform(...words);
    await this.run(code, [uniform, result, ...arrays.map(([, a]) => a)], this.#spread(Math.ceil(length / 64)));
    uniform.destroy();
    return result;
  }

  // --- Reductions -----------------------------------------------------------

  /** Combines load(i) over all i; each pass shrinks the data 1024 times. */
  async #reduce(kind, load, arrays) {
    const { identity, combine } = REDUCTIONS[kind];
    let length = arrays[0].length;
    for (const a of arrays) check(a.length === length, "Arrays must have the same length");
    if (length === 0) return identity;
    const kernel = (loader, count) => `
@group(0) @binding(0) var<uniform> length: vec4<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<f64>;
${Array.from({ length: count }, (_, k) => `@group(0) @binding(${k + 2}) var<storage, read> x${k}: array<f64>;`).join("\n")}
var<workgroup> partial: array<f64, 64>;
fn combine(a: f64, b: f64) -> f64 { return ${combine}; }
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
        @builtin(local_invocation_index) local: u32) {
  let index = group.x + group.y * groups.x;
  let first = index * 1024u + local * 16u;
  var value = f64(${identity < 0 ? "-F64_INF" : identity > 0 ? "F64_INF" : "0"});
  for (var i = first; i < min(first + 16u, length.x); i++) { value = ${loader}; }
  partial[local] = value;
  for (var step = 1u; step < 64u; step *= 2u) {
    workgroupBarrier();
    if (local % (2u * step) == 0u) { partial[local] = combine(partial[local], partial[local + step]); }
  }
  workgroupBarrier();
  if (local == 0u && index * 1024u < length.x) { output[index] = partial[0]; }
}`;
    const temporary = [];
    let inputs = arrays;
    let loader = load;
    do {
      const next = Math.ceil(length / 1024);
      const output = this.array(next);
      const uniform = this.#uniform(length);
      await this.run(kernel(loader, inputs.length), [uniform, output, ...inputs], this.#spread(next));
      uniform.destroy();
      temporary.push(output);
      inputs = [output];
      loader = "combine(value, x0[i])";
      length = next;
    } while (length > 1);
    const [result] = await inputs[0].read();
    temporary.forEach((t) => t.destroy());
    return result;
  }

  sum(x) { return this.#reduce("sum", "combine(value, x0[i])", [x]); }
  min(x) { return this.#reduce("min", "combine(value, x0[i])", [x]); }
  max(x) { return this.#reduce("max", "combine(value, x0[i])", [x]); }
  dot(x, y) { return this.#reduce("sum", "fma(x0[i], x1[i], value)", [x, y]); }

  /** Euclidean norm. */
  async norm(x) {
    return Math.sqrt(await this.#reduce("sum", "fma(x0[i], x0[i], value)", [x]));
  }

  /** Running sums: result[i] = x[0] + ... + x[i]. */
  async cumsum(x) {
    const result = this.array(x.length);
    if (x.length === 0) return result;
    const blocks = Math.ceil(x.length / 128);
    const totals = this.array(blocks);
    const uniform = this.#uniform(x.length);
    await this.run(`
@group(0) @binding(0) var<uniform> length: vec4<u32>;
@group(0) @binding(1) var<storage, read> x: array<f64>;
@group(0) @binding(2) var<storage, read_write> result: array<f64>;
@group(0) @binding(3) var<storage, read_write> totals: array<f64>;
var<workgroup> values: array<f64, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
        @builtin(local_invocation_index) local: u32) {
  let index = group.x + group.y * groups.x;
  let i = index * 128u + local;
  if (i < length.x) { values[local] = x[i]; } else { values[local] = 0.0; }
  // Sklansky's scan: the upper half of each span adds the end of the lower half.
  for (var half = 1u; half < 128u; half *= 2u) {
    workgroupBarrier();
    if ((local & half) != 0u) { values[local] += values[(local | (half - 1u)) ^ half]; }
  }
  workgroupBarrier();
  if (i < length.x) { result[i] = values[local]; }
  if (local == 127u && index * 128u < length.x) { totals[index] = values[127]; }
}`, [uniform, x, result, totals], this.#spread(blocks));
    if (blocks > 1) {
      const offsets = await this.cumsum(totals);
      await this.run(`
@group(0) @binding(0) var<uniform> length: vec4<u32>;
@group(0) @binding(1) var<storage, read_write> result: array<f64>;
@group(0) @binding(2) var<storage, read> offsets: array<f64>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
  let i = 128u + id.x + id.y * groups.x * 64u;
  if (i < length.x) { result[i] += offsets[i / 128u - 1u]; }
}`, [uniform, result, offsets], this.#spread(Math.ceil((x.length - 128) / 64)));
      offsets.destroy();
    }
    uniform.destroy();
    totals.destroy();
    return result;
  }

  // --- Sorting --------------------------------------------------------------

  /** Ascending copy, in the order of Float64Array.prototype.sort: NaN last. */
  async sort(x) {
    const n = x.length;
    const result = this.array(n);
    if (n === 0) return result;
    const size = Math.max(256, 2 ** Math.ceil(Math.log2(n)));
    const keys = this.array(size);
    const lengths = this.#uniform(n, size);

    // Keys whose unsigned order is the wanted one. NaN and padding are all ones.
    const indexed = (body) => `
@group(0) @binding(0) var<uniform> lengths: vec4<u32>;
@group(0) @binding(1) var<storage, read> source: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> target_values: array<vec2<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
  let i = id.x + id.y * groups.x * 64u;
${body}
}`;
    await this.run(indexed(`
  if (i >= lengths.y) { return; }
  var key = vec2<u32>(0xFFFFFFFFu);
  if (i < lengths.x && !isNan(bitcast<f64>(source[i]))) {
    let v = source[i];
    key = select(v ^ vec2<u32>(0u, 0x80000000u), ~v, (v.y >> 31u) != 0u);
  }
  target_values[i] = key;`), [lengths, x, keys], this.#spread(size / 64));

    // Bitonic sort. Spans of up to 256 elements are handled inside a workgroup.
    const less = "fn less(a: vec2<u32>, b: vec2<u32>) -> bool { return a.y < b.y || (a.y == b.y && a.x < b.x); }";
    const parameters = "struct Step { flip: u32, half: u32 }\n@group(0) @binding(0) var<uniform> step: Step;\n" +
      "@group(0) @binding(1) var<storage, read_write> keys: array<vec2<u32>>;";
    const local = await this.pipeline(`${parameters}
${less}
var<workgroup> block: array<vec2<u32>, 256>;
fn exchange(i: u32, j: u32) {
  if (less(block[j], block[i])) { let t = block[i]; block[i] = block[j]; block[j] = t; }
}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
        @builtin(local_invocation_index) local: u32) {
  let first = (group.x + group.y * groups.x) * 256u;
  block[2u * local] = keys[first + 2u * local];
  block[2u * local + 1u] = keys[first + 2u * local + 1u];
  // flip != 0: sort from scratch; else finish merging a longer span.
  for (var span = select(128u, 1u, step.flip != 0u); span <= 128u; span *= 2u) {
    for (var half = span; half > 0u; half /= 2u) {
      workgroupBarrier();
      let low = local % half;
      let i = (local - low) * 2u + low;
      if (step.flip != 0u && half == span) { exchange(i, i - low + 2u * half - 1u - low); }
      else { exchange(i, i + half); }
    }
  }
  workgroupBarrier();
  keys[first + 2u * local] = block[2u * local];
  keys[first + 2u * local + 1u] = block[2u * local + 1u];
}`);
    const global = await this.pipeline(`${parameters}
${less}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
  let n = id.x + id.y * groups.x * 64u;
  if (n >= arrayLength(&keys) / 2u) { return; }
  let low = n % step.half;
  let i = (n - low) * 2u + low;
  let j = select(i + step.half, i - low + 2u * step.half - 1u - low, step.flip != 0u);
  let a = keys[i];
  let b = keys[j];
  if (less(b, a)) { keys[i] = b; keys[j] = a; }
}`);
    const uniforms = [];
    const step = (pipeline, flip, half, groups) => {
      const uniform = this.#uniform(flip, half);
      uniforms.push(uniform);
      return [pipeline, this.#bind(pipeline, [uniform, keys]), this.#spread(groups)];
    };
    const steps = [step(local, 1, 0, size / 256)];
    for (let span = 256; span < size; span *= 2) {
      steps.push(step(global, 1, span, size / 128));
      for (let half = span / 2; half > 128; half /= 2) steps.push(step(global, 0, half, size / 128));
      steps.push(step(local, 0, 0, size / 256));
    }
    this.#submit(steps);

    await this.run(indexed(`
  if (i >= lengths.x) { return; }
  let key = source[i];
  let v = select(~key, key ^ vec2<u32>(0u, 0x80000000u), (key.y >> 31u) != 0u);
  target_values[i] = select(v, bitcast<vec2<u32>>(F64_NAN), all(key == vec2<u32>(0xFFFFFFFFu)));`),
    [lengths, keys, result], this.#spread(Math.ceil(n / 64)));
    [keys, lengths, ...uniforms].forEach((b) => b.destroy());
    return result;
  }

  // --- Linear algebra -------------------------------------------------------

  /**
   * a (rows x inner) times b (inner x columns). columns = 1 gives a vector.
   * Large products are computed in fixed point, see f64_products.js.
   */
  async matmul(a, b, { rows, inner, columns = 1 }) {
    check(a.length === rows * inner, `a has ${a.length} elements, expected ${rows} x ${inner}`);
    check(b.length === inner * columns, `b has ${b.length} elements, expected ${inner} x ${columns}`);
    const result = this.array(rows * columns);
    if (rows < 4 || columns < 4 || inner < 8 || inner > MAX_INNER) {
      await this.#multiplyDirectly(a, b, result, rows, inner, columns);
      return result;
    }
    const [lines, product] = await Promise.all([
      this.pipeline(linesShader, { plain: true }),
      this.pipeline(productShader(this.#tileRows, `
@group(0) @binding(1) var<storage, read> row_lines: array<u32>;
@group(0) @binding(2) var<storage, read> column_lines: array<u32>;
@group(0) @binding(3) var<storage, read> a: array<F64>;
@group(0) @binding(4) var<storage, read> b: array<F64>;
@group(0) @binding(5) var<storage, read_write> result: array<F64>;
fn load_a(row: u32, k: u32) -> F64 { return a[row * p.inner + k]; }
fn load_b(k: u32, column: u32) -> F64 { return b[k * p.columns + column]; }
fn store(row: u32, column: u32, value: F64) { result[row * p.columns + column] = value; }`), { plain: true }),
    ]);
    const [rowLines, columnLines] = [this.#words(rows), this.#words(columns)];
    const uniforms = [this.#uniform(0, inner, 1, inner, rows), this.#uniform(0, 1, columns, inner, columns)];
    this.#submit([
      [lines, this.#bind(lines, [uniforms[0], a, rowLines]), this.#spread(rows)],
      [lines, this.#bind(lines, [uniforms[1], b, columnLines]), this.#spread(columns)],
    ]);
    for (const { row, column, groups } of this.#tiles(rows, inner, columns)) {
      const uniform = this.#uniform(rows, inner, columns, row, column, 0, 0, 0, 0, 0);
      uniforms.push(uniform);
      this.#submit([[product, this.#bind(product, [uniform, rowLines, columnLines, a, b, result]), groups]]);
    }
    [rowLines, columnLines, ...uniforms].forEach((x) => x.destroy());
    return result;
  }

  /** Rows of the block that a workgroup of a product shader computes. */
  get #tileRows() {
    return this.device.limits.maxComputeInvocationsPerWorkgroup >= 256 ? 16 : 8;
  }

  /** Splits a product into dispatches that are short enough to be submitted at once. */
  #tiles(rows, inner, columns) {
    const across = Math.ceil(columns / TILE_COLUMNS);
    const down = Math.ceil(rows / this.#tileRows);
    // Elements that need a chain of fma take as long as there.
    const limit = Math.max(1, Math.floor(WORK_PER_SUBMIT / (this.#tileRows * TILE_COLUMNS * inner)));
    const width = Math.min(across, limit, MAX_GROUPS);
    const height = width < across ? 1 : Math.min(down, Math.floor(limit / across), MAX_GROUPS);
    const pieces = [];
    for (let y = 0; y < down; y += height) {
      for (let x = 0; x < across; x += width) {
        const groups = [Math.min(width, across - x), Math.min(height, down - y)];
        pieces.push({
          row: y * this.#tileRows, column: x * TILE_COLUMNS, groups,
          work: groups[0] * groups[1] * this.#tileRows * TILE_COLUMNS * inner,
        });
      }
    }
    return pieces;
  }

  async #multiplyDirectly(a, b, result, rows, inner, columns) {
    const pipeline = await this.pipeline(`
struct Parameters { rows: u32, inner: u32, columns: u32, first: u32, last: u32 }
@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> a: array<f64>;
@group(0) @binding(2) var<storage, read> b: array<f64>;
@group(0) @binding(3) var<storage, read_write> result: array<f64>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= p.columns || id.y >= p.rows) { return; }
  let i = id.y * p.columns + id.x;
  var sum = result[i];
  for (var k = p.first; k < p.last; k++) {
    sum = fma(a[id.y * p.inner + k], b[k * p.columns + id.x], sum);
  }
  result[i] = sum;
}`);
    const slice = Math.max(1, Math.floor(WORK_PER_SUBMIT / Math.max(1, rows * columns)));
    for (let first = 0; first < inner; first += slice) {
      const uniform = this.#uniform(rows, inner, columns, first, Math.min(inner, first + slice));
      this.#submit([[pipeline, this.#bind(pipeline, [uniform, a, b, result]), [Math.ceil(columns / 8), Math.ceil(rows / 8)]]]);
      uniform.destroy();
    }
  }

  /** Sparse matrix in CSR form times vector x. */
  async spmv({ rowOffsets, columnIndices, values }, x) {
    const rows = rowOffsets.length - 1;
    check(rows >= 0 && columnIndices.length === values.length && rowOffsets[rows] === values.length, "Invalid CSR matrix");
    const result = this.array(rows);
    if (rows === 0 || values.length === 0) return result;
    const offsets = this.#buffer(Uint32Array.from(rowOffsets), GPUBufferUsage.STORAGE);
    const columns = this.#buffer(Uint32Array.from(columnIndices), GPUBufferUsage.STORAGE);
    await this.run(`
@group(0) @binding(0) var<storage, read> offsets: array<u32>;
@group(0) @binding(1) var<storage, read> columns: array<u32>;
@group(0) @binding(2) var<storage, read> values: array<f64>;
@group(0) @binding(3) var<storage, read> x: array<f64>;
@group(0) @binding(4) var<storage, read_write> result: array<f64>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
  let row = id.x + id.y * groups.x * 64u;
  if (row >= arrayLength(&result)) { return; }
  var sum: f64 = 0.0;
  for (var k = offsets[row]; k < offsets[row + 1u]; k++) { sum = fma(values[k], x[columns[k]], sum); }
  result[row] = sum;
}`, [offsets, columns, values, x, result], this.#spread(Math.ceil(rows / 64)));
    offsets.destroy();
    columns.destroy();
    return result;
  }

  /**
   * Solves a x = b by Gaussian elimination with partial pivoting. a is n x n,
   * b is n x columns. Throws if a is exactly singular. See f64_solve.js.
   */
  async solve(a, b, { columns = 1 } = {}) {
    const n = b.length / columns;
    check(Number.isInteger(n) && a.length === n * n, `a must be ${n} x ${n}, but has ${a.length} elements`);
    const result = this.array(n * columns);
    if (n === 0) return result;
    const width = n + columns;
    const w = this.array(n * width);
    const buffers = {
      w, state: this.#words(2), candidates: this.#words(4 * Math.ceil(n / GROUP_ROWS)), pivots: this.#words(n),
    };
    const [rowLines, columnLines] = [this.#words(n), this.#words(width)];
    const temporary = [...Object.values(buffers), rowLines, columnLines];
    const uniform = (...values) => {
      temporary.push(this.#uniform(...values));
      return temporary.at(-1);
    };

    const pipelines = {};
    const [lines, product] = await Promise.all([
      this.pipeline(linesShader, { plain: true }),
      this.pipeline(subtractProductShader(this.#tileRows), { plain: true }),
      ...Object.entries(solveShaders).map(async ([name, { code }]) => { pipelines[name] = await this.pipeline(code); }),
    ]);

    // Collects dispatches, and submits them before they take too long.
    let steps = [];
    let cost = 0;
    const flush = () => {
      if (steps.length) this.#submit(steps);
      steps = [];
      cost = 0;
    };
    const add = (work, ...step) => {
      if (cost + work > WORK_PER_SUBMIT || steps.length >= 2000) flush();
      steps.push(step);
      cost += work;
    };
    /** w[rows, right...] -= w[rows, first...] * w[first..., right...], for the `inner` columns from first on. */
    const subtractProduct = (row, rows, first, inner, right, columns) => {
      const describe = (count, line, offset, lineStride, stride) => add(count * inner, lines,
        this.#bind(lines, [uniform(offset, lineStride, stride, inner, count), w, line]), this.#spread(count));
      describe(rows, rowLines, row * width + first, width, 1);
      describe(columns, columnLines, first * width + right, 1, width);
      for (const tile of this.#tiles(rows, inner, columns)) {
        const parameters = uniform(rows, inner, columns, tile.row, tile.column, width, row, first, first, right);
        add(tile.work, product, this.#bind(product, [parameters, rowLines, columnLines, w]), tile.groups);
      }
    };
    const blocks = Array.from({ length: Math.ceil(n / BLOCK) }, (_, k) => {
      const [first, end] = [k * BLOCK, Math.min(n, (k + 1) * BLOCK)];
      const parameters = uniform(n, width, first, end);
      const groups = {};
      const run = (name, items, work) => {
        const uses = ["w", ...solveShaders[name].uses];
        groups[name] ??= this.#bind(pipelines[name],
          [parameters, ...Object.entries(buffers).map(([key, buffer]) => (uses.includes(key) ? buffer : null))]);
        add(items * work, pipelines[name], groups[name], this.#spread(Math.ceil(items / solveShaders[name].size)));
      };
      return { first, end, run };
    });

    const size = uniform(n, width);
    await this.run(joinShader, [size, w, a, b], [Math.ceil(width / 8), Math.ceil(n / 8)]);
    for (const { first, end, run } of blocks) {
      run("search", n - first, 1);
      for (let k = first; k < end; k++) {
        run("pivot", 64, 4);
        if (k + 1 < n) run("eliminate", n - k - 1, end - k);
      }
      run("follow", width - end, BLOCK * BLOCK / 2);
      if (end < n) subtractProduct(end, n - end, first, end - first, end, width - end);
    }
    for (const { first, end, run } of blocks.reverse()) {
      run("substitute", columns, BLOCK * BLOCK / 2);
      if (first > 0) subtractProduct(0, first, first, end - first, n, columns);
    }
    flush();
    await this.run(resultShader, [size, w, result], [Math.ceil(columns / 8), Math.ceil(n / 8)]);

    const [, singular] = new Uint32Array(await readBuffer(this.device, buffers.state, 8));
    temporary.forEach((x) => x.destroy());
    if (singular) {
      result.destroy();
      throw new Error("Matrix is singular");
    }
    return result;
  }

  // --- Fourier transform ----------------------------------------------------

  /**
   * Discrete Fourier transform of interleaved complex values (re, im, ...). The
   * number of complex values must be a power of two. The inverse divides by it.
   */
  async fft(z, { inverse = false } = {}) {
    const n = z.length / 2;
    check(Number.isInteger(Math.log2(n)), "The number of complex values must be a power of two");
    if (n === 1) return this.map("z", { z });
    let twiddles = this.#twiddles.get(n);
    if (!twiddles) {
      const data = new Float64Array(n);
      for (let k = 0; k < n / 2; k++) {
        // Reduce to the first octant, where cos and sin are most accurate.
        const octant = Math.floor((8 * k) / n);
        const j = [k, n / 4 - k, k - n / 4, n / 2 - k][octant];
        const c = Math.cos((2 * Math.PI * j) / n);
        const s = Math.sin((2 * Math.PI * j) / n);
        data.set([[c, -s], [s, -c], [-s, -c], [-c, -s]][octant], 2 * k);
      }
      twiddles = this.array(data);
      this.#twiddles.set(n, twiddles);
    }
    // Stockham's radix-2 algorithm needs no bit reversal.
    const pipeline = await this.pipeline(`
struct Parameters { half_n: u32, stride: u32, conjugate: u32, shift: i32 }
@group(0) @binding(0) var<uniform> p: Parameters;
@group(0) @binding(1) var<storage, read> source: array<vec2<f64>>;
@group(0) @binding(2) var<storage, read_write> result: array<vec2<f64>>;
@group(0) @binding(3) var<storage, read> twiddles: array<vec2<f64>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
  let i = id.x + id.y * groups.x * 64u;
  if (i >= p.half_n) { return; }
  let low = i % p.stride;
  let high = i - low;
  let a = source[i];
  let b = source[i + p.half_n];
  var w = twiddles[high];
  if (p.conjugate != 0u) { w.y = -w.y; }
  let d = a - b;
  var sum = a + b;
  var product = vec2<f64>(f64_diff_of_products(d.x, w.x, d.y, w.y), f64_sum_of_products(d.x, w.y, d.y, w.x));
  if (p.shift != 0) {
    sum = ldexp(sum, vec2<i32>(p.shift));
    product = ldexp(product, vec2<i32>(p.shift));
  }
  result[2u * high + low] = sum;
  result[2u * high + low + p.stride] = product;
}`);
    const buffers = [this.array(z.length), this.array(z.length)];
    const uniforms = [];
    const steps = [];
    let source = z;
    for (let stride = 1, k = 0; stride < n; stride *= 2, k++) {
      const last = stride * 2 === n;
      const shift = inverse && last ? -Math.log2(n) : 0;
      uniforms.push(this.#uniform(n / 2, stride, inverse ? 1 : 0, shift));
      steps.push([pipeline, this.#bind(pipeline, [uniforms.at(-1), source, buffers[k % 2], twiddles]),
        this.#spread(Math.ceil(n / 128))]);
      source = buffers[k % 2];
    }
    this.#submit(steps);
    uniforms.forEach((u) => u.destroy());
    buffers.find((b) => b !== source).destroy();
    return source;
  }
}
