// Tests of the linker, the compiler, linear algebra and F64Compute.

import { F64Compute } from "../f64_compute.js";
import { literal, loadF64 } from "../f64.js";
import { fma, sumOfProducts } from "./cases.js";

const same = (x, y) => Object.is(x, y);
const close = (x, y, tolerance) => same(x, y) || Math.abs(x - y) <= tolerance;
const uniform = (random) => (random() * 2 ** 32 + random()) / 2 ** 64;
const randomArray = (random, n, scale = 1) => Float64Array.from({ length: n }, () => (uniform(random) * 2 - 1) * scale);

const matrixOf = (values, c, r) => Array.from({ length: c }, (_, i) => values.slice(i * r, (i + 1) * r));
const dot = (a, b) => a.reduce((sum, x, i) => (i ? fma(x, b[i], sum) : x * b[i]), 0);
const cross = (a, b) => [0, 1, 2].map((i) => {
  const [j, k] = [(i + 1) % 3, (i + 2) % 3];
  return sumOfProducts(a[j], b[k], -a[k], b[j]);
});
const mulVec = (m, v) => m[0].map((_, row) => dot(v, m.map((column) => column[row])));
// The shader computes m[c][r] * v[c]; fma is symmetric in its factors.

/**
 * Runs expressions of the f64 dialect on `items` sets of random inputs.
 * Each case is [expression, component count, reference(inputs)].
 */
async function evaluate(context, cases, options = {}) {
  // A few expressions per shader, since compile time grows with its size.
  const batches = [];
  for (let i = 0; i < cases.length; i += 6) batches.push(cases.slice(i, i + 6));
  await Promise.all(batches.map((batch) => evaluateBatch(context, batch, options)));
}

async function evaluateBatch({ device, random, check }, cases, { items = 64, prelude = "", scale = 4 }) {
  const gpu = new F64Compute(device, await loadF64());
  const INPUTS = 40;
  const data = randomArray(random, items * INPUTS, scale);
  const outputs = cases.reduce((n, [, size]) => n + size, 0);
  const input = gpu.array(data);
  const output = gpu.array(items * outputs);
  let offset = 0;
  const body = cases.map(([expression, size], index) => {
    const base = `item * ${outputs}u + ${offset}u`;
    offset += size;
    return size === 1 ? `  out[${base}] = f64(${expression});`
      : `  let r${index} = ${expression};\n${Array.from({ length: size }, (_, i) => `  out[${base} + ${i}u] = r${index}[${i}];`).join("\n")}`;
  }).join("\n");
  await gpu.run(`${prelude}
@group(0) @binding(0) var<storage, read> x: array<f64>;
@group(0) @binding(1) var<storage, read_write> out: array<f64>;
fn load3(i: u32) -> vec3<f64> { return vec3<f64>(x[i], x[i + 1u], x[i + 2u]); }
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let item = id.x;
  let o = item * ${INPUTS}u;
  let a = x[o]; let b = x[o + 1u]; let c = x[o + 2u];
  let u = load3(o + 3u); let v = load3(o + 6u); let w = load3(o + 9u);
${body}
}`, [input, output], [items]);
  const actual = await output.read();
  for (let item = 0; item < items; item++) {
    const x = Array.from(data.subarray(item * INPUTS, (item + 1) * INPUTS));
    let at = item * outputs;
    for (const [expression, size, reference, tolerance = 0] of cases) {
      const expected = [reference({ x, a: x[0], b: x[1], c: x[2], u: x.slice(3, 6), v: x.slice(6, 9), w: x.slice(9, 12) })].flat(2);
      for (let i = 0; i < size; i++) {
        const limit = tolerance * Math.max(...expected.map(Math.abs), 1);
        check(close(actual[at + i], expected[i], limit), () =>
          `${expression}[${i}] = ${actual[at + i]}, expected ${expected[i]} for ${x.slice(0, 12)}`);
      }
      at += size;
    }
  }
  input.destroy();
  output.destroy();
}

const vector = (f) => ({ u, v, a, b }) => u.map((x, i) => f(x, v[i], a, b));

const operatorCases = [
  // Scalars
  ["a + b * c - a / b", 1, ({ a, b, c }) => a + b * c - a / b],
  ["(a + b) * c", 1, ({ a, b, c }) => (a + b) * c],
  ["-a * -b % c", 1, ({ a, b, c }) => (-a * -b) % c],
  ["a * 0.1 + 1", 1, ({ a }) => a * 0.1 + 1],
  ["a * (1.0 / 3.0) + HALF_TAU * 2", 1, ({ a }) => a * (1 / 3) + 6.283185307179586],
  ["SMALL + a - 0x1p-60 + 1e-3lf", 1, ({ a }) => 1e-20 + a - 2 ** -60 + 1e-3],
  ["sqrt(2.0) * a", 1, ({ a }) => Math.sqrt(2) * a],
  ["select(a, b, a < b)", 1, ({ a, b }) => (a < b ? b : a)],
  ["f64((a <= b) == !(a > b) && a != b)", 1, ({ a, b }) => (a !== b ? 1 : 0)],
  ["f64(i32(a)) + f64(u32(abs(b)))", 1, ({ a, b }) => Math.trunc(a) + Math.trunc(Math.abs(b))],
  ["f64(f32(a) * 2.0f)", 1, ({ a }) => Math.fround(a) * 2],
  ["max(a, 0) + min(1.5, b) + clamp(c, -1.0, 1.0)", 1,
    ({ a, b, c }) => Math.max(a, 0) + Math.min(1.5, b) + Math.min(Math.max(c, -1), 1)],
  ["fma(a, b, c)", 1, ({ a, b, c }) => fma(a, b, c)],
  ["mix(a, b, 0.25)", 1, ({ a, b }) => a * 0.75 + b * 0.25],
  ["ldexp(a, 5) + floor(b) - fract(c)", 1, ({ a, b, c }) => a * 32 + Math.floor(b) - (c - Math.floor(c))],
  ["frexp(a).fract * exp2(f64(frexp(a).exp))", 1, ({ a }) => a],
  ["modf(a).whole + modf(a).fract", 1, ({ a }) => a],
  ["length(a) + distance(a, b)", 1, ({ a, b }) => Math.abs(a) + Math.abs(a - b)],
  ["square(a) + triple(b)", 1, ({ a, b }) => a * a + b * 3],
  ["accumulate(a, b)", 1, ({ a, b }) => { let s = a; for (let i = 0; i < 5; i++) s = (s + b) * 0.5; return s; }],
  ["classify_sign(a)", 1, ({ a }) => (a < 0 ? -1 : 1)],
  ["update_once(a)", 1, ({ a }) => a + 1 + 1],
  ["Pair(a, 2).second + Pair(1.5, b).first", 1, () => 3.5],
  ["array<f64, 3>(a, 1, b)[2] + array(a, b)[0]", 1, ({ a, b }) => b + a],
  ["f64_hypot(a, b) + hypot(a, b)", 1, ({ a, b }) => 2 * Math.sqrt(a * a + b * b), 1e-15],
  ["F64_PI * a", 1, ({ a }) => Math.PI * a],
  ["bitcast<f64>(bitcast<vec2<u32>>(a) ^ vec2(0u, 0x80000000u))", 1, ({ a }) => -a],
  // Vectors
  ["u + v * 2.0 - 1", 3, vector((x, y) => x + y * 2 - 1)],
  ["a / u + -v", 3, vector((x, y, a) => a / x + -y)],
  ["u * v / vec3(1.0, 2.0, 4.0)", 3, ({ u, v }) => u.map((x, i) => (x * v[i]) / 2 ** i)],
  ["b * u % 3.0", 3, vector((x, y, a, b) => (b * x) % 3)],
  ["max(u, vec3<f64>(0)) + select(u, v, u < v)", 3, vector((x, y) => Math.max(x, 0) + (x < y ? y : x))],
  ["mix(u, v, a) + vec3d(b)", 3, vector((x, y, a, b) => x * (1 - a) + y * a + b)],
  ["vec3<f64>(u.zx, a) + vec3(b, v.yy)", 3, ({ u, v, a, b }) => [u[2] + b, u[0] + v[1], a + v[1]]],
  ["vec4(u.bgr, 1).wxyz", 4, ({ u }) => [1, u[2], u[1], u[0]]],
  ["vec3<f64>(vec3<f32>(u)) + vec3<f64>(vec3<i32>(v))", 3, vector((x, y) => Math.fround(x) + Math.trunc(y))],
  ["set_components(u, a)", 3, ({ u, a }) => [u[0], a, u[2] * 2 + 1]],
  ["dot(u, v)", 1, ({ u, v }) => dot(u, v)],
  ["cross(u, v)", 3, ({ u, v }) => cross(u, v)],
  ["length(u) - distance(u, v)", 1, ({ u, v }) => {
    const d = u.map((x, i) => x - v[i]);
    return Math.sqrt(dot(u, u)) - Math.sqrt(dot(d, d));
  }],
  ["normalize(u)", 3, ({ u }) => u.map((x) => x / Math.sqrt(dot(u, u)))],
  ["reflect(u, v)", 3, ({ u, v }) => { const d = dot(v, u); return u.map((x, i) => x - v[i] * (d + d)); }],
  ["faceForward(u, v, w)", 3, ({ u, v, w }) => u.map((x) => (dot(w, v) < 0 ? x : -x))],
  ["refract(normalize(u), normalize(v), 0.5)", 3, ({ u, v }) => {
    const [i, n] = [u, v].map((t) => t.map((x) => x / Math.sqrt(dot(t, t))));
    const d = dot(n, i);
    const k = 1 - 0.25 * (1 - d * d);
    return i.map((x, j) => x * 0.5 - n[j] * fma(0.5, d, Math.sqrt(k)));
  }],
  // Matrices
  ["mat3x3<f64>(u, v, w) * u", 3, ({ u, v, w }) => mulVec([u, v, w], u)],
  ["u * mat2x3<f64>(v, w)", 2, ({ u, v, w }) => [dot(u, v), dot(u, w)]],
  ["(mat2x3(u, v) * mat3x2(a, b, c, a, b, c))[2]", 3, ({ u, v, b, c }) => mulVec([u, v], [b, c])],
  ["(transpose(mat3x3(u, v, w)) * 2 + mat3x3(w, v, u))[1]", 3, ({ u, v, w }) => [u, v, w].map((t, i) => t[1] * 2 + v[i])],
];

const operatorPrelude = `
enable f64; // accepted, and removed
const HALF_TAU = PI_DIGITS; /* used before its declaration */
const PI_DIGITS = 3.141592653589793238;
const SMALL: f64 = 1e-20;
alias Real = f64;
struct Pair { first: Real, @align(8) second: f64, }
fn square(x: Real) -> Real { return x * x; }
fn triple(x: f64) -> f64 { var t = x; t *= 3.0; return t; }
fn accumulate(start: f64, amount: f64) -> f64 {
  var s = start;
  for (var i = 0; i < 5; i++) { s += amount; s /= 2; }
  return s;
}
fn classify_sign(x: f64) -> f64 {
  switch i32(sign(x)) {
    case -1: { return -1; }
    default: { if x >= 0.0 { return 1; } else if (x < 0) { return -1; } }
  }
  return 1;
}
var<private> calls: i32;
fn slot() -> i32 { calls++; return calls - 1; }
fn update_once(x: f64) -> f64 {
  calls = 0;
  var values = array<f64, 3>(x, 100, 100);
  values[slot()] += 1.0;
  let p = &values;
  p[0] += f64(calls);
  return values[0];
}
fn increment(p: ptr<function, f64>) { *p += 1; }
fn set_components(v: vec3<f64>, y: f64) -> vec3<f64> {
  var r = v;
  r.y = y;
  r[2] *= 2.0;
  var z = r.z;
  increment(&z);
  r.z = z;
  return r;
}
`;

const compileErrors = [
  ["fn f(x: f64) -> f32 { return x; }", /1:23: Cannot use f64 as f32/],
  ["fn f(x: f64, y: f32) -> f64 {\n  return x * y;\n}", /2:12: Cannot combine f64 and f32/],
  ["fn f(x: f64) { var y = x; y++; }", /not defined for f64/],
  ["const a: f64 = f64_sin(1.0lf);", /Constant f64/],
  ["override a: f64 = 1.0;", /override/],
  ["fn f(v: vec3<f64>) -> f64 { return v.w; }", /no component "w"/],
  ["fn f(x: f64) -> f64 { return x & x; }", /Operator &/],
  ["fn f(x: f64) -> f64 { return firstLeadingBit(x); }", /not available for f64/],
  ["fn f(v: vec3<f32>) -> vec3<f64> { return v; }", /convert it with vec3<f64>/],
  ["fn f(a: vec2<f64>, b: vec3<f64>) { let c = a + b; }", /Cannot combine/],
  ["fn f() { let x = 1.0 ", /Expected|end of input/],
];

/** |m * inverse - identity|, evaluated on the CPU. */
const inverseError = (m, inverse) => {
  const columns = inverse.map((v) => mulVec(m, v));
  return Math.max(...columns.flatMap((column, i) => column.map((x, j) => Math.abs(x - (i === j ? 1 : 0)))));
};
const determinant = (m) => m.length === 1 ? m[0][0]
  : m.reduce((sum, column, i) => sum + (i % 2 ? -1 : 1) * column[0] *
      determinant(m.filter((_, j) => j !== i).map((other) => other.slice(1))), 0);

const complexCases = (() => {
  const abs = Math.hypot;
  const mul = ([a, b], [c, d]) => [a * c - b * d, a * d + b * c];
  const exp = ([a, b]) => [Math.exp(a) * Math.cos(b), Math.exp(a) * Math.sin(b)];
  const log = ([a, b]) => [Math.log(abs(a, b)), Math.atan2(b, a)];
  const z = ({ x }) => [x[0], x[1]];
  const w = ({ x }) => [x[2], x[3]];
  const [Z, W] = ["vec2(a, b)", "vec2(c, u.x)"];
  return [
    [`f64c_mul(${Z}, ${W})`, 2, (t) => mul(z(t), w(t)), 1e-14],
    [`f64c_mul(f64c_div(${Z}, ${W}), ${W})`, 2, z, 1e-14],
    [`f64c_abs(${Z}) + f64c_arg(${Z})`, 1, (t) => abs(...z(t)) + Math.atan2(t.b, t.a), 1e-14],
    [`f64c_exp(${Z})`, 2, (t) => exp(z(t)), 1e-14],
    [`f64c_log(${Z})`, 2, (t) => log(z(t)), 1e-14],
    [`f64c_mul(f64c_sqrt(${Z}), f64c_sqrt(${Z}))`, 2, z, 1e-14],
    [`f64c_sqrt(${Z})`, 2, (t) => exp(log(z(t)).map((x) => x / 2)), 1e-14],
    [`f64c_pow(${Z}, ${W})`, 2, (t) => exp(mul(w(t), log(z(t)))), 1e-12],
    [`f64c_sin(${Z})`, 2, ({ a, b }) => [Math.sin(a) * Math.cosh(b), Math.cos(a) * Math.sinh(b)], 1e-14],
    [`f64c_cos(${Z})`, 2, ({ a, b }) => [Math.cos(a) * Math.cosh(b), -Math.sin(a) * Math.sinh(b)], 1e-14],
  ];
})();

const withCompute = (name, body) => ({
  name: `compute.${name}`,
  run: async (context) => body({ ...context, gpu: new F64Compute(context.device, await loadF64()) }),
});
const sizes = [1, 2, 15, 255, 256, 257, 1024, 1025, 65537, 300000];
const compareArrays = (check, label, actual, expected, tolerance = 0) => {
  check(actual.length === expected.length, () => `${label}: length ${actual.length}`);
  for (let i = 0; i < expected.length; i++) {
    check(close(actual[i], expected[i], tolerance), () => `${label}[${i}] = ${actual[i]}, expected ${expected[i]}`);
  }
};

export const suites = [
  {
    name: "whole library compiles",
    run: async ({ device, check }) => {
      const library = await loadF64();
      const names = [...library.source.matchAll(/^(?:fn|const|struct|alias) (\w+)/gm)].map((m) => m[1]);
      const missing = names.filter((n) => !library.has(n));
      check(!missing.length, () => `Not linkable: ${missing}`);
      // Linking one name must bring in everything that it refers to.
      for (const name of names) {
        const linked = library.link(name);
        const lost = [...new Set(linked.replace(/\/\/.*/g, "").match(/\b[fF]64\w*/g))]
          .filter((used) => !new RegExp(`^(fn|const|struct|alias) ${used}\\b`, "m").test(linked));
        check(!lost.length, () => `link(${name}) lacks ${lost}`);
      }
      const { messages } = await device.createShaderModule({ code: library.source }).getCompilationInfo();
      const errors = messages.filter((m) => m.type === "error");
      check(!errors.length, () => errors.map((m) => `${m.lineNum}: ${m.message}`).slice(0, 5).join("\n"));
    },
  },
  { name: "compiler", run: (context) => evaluate(context, operatorCases, { prelude: operatorPrelude }) },
  {
    name: "compiler errors",
    run: async ({ check }) => {
      const library = await loadF64();
      for (const [code, pattern] of compileErrors) {
        let message = "no error";
        try { library.compile(code); } catch (e) { message = `${e.name}: ${e.message}`; }
        check(pattern.test(message) && message.startsWith("F64CompileError"), () => `${code}\n  gave ${message}`);
      }
      // Code without f64 must come out unchanged, including comments.
      const plain = `// comment\n@group(0) @binding(0) var t: texture_2d<f32>;\nfn f(a: array<vec2<f32>, 4>) -> f32 {\n` +
        "  let i = 7u >> 1u; let ok = i >= 2u; // >> and >=\n  if (ok) { return textureLoad(t, vec2(0, 0), 0).x; }\n" +
        "  var x = a[i].y; x += 1; loop { x *= 2.0; continuing { break if x > 9.0; } }\n  return x;\n}\n";
      const compiled = library.compile(plain);
      check(compiled.startsWith(plain), () => `Changed code without f64:\n${compiled}`);
      check(literal(1.5) === "vec2<u32>(0x00000000u, 0x3ff80000u)", () => literal(1.5));
    },
  },
  { name: "complex", run: (context) => evaluate(context, complexCases, { items: 256 }) },
  {
    name: "matrix inverse",
    run: async (context) => {
      const m = (n) => `mat${n}x${n}<f64>(${Array.from({ length: n * n }, (_, i) => `x[o + ${i}u]`).join(", ")})`;
      for (const n of [2, 3, 4]) {
        await evaluate(context, [
          [`determinant(${m(n)})`, 1, ({ x }) => determinant(matrixOf(x, n, n)), 1e-12],
        ], { items: 256 });
        // Compare inverse(m) * m with the identity, scaled by the determinant.
        await evaluate(context, [
          [`(inverse(${m(n)}) * ${m(n)} - f64m${n}x${n}_identity())[1] * min(abs(determinant(${m(n)})), 1.0)`,
            n, () => Array(n).fill(0), 1e-11],
        ], { items: 256 });
      }
    },
  },
  withCompute("map", async ({ gpu, random, check }) => {
    for (const n of sizes) {
      const [x, y] = [randomArray(random, n), randomArray(random, n)];
      const [gx, gy] = [gpu.array(x), gpu.array(y)];
      const r = await gpu.map("x * s + y / (2 + y) + f64(i)", { x: gx, y: gy, s: 0.1 });
      compareArrays(check, `map ${n}`, await r.read(), x.map((v, i) => v * 0.1 + y[i] / (2 + y[i]) + i));
      [gx, gy, r].forEach((a) => a.destroy());
    }
  }),
  withCompute("reductions", async ({ gpu, random, check }) => {
    for (const n of [0, ...sizes, 2 ** 20 + 1]) {
      const [x, y] = [randomArray(random, n), randomArray(random, n)];
      const [gx, gy] = [gpu.array(x), gpu.array(y)];
      const near = (label, actual, expected) =>
        check(close(actual, expected, 1e-12 * Math.max(1, n)), () => `${label} ${n}: ${actual}, expected ${expected}`);
      near("sum", await gpu.sum(gx), x.reduce((a, b) => a + b, 0));
      near("dot", await gpu.dot(gx, gy), x.reduce((a, b, i) => a + b * y[i], 0));
      near("norm", await gpu.norm(gx), Math.sqrt(x.reduce((a, b) => a + b * b, 0)));
      const [low, high] = [await gpu.min(gx), await gpu.max(gx)];
      check(same(low, x.reduce((a, b) => Math.min(a, b), Infinity)), () => `min ${n}: ${low}`);
      check(same(high, x.reduce((a, b) => Math.max(a, b), -Infinity)), () => `max ${n}: ${high}`);
      // Integers are summed exactly in any order.
      const integers = gpu.array(x.map((v) => Math.round(v * 2 ** 30)));
      const total = await gpu.sum(integers);
      check(total === x.reduce((a, b) => a + Math.round(b * 2 ** 30), 0), () => `integer sum ${n}: ${total}`);
      [gx, gy, integers].forEach((a) => a.destroy());
    }
  }),
  withCompute("cumsum", async ({ gpu, random, check }) => {
    for (const n of [0, ...sizes]) {
      const x = randomArray(random, n).map((v) => Math.round(v * 2 ** 30));
      let total = 0;
      const gx = gpu.array(x);
      const r = await gpu.cumsum(gx);
      compareArrays(check, `cumsum ${n}`, await r.read(), x.map((v) => (total += v)));
      [gx, r].forEach((a) => a.destroy());
    }
  }),
  withCompute("sort", async ({ gpu, random, check }) => {
    for (const n of [0, ...sizes]) {
      const x = randomArray(random, n, 1e3);
      for (let i = 0; i < n; i += 7) x[i] = [NaN, 0, -0, Infinity, -Infinity, 5e-324, 1][random() % 7];
      const gx = gpu.array(x);
      const r = await gpu.sort(gx);
      compareArrays(check, `sort ${n}`, await r.read(), x.slice().sort());
      [gx, r].forEach((a) => a.destroy());
    }
  }),
  withCompute("matmul", async ({ gpu, random, check }) => {
    for (const [rows, inner, columns] of [[1, 1, 1], [3, 5, 2], [17, 9, 1], [64, 100, 33]]) {
      const [a, b] = [randomArray(random, rows * inner), randomArray(random, inner * columns)];
      const expected = Float64Array.from({ length: rows * columns }, (_, i) => {
        let sum = 0;
        for (let k = 0; k < inner; k++) sum = fma(a[Math.floor(i / columns) * inner + k], b[k * columns + (i % columns)], sum);
        return sum;
      });
      const r = await gpu.matmul(gpu.array(a), gpu.array(b), { rows, inner, columns });
      compareArrays(check, `matmul ${rows}x${inner}x${columns}`, await r.read(), expected);
    }
  }),
  withCompute("spmv", async ({ gpu, random, check }) => {
    const n = 5000;
    const rowOffsets = [0];
    const columnIndices = [];
    for (let i = 0; i < n; i++) {
      for (let k = random() % 6; k > 0; k--) columnIndices.push(random() % n);
      rowOffsets.push(columnIndices.length);
    }
    const [values, x] = [randomArray(random, columnIndices.length), randomArray(random, n)];
    const expected = x.map((_, row) => {
      let sum = 0;
      for (let k = rowOffsets[row]; k < rowOffsets[row + 1]; k++) sum = fma(values[k], x[columnIndices[k]], sum);
      return sum;
    });
    const r = await gpu.spmv({ rowOffsets, columnIndices, values: gpu.array(values) }, gpu.array(x));
    compareArrays(check, "spmv", await r.read(), expected);
  }),
  withCompute("solve", async ({ gpu, random, check }) => {
    for (const [n, columns] of [[1, 1], [2, 1], [3, 4], [50, 1], [130, 3]]) {
      const [a, x] = [randomArray(random, n * n), randomArray(random, n * columns)];
      if (n > 1) a[0] = 0; // forces a row exchange
      const b = x.map((_, i) => {
        let sum = 0;
        for (let k = 0; k < n; k++) sum += a[Math.floor(i / columns) * n + k] * x[k * columns + (i % columns)];
        return sum;
      });
      const r = await gpu.solve(gpu.array(a), gpu.array(b), { columns });
      compareArrays(check, `solve ${n}`, await r.read(), x, 1e-9);
    }
    let message = "no error";
    await gpu.solve(gpu.array([1, 2, 2, 4]), gpu.array([1, 1])).catch((e) => (message = e.message));
    check(message === "Matrix is singular", () => `singular: ${message}`);
  }),
  withCompute("fft", async ({ gpu, random, check }) => {
    for (const n of [1, 2, 4, 8, 64, 256]) {
      const z = randomArray(random, 2 * n);
      const expected = new Float64Array(2 * n);
      for (let k = 0; k < n; k++) for (let j = 0; j < n; j++) {
        const angle = (-2 * Math.PI * ((j * k) % n)) / n;
        const [c, s] = [Math.cos(angle), Math.sin(angle)];
        expected[2 * k] += z[2 * j] * c - z[2 * j + 1] * s;
        expected[2 * k + 1] += z[2 * j] * s + z[2 * j + 1] * c;
      }
      const forward = await gpu.fft(gpu.array(z));
      compareArrays(check, `fft ${n}`, await forward.read(), expected, 1e-15 * n * 8);
    }
    const z = randomArray(random, 2 ** 18);
    const back = await gpu.fft(await gpu.fft(gpu.array(z)), { inverse: true });
    compareArrays(check, "fft round trip", await back.read(), z, 1e-14);
  }),
];
