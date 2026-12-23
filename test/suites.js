// Tests of the linker, the compiler, linear algebra and F64Compute.

import { F64Compute } from "../f64_compute.js";
import { literal, loadF64 } from "../f64.js";
import { fma, roundExact, sumOfProducts } from "./cases.js";
import { decompose } from "../tools/hp.js";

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

/** Row-major matrix product with a chain of fma for each element. */
const chainProduct = (a, b, rows, inner, columns) => Float64Array.from({ length: rows * columns }, (_, i) => {
  let sum = 0;
  for (let k = 0; k < inner; k++) sum = fma(a[Math.floor(i / columns) * inner + k], b[k * columns + (i % columns)], sum);
  return sum;
});

/** Exact elements sum * 2^exponent of a matrix product, and the sums of the |products|. */
function exactProduct(a, b, rows, inner, columns) {
  const integers = (x) => {
    const parts = Array.from(x, decompose);
    const low = Math.min(...parts.filter(([m]) => m).map(([, e]) => e), 1100);
    return [parts.map(([m, e]) => (m ? m << BigInt(e - low) : 0n)), low];
  };
  const [[x, lowX], [y, lowY]] = [integers(a), integers(b)];
  return Array.from({ length: rows * columns }, (_, i) => {
    let [sum, magnitude] = [0n, 0n];
    for (let k = 0; k < inner; k++) {
      const product = x[Math.floor(i / columns) * inner + k] * y[k * columns + (i % columns)];
      sum += product;
      magnitude += product < 0n ? -product : product;
    }
    return { sum, magnitude, exponent: lowX + lowY };
  });
}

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
      // Firefox needs a single name for each array type.
      const arrays = library.compile("const N = 3;\nalias A = array<f64, 3>;\nfn f(x: f64) -> array<f64, N> {\n" +
        "  let m = array<vec2<f64>, 3>(); let k = array(vec2(x), vec2(x));\n  return array(x, 1, array<f64, 3u>()[0]);\n}");
      check(!/^(?!alias F64).*\barray\b/m.test(arrays.replace(/\/\/.*/g, "")), () => `Unnamed array type:\n${arrays}`);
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
  {
    name: "compute.create",
    run: async ({ check }) => {
      // Also when only the "compatibility" subset is available.
      const original = navigator.gpu.requestAdapter;
      const works = async (label) => {
        const gpu = await F64Compute.create();
        const sum = await gpu.sum(await gpu.map("sqrt(f64(i))", {}, { length: 5 }));
        check(close(sum, 1 + Math.SQRT2 + Math.sqrt(3) + 2, 1e-15), () => `${label}: ${sum}`);
        gpu.device.destroy();
      };
      await works("default");
      if (!await navigator.gpu.requestAdapter({ featureLevel: "compatibility" })) return;
      navigator.gpu.requestAdapter = (options) =>
        (options?.featureLevel === "compatibility" ? original.call(navigator.gpu, options) : Promise.resolve(null));
      try { await works("compatibility"); } finally { delete navigator.gpu.requestAdapter; }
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
  withCompute("transfer", async ({ gpu, random, check }) => {
    // Small and large writes, more at once than are kept, and in changing sizes.
    for (const sizes of [[1, 1000], [2 ** 17, 2 ** 18 + 3, 2 ** 17 + 1], [2 ** 20, 2 ** 17], [2 ** 24, 2 ** 24, 2 ** 23]]) {
      const data = sizes.map((n) => {
        const x = new Float64Array(n + 2);
        for (let i = 0; i < x.length; i += Math.max(1, n >> 12)) x[i] = uniform(random);
        return x.subarray(1, n + 1); // a view that does not start at the buffer's start
      });
      for (let round = 0; round < 2; round++) {
        const arrays = data.map((x) => gpu.array(x));
        data.forEach((x) => x.reverse());
        arrays.forEach((a, k) => { if (k % 2) a.write(data[k]); });
        for (const [k, a] of arrays.entries()) {
          if (k % 2 === 0) data[k].reverse();
          const target = new Float64Array(data[k].length).fill(7);
          const [read, into] = [await a.read(), await a.readInto(target)];
          check(into === target, () => "readInto returned another array");
          for (const actual of [read, into]) {
            check(actual.length === data[k].length && data[k].every((v, i) => same(v, actual[i])), () => `${data[k].length} values differ`);
          }
          a.destroy();
        }
      }
    }
    const [part] = await gpu.array([1, 2, 3]).read(1);
    check(part === 1, () => `partial read: ${part}`);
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
    // Short sums are chains of fma, as on the CPU.
    for (const [rows, inner, columns] of [[1, 1, 1], [3, 5, 2], [17, 9, 1], [2, 0, 3]]) {
      const [a, b] = [randomArray(random, rows * inner), randomArray(random, inner * columns)];
      const r = await gpu.matmul(gpu.array(a), gpu.array(b), { rows, inner, columns });
      compareArrays(check, `matmul ${rows}x${inner}x${columns}`, await r.read(), chainProduct(a, b, rows, inner, columns));
    }

    const scaled = (range) => (x) => x * 2 ** ((random() % (2 * range + 1)) - range);
    const middle = 2 ** 52 + 12345;
    const identity = (n) => Float64Array.from({ length: n * n }, (_, i) => (i % (n + 1) ? 0 : 1));
    const put = (x, values) => { values.forEach((v) => (x[random() % x.length] = v)); return x; };
    // [name, sizes, a, b, allowed error in units of 2^-53 times the sum of |products|]
    const cases = [
      ...[[64, 100, 33], [4, 8, 4], [17, 33, 16], [16, 32, 48], [33, 257, 65]].map((size) => ["random", size, (x) => x, (x) => x, 1]),
      ["integers", [40, 50, 30], (x) => Math.round(x * 2 ** 20), (x) => Math.round(x * 2 ** 20), 0],
      ["large integers", [20, 40, 20], (x) => Math.round(x * 2 ** 53), (x) => Math.round(x * 2 ** 53), 0],
      ["identity * random", [50, 50, 20], identity(50), scaled(3), 0],
      ["random * identity", [20, 50, 50], scaled(40), identity(50), 0],
      ["sparse", [40, 60, 40], (x) => (random() % 10 ? 0 : x), (x) => (random() % 10 ? 0 : x), 60],
      ["small range", [40, 64, 40], scaled(6), scaled(6), 64],
      ["wide range", [40, 64, 40], scaled(60), scaled(60), 64],
      ["very wide range", [20, 40, 20], scaled(400), scaled(400), 40],
      ["subnormal results", [20, 40, 20], (x) => x * 2 ** -530, (x) => x * 2 ** -530, 1],
      ["subnormal elements", [20, 40, 20], (x) => x * 2 ** -1040, (x) => x * 2 ** 1000, 1],
      ["overflow", [20, 40, 20], (x) => x * 2 ** 512, (x) => x * 2 ** 510, 1],
      ["cancellation", [16, 32, 16], (x, i) => (i % 2 ? -1 : 1) * (1 + (i >> 6) / 7), () => 1 / 3, 0],
      ["zero", [8, 16, 8], () => 0, (x) => x, 0],
      // Made for the fixed-point representation, see f64_products.js: elements
      // that are one bit too long for it,
      ["one bit too long", [16, 16, 8], identity(16), (x, i) => (i < 8 ? 4 : 1 + (2 * i + 1) * 2 ** -52), 0],
      // that lose nearly one unit if they are not rounded, in a sum that nearly cancels,
      ["rounding", [8, 512, 8], (x, i) => (i % 512 < 256 ? 1 : -1),
        (x, i) => (i < 8 ? 0.5 : (1 + (i < 256 * 8 ? 15 * 2 ** -52 : 0)) / 64), 2],
      // that leave a sum of minus one unit, whose carry runs through all digits,
      ["smallest sum", [8, 8, 8], (x, i) => [middle - 1, -middle][i % 8] ?? 0, (x, i) => [middle + 1, middle][Math.floor(i / 8)] ?? 0, 0],
      // and whose digits are as large as possible.
      ["largest digits", [16, 64, 16], () => 4095 * 2 ** 41 + 8191 * 2 ** 27 + 8191 * 2 ** 13 + 4095, () => 4095 * 2 ** 41 + 8191 * 2 ** 27 + 8191 * 2 ** 13 + 4095, 0],
      ["most negative digits", [16, 64, 16], () => 2 ** 53 - 2 ** 40 - 2 ** 26 - 2 ** 12, () => 2 ** 53 - 2 ** 40 - 2 ** 26 - 2 ** 12, 0],
    ];
    for (const [name, [rows, inner, columns], f, g, allowed] of cases) {
      const make = (h, n) => (typeof h === "function" ? randomArray(random, n).map(h) : h);
      const [a, b] = [make(f, rows * inner), make(g, inner * columns)];
      const r = await gpu.matmul(gpu.array(a), gpu.array(b), { rows, inner, columns });
      const actual = await r.read();
      const exact = exactProduct(a, b, rows, inner, columns);
      exact.forEach(({ sum, magnitude, exponent }, i) => {
        const expected = roundExact(sum, exponent);
        let ok = same(actual[i], expected);
        if (!ok && Number.isFinite(actual[i])) {
          // |actual - sum| <= half a unit in the last place + allowed * 2^-53 * magnitude
          const [m, e] = decompose(actual[i]);
          const low = BigInt(exponent - Math.min(e, exponent) + 60);
          const difference = (m << BigInt(e - exponent + Number(low))) - (sum << low);
          const unit = 1n << BigInt(Math.max(e - 1 - exponent + Number(low), 0));
          ok = (difference < 0n ? -difference : difference) <= unit + ((BigInt(allowed) * magnitude << low) >> 53n);
        }
        check(ok, () => `${name} ${rows}x${inner}x${columns}[${i}] = ${actual[i]}, expected ${expected}`);
      });
    }

    // Elements that involve NaN or infinity are those of a chain of fma.
    const [rows, inner, columns] = [30, 40, 25];
    const a = put(randomArray(random, rows * inner), [NaN, Infinity, -Infinity, Infinity]);
    const b = put(randomArray(random, inner * columns), [NaN, Infinity, -Infinity, 0]);
    const actual = await (await gpu.matmul(gpu.array(a), gpu.array(b), { rows, inner, columns })).read();
    chainProduct(a, b, rows, inner, columns).forEach((expected, i) =>
      check(Number.isFinite(expected) ? close(actual[i], expected, 1e-13) : same(actual[i], expected),
        () => `special[${i}] = ${actual[i]}, expected ${expected}`));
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
    const solve = async (a, b, options) => (await gpu.solve(gpu.array(a), gpu.array(b), options)).read();
    const scale = (values, n, f) => values.map((v, i) => v * 2 ** f(i % n));
    // Sizes around those of blocks (32), and more unknowns or right-hand sides than one dispatch takes.
    for (const [n, columns] of [[1, 1], [2, 1], [3, 4], [31, 2], [32, 1], [33, 35], [64, 3], [65, 1], [130, 3], [300, 1], [2, 140000]]) {
      const [a, x] = [randomArray(random, n * n), randomArray(random, n * columns)];
      if (n > 1) a[0] = 0; // forces a row exchange
      const b = chainProduct(a, x, n, n, columns);
      const actual = await solve(a, b, { columns });
      // The solution must be exact for a matrix very close to a.
      const residual = chainProduct(a, actual, n, n, columns).map((v, i) => Math.abs(v - b[i]));
      const size = chainProduct(a.map(Math.abs), actual.map(Math.abs), n, n, columns);
      const worst = residual.reduce((m, r, i) => Math.max(m, r / Math.max(...(columns < 100 ? size.filter((_, k) => k % columns === i % columns) : [size[i], size[(i + columns) % size.length]]))), 0);
      check(actual.length === x.length && worst < 4 * n * 2 ** -53, () => `solve ${n}, ${columns}: residual ${worst}`);
    }

    // Rows in reverse order need an exchange at every step.
    const n = 70;
    const reversed = Float64Array.from({ length: n * n }, (_, i) => (Math.floor(i / n) + (i % n) === n - 1 ? 2 ** ((i % 7) - 3) : 0));
    const known = randomArray(random, n);
    compareArrays(check, "permutation", await solve(reversed, chainProduct(reversed, known, n, n, 1)), known);

    // Columns of very different size only scale the solution.
    const a = randomArray(random, n * n);
    const b = randomArray(random, n);
    const factor = (column) => ((column * 37) % 101) - 50;
    const plain = await solve(a, b);
    const scaled = scale(await solve(scale(a, n, factor), b), n, factor);
    const largest = Math.max(...plain.map(Math.abs));
    compareArrays(check, "scaled columns", scaled, plain, 1e-10 * largest);

    for (const [name, matrix, size] of [
      ["2 x 2", [1, 2, 2, 4], 2],
      ["zero column", a.map((v, i) => (i % n === 45 ? 0 : v)), n],
    ]) {
      let message = "no error";
      await solve(matrix, randomArray(random, size)).catch((e) => (message = e.message));
      check(message === "Matrix is singular", () => `${name}: ${message}`);
    }
    const nan = await solve(a.map((v, i) => (i === 40 * n + 50 ? NaN : v)), b);
    check(nan.every(Number.isNaN), () => "NaN in the matrix must reach the solution");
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
