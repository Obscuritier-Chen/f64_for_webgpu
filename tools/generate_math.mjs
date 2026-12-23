// Generates the constants, tables and polynomial kernels of f64_math.wgsl and
// writes them between the GENERATED markers: node tools/generate_math.mjs
//
// Each polynomial interpolates its function at Chebyshev nodes, computed with
// about 300 bits, which is close to the best possible for its degree.

import { readFileSync, writeFileSync } from "node:fs";
import * as hp from "./hp.js";

const P = 420;
const ONE = 1n << BigInt(P);
const rational = (a, b = 1) => (BigInt(a) * ONE) / BigInt(b);
const { mul, div } = hp;

/** Monomial coefficients (fixed point) of the interpolant of f on [lo, hi]. */
function interpolate(f, lo, hi, degree) {
  const n = degree + 1;
  const cosines = Array.from({ length: 4 * n }, (_, k) => {
    // cos(k pi / 2n), folded into [0, pi / 2]
    let j = k % (4 * n);
    if (j > 2 * n) j = 4 * n - j;
    const negate = j > n;
    if (negate) j = 2 * n - j;
    const c = hp.sincos((hp.pi(P) * BigInt(j)) / BigInt(2 * n), P)[1];
    return negate ? -c : c;
  });
  const half = (hi - lo) / 2n;
  const mid = (hi + lo) / 2n;
  const values = Array.from({ length: n }, (_, j) => f(mid + mul(half, cosines[2 * j + 1], P)));
  const chebyshev = Array.from({ length: n }, (_, k) => {
    let sum = 0n;
    for (let j = 0; j < n; j++) sum += mul(values[j], cosines[(k * (2 * j + 1)) % (4 * n)], P);
    return (sum * (k ? 2n : 1n)) / BigInt(n);
  });
  // T_k(t) with t = (x - mid) / half, as polynomials in x.
  const a = div(ONE, half, P);
  const b = -div(mid, half, P);
  let previous = [ONE];
  let current = [b, a];
  const result = Array(n).fill(0n);
  for (let k = 0; k < n; k++) {
    const t = k === 0 ? previous : current;
    t.forEach((c, i) => (result[i] += mul(c, chebyshev[k], P)));
    if (k === 0) continue;
    const next = Array(k + 2).fill(0n);
    current.forEach((c, i) => {
      next[i] += 2n * mul(b, c, P);
      next[i + 1] += 2n * mul(a, c, P);
    });
    previous.forEach((c, i) => (next[i] -= c));
    previous = current;
    current = next;
  }
  return result;
}

const roundTo = (x, bits) => ((x >> BigInt(P - bits - 1)) + 1n) >> 1n;
const word = (x, i) => `0x${((x >> BigInt(32 * i)) & 0xffffffffn).toString(16).toUpperCase().padStart(8, "0")}u`;
const vec = (x, n) => `vec${n}<u32>(${Array.from({ length: n }, (_, i) => word(x, i)).join(", ")})`;

const out = [];

/**
 * Fixed-point coefficients of f, and the Horner step to use with them. x has 64
 * fraction bits, the result `bits`. variable: "unsigned" for x in [0, 1),
 * "signed" for two's complement x.
 */
function fit(name, f, lo, hi, degree, bits, variable) {
  const coefficients = interpolate(f, lo, hi, degree);
  // Every multiplication truncates, losing about one unit on average.
  const fixed = coefficients.map((c, i) => roundTo(c, bits) + (i < degree ? 1n : 0n));

  // Simulate the evaluation to pick the signedness and to measure the error.
  const samples = 2001;
  let worst = 0n;
  let method = 0n; // the part of it that a higher degree would remove
  let min = 0n;
  let max = 0n;
  const shift = BigInt(P - 64);
  for (let i = 0; i < samples; i++) {
    const x = (lo + ((hi - lo) * BigInt(i) + (hi - lo) / 2n) / BigInt(samples)) >> shift;
    let q = fixed[degree];
    for (let k = degree - 1; k >= 0; k--) {
      q = ((q * x) >> 64n) + fixed[k];
      if (q < min) min = q;
      // Nothing interprets the final value as signed.
      if (k > 0 && q > max) max = q;
      if (q >= 1n << 64n) throw new Error(`${name}: the result does not fit with ${bits} fraction bits`);
    }
    const target = f(x << shift);
    let ideal = 0n;
    for (let k = degree; k >= 0; k--) ideal = mul(ideal, x << shift, P) + coefficients[k];
    if (ideal - target > method) method = ideal - target;
    if (target - ideal > method) method = target - ideal;
    const error = (q << BigInt(P - bits)) - target;
    if (error > worst) worst = error;
    if (-error > worst) worst = -error;
  }
  const signed = min < 0n || fixed.some((c) => c < 0n);
  const limit = signed ? 1n << 63n : 1n << 64n;
  if (max >= limit || min < -limit) throw new Error(`${name}: does not fit with ${bits} fraction bits`);
  const accuracy = hp.bitLength(worst) - P;
  console.log(`${name.padEnd(12)} degree ${String(degree).padStart(2)}  error < 2^${accuracy} (truncation 2^${hp.bitLength(method) - P})  range ${(Number(min) / 2 ** bits).toFixed(3)}..${(Number(max) / 2 ** bits).toFixed(3)}  ${signed ? "signed" : "unsigned"}`);

  const step = variable === "signed" ? "f64i_horner_ss" : signed ? "f64i_horner_su" : "f64i_horner_uu";
  return { step, accuracy, coefficients: fixed.map((c) => vec(c, 2)) };
}

function emitPolynomial(name, comments, parameters, step, coefficients) {
  const [first, ...rest] = [...coefficients].reverse();
  out.push(...comments.map((c) => `// ${c}`));
  out.push(`fn f64i_poly_${name}(${parameters}) -> vec2<u32> {`);
  out.push(`  var q = ${first};`);
  for (const c of rest) out.push(`  q = ${step}(q, x, ${c});`);
  out.push("  return q;", "}", "");
}

/** Emits fn f64i_poly_<name>(x) for f on [lo, hi]. */
function polynomial(name, formula, f, lo, hi, degree, bits, variable = "unsigned") {
  const { step, accuracy, coefficients } = fit(name, f, lo, hi, degree, bits, variable);
  emitPolynomial(name, [formula, `${bits} fraction bits, error < 2^${accuracy}`], "x: vec2<u32>", step, coefficients);
}

/**
 * Emits fn f64i_poly_<name>(x, <flag>) for f, or for g if the flag is set. Only
 * the coefficients differ, so neighbouring invocations stay together.
 */
function polynomialPair(name, formula, flag, f, g, lo, hi, degree, bits) {
  const [a, b] = [f, g].map((h, i) => fit(`${name}[${i}]`, h, lo, hi, degree, bits, "unsigned"));
  if (a.step !== b.step) throw new Error(`${name}: different signedness`);
  emitPolynomial(name, [formula, `${bits} fraction bits, error < 2^${Math.max(a.accuracy, b.accuracy)}`],
    `x: vec2<u32>, ${flag}: bool`, a.step,
    a.coefficients.map((c, i) => `select(${c}, ${b.coefficients[i]}, ${flag})`));
}

// ---------------------------------------------------------------------------

const LN2 = hp.ln2(P);
const PI = hp.pi(P);
const LOG2E = div(ONE, LN2, P);
const LN10 = hp.ln(rational(10), P);
const HALF_LN_2PI = hp.ln(2n * PI, P) / 2n;

/** F64iExt / F64iWide constant for a positive value. */
function normalized(x, bits) {
  const lead = hp.bitLength(x);
  const sig = ((x << BigInt(P)) >> BigInt(lead + P - bits - 1)) + 1n >> 1n;
  return [sig, lead - 1 - P];
}
const extConstant = (name, x) => {
  const [sig, e] = normalized(x, 64);
  out.push(`const F64I_EXT_${name} = F64iExt(${vec(sig, 2)}, ${e}, 0u);`);
};
const wideConstant = (name, x) => {
  const [sig, e] = normalized(x, 128);
  out.push(`const F64I_WIDE_${name} = F64iWide(${vec(sig, 4)}, ${e}, 0u);`);
};

extConstant("ONE", ONE);
extConstant("PI", PI);
extConstant("HALF_PI", PI / 2n);
extConstant("LN2", LN2);
extConstant("LOG10_2", div(LN2, LN10, P));
extConstant("TWO_OVER_SQRT_PI", div(2n * ONE, hp.sqrt(PI, P), P));
extConstant("HALF_LN_2PI_MINUS_HALF", HALF_LN_2PI - ONE / 2n);
wideConstant("LOG2_E", LOG2E);
wideConstant("LOG2_10", div(LN10, LN2, P));
wideConstant("ONE_THIRD", ONE / 3n);
out.push(`const F64I_LOG2_E_Q127 = ${vec(roundTo(LOG2E, 127), 4)};`);
out.push(`const F64I_HALF_LOG2_2PI_Q96 = ${vec(roundTo(mul(HALF_LN_2PI, LOG2E, P), 96), 4)};`);
out.push("");

// 2 / pi after 64 zero bits, most significant word first.
{
  const words = 42;
  const bits = 32 * (words - 2);
  const x = (2n << BigInt(2 * bits)) / hp.pi(bits);
  out.push("// 64 zero bits, then the fraction bits of 2 / pi, most significant word first");
  out.push(`const F64I_TWO_OVER_PI = array<u32, ${words}>(`);
  const all = Array.from({ length: words }, (_, i) => word(x, words - 1 - i));
  for (let i = 0; i < words; i += 6) out.push("  " + all.slice(i, i + 6).join(", ") + ",");
  out.push(");", "");
}

// Entry i covers m in [1 + i/128, 1 + (i+1)/128): c close to 512 / m, and
// -log2(c / 512) with 96 fraction bits. c = 256 stands for exactly 1.
{
  out.push("// (-log2(c / 512) with 96 fraction bits, c), c close to 512 / (1 + (i + 0.5) / 128)");
  out.push("const F64I_LOG2_TABLE = array<vec4<u32>, 128>(");
  for (let i = 0; i < 128; i++) {
    const c = i === 0 ? 512 : i === 127 ? 256 : Math.round(512 / (1 + (i + 0.5) / 128));
    const value = c === 512 || c === 256 ? 0n : roundTo(mul(hp.ln(rational(512, c), P), LOG2E, P), 96);
    for (const m of [1 + i / 128, 1 + (i + 1) / 128]) {
      if (Math.abs((m * c) / 512 - 1) > 1 / 128) throw new Error(`log2 table entry ${i}`);
    }
    out.push(`  vec4<u32>(${word(value, 0)}, ${word(value, 1)}, ${word(value, 2)}, ${c}u),`);
  }
  out.push(");", "");
}

{
  out.push("// atan(i / 8) with 64 fraction bits");
  out.push("const F64I_ATAN_TABLE = array<vec2<u32>, 9>(");
  for (let i = 0; i <= 8; i++) out.push(`  ${vec(roundTo(hp.atan2(BigInt(i), 8n, P), 64), 2)},`);
  out.push(");", "");
}

// Functions of u = x^2 get x from it.
const root = (u) => hp.sqrt(u, P);
const SMALL = ONE >> 100n; // keeps nodes away from removable singularities at 0
const away = (f) => (x) => f(x > -SMALL && x < SMALL ? SMALL : x);

polynomial("exp2", "(2^x - 1) / x on [0, 1)",
  away((x) => div(hp.expFixed(mul(x, LN2, P), P) - ONE, x, P)), 0n, ONE, 12, 63);

polynomial("log2", "(log2(e) - log2(1 + x) / x) / x on [-2^-7, 2^-7]",
  away((x) => div(LOG2E - div(mul(hp.ln(ONE + x, P), LOG2E, P), x, P), x, P)),
  -(ONE >> 7n), ONE >> 7n, 7, 63, "signed");

const QUARTER_PI_SQUARED = mul(PI / 4n, PI / 4n, P) + (ONE >> 20n);
polynomialPair("sincos", "(1 - sin(r) / r) / x or (1 - cos(r)) / x with x = r^2, on [0, (pi/4)^2]", "cosine",
  away((u) => {
    const r = root(u);
    return div(ONE - div(hp.sincos(r, P)[0], r, P), u, P);
  }),
  away((u) => div(ONE - hp.sincos(root(u), P)[1], u, P)), 0n, QUARTER_PI_SQUARED, 7, 64);

polynomial("atan", "(1 - atan(z) / z) / x with x = z^2, on [0, 0.0041]", away((u) => {
  const z = root(u);
  return div(ONE - div(hp.atan2(z, ONE, P), z, P), u, P);
}), 0n, rational(41, 10000), 6, 64);

polynomial("sinh", "(sinh(z) / z - 1) / x with x = z^2, on [0, 1)", away((u) => {
  const z = root(u);
  const s = (hp.expFixed(z, P) - hp.expFixed(-z, P)) / 2n;
  return div(div(s, z, P) - ONE, u, P);
}), 0n, ONE, 8, 64);

polynomial("asinh", "(1 - asinh(z) / z) / x with x = z^2, on [0, 1/16]", away((u) => {
  const z = root(u);
  return div(ONE - div(hp.ln(z + hp.sqrt(ONE + u, P), P), z, P), u, P);
}), 0n, ONE >> 4n, 11, 64);

polynomial("atanh", "(atanh(z) / z - 1) / x with x = z^2, on [0, 1/16]", away((u) => {
  const z = root(u);
  return div(div(hp.ln(div(ONE + z, ONE - z, P), P) / 2n, z, P) - ONE, u, P);
}), 0n, ONE >> 4n, 11, 64);

polynomial("erf", "(2 / sqrt(pi) - erf(z) / z) / x with x = z^2, on [0, 1)", away((u) => {
  const z = root(u);
  return div(div(2n * ONE, hp.sqrt(PI, P), P) - div(hp.erf(z, P), z, P), u, P);
}), 0n, ONE, 14, 64);

// erfc needs e^(z^2) more bits than usual; z stays below 28.
polynomial("erfcx", "erfc(z) * exp(z^2) / x with x = 3 / (3 + z), z in [1, 28]", (t) => {
  const W = P + 1200;
  const z = hp.rescale(div(3n * ONE, t, P) - 3n * ONE, P, W);
  const erfc = (1n << BigInt(W)) - hp.erf(z, W);
  return hp.rescale(div(mul(erfc, hp.expFixed(mul(z, z, W), W), W), hp.rescale(t, P, W), W), W, P);
}, rational(3, 31), rational(3, 4), 24, 62);

polynomial("stirling", "y * (lnGamma(y) - Stirling's formula) with x = 1 / y^2, y >= 12", (v) => {
  const y = div(ONE, root(v > 1000n ? v : 1000n), P);
  return mul(y, hp.stirlingRemainder(y, P), P);
}, 0n, ONE / 144n, 8, 64);

polynomial("lgamma", "lnGamma(y) / ((y - 1) (y - 2)) with x = y - 1.5, y in [1, 2)", (x) => {
  const y = x + rational(3, 2);
  return div(hp.lnGamma(y, P), mul(y - ONE, y - 2n * ONE, P), P);
}, -ONE / 2n, ONE / 2n, 25, 63, "signed");

const file = new URL("../f64_math.wgsl", import.meta.url);
const text = readFileSync(file, "utf8").replaceAll("\r\n", "\n");
const pattern = /(\/\/ BEGIN GENERATED[^\n]*\n)[\s\S]*?(\/\/ END GENERATED)/;
if (!pattern.test(text)) throw new Error("GENERATED markers not found in f64_math.wgsl");
writeFileSync(file, text.replace(pattern, (_, begin, end) => `${begin}\n${out.join("\n")}\n${end}`));
