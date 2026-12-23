// Test inputs and CPU reference results.

import { bitLength, decompose } from "../tools/hp.js";

const f64 = new Float64Array(1);
const u64 = new BigUint64Array(f64.buffer);
const f32 = new Float32Array(1);
const u32of32 = new Uint32Array(f32.buffer);

export const toBits = (x) => ((f64[0] = x), u64[0]);
export const fromBits = (b) => ((u64[0] = b), f64[0]);
const f32Bits = (x) => ((f32[0] = x), u32of32[0]);
const f32FromBits = (b) => ((u32of32[0] = b), f32[0]);

const CANONICAL_NAN = 0x7ff8000000000000n;
const resultBits = (x) => (Number.isNaN(x) ? CANONICAL_NAN : toBits(x));

// ---------------------------------------------------------------------------
// Reference implementations of what JavaScript does not have natively
// ---------------------------------------------------------------------------

function roundEven(x) {
  const a = Math.abs(x);
  if (!(a < 2 ** 52)) return x;
  const r = a + 2 ** 52 - 2 ** 52; // rounds to even in hardware
  return x < 0 || Object.is(x, -0) ? -r : r;
}

/** n * 2^e (n != 0) correctly rounded to a double. */
export function roundExact(n, e) {
  const negative = n < 0n;
  if (negative) n = -n;
  const length = bitLength(n);
  // Unit in the last place of the result, limited by the subnormal range.
  const ulp = Math.max(length + e - 53, -1074);
  let q;
  if (ulp <= e) {
    q = n << BigInt(e - ulp);
  } else {
    const drop = BigInt(ulp - e);
    q = n >> drop;
    const rest = n - (q << drop);
    const half = 1n << (drop - 1n);
    if (rest > half || (rest === half && q & 1n)) q += 1n;
  }
  let r = Number(q); // exact: q <= 2^53
  // Scale in two exact steps so that 2^ulp itself cannot over- or underflow.
  if (ulp > 971) r = Infinity;
  else r = ulp < -1000 ? r * 2 ** -74 * 2 ** (ulp + 74) : r * 2 ** ulp;
  return negative ? -r : r;
}

export function fma(a, b, c) {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return a * b + c;
  if (!Number.isFinite(c)) return c;
  if (a === 0 || b === 0) return a * b + c;
  const [na, ea] = decompose(a);
  const [nb, eb] = decompose(b);
  const [nc, ec] = decompose(c);
  const ep = ea + eb;
  const e = Math.min(ep, ec);
  const n = ((na * nb) << BigInt(ep - e)) + (nc << BigInt(ec - e));
  if (n === 0n) return 0; // the product is nonzero, so this is x - x
  return roundExact(n, e);
}

/** a * b + c * d, rounded once. */
export function sumOfProducts(a, b, c, d) {
  const finite = [a, b, c, d].map(Number.isFinite);
  if (!finite.every(Boolean)) return (finite[0] && finite[1] ? 0 : a * b) + (finite[2] && finite[3] ? 0 : c * d);
  const zero = a === 0 || b === 0 ? a * b : null;
  const other = c === 0 || d === 0 ? c * d : null;
  if (zero !== null) return other !== null ? zero + other : c * d;
  if (other !== null) return a * b;
  const [[na, ea], [nb, eb], [nc, ec], [nd, ed]] = [a, b, c, d].map(decompose);
  const e = Math.min(ea + eb, ec + ed);
  const n = ((na * nb) << BigInt(ea + eb - e)) + ((nc * nd) << BigInt(ec + ed - e));
  return n === 0n ? 0 : roundExact(n, e);
}

const clampTrunc = (x, lo, hi) =>
  Number.isNaN(x) ? 0 : Math.min(hi, Math.max(lo, Math.trunc(x)));

const flags = (...bools) => BigInt(bools.reduce((acc, b, i) => acc | (b ? 1 << i : 0), 0));

// ---------------------------------------------------------------------------
// Operations: WGSL expression of (a, b, c) giving vec2<u32>, and the expected
// 64 result bits. `inputs` names the generator below.
// ---------------------------------------------------------------------------

const unary = (name, fn) => ({
  name, inputs: "unary", wgsl: `f64_${name}(a)`, expect: (a) => resultBits(fn(a)),
});
const binary = (name, inputs, fn) => ({
  name, inputs, wgsl: `f64_${name}(a, b)`, expect: (a, b) => resultBits(fn(a, b)),
});
const low32 = (x) => BigInt(x >>> 0);
const low32Of = (bits) => Number(bits & 0xffffffffn);
const SIGN = 1n << 63n;

export const operations = [
  binary("add", "additive", (a, b) => a + b),
  binary("sub", "additive", (a, b) => a - b),
  binary("mul", "multiplicative", (a, b) => a * b),
  binary("div", "quotient", (a, b) => a / b),
  { ...unary("sqrt", Math.sqrt), inputs: "squares" },
  {
    name: "fma", inputs: "fused", wgsl: "f64_fma(a, b, c)",
    expect: (a, b, c) => resultBits(fma(a, b, c)),
  },
  { // a * b - c * b', with b' a neighbour of b so that the products often cancel
    name: "diff_of_products", inputs: "fused",
    wgsl: "f64_diff_of_products(a, b, c, vec2<u32>(b.x ^ (c.x & 1u), b.y))",
    expect: (a, b, c, bits) => resultBits(sumOfProducts(a, b, -c, fromBits(bits[1] ^ (bits[2] & 1n)))),
  },
  {
    name: "sum_of_products", inputs: "fused", wgsl: "f64_sum_of_products(a, b, b, vec2<u32>(a.x ^ 1u, a.y ^ 0x80000000u))",
    expect: (a, b, c, bits) => resultBits(sumOfProducts(a, b, b, fromBits(bits[0] ^ 1n ^ SIGN))),
  },
  binary("min", "additive", Math.min),
  binary("max", "additive", Math.max),
  {
    name: "compare", inputs: "additive",
    wgsl: `vec2<u32>(
      u32(f64_eq(a, b)) | (u32(f64_ne(a, b)) << 1u) | (u32(f64_lt(a, b)) << 2u) |
      (u32(f64_le(a, b)) << 3u) | (u32(f64_gt(a, b)) << 4u) | (u32(f64_ge(a, b)) << 5u), 0u)`,
    expect: (a, b) => flags(a === b, a !== b, a < b, a <= b, a > b, a >= b),
  },
  {
    name: "classify", inputs: "unary",
    wgsl: `vec2<u32>(u32(f64_is_nan(a)) | (u32(f64_is_inf(a)) << 1u) |
      (u32(f64_is_finite(a)) << 2u) | (u32(f64_is_zero(a)) << 3u), 0u)`,
    expect: (a) =>
      flags(Number.isNaN(a), Math.abs(a) === Infinity, Number.isFinite(a), a === 0),
  },
  { name: "neg", inputs: "unary", wgsl: "f64_neg(a)", expect: (a, b, c, bits) => bits[0] ^ SIGN },
  { name: "abs", inputs: "unary", wgsl: "f64_abs(a)", expect: (a, b, c, bits) => bits[0] & ~SIGN },
  {
    name: "copysign", inputs: "additive", wgsl: "f64_copysign(a, b)",
    expect: (a, b, c, bits) => (bits[0] & ~SIGN) | (bits[1] & SIGN),
  },
  unary("trunc", Math.trunc),
  unary("floor", Math.floor),
  unary("ceil", Math.ceil),
  unary("round", roundEven),
  {
    name: "from_u32", inputs: "words", wgsl: "f64_from_u32(a.x)",
    expect: (a, b, c, bits) => toBits(low32Of(bits[0])),
  },
  {
    name: "from_i32", inputs: "words", wgsl: "f64_from_i32(bitcast<i32>(a.x))",
    expect: (a, b, c, bits) => toBits(low32Of(bits[0]) | 0),
  },
  {
    name: "from_f32_bits", inputs: "words", wgsl: "f64_from_f32_bits(a.x)",
    expect: (a, b, c, bits) => resultBits(f32FromBits(low32Of(bits[0]))),
  },
  {
    name: "to_f32_bits", inputs: "single", wgsl: "vec2<u32>(f64_to_f32_bits(a), 0u)",
    expect: (a) => low32(Number.isNaN(a) ? 0x7fc00000 : f32Bits(Math.fround(a))),
  },
  {
    name: "to_u32", inputs: "integer", wgsl: "vec2<u32>(f64_to_u32(a), 0u)",
    expect: (a) => low32(clampTrunc(a, 0, 0xffffffff)),
  },
  {
    name: "to_i32", inputs: "integer", wgsl: "vec2<u32>(bitcast<u32>(f64_to_i32(a)), 0u)",
    expect: (a) => low32(clampTrunc(a, -0x80000000, 0x7fffffff)),
  },
  binary("rem", "quotient", (a, b) => a % b),
  {
    name: "ldexp", inputs: "additive", wgsl: "f64_ldexp(a, bitcast<i32>(b.x) >> (b.y & 31u))",
    expect: (a, b, c, bits) => {
      const n = (low32Of(bits[1]) | 0) >> Number((bits[1] >> 32n) & 31n);
      if (!Number.isFinite(a) || a === 0) return resultBits(a);
      const [m, e] = decompose(a);
      return resultBits(roundExact(m, e + Math.max(-5000, Math.min(5000, n))));
    },
  },
  {
    // fract * 2^exp gives back a, and |fract| is in [0.5, 1)
    name: "frexp", inputs: "unary",
    wgsl: `f64_ldexp(f64_frexp(a).fract, f64_frexp(a).exp) ^
      vec2<u32>(select(1u, 0u, !f64_is_finite(a) || f64_is_zero(a) ||
        (f64_le(vec2<u32>(0u, 0x3FE00000u), f64_abs(f64_frexp(a).fract)) && f64_lt(f64_abs(f64_frexp(a).fract), F64_ONE))), 0u)`,
    expect: (a) => resultBits(a),
  },
  { ...unary("modf", (a) => (Number.isNaN(a) ? NaN : Math.abs(a) === Infinity ? (a > 0 ? 0 : -0) : a % 1)), wgsl: "f64_modf(a).fract" },
  { ...unary("modf", Math.trunc), name: "modf.whole", wgsl: "f64_modf(a).whole" },
  unary("fract", (a) => a - Math.floor(a)),
  unary("sign", Math.sign),
  { ...unary("saturate", (a) => jsClamp(a, 0, 1)) },
  unary("degrees", (a) => a * (180 / Math.PI)),
  unary("radians", (a) => a * (Math.PI / 180)),
  binary("step", "additive", (a, b) => (a <= b ? 1 : 0)),
  {
    name: "clamp", inputs: "fused", wgsl: "f64_clamp(a, b, c)",
    expect: (a, b, c) => resultBits(jsClamp(a, b, c)),
  },
  {
    name: "mix", inputs: "fused", wgsl: "f64_mix(a, b, c)",
    expect: (a, b, c) => resultBits(a * (1 - c) + b * c),
  },
  {
    name: "smoothstep", inputs: "fused", wgsl: "f64_smoothstep(a, b, c)",
    expect: (a, b, c) => {
      const t = jsClamp((c - a) / (b - a), 0, 1);
      return resultBits(t * t * (3 - (t + t)));
    },
  },
  {
    name: "from_u64", inputs: "wide_words", wgsl: "f64_from_u64(a)",
    expect: (a, b, c, bits) => toBits(Number(bits[0])),
  },
  {
    name: "from_i64", inputs: "wide_words", wgsl: "f64_from_i64(a)",
    expect: (a, b, c, bits) => toBits(Number(BigInt.asIntN(64, bits[0]))),
  },
  {
    name: "to_u64", inputs: "integer", wgsl: "f64_to_u64(a)",
    expect: (a) => (Number.isNaN(a) || a < 1 ? 0n : a >= 2 ** 64 ? 2n ** 64n - 1n : BigInt(Math.trunc(a))),
  },
  {
    name: "to_i64", inputs: "integer", wgsl: "f64_to_i64(a)",
    expect: (a) => BigInt.asUintN(64, Number.isNaN(a) ? 0n : a >= 2 ** 63 ? 2n ** 63n - 1n
      : a <= -(2 ** 63) ? -(2n ** 63n) : BigInt(Math.trunc(a))),
  },
];

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

/** xoshiro128**, seeded, so that failures can be reproduced. */
export function createRandom(seed) {
  const s = new Uint32Array(4);
  for (let i = 0; i < 4; i++) {
    seed = (seed + 0x9e3779b9) | 0;
    let z = seed;
    z = Math.imul(z ^ (z >>> 16), 0x21f0aaad);
    z = Math.imul(z ^ (z >>> 15), 0x735a2d97);
    s[i] = z ^ (z >>> 15);
  }
  return () => {
    const x = Math.imul(s[1], 5);
    const result = Math.imul((x << 7) | (x >>> 25), 9) >>> 0;
    const t = s[1] << 9;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = (s[3] << 11) | (s[3] >>> 21);
    return result;
  };
}

const MANTISSA = (1n << 52n) - 1n;

const positiveSpecials = [
  0x0000000000000000n, 0x0000000000000001n, 0x0000000000000002n, 0x0000000000000003n,
  0x00000000ffffffffn, 0x0000000100000000n, 0x0008000000000000n, 0x000fffffffffffffn,
  0x0010000000000000n, 0x0010000000000001n, 0x001fffffffffffffn, 0x0020000000000000n,
  0x3690000000000000n, 0x36a0000000000000n, 0x380fffffffffffffn, 0x3810000000000000n, // f32 limits
  0x3ca0000000000000n, 0x3cb0000000000000n, 0x3fdfffffffffffffn, 0x3fe0000000000000n,
  0x3fe0000000000001n, 0x3fefffffffffffffn, 0x3ff0000000000000n, 0x3ff0000000000001n,
  0x3ff8000000000000n, 0x4000000000000000n, 0x4004000000000000n, 0x4008000000000000n,
  0x41dfffffffc00000n, 0x41dfffffffffffffn, 0x41e0000000000000n, 0x41e0000000200000n, // 2^31
  0x41efffffffe00000n, 0x41efffffffffffffn, 0x41f0000000000000n, // 2^32
  0x4320000000000001n, 0x432fffffffffffffn, 0x4330000000000000n, 0x4330000000000001n, // 2^52
  0x4340000000000000n, 0x47efffffe0000000n, 0x47efffffefffffffn, 0x47effffff0000000n, // f32 max
  0x7fdfffffffffffffn, 0x7fe0000000000000n, 0x7fefffffffffffffn,
  0x7ff0000000000000n, 0x7ff0000000000001n, 0x7ff8000000000000n, 0x7fffffffffffffffn,
];
const specials = positiveSpecials.flatMap((b) => [b, b | SIGN]);

function createGenerators(random) {
  const below = (n) => random() % n;
  const random64 = () => (BigInt(random()) << 32n) | BigInt(random());

  // Uniform mantissas almost never produce ties, long carries or exact results,
  // so half of them are short, or runs of ones and zeros.
  const mantissa = () => {
    switch (below(6)) {
      case 0: return (random64() << BigInt(below(52))) & MANTISSA;
      case 1: return (MANTISSA << BigInt(below(53))) & MANTISSA;
      case 2: return (random64() & MANTISSA) >> BigInt(below(53));
      default: return random64() & MANTISSA;
    }
  };
  const make = (exponent) => {
    const e = BigInt(Math.min(0x7fe, Math.max(0, exponent)));
    return (BigInt(random() & 1) << 63n) | (e << 52n) | mantissa();
  };
  const exponentOf = (bits) => Number((bits >> 52n) & 0x7ffn);
  const any = () => (below(64) === 0 ? specials[below(specials.length)] : make(below(0x7ff)));
  const nearby = (bits, spread) => make(exponentOf(bits) + below(2 * spread + 1) - spread);
  // Exponent whose combination with another lands near `target`.
  const around = (target) => target + below(130) - 65;

  return {
    unary: () => [below(2) ? any() : make(1023 + below(60) - 4)],
    words: () => [below(4) ? BigInt(random()) : BigInt(random() >>> below(32))],
    single: () => [below(4) ? make(870 + below(290)) : any()],
    integer: () => [below(4) ? make(1020 + below(70)) : any()],
    wide_words: () => [random64() >> BigInt(below(2) ? 0 : below(64))],
    squares: () => {
      if (below(4)) return [any() & ~SIGN];
      const r = Number(random64() >> BigInt(38 + below(20)));
      return [toBits(r * r) + BigInt(below(3)) - (r ? 1n : 0n)];
    },
    additive: () => {
      const a = any();
      switch (below(8)) {
        case 0: return [a, any()];
        case 1: return [a, a ^ (BigInt(below(2)) << 63n)];
        case 2: return [a, (a ^ SIGN) ^ BigInt(random() >>> below(32))];
        case 3: { const s = make(below(4)); return [s, make(below(4))]; }
        default: return [a, nearby(a, 56)];
      }
    },
    multiplicative: () => {
      const a = any();
      switch (below(4)) {
        case 0: return [a, any()];
        case 1: return [a, make(around(1023) - exponentOf(a))]; // underflow
        case 2: return [a, make(around(3069) - exponentOf(a))]; // overflow
        default: { const x = make(1023 + below(200) - 100); return [x, nearby(x, 100)]; }
      }
    },
    quotient: () => {
      const a = any();
      switch (below(5)) {
        case 0: return [a, any()];
        case 1: return [a, make(exponentOf(a) + around(1023))]; // underflow
        case 2: return [a, make(exponentOf(a) - around(1023))]; // overflow
        case 3: { // exact, or one ulp away from it
          const x = fromBits(make(1023) & ~0x7ffffffn);
          const y = fromBits(make(1023) & ~0x3ffffffn);
          return [toBits(x * y) + BigInt(below(3)) - 1n, toBits(y)];
        }
        default: return [a, nearby(a, 100)];
      }
    },
    fused: () => {
      let a = any();
      let b = any();
      if (below(3)) {
        a = make(1023 + below(100) - 50);
        b = make(1023 + below(100) - 50);
      } else if (below(2)) {
        b = make((below(2) ? around(1023) : around(3069)) - exponentOf(a));
      }
      const p = toBits(fromBits(a) * fromBits(b));
      switch (below(6)) {
        case 0: return [a, b, any()];
        case 1: return [a, b, p ^ SIGN]; // leaves only the product's rounding error
        case 2: return [a, b, (p ^ SIGN) ^ BigInt(random() >>> below(32))];
        case 3: return [a, b, make(below(3))];
        default: return [a, b, nearby(p, 120)];
      }
    },
  };
}

const jsClamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);

const arity = {
  unary: 1, words: 1, wide_words: 1, single: 1, integer: 1, squares: 1,
  additive: 2, multiplicative: 2, quotient: 2, fused: 3,
};

/** Fills a, b, c (BigUint64Array): combinations of special values, then random. */
export function fillInputs(kind, random, round, a, b, c, generators = createGenerators(random)) {
  const generate = generators[kind];
  const n = arity[kind] ?? (kind === "pair" || kind === "power" ? 2 : 1);
  // All special pairs fit in one round; special triples are spread over rounds.
  const S = specials.length;
  const total = S ** n;
  const start = round * a.length;
  const count = Math.max(0, Math.min(a.length, total - start));
  for (let i = 0; i < a.length; i++) {
    if (i < count) {
      const k = start + i;
      a[i] = specials[k % S];
      b[i] = n > 1 ? specials[Math.floor(k / S) % S] : 0n;
      c[i] = n > 2 ? specials[Math.floor(k / S / S)] : 0n;
    } else {
      const v = generate();
      a[i] = v[0];
      b[i] = v[1] ?? 0n;
      c[i] = v[2] ?? 0n;
    }
  }
}
