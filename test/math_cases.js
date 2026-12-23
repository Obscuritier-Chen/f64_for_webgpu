// Reference values and inputs for f64_math.wgsl.
//
// `reference` returns either a double, when the result is exact by definition
// (special cases), or [n, e] standing for n * 2^e with 100 or more good bits.

import * as hp from "../tools/hp.js";
import { fromBits, toBits } from "./cases.js";

const { decompose, fromDouble, mul, div } = hp;
const exponent = (x) => { const [n, e] = decompose(x); return hp.bitLength(n) - 1 + e; };
const one = (P) => 1n << BigInt(P);
/** Precision that leaves about 160 significant bits in a value near x. */
const precision = (x) => 180 + Math.max(0, -exponent(x));

/** x = m * 2^k with m in [1, 2) as fixed point; ln(x) for any positive double. */
function lnDouble(x, P) {
  const [n, e] = decompose(x);
  const k = hp.bitLength(n) - 1;
  return hp.ln(n << BigInt(P - k), P) + BigInt(e + k) * hp.ln2(P);
}

/** exp of a fixed-point number as [n, e]; the caller bounds |x|. */
const expPair = (x, P) => {
  const [n, k] = hp.exp(x, P);
  return [n, k - P];
};
const tooLarge = (x, P) => (x > 2000n << BigInt(P) ? Infinity : x < -(2000n << BigInt(P)) ? 0 : null);
const ratio = (a, b) => {
  const shift = Math.max(0, 200 + hp.bitLength(b) - hp.bitLength(a));
  return [(a << BigInt(shift)) / b, -shift];
};

/** |x| = q * pi/2 + r, |r| <= pi/4; r with precision P. */
function reduce(x, P) {
  const [n, e] = decompose(Math.abs(x));
  const Q = P + 64 + Math.max(0, exponent(x)) + Math.max(0, -e);
  const half = hp.pi(Q + 1) >> 2n; // pi/2 at precision Q
  const v = n << BigInt(e + Q);
  const q = (v + half / 2n) / half;
  return [hp.rescale(v - q * half, Q, P), Number(q & 3n)];
}

function sincosDouble(x) {
  const P = 240 + Math.max(0, -exponent(x));
  const [r, q] = reduce(x, P);
  const [s, c] = hp.sincos(r, P);
  const [sin, cos] = [[s, c], [c, -s], [-s, -c], [-c, s]][q];
  return [x < 0 ? -sin : sin, cos, P];
}

function atan2Double(y, x) {
  const [ny, ey] = decompose(y);
  const [nx, ex] = decompose(x);
  const e = Math.min(ey, ex);
  const P = 200 + Math.abs(exponent(y) - exponent(x));
  return [hp.atan2(ny << BigInt(ey - e), nx << BigInt(ex - e), P), -P];
}

const sinPi = (x, P) => { // sin(pi x)
  let t = fromDouble(x, P) % (2n * one(P));
  if (t > one(P)) t -= 2n * one(P);
  if (t < -one(P)) t += 2n * one(P);
  return hp.sincos(mul(t > one(P) / 2n ? one(P) - t : t < -one(P) / 2n ? -one(P) - t : t, hp.pi(P), P), P)[0];
};

/** ln|Gamma(x)| for x not zero or a negative integer. */
function lnGammaDouble(x, P) {
  if (x > 0) return hp.lnGamma(fromDouble(x, P), P);
  const s = sinPi(x, P);
  return hp.ln(div(hp.pi(P), s < 0n ? -s : s, P), P) - hp.lnGamma(one(P) - fromDouble(x, P), P);
}
const isPole = (x) => x <= 0 && Number.isInteger(x);

const erfDouble = (x) => {
  const P = precision(x);
  const r = hp.erf(fromDouble(Math.abs(x), P), P);
  return [x < 0 ? -r : r, P];
};

/** Uses `special` for NaN, infinities, zeros and whatever `isSpecial` selects. */
const unary = (name, special, isSpecial, inputs, value, extra = {}) => ({
  name, inputs, wgsl: `f64_${name}(a)`, limit: 0.51, count: 24000,
  reference: (a) =>
    !Number.isFinite(a) || a === 0 || isSpecial(a) ? special(a) : value(a),
  ...extra,
});
const never = () => false;

function powSpecial(a, b) {
  if (b === 0 || a === 1) return 1;
  if (a === -1 && Math.abs(b) === Infinity) return 1;
  return Math.pow(a, b);
}

const factorial = Array.from({ length: 23 }, () => 1);
for (let i = 1; i < 23; i++) factorial[i] = factorial[i - 1] * i;

export const mathOperations = [
  unary("exp", Math.exp, never, "exponential", (a) => {
    const P = 220;
    const x = fromDouble(a, P);
    return tooLarge(x, P) ?? expPair(x, P);
  }),
  unary("exp2", (a) => Math.pow(2, a), never, "exponential", (a) => {
    const P = 220;
    const x = mul(fromDouble(a, P), hp.ln2(P), P);
    return tooLarge(x, P) ?? expPair(x, P);
  }),
  unary("exp10", (a) => Math.pow(10, a), never, "exponential", (a) => {
    const P = 220;
    const x = mul(fromDouble(a, P), hp.ln(10n << BigInt(P), P), P);
    return tooLarge(x, P) ?? expPair(x, P);
  }),
  unary("expm1", Math.expm1, never, "exponential", (a) => {
    if (a > 1000) return Infinity;
    if (a < -1000) return -1;
    const P = precision(a);
    return [hp.expFixed(fromDouble(a, P), P) - one(P), -P];
  }),
  unary("log", Math.log, (a) => a < 0, "logarithmic", (a) => [lnDouble(a, 260), -260]),
  unary("log2", Math.log2, (a) => a < 0, "logarithmic", (a) => ratio(lnDouble(a, 260), hp.ln2(260))),
  unary("log10", Math.log10, (a) => a < 0, "logarithmic",
    (a) => ratio(lnDouble(a, 260), hp.ln(10n << 260n, 260))),
  unary("log1p", Math.log1p, (a) => a <= -1, "small", (a) => {
    const P = precision(a) + 52;
    return [hp.ln(one(P) + fromDouble(a, P), P), -P];
  }),
  {
    name: "pow", inputs: "power", wgsl: "f64_pow(a, b)", limit: 0.51, count: 30000,
    reference: (a, b) => {
      if (!Number.isFinite(a) || !Number.isFinite(b) || a === 0 || b === 0 || (a < 0 && !Number.isInteger(b)) || Math.abs(a) === 1) {
        return powSpecial(a, b);
      }
      const P = 320;
      const negative = a < 0 && Math.abs(b % 2) === 1;
      const [n, e] = decompose(b);
      const x = lnDouble(Math.abs(a), P + 60) * n;
      const y = e >= 60 ? x << BigInt(e - 60) : x >> BigInt(60 - e);
      const limit = tooLarge(y, P);
      if (limit !== null) return negative ? -limit : limit;
      const [r, k] = expPair(y, P);
      return [negative ? -r : r, k];
    },
  },
  unary("cbrt", Math.cbrt, never, "cubes", (a) => {
    const P = 240;
    const [n, e] = expPair(lnDouble(Math.abs(a), P) / 3n, P);
    return [a < 0 ? -n : n, e];
  }),
  unary("inverse_sqrt", (a) => 1 / Math.sqrt(a), (a) => a < 0, "logarithmic", (a) => {
    const [n, e] = decompose(a);
    const [m, k] = e & 1 ? [n << 1n, e - 1] : [n, e];
    return [hp.sqrtInt((1n << 400n) / m), -200 - k / 2];
  }),
  {
    name: "hypot", inputs: "pair", wgsl: "f64_hypot(a, b)", limit: 0.51, count: 24000,
    reference: (a, b) => {
      if (!Number.isFinite(a) || !Number.isFinite(b) || a === 0 || b === 0) return Math.hypot(a, b);
      const [na, ea] = decompose(a);
      const [nb, eb] = decompose(b);
      const e = Math.min(ea, eb);
      const sum = (na * na << BigInt(2 * (ea - e))) + (nb * nb << BigInt(2 * (eb - e)));
      return [hp.sqrtInt(sum << 300n), e - 150];
    },
  },
  unary("sin", Math.sin, never, "angle", (a) => { const [s, , P] = sincosDouble(a); return [s, -P]; }),
  unary("cos", Math.cos, never, "angle", (a) => { const [, c, P] = sincosDouble(a); return [c, -P]; }),
  unary("tan", Math.tan, never, "angle", (a) => { const [s, c] = sincosDouble(a); return ratio(s, c); }),
  unary("sincos.sin", Math.sin, never, "angle",
    (a) => { const [s, , P] = sincosDouble(a); return [s, -P]; }, { wgsl: "f64_sincos(a).sin", count: 8000 }),
  unary("sincos.cos", Math.cos, never, "angle",
    (a) => { const [, c, P] = sincosDouble(a); return [c, -P]; }, { wgsl: "f64_sincos(a).cos", count: 8000 }),
  unary("asin", Math.asin, (a) => Math.abs(a) > 1, "unit", (a) => {
    const P = 2 * precision(a);
    const x = fromDouble(a, P);
    return [hp.atan2(x, hp.sqrt(one(P) - mul(x, x, P), P), P), -P];
  }),
  unary("acos", Math.acos, (a) => Math.abs(a) >= 1, "unit", (a) => {
    const P = 260;
    const x = fromDouble(a, P);
    return [hp.atan2(hp.sqrt(one(P) - mul(x, x, P), P), x, P), -P];
  }),
  unary("atan", Math.atan, never, "wide", (a) => atan2Double(a, 1)),
  {
    name: "atan2", inputs: "pair", wgsl: "f64_atan2(a, b)", limit: 0.51, count: 24000,
    reference: (a, b) =>
      !Number.isFinite(a) || !Number.isFinite(b) || a === 0 || b === 0 ? Math.atan2(a, b) : atan2Double(a, b),
  },
  ...["sinh", "cosh", "tanh"].map((name) =>
    unary(name, Math[name], never, "exponential", (a) => {
      if (Math.abs(a) > 1000) return Math[name](a);
      const P = precision(a);
      const up = hp.expFixed(fromDouble(a, P + 1500), P + 1500);
      const down = hp.expFixed(fromDouble(-a, P + 1500), P + 1500);
      if (name === "tanh") return [((up - down) << BigInt(P)) / (up + down), -P];
      return [name === "sinh" ? up - down : up + down, -(P + 1501)];
    }, { count: 8000 })),
  unary("asinh", Math.asinh, never, "wide", (a) => {
    const P = precision(a);
    const x = fromDouble(Math.abs(a), P);
    const r = hp.ln(x + hp.sqrt(mul(x, x, P) + one(P), P), P);
    return [a < 0 ? -r : r, -P];
  }),
  unary("acosh", Math.acosh, (a) => a <= 1, "aboveOne", (a) => {
    const P = 260;
    const x = fromDouble(a, P);
    return [hp.ln(x + hp.sqrt(mul(x, x, P) - one(P), P), P), -P];
  }),
  unary("atanh", Math.atanh, (a) => Math.abs(a) >= 1, "unit", (a) => {
    const P = precision(a) + 60;
    const x = fromDouble(a, P);
    return [hp.ln(div(one(P) + x, one(P) - x, P), P), -P - 1];
  }),
  unary("erf", (a) => (Number.isNaN(a) ? NaN : a === 0 ? a : Math.sign(a)), (a) => Math.abs(a) > 8, "error", (a) => {
    const [r, P] = erfDouble(a);
    return [r, -P];
  }, { count: 6000 }),
  unary("erfc", (a) => (Number.isNaN(a) ? NaN : 1 - Math.sign(a)), (a) => a > 30 || a < -8, "error", (a) => {
    const P = 200 + Math.ceil(1.5 * Math.max(0, a) ** 2) + Math.max(0, -exponent(a));
    const r = hp.erf(fromDouble(Math.abs(a), P), P);
    return [one(P) - (a < 0 ? -r : r), -P];
  }, { count: 5000, limit: 0.512 }), // about one in 10,000 is above 0.51
  unary("tgamma", (a) => (a === 0 ? 1 / a : a === Infinity ? Infinity : NaN), isPole, "gamma", (a) => {
    if (a > 0 && a < 24 && Number.isInteger(a)) return factorial[a - 1];
    if (a > 180) return Infinity;
    if (a < -200) return Math.floor(a) % 2 === 0 ? 0 : -0;
    const P = 200 + Math.max(0, -exponent(a));
    const [n, e] = expPair(lnGammaDouble(a, P), P);
    return [a < 0 && Math.floor(a) % 2 !== 0 ? -n : n, e];
  }, { count: 6000 }),
  // Relative accuracy is lost only around the irrational zeros below -2, so
  // for negative arguments the error is measured in ulps of max(|result|, 1).
  unary("lgamma", (a) => (Number.isNaN(a) ? NaN : a > 0 && a < 3 ? 0 : Infinity), (a) => isPole(a) || a === 1 || a === 2, "gammaLog", (a) => {
    const P = 220 + Math.max(0, -exponent(a));
    if (a > 1e6) {
      const x = fromDouble(a, P);
      const main = mul(x - one(P) / 2n, lnDouble(a, P), P) - x + hp.ln(2n * hp.pi(P), P) / 2n;
      return [main + hp.stirlingRemainder(x, P), -P];
    }
    return [lnGammaDouble(a, P), -P];
  }, { count: 6000, floor: (a) => (a < 0 ? 1 : 0), limit: 0.6 }),
];

// ---------------------------------------------------------------------------

/** Generators of the interesting argument ranges; each returns [a, b?] as bits. */
export function createMathGenerators(random) {
  const below = (n) => random() % n;
  const uniform = () => (random() * 2 ** 32 + random()) / 2 ** 64;
  const sign = () => (random() & 1 ? -1 : 1);
  const scaled = (lo, hi) => (1 + uniform()) * 2 ** (lo + below(hi - lo));
  const any = () => fromBits((BigInt(random()) << 32n) | BigInt(random()));
  const nudge = (x) => fromBits(toBits(x) + BigInt(below(5)) - 2n);
  const ulpsFrom = (x) => fromBits(toBits(x) + BigInt((random() >>> below(32)) * sign()));

  const one = {
    exponential: () => {
      switch (below(8)) {
        case 0: return sign() * scaled(-80, 0);
        case 1: return sign() * scaled(-8, 11);
        case 2: return sign() * below(1100);
        case 3: return -745 + uniform() * 40; // subnormal results of exp
        case 4: return nudge(sign() * below(2000) * Math.LN2 / 2 || 1);
        default: return sign() * uniform() * 30;
      }
    },
    logarithmic: () => {
      switch (below(6)) {
        case 0: return Math.abs(any());
        case 1: return ulpsFrom(1);
        case 2: return 1 + sign() * scaled(-30, -1);
        case 3: return nudge(below(3) ? 2 ** (below(100) - 50) : 10 ** below(23));
        case 4: return nudge(1 + below(256) / 128);
        default: return scaled(-10, 10);
      }
    },
    small: () => {
      const x = [() => sign() * scaled(-70, 0), () => scaled(-3, 60), () => -1 + scaled(-53, 0), () => nudge(sign() * 2 ** -7)][below(4)]();
      return x;
    },
    cubes: () => (below(3) ? any() : nudge(sign() * below(2 ** 17) ** 3 || 1)),
    angle: () => {
      switch (below(6)) {
        case 0: return any();
        case 1: return nudge(sign() * below(1 << 20) * (Math.PI / 4) || 1);
        case 2: return Math.round(uniform() * 2 ** 40) * (Math.PI / 2);
        case 3: return sign() * scaled(-40, 0);
        case 4: return sign() * scaled(0, 1000);
        default: return sign() * uniform() * 10;
      }
    },
    unit: () => {
      switch (below(5)) {
        case 0: return sign() * scaled(-60, 0);
        case 1: return sign() * (1 - scaled(-54, -1));
        case 2: return nudge(sign() * (below(16) + 1) / 16);
        default: return sign() * uniform();
      }
    },
    wide: () => {
      switch (below(5)) {
        case 0: return sign() * scaled(-60, 0);
        case 1: return sign() * scaled(0, 80);
        case 2: return nudge(sign() * (below(16) + 1) / 8);
        case 3: return any();
        default: return sign() * uniform() * 4;
      }
    },
    aboveOne: () => [() => 1 + scaled(-52, 0), () => scaled(0, 60), () => Math.abs(any()), () => 1 + uniform() * 3][below(4)](),
    error: () => {
      switch (below(6)) {
        case 0: return sign() * scaled(-60, 0);
        case 1: return nudge(sign());
        case 2: return sign() * uniform() * 28; // slow reference
        default: return sign() * uniform() * 6;
      }
    },
    gamma: () => {
      switch (below(6)) {
        case 0: return sign() * scaled(-60, 0);
        case 1: return uniform() * 172;
        case 2: return -uniform() * 185;
        case 3: return nudge(below(173) + 1);
        case 4: return sign() * (below(180) + 1) + sign() * scaled(-40, -1);
        default: return uniform() * 16;
      }
    },
    gammaLog: () => {
      switch (below(8)) {
        case 0: return sign() * scaled(-60, 0);
        case 1: return 1 + below(2) + sign() * scaled(-50, -1);
        case 2: return scaled(0, 60);
        case 3: return -uniform() * 60;
        case 4: return 250 + uniform() * 12;
        default: return uniform() * 14;
      }
    },
  };
  const pair = () => {
    const a = below(4) ? sign() * scaled(-30, 30) : any();
    const e = below(3) ? scaled(-8, 8) : scaled(-70, 70);
    if (below(8) === 0) return [sign() * below(100), sign() * below(100)];
    return [a, sign() * e * a];
  };
  const power = () => {
    switch (below(6)) {
      case 0: return [sign() * below(200), below(60) - 20];
      case 1: { // result close to the overflow or underflow threshold
        const a = scaled(-20, 20);
        return [a, (sign() * (1000 + uniform() * 80)) / Math.log2(a)];
      }
      case 2: { const a = 1 + sign() * scaled(-40, -2); return [a, (uniform() * 2000 - 1000) / Math.log2(a)]; }
      case 3: return [scaled(-10, 10), [0.5, -0.5, 1 / 3, 2, 3, 1.5][below(6)]];
      case 4: return [any(), any()];
      default: return [scaled(-10, 10), sign() * scaled(-5, 5)];
    }
  };
  const wrap = (f) => () => [toBits(f())];
  const wrapPair = (f) => () => f().map(toBits);
  return {
    ...Object.fromEntries(Object.entries(one).map(([k, f]) => [k, wrap(f)])),
    pair: wrapPair(pair),
    power: wrapPair(power),
  };
}
