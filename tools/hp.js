// High-precision real arithmetic on BigInt fixed-point numbers.
//
// A value v at precision P is the integer round(v * 2^P). This is used to
// generate the constants in f64_math.wgsl and as the reference in the tests.

const abs = (x) => (x < 0n ? -x : x);
export const mul = (a, b, P) => (a * b) >> BigInt(P);
export const div = (a, b, P) => (a << BigInt(P)) / b;
export const bitLength = (x) => (x === 0n ? 0 : abs(x).toString(16).length * 4 - Math.clz32(parseInt(abs(x).toString(16)[0], 16)) + 28);

/** Changes the precision of a fixed-point number. */
export const rescale = (x, from, to) =>
  to >= from ? x << BigInt(to - from) : x >> BigInt(from - to);

const scratch = new DataView(new ArrayBuffer(8));

/** Finite double as [n, e] with x = n * 2^e exactly. */
export function decompose(x) {
  scratch.setFloat64(0, x);
  const bits = scratch.getBigUint64(0);
  const e = Number((bits >> 52n) & 0x7ffn);
  const m = bits & 0xfffffffffffffn;
  const n = e === 0 ? m : m | (1n << 52n);
  return [bits >> 63n ? -n : n, Math.max(e, 1) - 1075];
}

/** Double to fixed point; exact when P >= 1074, else truncated. */
export function fromDouble(x, P) {
  const [n, e] = decompose(x);
  return e + P >= 0 ? n << BigInt(e + P) : n >> BigInt(-(e + P));
}

/** Fixed point to the nearest double (approximately; used for Newton seeds). */
export function toDouble(x, P) {
  const drop = Math.max(0, bitLength(x) - 64);
  const m = Number(x >> BigInt(drop));
  const e = drop - P;
  return e < -1000 ? m * 2 ** -1000 * 2 ** (e + 1000) : m * 2 ** e;
}

export function sqrtInt(n) {
  if (n < 2n) return n;
  let x = 1n << BigInt((bitLength(n) + 1) >> 1);
  for (;;) {
    const y = (x + n / x) >> 1n;
    if (y >= x) return x;
    x = y;
  }
}
export const sqrt = (x, P) => sqrtInt(x << BigInt(P));

function cachedConstant(compute) {
  let best = -1;
  let value = 0n;
  const views = new Map();
  return (P) => {
    if (views.has(P)) return views.get(P);
    if (P > best) {
      best = P + 64;
      value = compute(best);
    }
    const v = rescale(value, best, P);
    views.set(P, v);
    return v;
  };
}

// Machin: pi = 16 atan(1/5) - 4 atan(1/239)
export const pi = cachedConstant((P) => {
  const W = P + 32;
  const atanInverse = (k) => {
    let term = (1n << BigInt(W)) / k;
    let sum = 0n;
    for (let n = 1n; term !== 0n; n += 2n) {
      sum += n & 2n ? -term / n : term / n;
      term /= k * k;
    }
    return sum;
  };
  return rescale(16n * atanInverse(5n) - 4n * atanInverse(239n), W, P);
});

// ln 2 = 2 atanh(1/3)
export const ln2 = cachedConstant((P) => {
  const W = P + 32;
  let term = (2n << BigInt(W)) / 3n;
  let sum = 0n;
  for (let n = 1n; term !== 0n; n += 2n) {
    sum += term / n;
    term /= 9n;
  }
  return rescale(sum, W, P);
});

/** exp(x) for |x| up to about 1. */
function expSmall(x, P) {
  const halvings = 12;
  const W = P + 40;
  const r = rescale(x, P, W) >> BigInt(halvings);
  let term = 1n << BigInt(W);
  let sum = term;
  for (let n = 1n; ; n++) {
    term = mul(term, r, W) / n;
    if (term === 0n || term === -1n) break;
    sum += term;
  }
  for (let i = 0; i < halvings; i++) sum = mul(sum, sum, W);
  return rescale(sum, W, P);
}

/** exp(x) as [n, k] with value n * 2^(k - P) and n / 2^P in [0.7, 1.5]. */
export function exp(x, P) {
  const L = ln2(P);
  const k = (x + (L >> 1n)) / L - (x + (L >> 1n) < 0n ? 1n : 0n);
  // k is at most a few thousand here, so guard bits in ln2 cover k * error.
  const r = rescale(rescale(x, P, P + 24) - k * ln2(P + 24), P + 24, P);
  return [expSmall(r, P), Number(k)];
}

/** exp(x) as an ordinary fixed-point number. */
export function expFixed(x, P) {
  const [n, k] = exp(x, P);
  return k >= 0 ? n << BigInt(k) : n >> BigInt(-k);
}

/** ln(x) for x > 0. */
export function ln(x, P) {
  const k = bitLength(x) - P;
  const W = P + 24;
  const m = k >= 0 ? rescale(x, P, W) >> BigInt(k) : rescale(x, P, W) << BigInt(-k);
  let y = fromDouble(Math.log(toDouble(m, W)), W);
  // y += 2 (m - e^y) / (m + e^y) triples the number of correct bits.
  for (let bits = 48; bits < W; bits *= 3) {
    const e = expSmall(y, W);
    y += div(2n * (m - e), m + e, W);
  }
  return rescale(y + BigInt(k) * ln2(W), W, P);
}

/** [sin x, cos x] for |x| up to about 2. */
export function sincos(x, P) {
  const halvings = 6;
  const W = P + 40;
  const r = rescale(x, P, W) >> BigInt(halvings);
  const one = 1n << BigInt(W);
  // Track 1 - cos to avoid losing bits when doubling the angle.
  const r2 = mul(r, r, W);
  let term = r;
  let s = r;
  for (let n = 2n; term !== 0n && term !== -1n; n += 2n) {
    term = -mul(term, r2, W) / (n * (n + 1n));
    s += term;
  }
  let v = 0n;
  term = one;
  for (let n = 1n; term !== 0n && term !== -1n; n += 2n) {
    term = -mul(term, r2, W) / (n * (n + 1n));
    v -= term;
  }
  for (let i = 0; i < halvings; i++) {
    s = 2n * mul(s, one - v, W);
    v = 2n * mul(v, 2n * one - v, W);
  }
  return [rescale(s, W, P), rescale(one - v, W, P)];
}

/** atan2(y, x) for (y, x) != (0, 0); the two may share any common scale. */
export function atan2(y, x, P) {
  // Bring the larger one to about 1 so that P fraction bits are meaningful.
  const shift = P + 8 - Math.max(bitLength(x), bitLength(y));
  const scale = (v) => (shift >= 0 ? v << BigInt(shift) : v >> BigInt(-shift));
  const X = scale(x);
  const Y = scale(y);
  const angle = fromDouble(Math.atan2(toDouble(Y, P), toDouble(X, P)), P);
  const [s, c] = sincos(angle > pi(P) / 2n ? pi(P) - angle : angle < -pi(P) / 2n ? -pi(P) - angle : angle, P);
  const cosine = abs(angle) > pi(P) / 2n ? -c : c;
  // Rotate by -angle; what remains is below 2^-50.
  const t = div(mul(Y, cosine, P) - mul(X, s, P), mul(X, cosine, P) + mul(Y, s, P), P);
  const t2 = mul(t, t, P);
  let sum = 0n;
  let term = t;
  for (let n = 1n; term !== 0n && term !== -1n; n += 2n) {
    sum += term / n;
    term = -mul(term, t2, P);
  }
  return angle + sum;
}

/** erf(x) for x >= 0 by its Taylor series; cost grows with x^2. */
export function erf(x, P) {
  // Terms reach e^(x^2), so carry that many extra bits.
  const magnitude = toDouble(x, P);
  const W = P + 32 + Math.ceil(magnitude * magnitude * 3);
  const X = rescale(x, P, W);
  const x2 = mul(X, X, W);
  let term = X;
  let sum = 0n;
  for (let n = 0n; term !== 0n && term !== -1n; ) {
    sum += term / (2n * n + 1n);
    n++;
    term = -mul(term, x2, W) / n;
  }
  return rescale(div(2n * sum, sqrt(pi(W), W), W), W, P);
}

// Bernoulli numbers B_2, B_4, ... as [numerator, denominator]
const bernoulli = (() => {
  const count = 60;
  const gcd = (a, b) => (b ? gcd(b, a % b) : abs(a));
  const B = [[1n, 1n], [-1n, 2n]];
  for (let m = 2; m <= 2 * count; m++) {
    if (m & 1) { B.push([0n, 1n]); continue; }
    let num = 0n, den = 1n, binomial = 1n;
    for (let k = 0; k < m; k++) {
      const [a, b] = B[k];
      num = num * b + binomial * a * den;
      den *= b;
      const g = gcd(num, den);
      num /= g; den /= g;
      binomial = (binomial * BigInt(m + 1 - k)) / BigInt(k + 1);
    }
    num = -num; den *= BigInt(m + 1);
    const g = gcd(num, den);
    B.push([num / g, den / g]);
  }
  return Array.from({ length: count }, (_, i) => B[2 * i + 2]);
})();

/** Stirling remainder: lnGamma(x) - ((x - 1/2) ln x - x + ln(2 pi) / 2), x >= 40. */
function stirlingTail(x, P) {
  const inverse = div(1n << BigInt(P), x, P);
  const inverse2 = mul(inverse, inverse, P);
  let power = inverse;
  let sum = 0n;
  for (let k = 1; k <= bernoulli.length; k++) {
    const [num, den] = bernoulli[k - 1];
    const term = (power * num) / (den * BigInt(2 * k * (2 * k - 1)));
    if (term === 0n) break;
    sum += term;
    power = mul(power, inverse2, P);
  }
  return sum;
}

/** lnGamma(x) for x > 0. Accurate to about 2^-200. */
export function lnGamma(x, P) {
  const one = 1n << BigInt(P);
  let y = x;
  let product = one;
  while (y < 45n * one) {
    product = mul(product, y, P);
    y += one;
  }
  const half = one >> 1n;
  const main = mul(y - half, ln(y, P), P) - y + ln(2n * pi(P), P) / 2n;
  return main + stirlingTail(y, P) - (product === one ? 0n : ln(product, P));
}

/** lnGamma(x) - ((x - 1/2) ln x - x + ln(2 pi) / 2) for x > 0. */
export function stirlingRemainder(x, P) {
  if (x >= 45n << BigInt(P)) return stirlingTail(x, P);
  const main = mul(x - (1n << BigInt(P - 1)), ln(x, P), P) - x + ln(2n * pi(P), P) / 2n;
  return lnGamma(x, P) - main;
}
