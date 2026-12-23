// f64.wgsl - IEEE 754 binary64 emulated with u32 integer arithmetic.
//
// Every operation is integer-only (sqrt uses an f32 seed that is then corrected
// exactly), so results do not depend on the driver's floating-point behaviour.
//
//   * Rounding: to nearest, ties to even. Subnormals, infinities and signed
//     zeros are fully supported.
//   * NaN: every operation that yields NaN returns the canonical quiet NaN
//     0x7FF8000000000000; payloads are not propagated. Exceptions are neg, abs
//     and copysign, which only touch the sign bit, as in IEEE 754.
//   * Layout: x = low word, y = high word, which is exactly how a little-endian
//     Float64Array looks when it is bound as array<vec2<u32>>.
//
// Names starting with f64i_ are internal.

alias F64 = vec2<u32>;

const F64_ZERO = vec2<u32>(0u, 0u);
const F64_ONE = vec2<u32>(0u, 0x3FF00000u);
const F64_INF = vec2<u32>(0u, 0x7FF00000u);
const F64_NAN = vec2<u32>(0u, 0x7FF80000u);
const F64_MAX = vec2<u32>(0xFFFFFFFFu, 0x7FEFFFFFu);
const F64_MIN_POSITIVE = vec2<u32>(0u, 0x00100000u); // smallest normal
const F64_EPSILON = vec2<u32>(0u, 0x3CB00000u); // 2^-52
const F64_PI = vec2<u32>(0x54442D18u, 0x400921FBu);
const F64_E = vec2<u32>(0x8B145769u, 0x4005BF0Au);

// ---------------------------------------------------------------------------
// Internal: 64-bit and 128-bit integers, least significant word first
//
// WGSL takes shift amounts modulo 32, so "x << (32 - n)" is wrong for n == 0.
// It is written as "(x << 1) << (31 - n)" throughout.
// ---------------------------------------------------------------------------

fn f64i_lt64(a: vec2<u32>, b: vec2<u32>) -> bool {
  return a.y < b.y || (a.y == b.y && a.x < b.x);
}

fn f64i_add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = a.x + b.x;
  return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

fn f64i_sub64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

fn f64i_clz64(a: vec2<u32>) -> u32 {
  return select(countLeadingZeros(a.y), 32u + countLeadingZeros(a.x), a.y == 0u);
}

// n must be in 0..63.
fn f64i_shl64(a: vec2<u32>, n: u32) -> vec2<u32> {
  let s = n & 31u;
  if (n >= 32u) {
    return vec2<u32>(0u, a.x << s);
  }
  return vec2<u32>(a.x << s, (a.y << s) | ((a.x >> 1u) >> (31u - s)));
}

// Right shift by any amount; bits shifted out are ORed into bit 0 ("sticky").
fn f64i_shr_jam64(a: vec2<u32>, n: u32) -> vec2<u32> {
  let s = n & 31u;
  if (n < 32u) {
    let lost = (a.x << 1u) << (31u - s);
    let lo = (a.x >> s) | ((a.y << 1u) << (31u - s));
    return vec2<u32>(lo | select(0u, 1u, lost != 0u), a.y >> s);
  }
  if (n < 64u) {
    let lost = a.x | ((a.y << 1u) << (31u - s));
    return vec2<u32>((a.y >> s) | select(0u, 1u, lost != 0u), 0u);
  }
  return vec2<u32>(select(0u, 1u, (a.x | a.y) != 0u), 0u);
}

// 32 x 32 -> 64.
fn f64i_mul32(a: u32, b: u32) -> vec2<u32> {
  let al = a & 0xFFFFu;
  let ah = a >> 16u;
  let bl = b & 0xFFFFu;
  let bh = b >> 16u;
  let lh = al * bh;
  let hl = ah * bl;
  let mid = ((al * bl) >> 16u) + (lh & 0xFFFFu) + (hl & 0xFFFFu);
  return vec2<u32>(a * b, ah * bh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u));
}

// a * d modulo 2^64, for d < 2^16.
fn f64i_mul64_small(a: vec2<u32>, d: u32) -> vec2<u32> {
  let t = (a.x >> 16u) * d + (((a.x & 0xFFFFu) * d) >> 16u);
  return vec2<u32>(a.x * d, a.y * d + (t >> 16u));
}

// 64 x 64 -> 128.
fn f64i_mul64(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
  let p00 = f64i_mul32(a.x, b.x);
  let p01 = f64i_mul32(a.x, b.y);
  let p10 = f64i_mul32(a.y, b.x);
  let p11 = f64i_mul32(a.y, b.y);
  // The sum of the cross terms and the carry out of p00 needs up to 65 bits.
  let m0 = f64i_add64(p01, vec2<u32>(p00.y, 0u));
  let m1 = f64i_add64(m0, p10);
  let carry = select(0u, 1u, f64i_lt64(m1, p10));
  let hi = f64i_add64(p11, vec2<u32>(m1.y, carry));
  return vec4<u32>(p00.x, m1.x, hi.x, hi.y);
}

fn f64i_lt128(a: vec4<u32>, b: vec4<u32>) -> bool {
  if (any(a.zw != b.zw)) {
    return f64i_lt64(a.zw, b.zw);
  }
  return f64i_lt64(a.xy, b.xy);
}

fn f64i_add128(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
  let lo = f64i_add64(a.xy, b.xy);
  let carry = select(0u, 1u, f64i_lt64(lo, a.xy));
  let hi = f64i_add64(f64i_add64(a.zw, b.zw), vec2<u32>(carry, 0u));
  return vec4<u32>(lo, hi);
}

fn f64i_sub128(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
  let borrow = select(0u, 1u, f64i_lt64(a.xy, b.xy));
  let hi = f64i_sub64(f64i_sub64(a.zw, b.zw), vec2<u32>(borrow, 0u));
  return vec4<u32>(f64i_sub64(a.xy, b.xy), hi);
}

// n must be in 0..127.
fn f64i_shl128(a: vec4<u32>, n: u32) -> vec4<u32> {
  var w = a;
  if ((n & 64u) != 0u) {
    w = vec4<u32>(0u, 0u, w.x, w.y);
  }
  if ((n & 32u) != 0u) {
    w = vec4<u32>(0u, w.x, w.y, w.z);
  }
  let s = n & 31u;
  let below = vec4<u32>(0u, w.x, w.y, w.z);
  return (w << vec4<u32>(s)) | ((below >> vec4<u32>(1u)) >> vec4<u32>(31u - s));
}

fn f64i_shr_jam128(a: vec4<u32>, n: u32) -> vec4<u32> {
  if (n >= 128u) {
    return vec4<u32>(select(0u, 1u, any(a != vec4<u32>(0u))), 0u, 0u, 0u);
  }
  var w = a;
  var lost = 0u;
  if ((n & 64u) != 0u) {
    lost = w.x | w.y;
    w = vec4<u32>(w.z, w.w, 0u, 0u);
  }
  if ((n & 32u) != 0u) {
    lost |= w.x;
    w = vec4<u32>(w.y, w.z, w.w, 0u);
  }
  let s = n & 31u;
  lost |= (w.x << 1u) << (31u - s);
  let above = vec4<u32>(w.y, w.z, w.w, 0u);
  w = (w >> vec4<u32>(s)) | ((above << vec4<u32>(1u)) << vec4<u32>(31u - s));
  w.x |= select(0u, 1u, lost != 0u);
  return w;
}

// ---------------------------------------------------------------------------
// Internal: unpacking and rounding
// ---------------------------------------------------------------------------

struct F64iParts {
  sig: vec2<u32>, // leading one at bit 52
  exp: i32,       // biased; below 1 when the input was subnormal
}

// a must be finite and nonzero.
fn f64i_unpack(a: F64) -> F64iParts {
  let e = (a.y >> 20u) & 0x7FFu;
  let m = vec2<u32>(a.x, a.y & 0xFFFFFu);
  if (e != 0u) {
    return F64iParts(vec2<u32>(m.x, m.y | 0x100000u), i32(e));
  }
  let s = f64i_clz64(m) - 11u;
  return F64iParts(f64i_shl64(m, s), 1 - i32(s));
}

// Rounds sig * 2^(exp - 1023 - 62) and packs it. The leading one of sig must be
// at bit 62, except that it may be lower when exp == 1 (subnormal result).
// Bit 0 of sig is sticky.
fn f64i_round_pack(sign: u32, exp: i32, sig: vec2<u32>) -> F64 {
  if (exp >= 0x7FF) {
    return vec2<u32>(0u, sign | 0x7FF00000u);
  }
  var s = sig;
  var e = exp;
  if (e < 1) {
    s = f64i_shr_jam64(s, u32(1 - e));
    e = 1;
  }
  let rest = s.x & 0x3FFu;
  let m = vec2<u32>((s.x >> 10u) | (s.y << 22u), s.y >> 10u);
  let up = rest > 0x200u || (rest == 0x200u && (m.x & 1u) != 0u);
  let r = f64i_add64(m, vec2<u32>(select(0u, 1u, up), 0u));
  // Adding the significand with its leading one to exponent e - 1 also covers
  // subnormals, a rounding carry into the exponent, and overflow to infinity.
  return vec2<u32>(r.x, sign | ((u32(e - 1) << 20u) + r.y));
}

// ---------------------------------------------------------------------------
// Classification and sign
// ---------------------------------------------------------------------------

fn f64_is_nan(a: F64) -> bool {
  let hi = a.y & 0x7FFFFFFFu;
  return hi > 0x7FF00000u || (hi == 0x7FF00000u && a.x != 0u);
}

fn f64_is_inf(a: F64) -> bool {
  return (a.y & 0x7FFFFFFFu) == 0x7FF00000u && a.x == 0u;
}

fn f64_is_finite(a: F64) -> bool {
  return (a.y & 0x7FF00000u) != 0x7FF00000u;
}

fn f64_is_zero(a: F64) -> bool {
  return ((a.y & 0x7FFFFFFFu) | a.x) == 0u;
}

fn f64_neg(a: F64) -> F64 {
  return vec2<u32>(a.x, a.y ^ 0x80000000u);
}

fn f64_abs(a: F64) -> F64 {
  return vec2<u32>(a.x, a.y & 0x7FFFFFFFu);
}

// Magnitude of a with the sign of b.
fn f64_copysign(a: F64, b: F64) -> F64 {
  return vec2<u32>(a.x, (a.y & 0x7FFFFFFFu) | (b.y & 0x80000000u));
}

// ---------------------------------------------------------------------------
// Comparison. Any comparison with NaN is false, except ne; -0 equals +0.
// ---------------------------------------------------------------------------

fn f64_eq(a: F64, b: F64) -> bool {
  if (f64_is_nan(a) || f64_is_nan(b)) {
    return false;
  }
  return all(a == b) || (f64_is_zero(a) && f64_is_zero(b));
}

fn f64_ne(a: F64, b: F64) -> bool {
  return !f64_eq(a, b);
}

fn f64_lt(a: F64, b: F64) -> bool {
  if (f64_is_nan(a) || f64_is_nan(b) || (f64_is_zero(a) && f64_is_zero(b))) {
    return false;
  }
  let neg_a = (a.y >> 31u) != 0u;
  let neg_b = (b.y >> 31u) != 0u;
  if (neg_a != neg_b) {
    return neg_a;
  }
  if (neg_a) {
    return f64i_lt64(b, a);
  }
  return f64i_lt64(a, b);
}

fn f64_le(a: F64, b: F64) -> bool {
  return f64_lt(a, b) || f64_eq(a, b);
}

fn f64_gt(a: F64, b: F64) -> bool {
  return f64_lt(b, a);
}

fn f64_ge(a: F64, b: F64) -> bool {
  return f64_le(b, a);
}

// NaN if either argument is NaN; -0 orders below +0 (like Math.min / Math.max).
fn f64_min(a: F64, b: F64) -> F64 {
  if (f64_is_nan(a) || f64_is_nan(b)) {
    return F64_NAN;
  }
  if (f64_is_zero(a) && f64_is_zero(b)) {
    return a | b;
  }
  return select(b, a, f64_lt(a, b));
}

fn f64_max(a: F64, b: F64) -> F64 {
  if (f64_is_nan(a) || f64_is_nan(b)) {
    return F64_NAN;
  }
  if (f64_is_zero(a) && f64_is_zero(b)) {
    return a & b;
  }
  return select(a, b, f64_lt(a, b));
}

// ---------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------

fn f64_add(a: F64, b: F64) -> F64 {
  // Order the operands so that |x| >= |y|.
  let swap = f64i_lt64(f64_abs(a), f64_abs(b));
  let x = select(a, b, swap);
  let y = select(b, a, swap);
  let sign = x.y & 0x80000000u;
  let subtract = ((x.y ^ y.y) >> 31u) != 0u;
  let ex = (x.y >> 20u) & 0x7FFu;
  let ey = (y.y >> 20u) & 0x7FFu;

  if (ex == 0x7FFu) {
    // If either operand is NaN then x is, since NaN has the larger magnitude.
    if (f64_is_nan(x) || (subtract && ey == 0x7FFu)) {
      return F64_NAN;
    }
    return x;
  }

  // Significands with the leading one at bit 62. Subnormals use exponent 1
  // and have no leading one.
  let hx = (x.y & 0xFFFFFu) | select(0u, 0x100000u, ex != 0u);
  let hy = (y.y & 0xFFFFFu) | select(0u, 0x100000u, ey != 0u);
  let sx = vec2<u32>(x.x << 10u, (hx << 10u) | (x.x >> 22u));
  let sy = f64i_shr_jam64(
    vec2<u32>(y.x << 10u, (hy << 10u) | (y.x >> 22u)),
    max(ex, 1u) - max(ey, 1u));
  var e = max(ex, 1u);
  var s: vec2<u32>;

  if (subtract) {
    s = f64i_sub64(sx, sy);
    if ((s.x | s.y) == 0u) {
      return F64_ZERO;
    }
    let shift = min(f64i_clz64(s) - 1u, e - 1u);
    s = f64i_shl64(s, shift);
    e -= shift;
  } else {
    s = f64i_add64(sx, sy);
    if ((s.y >> 31u) != 0u) {
      s = vec2<u32>((s.x >> 1u) | (s.y << 31u) | (s.x & 1u), s.y >> 1u);
      e += 1u;
    }
  }
  return f64i_round_pack(sign, i32(e), s);
}

fn f64_sub(a: F64, b: F64) -> F64 {
  return f64_add(a, f64_neg(b));
}

fn f64_mul(a: F64, b: F64) -> F64 {
  let sign = (a.y ^ b.y) & 0x80000000u;
  if (!f64_is_finite(a) || !f64_is_finite(b)) {
    if (f64_is_nan(a) || f64_is_nan(b) || f64_is_zero(a) || f64_is_zero(b)) {
      return F64_NAN;
    }
    return vec2<u32>(0u, sign | 0x7FF00000u);
  }
  if (f64_is_zero(a) || f64_is_zero(b)) {
    return vec2<u32>(0u, sign);
  }
  let ua = f64i_unpack(a);
  let ub = f64i_unpack(b);
  // Leading ones at bits 62 and 63 put that of the product at bit 125 or 126.
  let p = f64i_mul64(f64i_shl64(ua.sig, 10u), f64i_shl64(ub.sig, 11u));
  var s = vec2<u32>(p.z | select(0u, 1u, (p.x | p.y) != 0u), p.w);
  var e = ua.exp + ub.exp - 1022;
  if ((s.y & 0x40000000u) == 0u) {
    s = f64i_shl64(s, 1u);
    e -= 1;
  }
  return f64i_round_pack(sign, e, s);
}

fn f64_div(a: F64, b: F64) -> F64 {
  let sign = (a.y ^ b.y) & 0x80000000u;
  if (f64_is_nan(a) || f64_is_nan(b)) {
    return F64_NAN;
  }
  let inf_a = f64_is_inf(a);
  let inf_b = f64_is_inf(b);
  let zero_a = f64_is_zero(a);
  let zero_b = f64_is_zero(b);
  if ((inf_a && inf_b) || (zero_a && zero_b)) {
    return F64_NAN;
  }
  if (inf_a || zero_b) {
    return vec2<u32>(0u, sign | 0x7FF00000u);
  }
  if (zero_a || inf_b) {
    return vec2<u32>(0u, sign);
  }

  let ua = f64i_unpack(a);
  let ub = f64i_unpack(b);
  let d = ub.sig;
  var r = ua.sig;
  var e = ua.exp - ub.exp + 1023;
  if (f64i_lt64(r, d)) {
    r = f64i_shl64(r, 1u);
    e -= 1;
  }

  // Long division, 11 quotient bits per step. The quotient is in [1, 2), so its
  // first digit is 1. r < d < 2^53 holds before every step, so r << 11 fits.
  r = f64i_sub64(r, d);
  var q = vec2<u32>(1u, 0u);
  for (var i = 0u; i < 5u; i++) {
    let n = f64i_shl64(r, 11u);
    // d.y >= 2^20, so this estimate is either exact or one too large.
    var digit = n.y / d.y;
    var p = f64i_mul64_small(d, digit);
    if (f64i_lt64(n, p)) {
      digit -= 1u;
      p = f64i_sub64(p, d);
    }
    r = f64i_sub64(n, p);
    q = f64i_shl64(q, 11u);
    q.x |= digit;
  }
  // 1 + 55 quotient bits: move the leading one from bit 55 to bit 62.
  q = f64i_shl64(q, 7u);
  q.x |= select(0u, 1u, (r.x | r.y) != 0u);
  return f64i_round_pack(sign, e, q);
}

fn f64_sqrt(a: F64) -> F64 {
  if (f64_is_nan(a)) {
    return F64_NAN;
  }
  if (f64_is_zero(a)) {
    return a;
  }
  if ((a.y >> 31u) != 0u) {
    return F64_NAN;
  }
  if (f64_is_inf(a)) {
    return a;
  }

  // a = m * 2^(2k) with m in [1, 4). All values below have 54 fraction bits.
  let u = f64i_unpack(a);
  let e = u.exp - 1023;
  let m = f64i_shl64(u.sig, 2u + u32(e & 1));

  // First 14 fraction bits of the root: floor(sqrt(top)) for a 30-bit integer.
  // The f32 result is off by at most one, which the integer checks repair.
  let top = (m.y << 6u) | (m.x >> 26u);
  var seed = u32(sqrt(f32(top)));
  if (seed * seed > top) {
    seed -= 1u;
  } else if ((seed + 1u) * (seed + 1u) <= top) {
    seed += 1u;
  }
  let sq = seed * seed;
  var root = vec2<u32>(0u, seed << 8u);
  // w = 2^p * (m - root^2), with p the number of root fraction bits found.
  var w = f64i_shl64(f64i_sub64(m, vec2<u32>(sq << 26u, sq >> 6u)), 14u);

  // 8 more bits per step: w' = 2^8 w - digit * (2 root + digit * 2^-(p + 8)).
  for (var i = 0u; i < 5u; i++) {
    let n = f64i_shl64(w, 8u);
    let twice = f64i_shl64(root, 1u);
    let pos = 32u - 8u * i;
    // Exact or one too large, as in f64_div. An estimate of 256 is harmless:
    // root + 2^-p <= 2, so the product below still fits in 64 bits.
    var digit = n.y / twice.y;
    var step = f64i_shl64(vec2<u32>(digit, 0u), pos);
    var p = f64i_mul64_small(twice | step, digit);
    if (f64i_lt64(n, p)) {
      digit -= 1u;
      step = f64i_shl64(vec2<u32>(digit, 0u), pos);
      p = f64i_mul64_small(twice | step, digit);
    }
    w = f64i_sub64(n, p);
    root |= step;
  }
  root = f64i_shl64(root, 8u);
  root.x |= select(0u, 1u, (w.x | w.y) != 0u);
  return f64i_round_pack(0u, (e >> 1u) + 1023, root);
}

struct F64iProduct {
  sig: vec4<u32>, // leading one at bit 126, or zero
  exp: i32,       // biased, for that leading one
  sign: u32,
}

// Exact a * b for finite a and b.
fn f64i_product(a: F64, b: F64) -> F64iProduct {
  let sign = (a.y ^ b.y) & 0x80000000u;
  if (f64_is_zero(a) || f64_is_zero(b)) {
    return F64iProduct(vec4<u32>(0u), 0, sign);
  }
  let ua = f64i_unpack(a);
  let ub = f64i_unpack(b);
  let p = f64i_mul64(f64i_shl64(ua.sig, 10u), f64i_shl64(ub.sig, 11u));
  let e = ua.exp + ub.exp - 1022;
  if ((p.w & 0x40000000u) == 0u) {
    return F64iProduct(f64i_shl128(p, 1u), e - 1, sign);
  }
  return F64iProduct(p, e, sign);
}

// a + b with a single rounding.
fn f64i_add_products(a: F64iProduct, b: F64iProduct) -> F64 {
  let zero_a = (a.sig.z | a.sig.w) == 0u;
  let zero_b = (b.sig.z | b.sig.w) == 0u;
  if (zero_a && zero_b) {
    return vec2<u32>(0u, a.sign & b.sign);
  }
  var x = a;
  var y = b;
  if (zero_a || (!zero_b && (a.exp < b.exp || (a.exp == b.exp && f64i_lt128(a.sig, b.sig))))) {
    x = b;
    y = a;
  }
  var s = x.sig;
  var e = x.exp;
  if (!zero_a && !zero_b) {
    let t = f64i_shr_jam128(y.sig, u32(x.exp - y.exp));
    if (x.sign == y.sign) {
      s = f64i_add128(s, t);
    } else {
      s = f64i_sub128(s, t);
      if (all(s == vec4<u32>(0u))) {
        return F64_ZERO;
      }
    }
    // Bring the leading one, now anywhere up to bit 127, back to bit 126.
    let lead = select(f64i_clz64(s.zw), 64u + f64i_clz64(s.xy), (s.z | s.w) == 0u);
    if (lead == 0u) {
      s = f64i_shr_jam128(s, 1u);
    } else {
      s = f64i_shl128(s, lead - 1u);
    }
    e -= i32(lead) - 1;
  }
  return f64i_round_pack(x.sign, e, vec2<u32>(s.z | select(0u, 1u, (s.x | s.y) != 0u), s.w));
}

// a * b + c with a single rounding.
fn f64_fma(a: F64, b: F64, c: F64) -> F64 {
  if (!f64_is_finite(a) || !f64_is_finite(b) || !f64_is_finite(c)) {
    // A finite product does not affect the result, even if it would overflow.
    if (f64_is_finite(a) && f64_is_finite(b)) {
      return f64_add(F64_ZERO, c);
    }
    return f64_add(f64_mul(a, b), c);
  }
  var y = F64iProduct(vec4<u32>(0u), 0, c.y & 0x80000000u);
  if (!f64_is_zero(c)) {
    let u = f64i_unpack(c);
    y = F64iProduct(vec4<u32>(0u, 0u, f64i_shl64(u.sig, 10u)), u.exp, y.sign);
  }
  return f64i_add_products(f64i_product(a, b), y);
}

// a * b + c * d with a single rounding.
fn f64_sum_of_products(a: F64, b: F64, c: F64, d: F64) -> F64 {
  let finite_ab = f64_is_finite(a) && f64_is_finite(b);
  let finite_cd = f64_is_finite(c) && f64_is_finite(d);
  if (!finite_ab || !finite_cd) {
    if (finite_ab) {
      return f64_mul(c, d);
    }
    if (finite_cd) {
      return f64_mul(a, b);
    }
    return f64_add(f64_mul(a, b), f64_mul(c, d));
  }
  return f64i_add_products(f64i_product(a, b), f64i_product(c, d));
}

// a * b - c * d with a single rounding.
fn f64_diff_of_products(a: F64, b: F64, c: F64, d: F64) -> F64 {
  return f64_sum_of_products(a, b, f64_neg(c), d);
}

// ---------------------------------------------------------------------------
// Rounding to an integral value
// ---------------------------------------------------------------------------

const F64I_TRUNC = 0u;
const F64I_FLOOR = 1u;
const F64I_CEIL = 2u;
const F64I_EVEN = 3u;

fn f64i_round_integral(a: F64, mode: u32) -> F64 {
  let e = (a.y >> 20u) & 0x7FFu;
  if (e >= 1075u) {
    return select(a, F64_NAN, f64_is_nan(a));
  }
  if (f64_is_zero(a)) {
    return a;
  }
  let sign = a.y & 0x80000000u;
  let away = (mode == F64I_FLOOR && sign != 0u) || (mode == F64I_CEIL && sign == 0u);
  if (e < 1023u) {
    // 0 < |a| < 1
    let above_half = e == 1022u && ((a.y & 0xFFFFFu) | a.x) != 0u;
    let up = away || (mode == F64I_EVEN && above_half);
    return vec2<u32>(0u, sign | select(0u, 0x3FF00000u, up));
  }
  // The bit worth 1.0. For |a| < 2 it is the lowest exponent bit, which is set
  // there, so testing it for oddness still works.
  let unit = f64i_shl64(vec2<u32>(1u, 0u), 1075u - e);
  let mask = f64i_sub64(unit, vec2<u32>(1u, 0u));
  let frac = a & mask;
  let whole = a & ~mask;
  if ((frac.x | frac.y) == 0u) {
    return a;
  }
  var up = away;
  if (mode == F64I_EVEN) {
    let half = f64i_shl64(vec2<u32>(1u, 0u), 1074u - e);
    up = f64i_lt64(half, frac) || (all(frac == half) && any((whole & unit) != vec2<u32>(0u)));
  }
  // A carry out of the significand correctly increments the exponent.
  return select(whole, f64i_add64(whole, unit), up);
}

fn f64_trunc(a: F64) -> F64 {
  return f64i_round_integral(a, F64I_TRUNC);
}

fn f64_floor(a: F64) -> F64 {
  return f64i_round_integral(a, F64I_FLOOR);
}

fn f64_ceil(a: F64) -> F64 {
  return f64i_round_integral(a, F64I_CEIL);
}

// Ties to even, like WGSL's round() (and unlike JavaScript's Math.round).
fn f64_round(a: F64) -> F64 {
  return f64i_round_integral(a, F64I_EVEN);
}

// ---------------------------------------------------------------------------
// Conversion
// ---------------------------------------------------------------------------

fn f64_from_u32(v: u32) -> F64 {
  if (v == 0u) {
    return F64_ZERO;
  }
  let s = countLeadingZeros(v);
  let frac = (v << s) & 0x7FFFFFFFu;
  return vec2<u32>(frac << 21u, ((1054u - s) << 20u) | (frac >> 11u));
}

fn f64_from_i32(v: i32) -> F64 {
  let u = bitcast<u32>(v);
  let r = f64_from_u32(select(u, 0u - u, v < 0));
  return vec2<u32>(r.x, r.y | (u & 0x80000000u));
}

// Exact. Takes the bit pattern of an f32.
fn f64_from_f32_bits(v: u32) -> F64 {
  let sign = v & 0x80000000u;
  var e = (v >> 23u) & 0xFFu;
  var m = v & 0x7FFFFFu;
  if (e == 0xFFu) {
    return select(vec2<u32>(0u, sign | 0x7FF00000u), F64_NAN, m != 0u);
  }
  e += 896u;
  if (e == 896u) {
    if (m == 0u) {
      return vec2<u32>(0u, sign);
    }
    let s = countLeadingZeros(m) - 8u;
    m = (m << s) & 0x7FFFFFu;
    e = 897u - s;
  }
  return vec2<u32>(m << 29u, sign | (e << 20u) | (m >> 3u));
}

// The GPU may flush a subnormal f32 to zero before it gets here. Use
// f64_from_f32_bits on data loaded as u32 when that matters.
fn f64_from_f32(v: f32) -> F64 {
  return f64_from_f32_bits(bitcast<u32>(v));
}

// Correctly rounded; returns the bit pattern of an f32.
fn f64_to_f32_bits(a: F64) -> u32 {
  let sign = a.y & 0x80000000u;
  let e64 = (a.y >> 20u) & 0x7FFu;
  if (f64_is_nan(a)) {
    return 0x7FC00000u;
  }
  if (e64 == 0u) {
    return sign; // zero, or far below the smallest f32 subnormal
  }
  var e = i32(e64) - 896;
  if (e >= 0xFF) {
    return sign | 0x7F800000u;
  }
  // Leading one at bit 30, sticky bit 0.
  var s = (((a.y & 0xFFFFFu) | 0x100000u) << 10u) | (a.x >> 22u);
  s |= select(0u, 1u, (a.x << 10u) != 0u);
  if (e < 1) {
    s = f64i_shr_jam64(vec2<u32>(s, 0u), u32(1 - e)).x;
    e = 1;
  }
  let rest = s & 0x7Fu;
  let m = s >> 7u;
  let up = rest > 0x40u || (rest == 0x40u && (m & 1u) != 0u);
  return sign | ((u32(e - 1) << 23u) + m + select(0u, 1u, up));
}

// NaN, infinities and subnormals are subject to WGSL's f32 rules, which let an
// implementation change them. Use f64_to_f32_bits when that matters.
fn f64_to_f32(a: F64) -> f32 {
  return bitcast<f32>(f64_to_f32_bits(a));
}

// Integer part of |a| for |a| < 2^32.
fn f64i_magnitude_u32(a: F64) -> u32 {
  let e = (a.y >> 20u) & 0x7FFu;
  if (e < 1023u) {
    return 0u;
  }
  return ((((a.y & 0xFFFFFu) | 0x100000u) << 11u) | (a.x >> 21u)) >> (1054u - e);
}

// Truncates toward zero and saturates; NaN gives 0.
fn f64_to_u32(a: F64) -> u32 {
  if (f64_is_nan(a) || (a.y >> 31u) != 0u) {
    return 0u;
  }
  if (a.y >= 0x41F00000u) { // 2^32
    return 0xFFFFFFFFu;
  }
  return f64i_magnitude_u32(a);
}

fn f64_to_i32(a: F64) -> i32 {
  if (f64_is_nan(a)) {
    return 0;
  }
  let negative = (a.y >> 31u) != 0u;
  if ((a.y & 0x7FFFFFFFu) >= 0x41E00000u) { // 2^31
    return select(0x7FFFFFFF, bitcast<i32>(0x80000000u), negative);
  }
  let v = bitcast<i32>(f64i_magnitude_u32(a));
  return select(v, -v, negative);
}

fn f64_from_bits(v: vec2<u32>) -> F64 {
  return v;
}

fn f64_to_bits(a: F64) -> vec2<u32> {
  return a;
}

// 64-bit integers are vec2<u32>, low word first; i64 is two's complement.

fn f64_from_u64(v: vec2<u32>) -> F64 {
  if ((v.x | v.y) == 0u) {
    return F64_ZERO;
  }
  let s = f64i_clz64(v);
  return f64i_round_pack(0u, 1086 - i32(s), f64i_shr_jam64(f64i_shl64(v, s), 1u));
}

fn f64_from_i64(v: vec2<u32>) -> F64 {
  let negative = (v.y >> 31u) != 0u;
  let r = f64_from_u64(select(v, f64i_sub64(vec2<u32>(0u), v), negative));
  return vec2<u32>(r.x, r.y | (v.y & 0x80000000u));
}

// Integer part of |a| for 1 <= |a| < 2^64.
fn f64i_magnitude_u64(a: F64) -> vec2<u32> {
  let e = (a.y >> 20u) & 0x7FFu;
  let sig = vec2<u32>(a.x, (a.y & 0xFFFFFu) | 0x100000u);
  if (e >= 1075u) {
    return f64i_shl64(sig, e - 1075u);
  }
  let v = f64i_shl64(sig, 11u);
  let s = 1086u - e; // 12..63
  if (s >= 32u) {
    return vec2<u32>(v.y >> (s - 32u), 0u);
  }
  return vec2<u32>((v.x >> s) | ((v.y << 1u) << (31u - s)), v.y >> s);
}

// Truncates toward zero and saturates; NaN gives 0.
fn f64_to_u64(a: F64) -> vec2<u32> {
  if (f64_is_nan(a) || (a.y >> 31u) != 0u || a.y < 0x3FF00000u) {
    return vec2<u32>(0u);
  }
  if (a.y >= 0x43F00000u) { // 2^64
    return vec2<u32>(0xFFFFFFFFu);
  }
  return f64i_magnitude_u64(a);
}

fn f64_to_i64(a: F64) -> vec2<u32> {
  let hi = a.y & 0x7FFFFFFFu;
  if (f64_is_nan(a) || hi < 0x3FF00000u) {
    return vec2<u32>(0u);
  }
  let negative = (a.y >> 31u) != 0u;
  if (hi >= 0x43E00000u) { // 2^63
    return select(vec2<u32>(0xFFFFFFFFu, 0x7FFFFFFFu), vec2<u32>(0u, 0x80000000u), negative);
  }
  let v = f64i_magnitude_u64(a);
  return select(v, f64i_sub64(vec2<u32>(0u), v), negative);
}

// ---------------------------------------------------------------------------
// Remainder, scaling and the simple numeric built-ins of WGSL
// ---------------------------------------------------------------------------

// a - b * trunc(a / b), exact. Same as % in WGSL and JavaScript, fmod in C.
fn f64_rem(a: F64, b: F64) -> F64 {
  if (f64_is_nan(a) || f64_is_nan(b) || !f64_is_finite(a) || f64_is_zero(b)) {
    return F64_NAN;
  }
  if (f64i_lt64(f64_abs(a), f64_abs(b))) {
    return a;
  }
  let ua = f64i_unpack(a);
  let ub = f64i_unpack(b);
  let d = ub.sig;
  var r = ua.sig;
  if (!f64i_lt64(r, d)) {
    r = f64i_sub64(r, d);
  }
  // Long division as in f64_div, keeping only the remainder.
  var bits = u32(ua.exp - ub.exp);
  while (bits != 0u && (r.x | r.y) != 0u) {
    let step = min(bits, 11u);
    bits -= step;
    let n = f64i_shl64(r, step);
    var p = f64i_mul64_small(d, n.y / d.y);
    if (f64i_lt64(n, p)) {
      p = f64i_sub64(p, d);
    }
    r = f64i_sub64(n, p);
  }
  let sign = a.y & 0x80000000u;
  if ((r.x | r.y) == 0u) {
    return vec2<u32>(0u, sign);
  }
  let s = f64i_clz64(r) - 1u;
  return f64i_round_pack(sign, ub.exp + 10 - i32(s), f64i_shl64(r, s));
}

// a * 2^n with a single rounding.
fn f64_ldexp(a: F64, n: i32) -> F64 {
  if (!f64_is_finite(a) || f64_is_zero(a)) {
    return select(a, F64_NAN, f64_is_nan(a));
  }
  let u = f64i_unpack(a);
  return f64i_round_pack(
    a.y & 0x80000000u, u.exp + clamp(n, -5000, 5000), f64i_shl64(u.sig, 10u));
}

struct F64Frexp {
  fract: F64,
  exp: i32,
}

// a = fract * 2^exp with |fract| in [0.5, 1). Zero, infinities and NaN give exp = 0.
fn f64_frexp(a: F64) -> F64Frexp {
  if (!f64_is_finite(a) || f64_is_zero(a)) {
    return F64Frexp(select(a, F64_NAN, f64_is_nan(a)), 0);
  }
  let u = f64i_unpack(a);
  return F64Frexp(
    vec2<u32>(u.sig.x, (a.y & 0x80000000u) | 0x3FE00000u | (u.sig.y & 0xFFFFFu)), u.exp - 1022);
}

struct F64Modf {
  fract: F64,
  whole: F64,
}

// Both parts have the sign of a.
fn f64_modf(a: F64) -> F64Modf {
  let whole = f64_trunc(a);
  if (f64_is_inf(a)) {
    return F64Modf(vec2<u32>(0u, a.y & 0x80000000u), a);
  }
  let fract = f64_sub(a, whole);
  return F64Modf(select(f64_copysign(fract, a), F64_NAN, f64_is_nan(a)), whole);
}

// a - floor(a)
fn f64_fract(a: F64) -> F64 {
  return f64_sub(a, f64_floor(a));
}

// -1, 0 or 1; keeps the sign of zero, NaN gives NaN.
fn f64_sign(a: F64) -> F64 {
  if (f64_is_nan(a)) {
    return F64_NAN;
  }
  return select(vec2<u32>(0u, (a.y & 0x80000000u) | 0x3FF00000u), a, f64_is_zero(a));
}

fn f64_clamp(a: F64, low: F64, high: F64) -> F64 {
  return f64_min(f64_max(a, low), high);
}

fn f64_saturate(a: F64) -> F64 {
  return f64_clamp(a, F64_ZERO, F64_ONE);
}

// a * (1 - t) + b * t
fn f64_mix(a: F64, b: F64, t: F64) -> F64 {
  return f64_add(f64_mul(a, f64_sub(F64_ONE, t)), f64_mul(b, t));
}

fn f64_step(edge: F64, a: F64) -> F64 {
  return select(F64_ZERO, F64_ONE, f64_le(edge, a));
}

fn f64_smoothstep(low: F64, high: F64, a: F64) -> F64 {
  let t = f64_saturate(f64_div(f64_sub(a, low), f64_sub(high, low)));
  let three = vec2<u32>(0u, 0x40080000u);
  return f64_mul(f64_mul(t, t), f64_sub(three, f64_add(t, t)));
}

fn f64_degrees(a: F64) -> F64 {
  return f64_mul(a, vec2<u32>(0x1A63C1F8u, 0x404CA5DCu)); // 180 / pi
}

fn f64_radians(a: F64) -> F64 {
  return f64_mul(a, vec2<u32>(0xA2529D39u, 0x3F91DF46u)); // pi / 180
}
