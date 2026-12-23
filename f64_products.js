// Shaders for matrix products in fixed point, used by F64Compute.
//
// A chain of fma rounds after every step, which takes most of the time. Instead,
// each row of a and each column of b (a "line") gets a common exponent, so that
// its elements become integers of up to 54 bits, and a sum of products is an
// exact integer sum that is rounded once. This is several times as fast.
//
// Elements much smaller than the largest of their line lose bits. An element of
// the result whose error could exceed that of the usual algorithm because of
// this is computed again with a chain of fma, as are those that involve
// infinities or NaN. See `limit` below.
//
// Integers are split into digits of 14 bits, d0 + d1 2^14 + d2 2^28 + d3 2^42,
// with |d0|, |d1|, |d2| <= 2^13 and |d3| <= 2^12. Two fit into the space of one
// u32. The sums of eight products of them fit into 32 bits.

/** Longest sums that fit into 128 bits. */
export const MAX_INNER = 2 ** 18;

/** Columns of the block of results that one workgroup computes. */
export const TILE_COLUMNS = 16;

/**
 * Describes lines of a matrix: the largest biased exponent, plus LINE_INEXACT if
 * not all elements are exact in fixed point, plus LINE_SPECIAL if not all of
 * them are finite. One workgroup per line.
 */
export const linesShader = `
struct Lines { offset: u32, line_stride: u32, stride: u32, count: u32, lines: u32 }
@group(0) @binding(0) var<uniform> p: Lines;
@group(0) @binding(1) var<storage, read> x: array<F64>;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;
var<workgroup> top: atomic<u32>;
var<workgroup> low: atomic<u32>; // 0xFFFF minus the biased exponent of the lowest set bit
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
        @builtin(local_invocation_index) local: u32) {
  let line = group.x + group.y * groups.x;
  if (line >= p.lines) { return; }
  var t = 1u;
  var b = 0xFFFFu;
  for (var n = local; n < p.count; n += 64u) {
    let v = x[p.offset + line * p.line_stride + n * p.stride];
    if (((v.y << 1u) | v.x) == 0u) { continue; }
    let e = max((v.y >> 20u) & 0x7FFu, 1u);
    t = max(t, e);
    b = min(b, e + select(countTrailingZeros(v.x), 32u + countTrailingZeros(v.y | 0x100000u), v.x == 0u));
  }
  atomicMax(&top, t);
  atomicMax(&low, 0xFFFFu - b);
  workgroupBarrier();
  if (local == 0u) {
    let e = atomicLoad(&top);
    let lowest = 0xFFFFu - atomicLoad(&low);
    result[line] = e | select(0u, 0x800u, lowest + 1u < e) | select(0u, 0x1000u, e == 0x7FFu);
  }
}`;

/**
 * Computes a (rows x inner) times b (inner x columns). \`bindings\` declares the
 * buffers from binding 1 on, among them row_lines and column_lines, and
 *   fn load_a(row: u32, k: u32) -> F64
 *   fn load_b(k: u32, column: u32) -> F64
 *   fn store(row: u32, column: u32, value: F64)
 * A workgroup computes tileRows x TILE_COLUMNS elements.
 */
export const productShader = (tileRows, bindings) => `
struct Product {
  rows: u32, inner: u32, columns: u32,
  first_row: u32, first_column: u32, // where this dispatch starts
  // For the use of load_a, load_b and store:
  width: u32, a_row: u32, a_column: u32, b_row: u32, b_column: u32,
}
@group(0) @binding(0) var<uniform> p: Product;
${bindings}
const TILE_ROWS = ${tileRows}u;
const TILE_COLUMNS = ${TILE_COLUMNS}u;
const SIZE = TILE_ROWS * TILE_COLUMNS;
const DEPTH = 32u; // elements of each line that are loaded at once
var<workgroup> tile_a: array<vec2<u32>, TILE_ROWS * DEPTH>;
var<workgroup> tile_b: array<vec2<u32>, TILE_COLUMNS * DEPTH>;

// v / 2^(e - 1076), rounded to an integer. e is the largest biased exponent of
// the line. Each half of the result holds two digits.
fn to_digits(v: F64, e: u32) -> vec2<u32> {
  let own = (v.y >> 20u) & 0x7FFu;
  var q = f64i_shl64(vec2<u32>(v.x, (v.y & 0xFFFFFu) | select(0u, 0x100000u, own != 0u)), 1u);
  let s = e - max(own, 1u);
  if (s > 55u) { return vec2<u32>(0u); }
  if (s != 0u) {
    q = f64i_add64(q, f64i_shl64(vec2<u32>(1u, 0u), s - 1u));
    if (s < 32u) { q = vec2<u32>((q.x >> s) | ((q.y << 1u) << (31u - s)), q.y >> s); } else { q = vec2<u32>(q.y >> (s - 32u), 0u); }
  }
  // With 2^13 added to each of the lower three digits they are not negative.
  q = f64i_add64(q, vec2<u32>(0x08002000u, 0x200u));
  var d = vec4<i32>(vec4<u32>(q.x & 0x3FFFu, (q.x >> 14u) & 0x3FFFu, ((q.x >> 28u) | (q.y << 4u)) & 0x3FFFu, q.y >> 10u))
    - vec4<i32>(0x2000, 0x2000, 0x2000, 0);
  if ((v.y >> 31u) != 0u) { d = -d; }
  let u = vec4<u32>(d) & vec4<u32>(0xFFFFu);
  return vec2<u32>(u.x | (u.y << 16u), u.z | (u.w << 16u));
}

fn unpack(d: vec2<u32>) -> vec4<i32> {
  let s = vec2<i32>(d);
  let low = (s << vec2<u32>(16u)) >> vec2<u32>(16u);
  let high = s >> vec2<u32>(16u);
  return vec4<i32>(low.x, high.x, low.y, high.y);
}

// lo.x + lo.y 2^14 + ... + hi.w 2^98
struct Sum { lo: vec4<i32>, hi: vec4<i32> }

// Moves everything above 14 bits one digit up.
fn carry(s: Sum) -> Sum {
  let lo = s.lo >> vec4<u32>(14u);
  let hi = s.hi >> vec4<u32>(14u);
  return Sum((s.lo & vec4<i32>(0x3FFF)) + vec4<i32>(0, lo.x, lo.y, lo.z),
    (s.hi & vec4<i32>(0x3FFF, 0x3FFF, 0x3FFF, -1)) + vec4<i32>(lo.w, hi.x, hi.y, hi.z));
}

// s * 2^(e - 2152)
fn round_sum(sum: Sum, e: i32) -> F64 {
  var s = sum;
  // Two rounds for large carries; after that a carry of one may still have to
  // run through all digits.
  for (var i = 0; i < 10; i++) { s = carry(s); }
  let l = vec4<u32>(s.lo);
  let h = vec4<u32>(s.hi);
  var w = vec4<u32>(l.x | (l.y << 14u) | (l.z << 28u), (l.z >> 4u) | (l.w << 10u) | (h.x << 24u),
    (h.x >> 8u) | (h.y << 6u) | (h.z << 20u), (h.z >> 12u) | (h.w << 2u));
  if (all(w == vec4<u32>(0u))) { return F64_ZERO; }
  let sign = w.w & 0x80000000u;
  if (sign != 0u) { w = f64i_neg128(w); }
  let z = f64i_clz128(w);
  let n = f64i_shl128(w, z - 1u);
  return f64i_round_pack(sign, e - 1002 - i32(z), vec2<u32>(n.z | select(0u, 1u, (n.x | n.y) != 0u), n.w));
}

@compute @workgroup_size(SIZE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) local: u32) {
  let first_row = p.first_row + group.y * TILE_ROWS;
  let first_column = p.first_column + group.x * TILE_COLUMNS;
  let i = local / TILE_COLUMNS;
  let j = local % TILE_COLUMNS;
  var sum = Sum();
  var magnitude = 0.0; // of the products, in units of 2^-24 of the largest possible
  for (var k0 = 0u; k0 < p.inner; k0 += DEPTH) {
    for (var t = local; t < TILE_ROWS * DEPTH; t += SIZE) {
      let row = first_row + t / DEPTH;
      let k = k0 + t % DEPTH;
      var d = vec2<u32>(0u);
      if (row < p.rows && k < p.inner) { d = to_digits(load_a(row, k), row_lines[row] & 0x7FFu); }
      tile_a[t] = d;
    }
    for (var t = local; t < TILE_COLUMNS * DEPTH; t += SIZE) {
      let column = first_column + t % TILE_COLUMNS;
      let k = k0 + t / TILE_COLUMNS;
      var d = vec2<u32>(0u);
      if (column < p.columns && k < p.inner) { d = to_digits(load_b(k, column), column_lines[column] & 0x7FFu); }
      tile_b[t] = d;
    }
    workgroupBarrier();
    var tops = 0u;
    for (var k1 = 0u; k1 < DEPTH; k1 += 8u) {
      for (var k = k1; k < k1 + 8u; k++) {
        let x = unpack(tile_a[i * DEPTH + k]);
        let y = unpack(tile_b[k * TILE_COLUMNS + j]);
        let top = x.w * y.w;
        sum.lo += vec4<i32>(x.x * y.x, x.x * y.y + x.y * y.x, x.x * y.z + x.y * y.y + x.z * y.x,
          x.x * y.w + x.y * y.z + x.z * y.y + x.w * y.x);
        sum.hi += vec4<i32>(x.y * y.w + x.z * y.z + x.w * y.y, x.z * y.w + x.w * y.z, top, 0);
        tops += u32(abs(top));
      }
      sum = carry(sum);
    }
    magnitude += f32(tops);
    workgroupBarrier();
  }
  let row = first_row + i;
  let column = first_column + j;
  if (row >= p.rows || column >= p.columns) { return; }
  let lines = vec2<u32>(row_lines[row], column_lines[column]);
  let inexact = (lines >> vec2<u32>(11u)) & vec2<u32>(1u);
  // Let A and B be the powers of two above the largest elements of the lines.
  // Fixed point changes an element by up to 2^-55 A or 2^-55 B, and so each
  // nonzero product by up to 2^-55 A B for each inexact line. In a chain of
  // fma, the bound for that is 2^-53 times the sum of all |products|. Hence
  // the sum must be at least A B / 4 for each inexact line.
  let limit = f32(inexact.x + inexact.y) * 0x1p22;
  var value: F64;
  if (magnitude < limit || any((lines & vec2<u32>(0x1000u)) != vec2<u32>(0u))) {
    value = F64_ZERO;
    for (var k = 0u; k < p.inner; k++) { value = f64_fma(load_a(row, k), load_b(k, column), value); }
  } else {
    value = round_sum(sum, i32(lines.x & 0x7FFu) + i32(lines.y & 0x7FFu));
  }
  store(row, column, value);
}`;
