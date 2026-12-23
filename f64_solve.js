// Shaders of F64Compute.solve, in the f64 dialect: Gaussian elimination with
// partial pivoting of w = [a | b], n rows and `width` columns.
//
// Columns are eliminated in blocks. Only the block itself is brought up to date
// after each column; everything to its right follows in one matrix product per
// block (f64_products.js), which is where nearly all of the work is.

import { productShader } from "./f64_products.js";

/** Columns per block. */
export const BLOCK = 32;
/** Rows for each candidate for a pivot. */
export const GROUP_ROWS = 4;

const declarations = `
struct Block { n: u32, width: u32, first: u32, end: u32 } // columns first to end - 1
struct State { next: u32, singular: u32 }                 // next column to eliminate
@group(0) @binding(0) var<uniform> block: Block;
@group(0) @binding(1) var<storage, read_write> w: array<f64>;
@group(0) @binding(2) var<storage, read_write> state: State;
@group(0) @binding(3) var<storage, read_write> candidates: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> pivots: array<u32>;
fn at(row: u32, column: u32) -> u32 { return row * block.width + column; }
fn exchange(i: u32, j: u32) {
  let t = w[i];
  w[i] = w[j];
  w[j] = t;
}`;

// Candidates for a pivot are |value|, row. The largest value wins, and of equal
// ones that in the first row. Integer order of |x| is numeric order, with NaN on top.
const search = `
const NONE = vec4<u32>(0u, 0u, 0xFFFFFFFFu, 0u);
fn candidate(row: u32, column: u32) -> vec4<u32> {
  return vec4<u32>(bitcast<vec2<u32>>(abs(w[at(row, column)])), row, 0u);
}
fn better(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
  return select(b, a, f64i_lt64(b.xy, a.xy) || (all(a.xy == b.xy) && a.z < b.z));
}`;

/**
 * name -> { code, uses: the bindings from 2 on that it refers to, size: how many
 * of its items (rows or columns) one workgroup handles }
 *
 * An invocation does only one or two operations between barriers, and the work
 * is spread over rows and columns. With longer chains of dependent operations
 * most of the GPU would be idle.
 */
export const solveShaders = {
  // Candidates in the first column of the block, for rows from there on.
  search: { uses: ["candidates"], size: 64 * GROUP_ROWS, code: `${declarations}${search}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let first = block.first + id.x * ${GROUP_ROWS}u;
  if (first >= block.n) { return; }
  var best = NONE;
  for (var i = first; i < min(first + ${GROUP_ROWS}u, block.n); i++) { best = better(candidate(i, block.first), best); }
  candidates[id.x] = best;
}` },

  // Picks the pivot of the next column, and exchanges rows within the block.
  pivot: { uses: ["state", "candidates", "pivots"], size: 64, code: `${declarations}${search}
var<workgroup> best: array<vec4<u32>, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) local: u32) {
  let k = state.next;
  var mine = NONE;
  for (var c = local; c * ${GROUP_ROWS}u < block.n - k; c += 64u) { mine = better(candidates[c], mine); }
  best[local] = mine;
  for (var step = 1u; step < 64u; step *= 2u) {
    workgroupBarrier();
    if (local % (2u * step) == 0u) { best[local] = better(best[local + step], best[local]); }
  }
  workgroupBarrier();
  let chosen = best[0];
  storageBarrier();
  if (local == 0u) {
    pivots[k] = chosen.z;
    state.next = k + 1u;
    if (all(chosen.xy == vec2<u32>(0u))) { state.singular = 1u; }
  }
  let j = block.first + local;
  if (j < block.end && chosen.z != k) { exchange(at(k, j), at(chosen.z, j)); }
}` },

  // Eliminates that column from the rows below, within the block, and finds the
  // candidates in the next one.
  eliminate: { uses: ["state", "candidates"], size: GROUP_ROWS, code: `${declarations}${search}
var<workgroup> factors: array<f64, ${GROUP_ROWS}>;
var<workgroup> found: array<vec4<u32>, ${GROUP_ROWS}>;
@compute @workgroup_size(${GROUP_ROWS * BLOCK})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) local: u32) {
  let next = state.next;
  let k = next - 1u;
  let r = local / ${BLOCK}u;
  let i = next + group.x * ${GROUP_ROWS}u + r;
  let j = block.first + local % ${BLOCK}u;
  let inside = i < block.n && j < block.end;
  if (j == k) { found[r] = NONE; }
  if (inside && j == k) {
    let factor = w[at(i, k)] / w[at(k, k)];
    factors[r] = factor;
    w[at(i, k)] = factor;
  }
  workgroupBarrier();
  if (inside && j >= next) {
    w[at(i, j)] = fma(-factors[r], w[at(k, j)], w[at(i, j)]);
    if (j == next) { found[r] = candidate(i, j); }
  }
  workgroupBarrier();
  if (local == 0u) {
    var best = NONE;
    for (var n = 0u; n < ${GROUP_ROWS}u; n++) { best = better(found[n], best); }
    candidates[group.x] = best;
  }
}` },

  // Brings the rows of the block up to date in the columns to its right: the
  // exchanges, then forward substitution. Two columns per workgroup.
  follow: { uses: ["pivots"], size: 2, code: `${declarations}
var<workgroup> v: array<f64, ${2 * BLOCK}>;
@compute @workgroup_size(${2 * BLOCK})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
        @builtin(local_invocation_index) local: u32) {
  let i = local % ${BLOCK}u;
  let column = local - i;
  let j = block.end + (group.x + group.y * groups.x) * 2u + local / ${BLOCK}u;
  let size = block.end - block.first;
  let inside = j < block.width && i < size;
  if (inside && i == 0u) {
    for (var k = block.first; k < block.end; k++) {
      if (pivots[k] != k) { exchange(at(k, j), at(pivots[k], j)); }
    }
  }
  storageBarrier();
  if (inside) { v[local] = w[at(block.first + i, j)]; }
  for (var k = 0u; k < size; k++) {
    workgroupBarrier();
    if (inside && i > k) { v[local] = fma(-w[at(block.first + i, block.first + k)], v[column + k], v[local]); }
  }
  if (inside) { w[at(block.first + i, j)] = v[local]; }
}` },

  // Solves for the unknowns of the block, once those below are accounted for:
  // backward substitution. Two right-hand sides per workgroup.
  substitute: { uses: [], size: 2, code: `${declarations}
var<workgroup> v: array<f64, ${2 * BLOCK}>;
@compute @workgroup_size(${2 * BLOCK})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>,
        @builtin(local_invocation_index) local: u32) {
  let i = local % ${BLOCK}u;
  let column = local - i;
  let j = block.n + (group.x + group.y * groups.x) * 2u + local / ${BLOCK}u;
  let size = block.end - block.first;
  let inside = j < block.width && i < size;
  if (inside) { v[local] = w[at(block.first + i, j)]; }
  for (var left = size; left > 0u; left--) {
    let k = left - 1u;
    workgroupBarrier();
    if (inside && i == k) { v[local] /= w[at(block.first + k, block.first + k)]; }
    workgroupBarrier();
    if (inside && i < k) { v[local] = fma(-w[at(block.first + i, block.first + k)], v[column + k], v[local]); }
  }
  if (inside) { w[at(block.first + i, j)] = v[local]; }
}` },
};

/** Subtracts the product of two parts of w from a third. Plain WGSL. */
export const subtractProductShader = (tileRows) => productShader(tileRows, `
@group(0) @binding(1) var<storage, read> row_lines: array<u32>;
@group(0) @binding(2) var<storage, read> column_lines: array<u32>;
@group(0) @binding(3) var<storage, read_write> w: array<F64>;
fn load_a(row: u32, k: u32) -> F64 { return w[(p.a_row + row) * p.width + p.a_column + k]; }
fn load_b(k: u32, column: u32) -> F64 { return w[(p.b_row + k) * p.width + p.b_column + column]; }
fn store(row: u32, column: u32, value: F64) {
  let i = (p.a_row + row) * p.width + p.b_column + column;
  w[i] = f64_sub(w[i], value);
}`);

const copyShader = (body) => `
@group(0) @binding(0) var<uniform> size: vec4<u32>; // n, width
@group(0) @binding(1) var<storage, read_write> w: array<f64>;
${body}`;

/** w = [a | b] */
export const joinShader = copyShader(`
@group(0) @binding(2) var<storage, read> a: array<f64>;
@group(0) @binding(3) var<storage, read> b: array<f64>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = size.x;
  if (id.y >= n || id.x >= size.y) { return; }
  let i = id.y * size.y + id.x;
  if (id.x < n) { w[i] = a[id.y * n + id.x]; } else { w[i] = b[id.y * (size.y - n) + id.x - n]; }
}`);

/** x = the right part of w */
export const resultShader = copyShader(`
@group(0) @binding(2) var<storage, read_write> x: array<f64>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let columns = size.y - size.x;
  if (id.y < size.x && id.x < columns) { x[id.y * columns + id.x] = w[id.y * size.y + size.x + id.x]; }
}`);
