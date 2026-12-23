// CPU-side entry point: loads the WGSL library and links or compiles shaders.
//
//   const f64 = await loadF64();
//   const wgsl = f64.link(code);     // code calls f64_add() etc. itself
//   const wgsl = f64.compile(code);  // code uses the f64 type and operators
//
// Buffers need no conversion: upload a Float64Array and bind it as array<F64>.
// (Little-endian hosts only, which is every WebGPU platform in practice.)

import { compile } from "./f64_compiler.js";

const FILES = ["f64.wgsl", "f64_math.wgsl", "f64_linalg.wgsl", "f64_complex.wgsl"];

/** WGSL expression for a JavaScript number, e.g. literal(0.1). */
export function literal(value) {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value);
  const hex = (offset) => `0x${view.getUint32(offset).toString(16).padStart(8, "0")}u`;
  return `vec2<u32>(${hex(4)}, ${hex(0)})`;
}

async function readText(file) {
  const url = new URL(file, import.meta.url);
  if (url.protocol === "file:") {
    const { readFile } = await import("node:fs/promises");
    return readFile(url, "utf8");
  }
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Cannot load ${url}: HTTP ${response.status}`);
  return response.text();
}

const withoutComments = (code) => code.replace(/\/\/.*|\/\*[\s\S]*?\*\//g, " ");
const identifiers = (code) => new Set(withoutComments(code).match(/\b[A-Za-z_]\w*/g) ?? []);

export class F64Library {
  #declarations = new Map(); // name -> { text, uses, order }

  /** @param {string} source The library files, concatenated. */
  constructor(source) {
    this.source = source.replaceAll("\r\n", "\n");
    // Library files put every module-scope declaration at the start of a line.
    const pattern = /^(?:(?:fn|struct) (\w+)[\s\S]*?^\}|(?:const|alias) (\w+)[^;]*;)/gm;
    for (const { 0: text, 1: block, 2: line } of this.source.matchAll(pattern)) {
      this.#declarations.set(block ?? line, { text, uses: null, order: this.#declarations.size });
    }
  }

  has(name) {
    return this.#declarations.has(name);
  }

  /** Source text of one declaration. */
  declaration(name) {
    return this.#declarations.get(name)?.text;
  }

  /** Appends the parts of the library that `code` uses, directly or not. */
  link(code) {
    const needed = new Set();
    const pending = [...identifiers(code)];
    while (pending.length) {
      const name = pending.pop();
      const declaration = this.#declarations.get(name);
      if (!declaration || needed.has(declaration)) continue;
      needed.add(declaration);
      declaration.uses ??= [...identifiers(declaration.text)];
      pending.push(...declaration.uses);
    }
    const parts = [...needed].sort((a, b) => a.order - b.order).map((d) => d.text);
    // The library goes last so that line numbers in error messages stay right
    // and directives such as "enable f16;" remain first.
    return `${code}\n\n// --- f64 library ---\n\n${parts.join("\n\n")}\n`;
  }

  /** Translates WGSL that uses f64 as a type into plain WGSL, and links it. */
  compile(code) {
    return this.link(compile(code, this));
  }
}

let loading;

/** Loads the library once; later calls share the result. */
export function loadF64() {
  loading ??= Promise.all(FILES.map(readText)).then((texts) => new F64Library(texts.join("\n")));
  return loading;
}
