// Translates WGSL extended with an f64 type into plain WGSL that calls the
// library. f64, vecN<f64> and matCxR<f64> get operators, constructors,
// conversions, swizzles and the numeric built-ins; everything else is copied
// through unchanged, including comments and line breaks.
//
// This is a type-directed rewrite, not a validator: code that does not involve
// f64 is only parsed as far as needed to know its types, and mistakes in it are
// reported by the browser as usual. Use compile() of f64.js, which also links.

export class F64CompileError extends Error {
  constructor(message, line, column) {
    super(`${line}:${column}: ${message}`);
    this.name = "F64CompileError";
    this.line = line;
    this.column = column;
  }
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

const scalar = (name) => ({ kind: "scalar", name });
const vec = (n, element) => ({ kind: "vec", n, element });
const mat = (c, r, element) => ({ kind: "mat", c, r, element });

const F64 = scalar("f64");
const F32 = scalar("f32");
const I32 = scalar("i32");
const U32 = scalar("u32");
const BOOL = scalar("bool");
const ABSTRACT_INT = scalar("abstract int");
const ABSTRACT_FLOAT = scalar("abstract float");
const UNKNOWN = { kind: "unknown" };
const VOID = { kind: "void" };

const elementOf = (t) => (t.kind === "vec" || t.kind === "mat" ? t.element : t);
const isScalar = (t) => t.kind === "scalar";
const isF64 = (t) => elementOf(t) === F64;
const isAbstract = (t) => elementOf(t) === ABSTRACT_INT || elementOf(t) === ABSTRACT_FLOAT;
const withElement = (t, e) =>
  t.kind === "vec" ? vec(t.n, e) : t.kind === "mat" ? mat(t.c, t.r, e) : e;

function typeName(t) {
  switch (t.kind) {
    case "scalar": return t.name;
    case "vec": return `vec${t.n}<${typeName(t.element)}>`;
    case "mat": return `mat${t.c}x${t.r}<${typeName(t.element)}>`;
    case "array": return `array<${typeName(t.element)}>`;
    case "ptr": return `ptr<${typeName(t.element)}>`;
    case "struct": return t.name;
    default: return "a value of unknown type";
  }
}
const sameType = (a, b) => a === b || typeName(a) === typeName(b);

/** Prefix of the library functions for an f64 type. */
const prefixOf = (t) =>
  t.kind === "vec" ? `f64x${t.n}` : t.kind === "mat" ? `f64m${t.c}x${t.r}` : "f64";
const f64TypeCode = (t) =>
  t.kind === "vec" ? `F64x${t.n}` : t.kind === "mat" ? `F64Mat${t.c}x${t.r}` : "F64";

/**
 * Library name of the vector or matrix type that array<t, n> is identical to in
 * the output. Firefox rejects shaders that build the same array type under two
 * names, such as F64x3 and array<F64, 3>.
 */
const arrayTypeCode = (t, n) =>
  !(n >= 2 && n <= 4) ? null : t === F64 ? `F64x${n}` : t.kind === "vec" ? `F64Mat${n}x${t.n}` : null;

const SCALARS = { f64: F64, F64, f32: F32, i32: I32, u32: U32, bool: BOOL, f16: scalar("f16") };
const SHORT_ELEMENTS = { f: F32, h: SCALARS.f16, i: I32, u: U32, d: F64 };

/** Types that need no template arguments: vec3f, mat4x4d, F64x3, ... */
function predeclaredType(name) {
  if (Object.hasOwn(SCALARS, name)) return SCALARS[name];
  if (name === "F64Complex") return vec(2, F64);
  let m = /^vec([234])([fhiud])$/.exec(name);
  if (m) return vec(+m[1], SHORT_ELEMENTS[m[2]]);
  m = /^mat([234])x([234])([fhd])$/.exec(name);
  if (m) return mat(+m[1], +m[2], SHORT_ELEMENTS[m[3]]);
  m = /^F64x([234])$/.exec(name);
  if (m) return vec(+m[1], F64);
  m = /^F64Mat([234])x([234])$/.exec(name);
  if (m) return mat(+m[1], +m[2], F64);
  return null;
}

const isTemplated = (name) =>
  /^(vec[234]|mat[234]x[234]|array|ptr|atomic|bitcast|var|texture_\w+|binding_array)$/.test(name);

// ---------------------------------------------------------------------------
// Built-in functions
// ---------------------------------------------------------------------------

// WGSL and extra names -> library suffix, by number of component-wise arguments
const COMPONENTWISE = {
  1: {
    abs: "abs", sign: "sign", trunc: "trunc", floor: "floor", ceil: "ceil", round: "round",
    fract: "fract", saturate: "saturate", degrees: "degrees", radians: "radians", sqrt: "sqrt",
    inverseSqrt: "inverse_sqrt", exp: "exp", exp2: "exp2", log: "log", log2: "log2", sin: "sin",
    cos: "cos", tan: "tan", asin: "asin", acos: "acos", atan: "atan", sinh: "sinh", cosh: "cosh",
    tanh: "tanh", asinh: "asinh", acosh: "acosh", atanh: "atanh",
    cbrt: "cbrt", exp10: "exp10", expm1: "expm1", log10: "log10", log1p: "log1p", erf: "erf",
    erfc: "erfc", tgamma: "tgamma", lgamma: "lgamma",
  },
  2: { min: "min", max: "max", pow: "pow", atan2: "atan2", step: "step", hypot: "hypot", copysign: "copysign" },
  3: { fma: "fma", clamp: "clamp", mix: "mix", smoothstep: "smoothstep" },
};
const SCALAR_ONLY = {
  isNan: ["f64_is_nan", BOOL], isInf: ["f64_is_inf", BOOL], isFinite: ["f64_is_finite", BOOL],
  sincos: ["f64_sincos", { kind: "struct", name: "F64SinCos", members: new Map([["sin", F64], ["cos", F64]]) }],
  frexp: ["f64_frexp", { kind: "struct", name: "F64Frexp", members: new Map([["fract", F64], ["exp", I32]]) }],
  modf: ["f64_modf", { kind: "struct", name: "F64Modf", members: new Map([["fract", F64], ["whole", F64]]) }],
};

// Constant folding for abstract arguments, in full double precision.
const FOLDABLE = {
  abs: Math.abs, sign: Math.sign, trunc: Math.trunc, floor: Math.floor, ceil: Math.ceil,
  sqrt: Math.sqrt, inverseSqrt: (x) => 1 / Math.sqrt(x), min: Math.min, max: Math.max,
  exp: Math.exp, exp2: (x) => 2 ** x, log: Math.log, log2: Math.log2, pow: Math.pow,
  sin: Math.sin, cos: Math.cos, tan: Math.tan, asin: Math.asin, acos: Math.acos, atan: Math.atan,
  atan2: Math.atan2, sinh: Math.sinh, cosh: Math.cosh, tanh: Math.tanh,
};

const ARITHMETIC = { "+": "add", "-": "sub", "*": "mul", "/": "div", "%": "rem" };
const COMPARISON = { "==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge" };
const PRECEDENCE = {
  "||": 1, "&&": 2, "|": 3, "^": 4, "&": 5, "==": 6, "!=": 6, "<": 6, "<=": 6, ">": 6, ">=": 6,
  "<<": 7, ">>": 7, "+": 8, "-": 8, "*": 9, "/": 9, "%": 9,
};

const TOKEN = new RegExp([
  /(?<space>(?:\s|\/\/[^\n]*|\/\*(?:(?!\*\/)[^])*\*\/)+)/,
  /(?<number>0[xX](?:[\da-fA-F]*\.[\da-fA-F]+|[\da-fA-F]+\.?)(?:[pP][+-]?\d+[fh]?|[iu])?|(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][+-]?\d+)?(?:lf|[fh])?|\d+(?:lf|[iufh])?)/,
  /(?<name>[\p{XID_Start}_][\p{XID_Continue}]*)/,
  // ">" always stands alone here, since it may close a template list.
  /(?<punctuation>->|\+\+|--|&&|\|\||<<=|<<|<=|==|!=|\+=|-=|\*=|\/=|%=|&=|\|=|\^=|[-+*/%&|^~!<>=.,;:(){}[\]@])/,
].map((r) => r.source).join("|"), "uy");

function numberValue(text) {
  const hex = /^0[xX]([\da-fA-F]*)\.?([\da-fA-F]*)(?:[pP]([+-]?\d+))?/.exec(text);
  if (!hex) return parseFloat(text);
  const digits = BigInt(`0x${hex[1]}${hex[2]}` === "0x" ? 0 : `0x${hex[1]}${hex[2]}`);
  return Number(digits) * 2 ** (Number(hex[3] ?? 0) - 4 * hex[2].length);
}

function f64Literal(value) {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value);
  const word = (offset) => `0x${view.getUint32(offset).toString(16).padStart(8, "0")}u`;
  return `vec2<u32>(${word(4)}, ${word(0)})`;
}

// ---------------------------------------------------------------------------
// Compiler. Parsing methods return nodes:
//   pre    white space and comments before the first token
//   code   translated text
//   type
//   value  for constants: a number, a boolean, or an array of them for vectors
// ---------------------------------------------------------------------------

class Compiler {
  constructor(source, library) {
    this.source = source;
    this.library = library;
    this.tokens = this.tokenize(source);
    this.position = 0;
    this.globals = new Map(); // name -> { kind, start, resolved }
    this.scopes = [];
    this.helpers = new Map();
    this.libraryTypes = new Map();
  }

  // --- Tokens ---------------------------------------------------------------

  tokenize(source) {
    const tokens = [];
    let pre = "";
    let index = 0;
    while (index < source.length) {
      TOKEN.lastIndex = index;
      const match = TOKEN.exec(source);
      if (!match) this.failAt(index, `Unexpected character ${JSON.stringify(source[index])}`);
      const { space, number, name } = match.groups;
      if (space !== undefined) {
        pre = space;
      } else {
        tokens.push({ kind: number ? "number" : name ? "name" : "punctuation", text: match[0], pre, index });
        pre = "";
      }
      index = TOKEN.lastIndex;
    }
    tokens.push({ kind: "end", text: "", pre, index });
    return tokens;
  }

  failAt(index, message) {
    const before = this.source.slice(0, index).split("\n");
    throw new F64CompileError(message, before.length, before.at(-1).length + 1);
  }

  fail(message, token = this.tokens[this.position]) {
    this.failAt(token.index, message);
  }

  peek(offset = 0) {
    return this.tokens[Math.min(this.position + offset, this.tokens.length - 1)];
  }

  is(text, offset = 0) {
    const token = this.peek(offset);
    return token.text === text && token.kind !== "end";
  }

  next() {
    const token = this.peek();
    if (token.kind === "end") this.fail("Unexpected end of input");
    this.position++;
    return token;
  }

  /** Consumes a token and returns its full text. */
  expect(text) {
    if (!this.is(text)) this.fail(`Expected "${text}" but found "${this.peek().text}"`);
    const token = this.next();
    return token.pre + token.text;
  }

  accept(text) {
    return this.is(text) ? this.expect(text) : "";
  }

  name() {
    if (this.peek().kind !== "name") this.fail(`Expected a name but found "${this.peek().text}"`);
    return this.next();
  }

  /** The operator at the current position, joining split ">" tokens. */
  operator() {
    const token = this.peek();
    if (token.kind !== "punctuation") return null;
    let text = token.text;
    let length = 1;
    for (const part of text === ">" ? [">", "="] : []) {
      if (this.is(part, length) && this.peek(length).pre === "") {
        text += part;
        length++;
      }
    }
    return { text, length, pre: token.pre, token };
  }

  /** Copies tokens verbatim up to and including a balanced closing `end`. */
  copyUntil(end) {
    let code = "";
    let depth = 0;
    for (;;) {
      const token = this.next();
      code += token.pre + token.text;
      if (depth === 0 && token.text === end) return code;
      if ("([{".includes(token.text)) depth++;
      if (")]}".includes(token.text)) depth--;
    }
  }

  skipBalanced(open, close) {
    let depth = 0;
    do {
      const { text } = this.next();
      if (text === open) depth++;
      if (text === close) depth--;
    } while (depth > 0);
  }

  at(position, action) {
    const saved = [this.position, this.scopes, this.returnType];
    this.position = position;
    this.scopes = [];
    try {
      return action();
    } finally {
      [this.position, this.scopes, this.returnType] = saved;
    }
  }

  // --- Names ----------------------------------------------------------------

  declare(name, entry) {
    this.scopes.at(-1).set(name, entry);
  }

  scoped(action) {
    this.scopes.push(new Map());
    try {
      return action();
    } finally {
      this.scopes.pop();
    }
  }

  /** A local variable, module-scope declaration or library function. */
  lookup(name) {
    for (let i = this.scopes.length - 1; i >= 0; i--) {
      if (this.scopes[i].has(name)) return this.scopes[i].get(name);
    }
    const global = this.globals.get(name);
    if (global) {
      if (!global.resolved) {
        if (global.resolving) this.failAt(this.tokens[global.start].index, `"${name}" refers to itself`);
        global.resolving = true;
        global.resolved = this.at(global.start, () => this.resolveGlobal(global));
        global.resolving = false;
      }
      return global.resolved;
    }
    return this.lookupLibrary(name);
  }

  lookupLibrary(name) {
    if (!/^f64/i.test(name) || !this.library?.has(name)) return null;
    // The aliases and constants stand for f64 types, not for what they expand to.
    const type = predeclaredType(name);
    if (type) return { kind: "type", type };
    if (name.startsWith("F64_")) return { kind: "value", type: F64 };
    if (!this.libraryTypes.has(name)) {
      const inner = new Compiler(this.library.declaration(name), this.library);
      inner.collectGlobals();
      this.libraryTypes.set(name, inner.lookup(name));
    }
    return this.libraryTypes.get(name);
  }

  /** Records where every module-scope declaration starts. */
  collectGlobals() {
    this.position = 0;
    while (this.peek().kind !== "end") {
      while (this.is("@")) {
        this.next();
        this.next();
        if (this.is("(")) this.skipBalanced("(", ")");
      }
      const { text: kind } = this.peek();
      const start = this.position;
      if (["alias", "struct", "fn", "const", "override", "var"].includes(kind)) {
        this.next();
        if (kind === "var" && this.is("<")) while (this.next().text !== ">");
        const { text } = this.name();
        this.globals.set(text, { kind, name: text, start, resolved: null });
      }
      if (kind === "fn") {
        while (!this.is("{")) this.next();
        this.skipBalanced("{", "}");
      } else if (kind === "struct") {
        this.skipBalanced("{", "}");
      } else if (this.is(";")) {
        this.next();
      } else {
        this.copyUntil(";");
      }
    }
    this.position = 0;
  }

  resolveGlobal({ kind, name }) {
    switch (kind) {
      case "alias":
        this.next(); this.name(); this.expect("=");
        return { kind: "type", type: this.type().type };
      case "struct":
        return { kind: "type", type: this.structDeclaration().type };
      case "fn":
        return { kind: "function", ...this.functionHeader() };
      default: {
        const { type, value } = this.variable();
        return { kind: "value", type, value, name };
      }
    }
  }

  // --- Types ----------------------------------------------------------------

  /** Parses a type: { pre, code, type }. */
  type() {
    const token = this.name();
    const { pre, text } = token;
    const plain = (type) => ({ pre, code: isF64(type) ? f64TypeCode(type) : text, type });
    if (this.is("<") && isTemplated(text)) return { pre, ...this.templatedType(token) };
    const entry = this.lookup(text);
    if (entry) {
      if (entry.kind !== "type") this.fail(`"${text}" is not a type`, token);
      return { pre, code: text, type: entry.type };
    }
    return plain(predeclaredType(text) ?? UNKNOWN);
  }

  /** The template list after a type generator, as { code, type }. */
  templatedType(token) {
    const { text } = token;
    let m;
    if ((m = /^vec([234])$/.exec(text)) || (m = /^mat([234])x([234])$/.exec(text))) {
      const open = this.expect("<");
      const element = this.type();
      const close = this.accept(",") + this.expect(">");
      const type = m[2] ? mat(+m[1], +m[2], element.type) : vec(+m[1], element.type);
      if (isF64(type)) return { code: f64TypeCode(type), type };
      return { code: text + open + element.pre + element.code + close, type };
    }
    if (text === "array" || text === "atomic" || text === "ptr" || text === "bitcast") {
      let code = text + this.expect("<");
      if (text === "ptr") {
        const space = this.name();
        code += space.pre + space.text + this.expect(",");
      }
      const element = this.type();
      if (text === "atomic" && isF64(element.type)) this.fail("atomic<f64> is not supported", token);
      code += element.pre + element.code;
      let count;
      while (!this.is(">")) {
        code += this.expect(",");
        if (this.is(">")) break;
        if (text === "array") {
          // Only + and tighter operators, since ">" ends the list.
          count = this.binary(PRECEDENCE["+"]);
          code += count.pre + count.code;
        } else {
          const access = this.name();
          code += access.pre + access.text;
        }
      }
      code += this.expect(">");
      if (text === "array" && isF64(element.type)) {
        const n = count?.value ?? /^(\d+)[iu]$/.exec(count?.code)?.[1];
        code = arrayTypeCode(element.type, Number(n)) ?? code;
      }
      return { code, type: text === "bitcast" ? element.type : { kind: text, element: element.type, count: count?.value } };
    }
    // Textures and anything newer: copy, but remember the sampled type.
    let code = text + this.expect("<");
    const first = this.peek().text;
    code += this.copyUntil(">");
    return { code, type: { kind: "texture", element: predeclaredType(first) ?? F32 } };
  }

  // --- Conversion -----------------------------------------------------------

  /** Converts a constant without a fixed type; other mismatches are errors. */
  materialize(node, target, token) {
    if (!isF64(target)) {
      if (isF64(node.type) && target.kind !== "unknown") {
        this.fail(`Cannot use ${typeName(node.type)} as ${typeName(target)}; convert it explicitly`, token);
      }
      return node;
    }
    if (sameType(node.type, target)) return node;
    if (isAbstract(node.type)) {
      const code = this.constant(node.value, target);
      if (code) return { ...node, code, type: target };
      if (withElement(node.type, F64).kind === target.kind) {
        this.fail("Cannot evaluate this constant in double precision; use f64(...) on its parts", token);
      }
    }
    this.fail(`Expected ${typeName(target)} but found ${typeName(node.type)}${
      node.type.kind !== "unknown" && sameType(withElement(node.type, F64), target) ? `; convert it with ${typeName(target)}(...)` : ""}`, token);
  }

  constant(value, type) {
    if (type === F64 && typeof value === "number") return f64Literal(value);
    if (type.kind === "vec" && Array.isArray(value) && value.length === type.n) {
      return `F64x${type.n}(${value.map(f64Literal).join(", ")})`;
    }
    return null;
  }

  /** The type that a declaration without an explicit one gets. */
  concrete(type) {
    if (!isAbstract(type)) return type;
    return withElement(type, elementOf(type) === ABSTRACT_INT ? I32 : F32);
  }

  /** Reads through pointers, as p.x and p[i] do. */
  loaded(node) {
    if (node.type.kind !== "ptr") return node;
    return { ...node, code: `(*${node.code})`, type: node.type.element };
  }

  helper(name, text) {
    if (!this.helpers.has(name)) this.helpers.set(name, text);
    return name;
  }

  // --- Expressions ----------------------------------------------------------

  expression() {
    return this.binary(1);
  }

  binary(minimum) {
    let left = this.unary();
    for (;;) {
      const operator = this.operator();
      const precedence = operator && PRECEDENCE[operator.text];
      if (!precedence || precedence < minimum) return left;
      this.position += operator.length;
      const right = this.binary(precedence + 1);
      left = this.combine(left, operator, right);
    }
  }

  combine(left, { text: op, pre, token }, right) {
    const plain = (type, value) => ({
      pre: left.pre, code: left.code + pre + op + right.pre + right.code, type, value,
    });
    const isArithmetic = Object.hasOwn(ARITHMETIC, op);
    const isComparison = Object.hasOwn(COMPARISON, op);
    if (isF64(left.type) || isF64(right.type)) {
      if (!isArithmetic && !isComparison) this.fail(`Operator ${op} is not defined for f64`, token);
      return this.combineF64(left, op, right, `${pre}${right.pre}`, token);
    }
    if (isComparison) {
      const shape = left.type.kind === "vec" ? left.type : right.type;
      return plain(shape.kind === "vec" ? vec(shape.n, BOOL) : BOOL);
    }
    if (op === "&&" || op === "||") return plain(BOOL);
    if (!isArithmetic) {
      return plain(isAbstract(left.type) && op !== "<<" && op !== ">>" ? right.type : left.type);
    }
    const type = this.arithmeticType(op, left.type, right.type);
    return plain(type, isAbstract(type) ? this.fold(op, left.value, right.value, type) : undefined);
  }

  /** Result of + - * / % on operands that are not f64, or UNKNOWN. */
  arithmeticType(op, a, b) {
    if (a.kind === "unknown" || b.kind === "unknown") return UNKNOWN;
    const ea = elementOf(a);
    const eb = elementOf(b);
    const element = !isAbstract(ea) ? ea : !isAbstract(eb) ? eb
      : ea === ABSTRACT_FLOAT || eb === ABSTRACT_FLOAT ? ABSTRACT_FLOAT : ABSTRACT_INT;
    return this.arithmeticShape(op, a, b, element) ?? UNKNOWN;
  }

  arithmeticShape(op, a, b, element) {
    if (isScalar(a) && isScalar(b)) return element;
    if (a.kind === "vec" && (isScalar(b) || (b.kind === "vec" && a.n === b.n))) return vec(a.n, element);
    if (isScalar(a) && b.kind === "vec") return vec(b.n, element);
    if (op === "*") {
      if (a.kind === "mat" && isScalar(b)) return mat(a.c, a.r, element);
      if (isScalar(a) && b.kind === "mat") return mat(b.c, b.r, element);
      if (a.kind === "mat" && b.kind === "vec" && a.c === b.n) return vec(a.r, element);
      if (a.kind === "vec" && b.kind === "mat" && a.n === b.r) return vec(b.c, element);
      if (a.kind === "mat" && b.kind === "mat" && a.c === b.r) return mat(b.c, a.r, element);
    }
    if ((op === "+" || op === "-") && a.kind === "mat" && b.kind === "mat" && a.c === b.c && a.r === b.r) {
      return mat(a.c, a.r, element);
    }
    return null;
  }

  fold(op, a, b, type) {
    if (Array.isArray(a) || Array.isArray(b)) {
      const n = Array.isArray(a) ? a.length : b.length;
      const component = (v, i) => (Array.isArray(v) ? v[i] : v);
      const result = Array.from({ length: n }, (_, i) =>
        this.fold(op, component(a, i), component(b, i), elementOf(type)));
      return result.includes(undefined) ? undefined : result;
    }
    if (typeof a !== "number" || typeof b !== "number") return undefined;
    switch (op) {
      case "+": return a + b;
      case "-": return a - b;
      case "*": return a * b;
      case "/": return type === ABSTRACT_INT ? Math.trunc(a / b) : a / b;
      default: return a % b;
    }
  }

  combineF64(left, op, right, space, token) {
    // Keep line breaks and comments between the operands, but not plain spaces.
    const gap = /^ *$/.test(space) ? " " : space;
    const adapt = (node) => (isAbstract(node.type) ? this.materialize(node, withElement(node.type, F64), token) : node);
    const a = adapt(left);
    const b = adapt(right);
    for (const node of [a, b]) {
      if (!isF64(node.type)) {
        this.fail(`Cannot combine ${typeName(a.type)} and ${typeName(b.type)} with ${op}${
          node.type.kind === "unknown" ? "" : `; convert the ${typeName(node.type)} with ${typeName(withElement(node.type, F64))}(...)`}`, token);
      }
    }
    const node = (code, type, value) => ({ pre: left.pre, code, type, value });

    if (Object.hasOwn(COMPARISON, op)) {
      if (!sameType(a.type, b.type) || a.type.kind === "mat") {
        this.fail(`Cannot compare ${typeName(a.type)} with ${typeName(b.type)}`, token);
      }
      return node(`${prefixOf(a.type)}_${COMPARISON[op]}(${a.code},${gap}${b.code})`,
        a.type.kind === "vec" ? vec(a.type.n, BOOL) : BOOL);
    }

    const type = this.arithmeticShape(op, a.type, b.type, F64);
    if (!type) this.fail(`Cannot combine ${typeName(a.type)} and ${typeName(b.type)} with ${op}`, token);
    const value = this.fold(op, a.value, b.value, type);
    const folded = value !== undefined && this.constant(value, type);
    if (folded) return node(folded, type, value);

    const call = (name, x, y) => node(`${name}(${x},${gap}${y})`, type);
    const pa = prefixOf(a.type);
    const pb = prefixOf(b.type);
    const splat = (x, t) => `f64x${t.n}_splat(${x.code})`;
    if (a.type.kind === b.type.kind && a.type.kind !== "mat") return call(`${pa}_${ARITHMETIC[op]}`, a.code, b.code);
    if (a.type.kind === "vec" && b.type === F64) {
      return op === "*" ? call(`${pa}_scale`, a.code, b.code) : call(`${pa}_${ARITHMETIC[op]}`, a.code, splat(b, a.type));
    }
    if (a.type === F64 && b.type.kind === "vec") return call(`${pb}_${ARITHMETIC[op]}`, splat(a, b.type), b.code);
    if (a.type.kind === "mat" && b.type === F64) return call(`${pa}_scale`, a.code, b.code);
    if (a.type === F64) return call(`${pb}_scale`, b.code, a.code);
    if (op !== "*") return call(`${pa}_${ARITHMETIC[op]}`, a.code, b.code);
    if (b.type.kind === "vec") return call(`${pa}_mul_vec`, a.code, b.code);
    return call(`${pa}_mul_${pb}`, a.code, b.code);
  }

  unary() {
    const token = this.peek();
    if (token.kind === "punctuation" && "-!~&*".includes(token.text)) {
      this.next();
      const operand = this.unary();
      const { type, value } = operand;
      const node = (code, t, v) => ({ pre: token.pre, code, type: t, value: v });
      const plain = (t, v) => node(token.text + operand.pre + operand.code, t, v);
      switch (token.text) {
        case "-": {
          const negated = Array.isArray(value) ? value.map((x) => -x) : typeof value === "number" ? -value : undefined;
          if (!isF64(type)) return plain(type, isAbstract(type) ? negated : undefined);
          const folded = negated !== undefined && this.constant(negated, type);
          if (folded) return node(folded, type, negated);
          if (type.kind === "mat") this.fail("Unary minus is not defined for matrices", token);
          return node(`${prefixOf(type)}_neg(${operand.pre}${operand.code})`, type);
        }
        case "&": return plain({ kind: "ptr", element: type });
        case "*": return plain(type.kind === "ptr" ? type.element : UNKNOWN);
        default:
          if (isF64(type)) this.fail(`Operator ${token.text} is not defined for f64`, token);
          return plain(type);
      }
    }
    return this.postfix(this.primary());
  }

  primary() {
    const token = this.next();
    const { pre, text } = token;
    if (token.kind === "number") {
      const value = numberValue(text);
      const isHex = /^0[xX]/.test(text);
      if (text.endsWith("lf")) return { pre, code: f64Literal(value), type: F64, value };
      if (/u$/.test(text)) return { pre, code: text, type: U32 };
      if (/i$/.test(text)) return { pre, code: text, type: I32 };
      if (isHex ? /p.*f$/i.test(text) : /f$/.test(text)) return { pre, code: text, type: F32 };
      if (isHex ? /p.*h$/i.test(text) : /h$/.test(text)) return { pre, code: text, type: SCALARS.f16 };
      return { pre, code: text, type: (isHex ? /[.p]/i : /[.e]/i).test(text) ? ABSTRACT_FLOAT : ABSTRACT_INT, value };
    }
    if (text === "(") {
      const inner = this.expression();
      const close = this.expect(")");
      return { ...inner, pre, code: `(${inner.pre}${inner.code}${close}` };
    }
    if (token.kind !== "name") this.fail(`Unexpected "${text}"`, token);
    if (text === "true" || text === "false") return { pre, code: text, type: BOOL };

    if (this.is("<") && isTemplated(text)) {
      const { code, type } = this.templatedType(token);
      if (text === "bitcast") {
        const args = this.arguments();
        const [source] = args.nodes;
        const pair = vec(2, U32);
        if (source && (isF64(type) || isF64(source.type))) { // same bits as vec2<u32>
          if (type === F64 && sameType(source.type, pair)) return { pre, code: `f64_from_bits${args.code}`, type };
          if (source.type === F64 && sameType(type, pair)) return { pre, code: `f64_to_bits${args.code}`, type };
          this.fail("bitcast of f64 is only defined to and from vec2<u32>", token);
        }
        return { pre, code: code + args.code, type };
      }
      return this.construct(type, code, token);
    }
    const entry = this.lookup(text);
    if (entry?.kind === "type") return this.construct(entry.type, text, token);
    if (entry?.kind === "function") return this.callFunction(entry, token);
    if (entry) {
      // Constants of abstract or f64 type keep their value for folding.
      return { pre, code: text, type: entry.type, value: entry.value };
    }
    if (!this.is("(")) return { pre, code: text, type: UNKNOWN };
    const predeclared = predeclaredType(text);
    if (predeclared) return this.construct(predeclared, isF64(predeclared) ? f64TypeCode(predeclared) : text, token);
    if (/^(vec[234]|mat[234]x[234]|array)$/.test(text)) return this.inferConstructor(token);
    return this.callBuiltin(token);
  }

  postfix(node) {
    for (;;) {
      if (this.is(".")) {
        const dot = this.next();
        const member = this.name();
        const base = isF64(node.type.element ?? VOID) || node.type.element?.kind === "struct" ? this.loaded(node) : node;
        const type = base.type.kind === "ptr" ? base.type.element : base.type;
        const text = dot.pre + "." + member.pre + member.text;
        if (type.kind === "struct") {
          const memberType = type.members.get(member.text);
          if (!memberType) this.fail(`${type.name} has no member "${member.text}"`, member);
          node = { pre: base.pre, code: base.code + text, type: memberType };
        } else if (type.kind === "vec") {
          node = this.swizzle(base, type, member, text);
        } else {
          node = { pre: base.pre, code: base.code + text, type: UNKNOWN };
        }
      } else if (this.is("[")) {
        const open = this.expect("[");
        const index = this.expression();
        const close = this.expect("]");
        const base = isF64(node.type.element ?? VOID) ? this.loaded(node) : node;
        const type = base.type.kind === "ptr" ? base.type.element : base.type;
        const element = type.kind === "mat" ? vec(type.r, type.element)
          : type.kind === "vec" || type.kind === "array" ? type.element : UNKNOWN;
        node = { pre: base.pre, code: base.code + open + index.pre + index.code + close, type: element };
      } else {
        return node;
      }
    }
  }

  swizzle(base, type, member, text) {
    const letters = /^[xyzw]{1,4}$/.test(member.text) ? "xyzw" : /^[rgba]{1,4}$/.test(member.text) ? "rgba" : "";
    const indices = [...member.text].map((c) => letters.indexOf(c));
    if (!letters || indices.some((i) => i >= type.n)) {
      this.fail(`${typeName(type)} has no component "${member.text}"`, member);
    }
    const result = indices.length === 1 ? type.element : vec(indices.length, type.element);
    if (!isF64(type)) return { pre: base.pre, code: base.code + text, type: result };
    if (indices.length === 1) return { pre: base.pre, code: `${base.code}[${indices[0]}]`, type: F64 };
    const n = indices.length;
    const name = this.helper(`f64u_swizzle${type.n}_${indices.join("")}`,
      `fn f64u_swizzle${type.n}_${indices.join("")}(v: F64x${type.n}) -> F64x${n} {\n` +
      `  return F64x${n}(${indices.map((i) => `v[${i}]`).join(", ")});\n}`);
    return { pre: base.pre, code: `${name}(${base.code})`, type: result };
  }

  /** Parenthesized arguments: nodes, and their text with the parentheses. */
  arguments() {
    const nodes = [];
    const open = this.expect("(");
    let code = open;
    while (!this.is(")")) {
      const node = this.expression();
      nodes.push(node);
      code += node.pre + node.code;
      if (this.is(")")) break;
      code += this.expect(",");
    }
    const close = this.expect(")");
    return { nodes, code: code + close, close: close.slice(0, -1) };
  }

  /** Text of a call with (possibly rewritten) argument nodes. */
  callText(name, nodes, close = "") {
    return `${name}(${nodes.map((n, i) => (i && !n.pre ? " " : n.pre) + n.code).join(",")}${close})`;
  }

  callFunction({ parameters, result }, token) {
    const args = this.arguments();
    const nodes = args.nodes.map((n, i) => (parameters[i] ? this.materialize(n, parameters[i], token) : n));
    if (nodes.length !== parameters.length) {
      this.fail(`${token.text} takes ${parameters.length} arguments, not ${nodes.length}`, token);
    }
    return { pre: token.pre, code: this.callText(token.text, nodes, args.close), type: result };
  }

  // --- Constructors and conversions -----------------------------------------

  inferConstructor(token) {
    const start = this.position;
    const { nodes, code } = this.arguments();
    const { pre, text } = token;
    const f64 = nodes.find((n) => isF64(n.type));
    if (text === "array") {
      const first = nodes.find((n) => !isAbstract(n.type)) ?? nodes[0];
      const type = { kind: "array", element: first ? this.concrete(first.type) : UNKNOWN, count: nodes.length };
      if (!f64) return { pre, code: text + code, type };
      const name = arrayTypeCode(f64.type, nodes.length) ?? `array<${f64TypeCode(f64.type)}, ${nodes.length}>`;
      return { pre, code: this.callText(name, nodes.map((n) => this.materialize(n, f64.type, token))), type };
    }
    const m = /(\d)(?:x(\d))?$/.exec(text);
    const shape = (e) => (m[2] ? mat(+m[1], +m[2], e) : vec(+m[1], e));
    if (f64) {
      this.position = start;
      return this.construct(shape(F64), "", token);
    }
    const elements = nodes.map((n) => elementOf(n.type));
    const element = elements.find((e) => e.kind === "unknown") ?? elements.find((e) => !isAbstract(e)) ??
      (elements.includes(ABSTRACT_FLOAT) ? ABSTRACT_FLOAT : ABSTRACT_INT);
    let value;
    if (!m[2] && isAbstract(element)) {
      const flat = nodes.flatMap((n) => n.value);
      const n = +m[1];
      if (!flat.includes(undefined)) value = flat.length === 1 ? Array(n).fill(flat[0]) : flat.length === n ? flat : undefined;
    }
    return { pre, code: text + code, type: shape(element), value };
  }

  construct(type, typeCode, token) {
    if (!this.is("(")) return { pre: token.pre, code: typeCode, type: UNKNOWN };
    const args = this.arguments();
    const { nodes } = args;
    const { pre } = token;
    const node = (code, value) => ({ pre, code, type, value });
    const plain = () => node(typeCode + args.code);

    if (type.kind === "struct" || type.kind === "array") {
      const members = type.kind === "struct" ? [...type.members.values()] : nodes.map(() => type.element);
      return node(this.callText(typeCode, nodes.map((n, i) => this.materialize(n, members[i] ?? UNKNOWN, token)), args.close));
    }
    if (isF64(type)) return this.constructF64(type, nodes, args, token);
    if (!nodes.some((n) => isF64(n.type))) return plain();

    // f64 -> another element type
    const target = elementOf(type);
    const [source] = nodes;
    if (nodes.length === 1 && source.type.kind === type.kind) {
      const inner = `${source.pre}${source.code}${args.close}`;
      if (type.kind === "mat" && target === F32) return node(`${prefixOf(source.type)}_to_f32(${inner})`);
      if (type.kind !== "mat" && (type.kind === "scalar" || type.n === source.type.n)) {
        const prefix = prefixOf(source.type);
        if ([F32, I32, U32].includes(target)) return node(`${prefix}_to_${target.name}(${inner})`);
        if (target.name === "f16") return node(`${typeCode}(${prefix}_to_f32(${inner}))`);
        if (type === BOOL) return node(`f64_ne(${inner}, F64_ZERO)`);
      }
    }
    this.fail(`Cannot construct ${typeName(type)} from ${nodes.map((n) => typeName(n.type)).join(", ")}`, token);
  }

  /** One component or whole vector converted to f64, or null. */
  toF64(node) {
    const target = withElement(node.type, F64);
    if (isF64(node.type)) return node;
    if (isAbstract(node.type)) {
      const code = this.constant(node.value, target);
      return code && { ...node, code, type: target };
    }
    const element = elementOf(node.type);
    const prefix = prefixOf(target);
    if (node.type.kind === "mat") return element === F32 ? { ...node, code: `${prefix}_from_f32(${node.code})`, type: target } : null;
    if ([F32, I32, U32].includes(element)) {
      return { ...node, code: `${prefix}_from_${element.name}(${node.code})`, type: target };
    }
    if (element.name === "f16") {
      const single = isScalar(node.type) ? "f32" : `vec${node.type.n}<f32>`;
      return { ...node, code: `${prefix}_from_f32(${single}(${node.code}))`, type: target };
    }
    if (node.type === BOOL) return { ...node, code: `select(F64_ZERO, F64_ONE, ${node.code})`, type: F64 };
    return null;
  }

  constructF64(type, nodes, args, token) {
    const { pre } = token;
    const name = f64TypeCode(type);
    const node = (code, value) => ({ pre, code, type, value });
    const mismatch = () => this.fail(
      `Cannot construct ${typeName(type)} from ${nodes.map((n) => typeName(n.type)).join(", ")}`, token);
    if (nodes.length === 0) {
      const zero = type === F64 ? 0 : type.kind === "vec" ? Array(type.n).fill(0) : undefined;
      return node(zero === undefined ? `${name}()` : this.constant(zero, type), zero);
    }
    // A single argument converts; components of a list must already be f64.
    if (nodes.length === 1) {
      const converted = this.toF64(nodes[0]) ?? mismatch();
      const text = `${converted.pre}${converted.code}`;
      if (sameType(converted.type, type)) return node(converted.code, converted.value);
      if (type.kind === "vec" && (isF64(nodes[0].type) || isAbstract(nodes[0].type)) && converted.type === F64) {
        if (typeof converted.value === "number") {
          const value = Array(type.n).fill(converted.value);
          return node(this.constant(value, type), value);
        }
        return node(`f64x${type.n}_splat(${text})`);
      }
      mismatch();
    }
    const parts = nodes.map((n) => (isAbstract(n.type) || isF64(n.type) ? this.toF64(n) : null) ?? mismatch());
    if (type.kind === "mat") {
      if (parts.length === type.c && parts.every((p) => p.type.kind === "vec" && p.type.n === type.r)) {
        return node(this.callText(name, parts, args.close));
      }
      if (parts.length === type.c * type.r && parts.every((p) => p.type === F64)) {
        const columns = Array.from({ length: type.c }, (_, c) => ({
          pre: "", code: this.callText(`F64x${type.r}`, parts.slice(c * type.r, (c + 1) * type.r)),
        }));
        return node(this.callText(name, columns, args.close));
      }
      mismatch();
    }
    const sizes = parts.map((p) => (p.type === F64 ? 1 : p.type.kind === "vec" ? p.type.n : NaN));
    if (type.kind !== "vec" || sizes.reduce((a, b) => a + b) !== type.n) mismatch();
    const values = parts.flatMap((p) => p.value);
    if (!values.includes(undefined)) return node(this.constant(values, type), values);
    if (sizes.every((s) => s === 1)) return node(this.callText(name, parts, args.close));
    const helper = this.helper(`f64u_vec${sizes.join("")}`,
      `fn f64u_vec${sizes.join("")}(${sizes.map((s, i) => `p${i}: ${s === 1 ? "F64" : `F64x${s}`}`).join(", ")}) -> ${name} {\n` +
      `  return ${name}(${sizes.flatMap((s, i) => (s === 1 ? [`p${i}`] : Array.from({ length: s }, (_, j) => `p${i}[${j}]`))).join(", ")});\n}`);
    return node(this.callText(helper, parts, args.close));
  }

  // --- Built-in functions ---------------------------------------------------

  callBuiltin(token) {
    const { text, pre } = token;
    const args = this.arguments();
    const { nodes } = args;
    const f64 = nodes.find((n) => isF64(n.type));
    if (!f64) {
      const { type, value } = this.builtinResult(text, nodes);
      return { pre, code: text + args.code, type, value };
    }
    const call = (name, list, type) => ({ pre, code: this.callText(name, list, args.close), type });
    const all = (type) => nodes.map((n) => this.materialize(n, type, token));
    const wrongCount = (n) => {
      if (nodes.length !== n) this.fail(`${text} takes ${n} argument${n > 1 ? "s" : ""}, not ${nodes.length}`, token);
    };
    // The widest f64 argument decides, so that mix(vec, vec, scalar) works.
    const shape = nodes.map((n) => n.type).filter(isF64).sort((a, b) => (b.n ?? 1) - (a.n ?? 1))[0];
    const prefix = prefixOf(shape);

    for (const count of [1, 2, 3]) {
      if (!Object.hasOwn(COMPONENTWISE[count], text)) continue;
      wrongCount(count);
      if (shape.kind === "mat") this.fail(`${text} is not defined for matrices`, token);
      if (text === "mix" && shape.kind === "vec" && isScalar(nodes[2].type)) {
        const t = this.materialize(nodes[2], F64, token);
        nodes[2] = { ...t, code: `${prefix}_splat(${t.code})`, type: shape };
      }
      return call(`${prefix}_${COMPONENTWISE[count][text]}`, all(shape), shape);
    }
    if (Object.hasOwn(SCALAR_ONLY, text)) {
      wrongCount(1);
      if (shape !== F64) this.fail(`${text} is only defined for scalar f64`, token);
      return call(SCALAR_ONLY[text][0], nodes, SCALAR_ONLY[text][1]);
    }
    const isVector = shape.kind === "vec";
    switch (text) {
      case "length":
        wrongCount(1);
        if (shape.kind !== "mat") return call(isVector ? `${prefix}_length` : "f64_abs", nodes, F64);
        break;
      case "distance":
        wrongCount(2);
        if (isVector) return call(`${prefix}_distance`, all(shape), F64);
        if (shape === F64) return { pre, code: `f64_abs(${this.callText("f64_sub", all(F64), args.close)})`, type: F64 };
        break;
      case "dot":
        wrongCount(2);
        if (isVector) return call(`${prefix}_dot`, all(shape), F64);
        break;
      case "normalize":
        wrongCount(1);
        if (isVector) return call(`${prefix}_normalize`, nodes, shape);
        break;
      case "cross":
        wrongCount(2);
        if (shape.n === 3) return call("f64x3_cross", all(shape), shape);
        break;
      case "reflect":
        wrongCount(2);
        if (isVector) return call(`${prefix}_reflect`, all(shape), shape);
        break;
      case "faceForward":
        wrongCount(3);
        if (isVector) return call(`${prefix}_face_forward`, all(shape), shape);
        break;
      case "refract":
        wrongCount(3);
        if (isVector) {
          return call(`${prefix}_refract`, [
            ...nodes.slice(0, 2).map((n) => this.materialize(n, shape, token)), this.materialize(nodes[2], F64, token),
          ], shape);
        }
        break;
      case "ldexp":
        wrongCount(2);
        return call(`${prefix}_ldexp`, nodes, shape);
      case "transpose":
        wrongCount(1);
        if (shape.kind === "mat") return call(`${prefix}_transpose`, nodes, mat(shape.r, shape.c, F64));
        break;
      case "determinant":
      case "inverse":
        wrongCount(1);
        if (shape.kind === "mat" && shape.c === shape.r) {
          return call(`${prefix}_${text}`, nodes, text === "inverse" ? shape : F64);
        }
        break;
      case "select": {
        wrongCount(3);
        const values = nodes.slice(0, 2).map((n) => this.materialize(n, shape, token));
        const condition = nodes[2];
        if (shape === F64) return call("select", [...values, condition], F64);
        if (isVector && condition.type.kind === "vec") return call(`${prefix}_select`, [...values, condition], shape);
        if (isVector) {
          return call(`${prefix}_select`, [...values, { ...condition, code: `vec${shape.n}<bool>(${condition.code})` }], shape);
        }
        break;
      }
      default:
    }
    this.fail(`${text}(${nodes.map((n) => typeName(n.type)).join(", ")}) is not available for f64`, token);
  }

  /** Result of a built-in function without f64 arguments. */
  builtinResult(name, nodes) {
    const types = nodes.map((n) => n.type);
    const first = types[0] ?? VOID;
    const result = (type) => ({ type });
    if (Object.hasOwn(FOLDABLE, name) && nodes.length && types.every((t) => isScalar(t) && isAbstract(t)) &&
        nodes.every((n) => typeof n.value === "number")) {
      const value = FOLDABLE[name](...nodes.map((n) => n.value));
      const keepsInt = ["abs", "min", "max", "sign"].includes(name) && types.every((t) => t === ABSTRACT_INT);
      return { type: keepsInt ? ABSTRACT_INT : ABSTRACT_FLOAT, value };
    }
    if (/^(arrayLength|pack\w+|dot4\w+|textureNum\w+)$/.test(name)) return result(name === "dot4I8Packed" ? I32 : U32);
    if (/^(any|all)$/.test(name)) return result(BOOL);
    if (/^(dot|length|distance|determinant)$/.test(name)) return result(elementOf(first));
    if (name === "transpose") return result(first.kind === "mat" ? mat(first.r, first.c, first.element) : UNKNOWN);
    if (/^unpack4x8/.test(name)) return result(vec(4, F32));
    if (/^unpack2x16/.test(name)) return result(vec(2, F32));
    if (/^unpack4x[IU]8|^unpack4x\w+/.test(name)) return result(vec(4, /I8/.test(name) ? I32 : U32));
    if (/^atomic(Load|Add|Sub|Max|Min|And|Or|Xor|Exchange)$/.test(name)) {
      return result(first.element?.kind === "atomic" ? first.element.element : UNKNOWN);
    }
    if (name === "workgroupUniformLoad") return result(first.element ?? UNKNOWN);
    if (name === "textureLoad" || /^textureSample(?!Compare)/.test(name)) {
      return result(first.kind === "texture" ? vec(4, isScalar(first.element) ? first.element : F32) : UNKNOWN);
    }
    if (/^(texture|atomic|subgroup|quad|frexp|modf|storage|workgroup)/.test(name)) return result(UNKNOWN);
    // Everything else returns the common type of its arguments.
    return result(types.find((t) => t.kind !== "unknown" && !isAbstract(t) && elementOf(t) !== BOOL) ?? first);
  }

  // --- Declarations ---------------------------------------------------------

  attributes() {
    let code = "";
    while (this.is("@")) {
      code += this.expect("@");
      const name = this.name();
      code += name.pre + name.text;
      if (this.is("(")) code += this.expect("(") + this.copyUntil(")");
    }
    return code;
  }

  structDeclaration() {
    let code = this.expect("struct");
    const name = this.name();
    code += name.pre + name.text + this.expect("{");
    const members = new Map();
    while (!this.is("}")) {
      code += this.attributes();
      const member = this.name();
      code += member.pre + member.text + this.expect(":");
      const type = this.type();
      code += type.pre + type.code + this.accept(",");
      members.set(member.text, type.type);
    }
    code += this.expect("}");
    return { code, type: { kind: "struct", name: name.text, members } };
  }

  functionHeader() {
    let code = this.expect("fn");
    const name = this.name();
    code += name.pre + name.text + this.expect("(");
    const names = [];
    const parameters = [];
    while (!this.is(")")) {
      code += this.attributes();
      const parameter = this.name();
      code += parameter.pre + parameter.text + this.expect(":");
      const type = this.type();
      code += type.pre + type.code + this.accept(",");
      names.push(parameter.text);
      parameters.push(type.type);
    }
    code += this.expect(")");
    let result = VOID;
    if (this.is("->")) {
      code += this.expect("->") + this.attributes();
      const type = this.type();
      code += type.pre + type.code;
      result = type.type;
    }
    return { code, names, parameters, result };
  }

  /** const, override, let or var, without the semicolon. */
  variable() {
    const keyword = this.next();
    let code = keyword.pre + keyword.text;
    if (keyword.text === "var" && this.is("<")) code += this.expect("<") + this.copyUntil(">");
    const name = this.name();
    code += name.pre + name.text;
    let type = null;
    if (this.is(":")) {
      const colon = this.expect(":");
      const declared = this.type();
      code += colon + declared.pre + declared.code;
      type = declared.type;
    }
    let value;
    if (this.is("=")) {
      code += this.expect("=");
      let node = this.expression();
      if (type) node = this.materialize(node, type, name);
      code += node.pre + node.code;
      type ??= keyword.text === "const" ? node.type : this.concrete(node.type);
      if (keyword.text === "const") {
        value = node.value;
        if (/\bf64\w*_\w+\(/.test(node.code)) {
          this.fail("Constant f64 expressions are limited to literals, + - * / % and constructors; use let or var", name);
        }
      }
    }
    if (keyword.text === "override" && type && isF64(type)) this.fail("override cannot have type f64", name);
    return { code, name: name.text, type: type ?? UNKNOWN, value };
  }

  // --- Statements -----------------------------------------------------------

  block() {
    let code = this.attributes() + this.expect("{");
    this.scoped(() => {
      while (!this.is("}")) code += this.statement();
    });
    return code + this.expect("}");
  }

  statement() {
    const attributes = this.attributes();
    const token = this.peek();
    const expression = () => {
      const node = this.expression();
      return node.pre + node.code;
    };
    switch (token.kind === "name" || token.text === "{" || token.text === ";" ? token.text : "") {
      case ";": return attributes + this.expect(";");
      case "{": return attributes + this.block();
      case "if": {
        let code = attributes + this.expect("if") + expression() + this.block();
        while (this.is("else")) {
          code += this.expect("else");
          if (this.is("if")) code += this.expect("if") + expression();
          code += this.block();
        }
        return code;
      }
      case "while": return attributes + this.expect("while") + expression() + this.block();
      case "loop": return attributes + this.expect("loop") + this.block();
      case "continuing": return this.expect("continuing") + this.block();
      case "for":
        return this.scoped(() => {
          let code = attributes + this.expect("for") + this.expect("(");
          if (!this.is(";")) code += this.simpleStatement(true);
          code += this.expect(";");
          if (!this.is(";")) code += expression();
          code += this.expect(";");
          if (!this.is(")")) code += this.simpleStatement(true);
          return code + this.expect(")") + this.block();
        });
      case "switch": {
        let code = attributes + this.expect("switch") + expression() + this.attributes() + this.expect("{");
        while (!this.is("}")) {
          if (this.is("default")) {
            code += this.expect("default");
          } else {
            code += this.expect("case");
            while (!this.is(":") && !this.is("{")) {
              code += (this.is("default") ? this.expect("default") : expression()) + this.accept(",");
            }
          }
          code += this.accept(":") + this.block();
        }
        return code + this.expect("}");
      }
      case "return": {
        let code = this.expect("return");
        if (!this.is(";")) {
          const node = this.materialize(this.expression(), this.returnType, token);
          code += (node.pre || " ") + node.code;
        }
        return code + this.expect(";");
      }
      case "break": {
        let code = this.expect("break");
        if (this.is("if")) code += this.expect("if") + expression();
        return code + this.expect(";");
      }
      case "continue": case "discard": return this.expect(token.text) + this.expect(";");
      case "const_assert": return this.expect("const_assert") + expression() + this.expect(";");
      default: return attributes + this.simpleStatement(false) + this.expect(";");
    }
  }

  /** Declaration, assignment, increment or call, without the semicolon. */
  simpleStatement(inFor) {
    const token = this.peek();
    if (["let", "var", "const"].includes(token.text)) {
      const { code, name, type, value } = this.variable();
      this.declare(name, { kind: "value", type, value });
      return code;
    }
    if (token.text === "_" && this.is("=", 1)) {
      const code = this.expect("_") + this.expect("=");
      const node = this.expression();
      return code + node.pre + node.code;
    }
    const target = this.unary();
    const operator = this.operator();
    const text = operator?.text ?? "";
    if (text === "++" || text === "--") {
      if (isF64(target.type)) this.fail(`${text} is not defined for f64; use ${text[0]}= 1.0`, operator.token);
      return target.pre + target.code + this.expect(text);
    }
    if (text === "=") {
      const equals = this.expect("=");
      const node = this.materialize(this.expression(), target.type, operator.token);
      return target.pre + target.code + equals + node.pre + node.code;
    }
    if (/^(<<|>>|[-+*/%&|^])=$/.test(text)) {
      this.position += operator.length;
      const node = this.expression();
      if (!isF64(target.type)) {
        if (isF64(node.type)) this.materialize(node, target.type, operator.token);
        return target.pre + target.code + operator.pre + text + node.pre + node.code;
      }
      const combine = (left) => {
        const result = this.combine(left, { ...operator, text: text.slice(0, -1), pre: "" }, node);
        if (!sameType(result.type, target.type)) {
          this.fail(`Cannot assign ${typeName(result.type)} to ${typeName(target.type)}`, operator.token);
        }
        return result.code;
      };
      if (!/\w\s*\(/.test(target.code)) {
        return `${target.pre}${target.code}${operator.pre}= ${combine({ ...target, pre: "", value: undefined })}`;
      }
      // Evaluate a target with calls in it only once.
      if (inFor) this.fail("Compound assignment to a target with function calls is not supported here", operator.token);
      const place = combine({ pre: "", code: "(*f64u_target)", type: target.type });
      return `${target.pre}{ let f64u_target = &${target.code}; *f64u_target = ${place}; }`.replace(/ \}$/, " } ");
    }
    return target.pre + target.code; // a function call
  }

  // --- Module ---------------------------------------------------------------

  module() {
    this.collectGlobals();
    let code = "";
    while (this.peek().kind !== "end") {
      const attributes = this.attributes();
      const token = this.peek();
      code += attributes;
      switch (token.text) {
        case "enable":
          if (this.is("f64", 1) && this.is(";", 2)) {
            code += token.pre; // "enable f64;" is accepted and dropped
            this.position += 3;
            break;
          }
          code += this.copyUntil(";");
          break;
        case "requires": case "diagnostic": case ";":
          code += this.copyUntil(";");
          break;
        case "alias": {
          code += this.expect("alias");
          const name = this.name();
          code += name.pre + name.text + this.expect("=");
          const type = this.type();
          code += type.pre + type.code + this.expect(";");
          break;
        }
        case "struct":
          code += this.structDeclaration().code;
          break;
        case "const": case "override": case "var":
          code += this.variable().code + this.expect(";");
          break;
        case "const_assert": {
          code += this.expect("const_assert");
          const node = this.expression();
          code += node.pre + node.code + this.expect(";");
          break;
        }
        case "fn": {
          const header = this.functionHeader();
          this.returnType = header.result;
          code += header.code + this.scoped(() => {
            header.names.forEach((name, i) => this.declare(name, { kind: "value", type: header.parameters[i] }));
            return this.block();
          });
          break;
        }
        default:
          this.fail(`Unexpected "${token.text}"`);
      }
    }
    code += this.peek().pre;
    return [code, ...this.helpers.values()].join("\n\n");
  }
}

/** Plain WGSL for `source`; `library` is an F64Library. */
export function compile(source, library) {
  return new Compiler(source.replaceAll("\r\n", "\n"), library).module();
}
