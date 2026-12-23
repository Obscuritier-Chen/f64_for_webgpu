# f64 for WebGPU

WebGPU 没有双精度浮点。这个项目用 `u32` 整数运算补上它，并提供配套的数学函数、线性代数、语法支持和 GPU 数值算法。无依赖，无构建步骤。

| 层 | 文件 | 内容 |
|---|---|---|
| 算法 | [f64_compute.js](f64_compute.js) | 逐元素计算、求和、排序、矩阵乘、解方程、FFT 等，直接在 JS 里调用 |
| 语法 | [f64_compiler.js](f64_compiler.js) | 在 WGSL 里直接写 `f64`、`vec3<f64>` 和 `a * b + sin(c)` |
| 线性代数 | [f64_linalg.wgsl](f64_linalg.wgsl)、[f64_complex.wgsl](f64_complex.wgsl) | 向量、2×2 到 4×4 的矩阵、复数 |
| 数学 | [f64_math.wgsl](f64_math.wgsl) | 指数、对数、三角、双曲、误差函数、伽马函数等 |
| 核心 | [f64.wgsl](f64.wgsl) | IEEE 754 算术、比较、取整、转换 |

## 用法一：直接调用算法

```js
import { F64Compute } from "./f64_compute.js";

const gpu = await F64Compute.create();
const x = gpu.array([1, 2, 3, 4]); // 数组或 Float64Array

const y = await gpu.map("sin(x) * s + 0.1", { x, s: 2 }); // 任意表达式
console.log(await y.read());   // Float64Array
console.log(await gpu.sum(y)); // number
```

| 方法 | 说明 |
|---|---|
| `map(表达式, { 名字: 数组或数字 })` | 逐元素计算，`i` 是下标（`u32`，参与运算时写 `f64(i)`） |
| `sum` `min` `max` `dot` `norm` | 归约，返回 JS 数字 |
| `cumsum(x)` | 前缀和 |
| `sort(x)` | 升序，与 `Float64Array.prototype.sort` 顺序相同 |
| `matmul(a, b, { rows, inner, columns })` | 矩阵乘，行优先存储；省略 `columns` 即矩阵乘向量 |
| `solve(a, b, { columns })` | 列主元高斯消元，矩阵奇异时抛出异常 |
| `spmv({ rowOffsets, columnIndices, values }, x)` | CSR 稀疏矩阵乘向量 |
| `fft(z, { inverse })` | 复数 FFT，实部虚部交错存放，点数须为 2 的幂 |
| `run(代码, 缓冲区列表, 工作组数)` | 运行自己写的 f64 着色器 |

除归约外都返回新的 `F64Array`，不用时调用 `destroy()` 释放显存。

## 用法二：在 WGSL 里写 f64

```js
import { loadF64 } from "./f64.js";

const f64 = await loadF64();
const code = f64.compile(`
@group(0) @binding(0) var<storage, read_write> points: array<vec3<f64>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= arrayLength(&points)) { return; }
  var p = points[id.x];
  p *= 1.0 + 0.1 * sin(length(p));
  p.z = max(p.z, 0.0);
  points[id.x] = p;
}`);
device.createShaderModule({ code }); // 普通 WGSL，任何实现都能用
```

- 支持 `f64`、`vecN<f64>`、`matCxR<f64>`（简写 `vec3d`、`mat4x4d`）的运算符、构造、分量访问，以及 WGSL 的数值内建函数。另外可用 `cbrt` `exp10` `expm1` `log10` `log1p` `hypot` `erf` `erfc` `tgamma` `lgamma` `inverse` `sincos` `isNan` 等。
- 与 f64 一起使用的小数字面量按双精度处理：`x * 0.1` 里的 `0.1` 不会先变成 `f32`。单独出现时用 `0.1lf` 或 `f64(0.1)`。
- `f32`、整数与 f64 之间必须显式转换，如 `f64(i)`、`f32(x)`、`vec3<f32>(v)`。混用会报错并给出行列号。
- 只打包实际用到的库函数，附在代码末尾，所以浏览器报错的行号与源码一致。
- `const` 的 f64 表达式只能用字面量、`+ - * / %` 和构造函数。

## 用法三：只用 WGSL 文件

不经过 JS（例如原生 Dawn）时，把需要的文件按上表从下往上的顺序拼在一起，用函数调用代替运算符：

```wgsl
let r = f64_sqrt(f64_add(f64_mul(x, x), f64_mul(y, y)));
let n = f64x3_normalize(v);
let z = f64c_mul(a, b);
```

`F64` 是 `vec2<u32>` 的别名。**直接写 `a + b` 能编译，但做的是整数加法，结果是错的。** 命名规则：标量 `f64_*`，向量 `f64x3_*`，矩阵 `f64m4x4_*`，复数 `f64c_*`；`f64i_*` 是内部函数。

## 数据布局

- 标量与 `Float64Array` 完全相同，上传和读回不用转换。
- `vec3<f64>` 紧密排列，占 24 字节，没有填充。矩阵按列存放。
- 向量和矩阵是数组，不能放进 `var<uniform>`（WGSL 要求其中的数组步长为 16 字节的倍数），请用 storage。标量 f64 可以放进 uniform。

## 精度

ulp 是相邻两个 double 的间距，完美舍入的误差不超过 0.5 ulp。

| 函数 | 误差 |
|---|---|
| 加减乘除、`%`、`sqrt`、`fma`、`a*b±c*d`、取整、转换 | 完美舍入，与 CPU 逐位一致 |
| 所有数学函数（负参数的 `lgamma` 除外） | 实测不超过 0.51 ulp，其中大部分不超过 0.503 |
| `lgamma`，参数为负 | 绝对误差很小，但在函数零点附近相对误差会变大 |

三角函数对任意大小的参数都准确，包括 `sin(1e300)`。结果**不保证**与 `Math.sin` 等逐位相同，因为浏览器自己的数学函数误差更大一些。

其他约定：

- 运算产生的 NaN 统一为 `0x7FF8000000000000`。
- `round` 平局取偶，与 WGSL 相同，与 `Math.round` 不同。
- `pow` 遵循 IEEE 754 和 C：`pow(1, NaN)` 是 1，而 `Math.pow` 给出 NaN。
- 转整数时向零截断，超出范围取边界值，NaN 得 0。
- `dot`、矩阵乘使用 `fma`，所以末位可能与朴素的 CPU 循环不同，通常更准。

## 性能

RTX 5070 Laptop 上粗略测得的吞吐量，单位为每秒十亿次。`f32` 乘加在同样测法下约 2000。

| add | mul | fma | div | sqrt | sin | exp | pow |
|---|---|---|---|---|---|---|---|
| 44 | 36 | 23 | 19 | 17 | 7.7 | 6.2 | 2.9 |

首次创建管线需要编译。单个运算在 0.1 秒左右，`sin`、`pow` 约 0.5 秒，`lgamma`、4×4 求逆需要数秒。GPU 编译器会把每次调用都展开，所以**同一个重函数不要在代码里写很多遍，改用循环**。请用 `createComputePipelineAsync` 避免卡住页面。

## 测试

```
npm test
npm test -- --gpu=low-power
npm test -- --gpu=software
```

需要本机有 Chrome 或 Edge。也可以运行 `npm run serve`，然后在浏览器里打开 <http://localhost:8064/test/>。

算术与 CPU 逐位比较；数学函数与 [tools/hp.js](tools/hp.js) 用 BigInt 算出的高精度值比较。

`f64_math.wgsl` 中标记的部分和整个 `f64_linalg.wgsl` 由脚本生成，修改 `tools/` 后运行 `npm run generate`。

## 许可证

[MIT](LICENSE)
