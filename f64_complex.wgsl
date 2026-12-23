// f64_complex.wgsl - complex numbers. Requires f64.wgsl, f64_math.wgsl and
// f64_linalg.wgsl.
//
// F64Complex is F64x2: z[0] is the real and z[1] the imaginary part, the usual
// interleaved layout. Add, subtract, negate and scale with the f64x2_ functions.
// Branch cuts are the usual ones: log, sqrt and pow use arg in [-pi, pi].

alias F64Complex = array<F64, 2>;

fn f64c_conj(z: F64Complex) -> F64Complex {
  return F64Complex(z[0], f64_neg(z[1]));
}

fn f64c_mul(a: F64Complex, b: F64Complex) -> F64Complex {
  // One call site for both parts; see f64_linalg.wgsl.
  var y = b;
  var r: F64Complex;
  for (var i = 0; i < 2; i++) {
    let s = select(a[1], f64_neg(a[1]), i == 0);
    r[i] = f64_sum_of_products(a[0], y[i], s, y[1 - i]);
  }
  return r;
}

fn f64c_div(a: F64Complex, b: F64Complex) -> F64Complex {
  // Scale b to about 1 so that |b|^2 can neither overflow nor underflow.
  let k = -f64_frexp(f64_max(f64_abs(b[0]), f64_abs(b[1]))).exp;
  let c = F64Complex(f64_ldexp(b[0], k), f64_ldexp(b[1], k));
  let n = f64x2_dot(c, c);
  let p = f64c_mul(a, f64c_conj(c));
  return F64Complex(f64_ldexp(f64_div(p[0], n), k), f64_ldexp(f64_div(p[1], n), k));
}

fn f64c_abs(z: F64Complex) -> F64 {
  return f64_hypot(z[0], z[1]);
}

fn f64c_arg(z: F64Complex) -> F64 {
  return f64_atan2(z[1], z[0]);
}

fn f64c_polar(radius: F64, angle: F64) -> F64Complex {
  let s = f64_sincos(angle);
  return F64Complex(f64_mul(radius, s.cos), f64_mul(radius, s.sin));
}

fn f64c_exp(z: F64Complex) -> F64Complex {
  return f64c_polar(f64_exp(z[0]), z[1]);
}

fn f64c_log(z: F64Complex) -> F64Complex {
  return F64Complex(f64_log(f64c_abs(z)), f64c_arg(z));
}

fn f64c_sqrt(z: F64Complex) -> F64Complex {
  if (f64_is_zero(z[0]) && f64_is_zero(z[1])) {
    return F64Complex(F64_ZERO, z[1]);
  }
  // t = sqrt((|re| + |z|) / 2), free of cancellation
  let t = f64_sqrt(f64_ldexp(f64_add(f64_abs(z[0]), f64c_abs(z)), -1));
  let u = f64_ldexp(f64_div(f64_abs(z[1]), t), -1);
  if ((z[0].y >> 31u) == 0u) {
    return F64Complex(t, f64_copysign(u, z[1]));
  }
  return F64Complex(u, f64_copysign(t, z[1]));
}

// exp(b log(a)); 0^b is 0 except that 0^0 is 1.
fn f64c_pow(a: F64Complex, b: F64Complex) -> F64Complex {
  if (f64_is_zero(a[0]) && f64_is_zero(a[1])) {
    return F64Complex(select(F64_ZERO, F64_ONE, f64_is_zero(b[0]) && f64_is_zero(b[1])), F64_ZERO);
  }
  return f64c_exp(f64c_mul(b, f64c_log(a)));
}

fn f64c_sin(z: F64Complex) -> F64Complex {
  let s = f64_sincos(z[0]);
  return F64Complex(f64_mul(s.sin, f64_cosh(z[1])), f64_mul(s.cos, f64_sinh(z[1])));
}

fn f64c_cos(z: F64Complex) -> F64Complex {
  let s = f64_sincos(z[0]);
  return F64Complex(f64_mul(s.cos, f64_cosh(z[1])), f64_neg(f64_mul(s.sin, f64_sinh(z[1]))));
}
