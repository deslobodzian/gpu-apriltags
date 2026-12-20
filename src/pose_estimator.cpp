#include "gpu_apriltags/pose.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#if (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(GPU_APRILTAGS_FORCE_SCALAR)
#include <arm_neon.h>
#define GPU_APRILTAGS_USE_NEON_FP64 1
#else
#define GPU_APRILTAGS_USE_NEON_FP64 0
#endif

namespace gpu_apriltags {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;

// ============================================================================
// Stack-Backed SmallVector<T, N> (Zero Heap Allocations for Typical Counts)
// ============================================================================

template <typename T, size_t InlineCap>
class SmallVector {
 public:
  SmallVector() = default;

  void reserve(size_t n) {
    if (n > InlineCap) {
      ensure_heap(n);
    }
  }

  void resize(size_t n, const T& val = T{}) {
    if (n <= InlineCap && heap_.empty()) {
      for (size_t i = size_; i < n; ++i) inline_[i] = val;
      size_ = n;
    } else {
      ensure_heap(n);
      heap_.resize(n, val);
      size_ = n;
    }
  }

  void push_back(const T& val) {
    if (heap_.empty() && size_ < InlineCap) {
      inline_[size_++] = val;
    } else {
      ensure_heap(size_ + 1);
      heap_.push_back(val);
      size_ = heap_.size();
    }
  }

  void clear() noexcept {
    heap_.clear();
    size_ = 0;
  }

  bool empty() const noexcept { return size_ == 0; }
  size_t size() const noexcept { return size_; }

  T* data() noexcept { return heap_.empty() ? inline_.data() : heap_.data(); }
  const T* data() const noexcept { return heap_.empty() ? inline_.data() : heap_.data(); }

  T& operator[](size_t i) noexcept { return data()[i]; }
  const T& operator[](size_t i) const noexcept { return data()[i]; }

  T* begin() noexcept { return data(); }
  T* end() noexcept { return data() + size_; }
  const T* begin() const noexcept { return data(); }
  const T* end() const noexcept { return data() + size_; }

  std::span<const T> span() const noexcept { return {data(), size_}; }
  std::span<T> span() noexcept { return {data(), size_}; }

 private:
  void ensure_heap(size_t min_cap) {
    if (heap_.empty()) {
      heap_.reserve(std::max(min_cap, InlineCap * 2));
      for (size_t i = 0; i < size_; ++i) heap_.push_back(inline_[i]);
    } else if (min_cap > heap_.capacity()) {
      heap_.reserve(min_cap);
    }
  }

  std::array<T, InlineCap> inline_{};
  std::vector<T> heap_;
  size_t size_ = 0;
};

// ============================================================================
// Fast Small-Matrix / Symmetric Linear Algebra Primitives
// ============================================================================

// Compute symmetric W^2 = [phi]_x * [phi]_x in 6 multiplies (vs 27 for dense mat3_mul).
inline Mat3 skew_sq(const Vec3& p) noexcept {
  const double xx = p[0] * p[0];
  const double yy = p[1] * p[1];
  const double zz = p[2] * p[2];
  const double xy = p[0] * p[1];
  const double xz = p[0] * p[2];
  const double yz = p[1] * p[2];
  return {-(yy + zz), xy,         xz,
          xy,         -(xx + zz), yz,
          xz,         yz,         -(xx + yy)};
}

// Optimized symmetric cyclic Jacobi eigensolver:
//   - Maintains eigenvectors row-major in Vt for contiguous NEON-vectorizable updates
//   - Fuses max_off tracking into the sweep
//   - Sorts ascending and transposes into column-major evecs at the end.
template <int N>
bool jacobi_eigen_symmetric_impl(const std::array<double, N * N>& A_in,
                                 std::array<double, N>& evals,
                                 std::array<double, N * N>& evecs) noexcept {
  std::array<double, N * N> A = A_in;
  double scale = 0.0;
  for (int i = 0; i < N; ++i) {
    scale = std::max(scale, std::abs(A[i * N + i]));
    for (int j = i + 1; j < N; ++j) {
      const double avg = 0.5 * (A[i * N + j] + A[j * N + i]);
      A[i * N + j] = avg;
      A[j * N + i] = avg;
      scale = std::max(scale, std::abs(avg));
    }
  }

  // Vt[row = eig_idx, col = component] for contiguous row rotations.
  std::array<double, N * N> Vt{};
  for (int i = 0; i < N; ++i) Vt[i * N + i] = 1.0;

  const double tol = std::max(scale, 1.0) * 1e-14;
  constexpr int kMaxSweeps = 40;

  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    double max_off = 0.0;
    for (int p = 0; p < N; ++p) {
      for (int q = p + 1; q < N; ++q) {
        const double apq = A[p * N + q];
        const double abs_apq = std::abs(apq);
        if (abs_apq > max_off) max_off = abs_apq;
        if (abs_apq <= tol * 0.1) continue;

        const double app = A[p * N + p];
        const double aqq = A[q * N + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
                             ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                             : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        A[p * N + p] = app - t * apq;
        A[q * N + q] = aqq + t * apq;
        A[p * N + q] = 0.0;
        A[q * N + p] = 0.0;

        // Update rows p and q contiguously, then mirror to columns p and q.
        double* row_p = &A[p * N];
        double* row_q = &A[q * N];
        for (int k = 0; k < N; ++k) {
          if (k == p || k == q) continue;
          const double apk = row_p[k];
          const double aqk = row_q[k];
          const double npk = c * apk - s * aqk;
          const double nqk = s * apk + c * aqk;
          row_p[k] = npk;
          row_q[k] = nqk;
          A[k * N + p] = npk;
          A[k * N + q] = nqk;
        }

        // Update eigenvectors contiguously in Vt (rows p and q).
        double* vp = &Vt[p * N];
        double* vq = &Vt[q * N];
        for (int k = 0; k < N; ++k) {
          const double vpk = vp[k];
          const double vqk = vq[k];
          vp[k] = c * vpk - s * vqk;
          vq[k] = s * vpk + c * vqk;
        }
      }
    }
    if (max_off <= tol) break;
  }

  std::array<int, N> order{};
  for (int i = 0; i < N; ++i) {
    evals[i] = A[i * N + i];
    order[i] = i;
  }

  for (int i = 0; i < N - 1; ++i) {
    int min_idx = i;
    for (int j = i + 1; j < N; ++j) {
      if (evals[j] < evals[min_idx]) min_idx = j;
    }
    if (min_idx != i) {
      std::swap(evals[i], evals[min_idx]);
      std::swap(order[i], order[min_idx]);
    }
  }

  for (int col = 0; col < N; ++col) {
    const double* v = &Vt[order[col] * N];
    for (int row = 0; row < N; ++row) {
      evecs[row * N + col] = v[row];
    }
  }
  return true;
}

// Closed-form Smith/Cardano 3x3 symmetric eigensolver (with Jacobi fallback on
// rare numerical edge cases). Outputs ascending eigenvalues & unit column evecs.
bool eigen_symmetric_3x3_fast(const Mat3& A_in, Vec3& evals, Mat3& evecs) noexcept {
  const double a00 = A_in[0];
  const double a01 = 0.5 * (A_in[1] + A_in[3]);
  const double a02 = 0.5 * (A_in[2] + A_in[6]);
  const double a11 = A_in[4];
  const double a12 = 0.5 * (A_in[5] + A_in[7]);
  const double a22 = A_in[8];

  const double scale = std::max({std::abs(a00), std::abs(a11), std::abs(a22),
                                 std::abs(a01), std::abs(a02), std::abs(a12)});
  if (!(scale > 0.0)) {
    evals = {0.0, 0.0, 0.0};
    evecs = mat3_identity();
    return true;
  }

  const double inv_s = 1.0 / scale;
  const double b00 = a00 * inv_s, b01 = a01 * inv_s, b02 = a02 * inv_s;
  const double b11 = a11 * inv_s, b12 = a12 * inv_s, b22 = a22 * inv_s;

  const double p1 = b01 * b01 + b02 * b02 + b12 * b12;
  if (p1 < 1e-30) {
    // Already diagonal: sort directly.
    std::array<std::pair<double, int>, 3> diag = {
        {{a00, 0}, {a11, 1}, {a22, 2}}};
    if (diag[1].first < diag[0].first) std::swap(diag[0], diag[1]);
    if (diag[2].first < diag[1].first) std::swap(diag[1], diag[2]);
    if (diag[1].first < diag[0].first) std::swap(diag[0], diag[1]);
    evals = {diag[0].first, diag[1].first, diag[2].first};
    evecs = mat3_zero();
    evecs[diag[0].second * 3 + 0] = 1.0;
    evecs[diag[1].second * 3 + 1] = 1.0;
    evecs[diag[2].second * 3 + 2] = 1.0;
    return true;
  }

  const double q = (b00 + b11 + b22) * (1.0 / 3.0);
  const double d0 = b00 - q;
  const double d1 = b11 - q;
  const double d2 = b22 - q;
  const double p2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * p1;
  const double p = std::sqrt(p2 * (1.0 / 6.0));
  const double inv_p = 1.0 / p;

  const double c00 = d0 * inv_p, c01 = b01 * inv_p, c02 = b02 * inv_p;
  const double c11 = d1 * inv_p, c12 = b12 * inv_p, c22 = d2 * inv_p;

  const double detC = c00 * (c11 * c22 - c12 * c12) -
                      c01 * (c01 * c22 - c12 * c02) +
                      c02 * (c01 * c12 - c11 * c02);
  const double r = std::clamp(0.5 * detC, -1.0, 1.0);
  const double phi = std::acos(r) * (1.0 / 3.0);

  // Ordered e0 <= e1 <= e2 in scaled coordinates.
  const double e2 = q + 2.0 * p * std::cos(phi);
  const double e0 = q + 2.0 * p * std::cos(phi + (2.0 * kPi / 3.0));
  const double e1 = 3.0 * q - e0 - e2;

  // Helper: extract a unit eigenvector of B for eigenvalue lam via maximal row cross product.
  auto extract_evec = [&](double lam, Vec3& out) -> bool {
    const Vec3 r0{b00 - lam, b01, b02};
    const Vec3 r1{b01, b11 - lam, b12};
    const Vec3 r2{b02, b12, b22 - lam};
    const Vec3 x01 = vec3_cross(r0, r1);
    const Vec3 x02 = vec3_cross(r0, r2);
    const Vec3 x12 = vec3_cross(r1, r2);
    const double n01 = vec3_dot(x01, x01);
    const double n02 = vec3_dot(x02, x02);
    const double n12 = vec3_dot(x12, x12);
    Vec3 best = x01;
    double best_n = n01;
    if (n02 > best_n) {
      best = x02;
      best_n = n02;
    }
    if (n12 > best_n) {
      best = x12;
      best_n = n12;
    }
    if (best_n < 1e-24) return false;
    out = vec3_scale(best, 1.0 / std::sqrt(best_n));
    return true;
  };

  // Extract the second eigenvector in the 2D subspace orthogonal to the first.
  auto extract_second_in_perp = [&](const Vec3& u_first, double lam_second, Vec3& out) -> bool {
    // Build orthonormal basis (w0, w1) for u_first^perp.
    const Vec3 seed = (std::abs(u_first[0]) < 0.9) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
    Vec3 w0 = vec3_cross(u_first, seed);
    w0 = vec3_scale(w0, 1.0 / vec3_norm(w0));
    const Vec3 w1 = vec3_cross(u_first, w0);

    // Project (B - lam_second * I) onto span(w0, w1): 2x2 symmetric matrix.
    auto b_mul = [&](const Vec3& v) -> Vec3 {
      return {b00 * v[0] + b01 * v[1] + b02 * v[2] - lam_second * v[0],
              b01 * v[0] + b11 * v[1] + b12 * v[2] - lam_second * v[1],
              b02 * v[0] + b12 * v[1] + b22 * v[2] - lam_second * v[2]};
    };
    const Vec3 bw0 = b_mul(w0);
    const Vec3 bw1 = b_mul(w1);
    const double m00 = vec3_dot(w0, bw0);
    const double m01 = vec3_dot(w0, bw1);
    const double m11 = vec3_dot(w1, bw1);

    // Nullspace of 2x2 matrix [[m00, m01], [m01, m11]]: pick row with larger norm.
    const double n0 = m00 * m00 + m01 * m01;
    const double n1 = m01 * m01 + m11 * m11;
    if (n0 >= n1) {
      if (n0 < 1e-28) {
        out = w0;
        return true;
      }
      const double inv_n = 1.0 / std::sqrt(n0);
      out = vec3_add(vec3_scale(w0, -m01 * inv_n), vec3_scale(w1, m00 * inv_n));
      return true;
    } else {
      if (n1 < 1e-28) {
        out = w0;
        return true;
      }
      const double inv_n = 1.0 / std::sqrt(n1);
      out = vec3_add(vec3_scale(w0, m11 * inv_n), vec3_scale(w1, -m01 * inv_n));
      return true;
    }
  };

  Vec3 v0{}, v1{}, v2{};
  bool ok = false;
  if ((e2 - e1) >= (e1 - e0)) {
    // e2 is the most isolated eigenvalue.
    ok = extract_evec(e2, v2);
    if (ok) {
      extract_second_in_perp(v2, e0, v0);
      v1 = vec3_cross(v2, v0);
    }
  } else {
    // e0 is the most isolated eigenvalue.
    ok = extract_evec(e0, v0);
    if (ok) {
      extract_second_in_perp(v0, e2, v2);
      v1 = vec3_cross(v2, v0);
    }
  }

  if (!ok) {
    return jacobi_eigen_symmetric_impl<3>(A_in, evals, evecs);
  }

  evals = {e0 * scale, e1 * scale, e2 * scale};
  evecs = {v0[0], v1[0], v2[0],
           v0[1], v1[1], v2[1],
           v0[2], v1[2], v2[2]};
  return true;
}

// Householder tridiagonalization + implicit QL for NxN symmetric matrices (used for N=9 SQPnP).
// Outputs ascending eigenvalues in evals[0..N-1] and eigenvectors as ROWS of Qt_out
// (Qt_out[eig_idx * N + component]). Falls back to Jacobi if QL fails to converge.
template <int N>
bool eigen_symmetric_ql_rows(const std::array<double, N * N>& A_in,
                             std::array<double, N>& evals,
                             std::array<double, N * N>& Qt_out) noexcept {
  double z[N][N];
  double max_abs = 0.0;
  for (int i = 0; i < N; ++i) {
    const double aii = A_in[i * N + i];
    z[i][i] = aii;
    max_abs = std::max(max_abs, std::abs(aii));
    for (int j = i + 1; j < N; ++j) {
      const double avg = 0.5 * (A_in[i * N + j] + A_in[j * N + i]);
      z[i][j] = avg;
      z[j][i] = avg;
      max_abs = std::max(max_abs, std::abs(avg));
    }
  }
  if (!(max_abs > 0.0)) {
    for (int i = 0; i < N; ++i) evals[i] = 0.0;
    for (int i = 0; i < N * N; ++i) Qt_out[i] = 0.0;
    for (int i = 0; i < N; ++i) Qt_out[i * N + i] = 1.0;
    return true;
  }

  // Scale once by 1 / max_abs so all entries are O(1) — eliminates overflow/underflow
  // and lets the serial QL loop use branchless sqrt(f*f + g*g) instead of pythag!
  const double inv_max = 1.0 / max_abs;
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) z[i][j] *= inv_max;
  }

  double d[N]{};
  double e[N]{};

  // Step 1: Householder tridiagonalization (tred2).
  for (int i = N - 1; i >= 1; --i) {
    const int l = i - 1;
    double h = 0.0;
    double scale = 0.0;
    if (l > 0) {
      for (int k = 0; k <= l; ++k) scale += std::abs(z[i][k]);
      if (scale == 0.0) {
        e[i] = z[i][l];
      } else {
        const double inv_scale = 1.0 / scale;
        for (int k = 0; k <= l; ++k) {
          z[i][k] *= inv_scale;
          h += z[i][k] * z[i][k];
        }
        double f = z[i][l];
        double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
        e[i] = scale * g;
        h -= f * g;
        z[i][l] = f - g;
        f = 0.0;
        const double inv_h = 1.0 / h;
        for (int j = 0; j <= l; ++j) {
          z[j][i] = z[i][j] * inv_h;
          g = 0.0;
          for (int k = 0; k <= j; ++k) g += z[j][k] * z[i][k];
          for (int k = j + 1; k <= l; ++k) g += z[k][j] * z[i][k];
          e[j] = g * inv_h;
          f += e[j] * z[i][j];
        }
        const double hh = f * (0.5 * inv_h);
        for (int j = 0; j <= l; ++j) {
          f = z[i][j];
          g = e[j] - hh * f;
          e[j] = g;
          for (int k = 0; k <= j; ++k) {
            z[j][k] -= (f * e[k] + g * z[i][k]);
          }
        }
      }
    } else {
      e[i] = z[i][l];
    }
    d[i] = h;
  }
  d[0] = 0.0;
  e[0] = 0.0;

  // Accumulate orthogonal Q in z (columns are eigenvectors).
  for (int i = 0; i < N; ++i) {
    if (d[i] != 0.0) {
      for (int j = 0; j < i; ++j) {
        double g = 0.0;
        for (int k = 0; k < i; ++k) g += z[i][k] * z[k][j];
        for (int k = 0; k < i; ++k) z[k][j] -= g * z[k][i];
      }
    }
    d[i] = z[i][i];
    z[i][i] = 1.0;
    for (int j = 0; j < i; ++j) {
      z[j][i] = 0.0;
      z[i][j] = 0.0;
    }
  }

  // Store Q^T so each eigenvector is a contiguous row during QL Givens rotations.
  double Qt[N][N];
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      Qt[i][j] = z[j][i];
    }
  }

  // Step 2: Implicit QL with Wilkinson shifts (tqli).
  for (int i = 1; i < N; ++i) e[i - 1] = e[i];
  e[N - 1] = 0.0;

  for (int l = 0; l < N; ++l) {
    int iter = 0;
    int m = l;
    do {
      for (m = l; m < N - 1; ++m) {
        const double dd = std::abs(d[m]) + std::abs(d[m + 1]);
        if (std::abs(e[m]) <= 1e-14 * dd) break;
      }
      if (m != l) {
        if (++iter > 40) {
          std::array<double, N * N> evecs_col{};
          if (!jacobi_eigen_symmetric_impl<N>(A_in, evals, evecs_col)) return false;
          for (int c = 0; c < N; ++c) {
            for (int r = 0; r < N; ++r) Qt_out[c * N + r] = evecs_col[r * N + c];
          }
          return true;
        }
        double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
        const double abs_g = std::abs(g);
        double r = (abs_g > 1e8) ? abs_g : std::sqrt(g * g + 1.0);
        g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? r : -r));
        double s = 1.0, c = 1.0, p = 0.0;
        int i;
        for (i = m - 1; i >= l; --i) {
          const double f = s * e[i];
          const double b = c * e[i];
          r = std::sqrt(f * f + g * g);
          e[i + 1] = r;
          if (r == 0.0) {
            d[i + 1] -= p;
            e[m] = 0.0;
            break;
          }
          const double inv_r = 1.0 / r;
          s = f * inv_r;
          c = g * inv_r;
          g = d[i + 1] - p;
          r = (d[i] - g) * s + 2.0 * c * b;
          p = s * r;
          d[i + 1] = g + p;
          g = c * r - b;

          double* row_i = Qt[i];
          double* row_ip1 = Qt[i + 1];
#if GPU_APRILTAGS_USE_NEON_FP64
          const float64x2_t vc = vdupq_n_f64(c);
          const float64x2_t vs = vdupq_n_f64(s);
          int k = 0;
          for (; k + 1 < N; k += 2) {
            const float64x2_t vp = vld1q_f64(&row_i[k]);
            const float64x2_t vq = vld1q_f64(&row_ip1[k]);
            vst1q_f64(&row_ip1[k], vfmaq_f64(vmulq_f64(vs, vp), vc, vq));
            vst1q_f64(&row_i[k], vfmsq_f64(vmulq_f64(vc, vp), vs, vq));
          }
          for (; k < N; ++k) {
            const double pk = row_i[k];
            const double qk = row_ip1[k];
            row_ip1[k] = s * pk + c * qk;
            row_i[k] = c * pk - s * qk;
          }
#else
          for (int k = 0; k < N; ++k) {
            const double pk = row_i[k];
            const double qk = row_ip1[k];
            row_ip1[k] = s * pk + c * qk;
            row_i[k] = c * pk - s * qk;
          }
#endif
        }
        if (r == 0.0 && i >= l) continue;
        d[l] -= p;
        e[l] = g;
        e[m] = 0.0;
      }
    } while (m != l);
  }

  // Sort eigenvalues ascending, rescale back by max_abs, and emit rows into Qt_out.
  std::array<int, N> order{};
  for (int i = 0; i < N; ++i) {
    evals[i] = d[i] * max_abs;
    order[i] = i;
  }
  for (int i = 0; i < N - 1; ++i) {
    int min_idx = i;
    for (int j = i + 1; j < N; ++j) {
      if (evals[j] < evals[min_idx]) min_idx = j;
    }
    if (min_idx != i) {
      std::swap(evals[i], evals[min_idx]);
      std::swap(order[i], order[min_idx]);
    }
  }
  for (int row = 0; row < N; ++row) {
    const double* src = Qt[order[row]];
    double* dst = &Qt_out[row * N];
    for (int k = 0; k < N; ++k) dst[k] = src[k];
  }
  return true;
}

// Fast LDL^T solver with cached ld[k] = L[j][k] * D[k]:
//   - Zero square roots (cuts half the serial diagonal latency vs LL^T!)
//   - Exactly N divisions total (6 vs 27 in naive LL^T)
//   - Single FMA per inner-loop tap.
template <int N>
bool ldlt_solve_impl(const std::array<double, N * N>& A,
                     const std::array<double, N>& b,
                     std::array<double, N>& x) noexcept {
  double L[N][N];
  double D[N];
  double invD[N];

  for (int j = 0; j < N; ++j) {
    double ld[N];
    double sum = A[j * N + j];
    for (int k = 0; k < j; ++k) {
      const double ljk = L[j][k];
      const double ldk = ljk * D[k];
      ld[k] = ldk;
      sum -= ljk * ldk;
    }
    if (!(sum > 1e-18)) return false;
    D[j] = sum;
    invD[j] = 1.0 / sum;
    L[j][j] = 1.0;

    const double inv_dj = invD[j];
    for (int i = j + 1; i < N; ++i) {
      double s = A[i * N + j];
      for (int k = 0; k < j; ++k) {
        s -= L[i][k] * ld[k];
      }
      L[i][j] = s * inv_dj;
    }
  }

  // Forward solve L * y = b (unit diagonal -> 0 divisions).
  double y[N];
  for (int i = 0; i < N; ++i) {
    double s = b[i];
    for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
    y[i] = s;
  }

  // Diagonal scale z = D^-1 * y and back solve L^T * x = z (0 divisions).
  for (int i = N - 1; i >= 0; --i) {
    double s = y[i] * invD[i];
    for (int k = i + 1; k < N; ++k) s -= L[k][i] * x[k];
    x[i] = s;
  }
  return true;
}

// Fast symmetric 6x6 LDL^T inverse with cached ld[k] & exact Frobenius condition
// and min-eigenvalue bounds. Returns true iff A is SPD AND mathematically guaranteed
// to satisfy lambda_max/lambda_min <= max_cond and lambda_min >= min_ev (zero clamping).
bool try_invert_spd_6x6_ldlt(const Mat6& fim,
                             double max_cond,
                             double min_ev,
                             Mat6& cov_out) noexcept {
  double A[6][6];
  double normA_sq = 0.0;
  for (int i = 0; i < 6; ++i) {
    const double aii = fim[i * 6 + i];
    A[i][i] = aii;
    normA_sq += aii * aii;
    for (int j = i + 1; j < 6; ++j) {
      const double aij = 0.5 * (fim[i * 6 + j] + fim[j * 6 + i]);
      A[i][j] = aij;
      A[j][i] = aij;
      normA_sq += 2.0 * aij * aij;
    }
  }
  if (!(normA_sq > 0.0) || !std::isfinite(normA_sq)) return false;

  double L[6][6]{};
  double D[6]{};
  double invD[6]{};
  for (int j = 0; j < 6; ++j) {
    double ld[6];
    double sum = A[j][j];
    for (int k = 0; k < j; ++k) {
      const double ljk = L[j][k];
      const double ldk = ljk * D[k];
      ld[k] = ldk;
      sum -= ljk * ldk;
    }
    if (!(sum > min_ev)) return false;
    D[j] = sum;
    invD[j] = 1.0 / sum;
    L[j][j] = 1.0;
    const double inv_dj = invD[j];
    for (int i = j + 1; i < 6; ++i) {
      double s = A[i][j];
      for (int k = 0; k < j; ++k) s -= L[i][k] * ld[k];
      L[i][j] = s * inv_dj;
    }
  }

  // Invert unit lower-triangular L into Linv (0 divisions) and pre-scale W[k][j] = Linv[k][j] * invD[k].
  double Linv[6][6]{};
  double W[6][6]{};
  for (int i = 0; i < 6; ++i) {
    Linv[i][i] = 1.0;
    W[i][i] = invD[i];
    const double id_i = invD[i];
    for (int j = i - 1; j >= 0; --j) {
      double s = 0.0;
      for (int k = j + 1; k <= i; ++k) s -= Linv[i][k] * L[k][j];
      Linv[i][j] = s;
      W[i][j] = s * id_i;
    }
  }

  // cov = Linv^T * W (symmetric, 1 FMA per tap!).
  double normInv_sq = 0.0;
  for (int i = 0; i < 6; ++i) {
    for (int j = i; j < 6; ++j) {
      double s = 0.0;
      for (int k = j; k < 6; ++k) {
        s += Linv[k][i] * W[k][j];
      }
      cov_out[i * 6 + j] = s;
      cov_out[j * 6 + i] = s;
      normInv_sq += (i == j) ? (s * s) : (2.0 * s * s);
    }
  }

  if (!std::isfinite(normInv_sq)) return false;
  const bool cond_ok = (normA_sq * normInv_sq <= max_cond * max_cond);
  const bool min_ev_ok = (normInv_sq * min_ev * min_ev <= 1.0);
  return cond_ok && min_ev_ok;
}

// Sparse pure-translation FIM centering: F_c = Ad(I, c)^T * F * Ad(I, c).
// Uses ~54 multiplies instead of 342 for dense mat6_sandwich.
Mat6 shift_fim_to_center(const Mat6& F, const Vec3& c) noexcept {
  // Let F = [[A, B], [B^T, C]], S = [c]_x.
  // Row vector v * S = v x c.
  //   A_c = A
  //   B_c = B + A * S
  //   C_c = C + B_c^T * S + (B^T * S)^T
  auto row_cross_c = [&](double v0, double v1, double v2) -> Vec3 {
    return {v1 * c[2] - v2 * c[1],
            v2 * c[0] - v0 * c[2],
            v0 * c[1] - v1 * c[0]};
  };

  double Bc[3][3];
  for (int i = 0; i < 3; ++i) {
    const Vec3 as_i = row_cross_c(F[i * 6 + 0], F[i * 6 + 1], F[i * 6 + 2]);
    Bc[i][0] = F[i * 6 + 3] + as_i[0];
    Bc[i][1] = F[i * 6 + 4] + as_i[1];
    Bc[i][2] = F[i * 6 + 5] + as_i[2];
  }

  double BtS[3][3];
  double BctS[3][3];
  for (int i = 0; i < 3; ++i) {
    // Row i of B^T is column i of B: [F[0,3+i], F[1,3+i], F[2,3+i]]
    const Vec3 bts_i = row_cross_c(F[0 * 6 + (3 + i)], F[1 * 6 + (3 + i)], F[2 * 6 + (3 + i)]);
    BtS[i][0] = bts_i[0];
    BtS[i][1] = bts_i[1];
    BtS[i][2] = bts_i[2];

    const Vec3 bcts_i = row_cross_c(Bc[0][i], Bc[1][i], Bc[2][i]);
    BctS[i][0] = bcts_i[0];
    BctS[i][1] = bcts_i[1];
    BctS[i][2] = bcts_i[2];
  }

  Mat6 out{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out[i * 6 + j] = F[i * 6 + j];
      out[i * 6 + (3 + j)] = Bc[i][j];
      out[(3 + j) * 6 + i] = Bc[i][j];
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      const double cij = F[(3 + i) * 6 + (3 + j)] + BctS[i][j] + BtS[j][i];
      out[(3 + i) * 6 + (3 + j)] = cij;
      out[(3 + j) * 6 + (3 + i)] = cij;
    }
  }
  return out;
}

// Sparse pure-translation covariance shift: Cov_left = Ad(I, c) * Cov_c * Ad(I, c)^T.
// Uses ~54 multiplies instead of 342 for dense mat6_sandwich.
Mat6 shift_cov_from_center(const Mat6& S_c, const Vec3& c) noexcept {
  // Let S_c = [[P, Q], [Q^T, R]], S = [c]_x.
  //   R_l = R
  //   Q_l = Q + S * R   (col j of S*R is c x R[:, j])
  //   P_l = P - (Q * S)^T - Q_l * S
  auto col_c_cross = [&](double v0, double v1, double v2) -> Vec3 {
    return {c[1] * v2 - c[2] * v1,
            c[2] * v0 - c[0] * v2,
            c[0] * v1 - c[1] * v0};
  };
  auto row_cross_c = [&](double v0, double v1, double v2) -> Vec3 {
    return {v1 * c[2] - v2 * c[1],
            v2 * c[0] - v0 * c[2],
            v0 * c[1] - v1 * c[0]};
  };

  double Ql[3][3];
  for (int j = 0; j < 3; ++j) {
    const Vec3 sr_j = col_c_cross(S_c[3 * 6 + (3 + j)],
                                  S_c[4 * 6 + (3 + j)],
                                  S_c[5 * 6 + (3 + j)]);
    Ql[0][j] = S_c[0 * 6 + (3 + j)] + sr_j[0];
    Ql[1][j] = S_c[1 * 6 + (3 + j)] + sr_j[1];
    Ql[2][j] = S_c[2 * 6 + (3 + j)] + sr_j[2];
  }

  double QS[3][3];
  double QlS[3][3];
  for (int i = 0; i < 3; ++i) {
    const Vec3 qs_i = row_cross_c(S_c[i * 6 + 3], S_c[i * 6 + 4], S_c[i * 6 + 5]);
    QS[i][0] = qs_i[0];
    QS[i][1] = qs_i[1];
    QS[i][2] = qs_i[2];

    const Vec3 qls_i = row_cross_c(Ql[i][0], Ql[i][1], Ql[i][2]);
    QlS[i][0] = qls_i[0];
    QlS[i][1] = qls_i[1];
    QlS[i][2] = qls_i[2];
  }

  Mat6 out{};
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      const double pij = S_c[i * 6 + j] - QS[j][i] - QlS[i][j];
      out[i * 6 + j] = pij;
      out[j * 6 + i] = pij;
    }
    for (int j = 0; j < 3; ++j) {
      out[i * 6 + (3 + j)] = Ql[i][j];
      out[(3 + j) * 6 + i] = Ql[i][j];
      out[(3 + i) * 6 + (3 + j)] = S_c[(3 + i) * 6 + (3 + j)];
    }
  }
  return out;
}

// Block-upper-triangular 6x6 sandwich: M * S * M^T where M = [[A, B], [0, D]]
// (covers both Ad(T) and left_jacobian_inv_se3, cutting FLOPs by >2x!).
Mat6 mat6_sandwich_upper_block(const Mat3& A, const Mat3& B, const Mat3& D,
                               const Mat6& S) noexcept {
  // Let S = [[P, Q], [Q^T, R]].
  // M * S = [[A*P + B*Q^T, A*Q + B*R], [D*Q^T, D*R]] = [[U0, U1], [L0, L1]].
  // (M * S) * M^T:
  //   Top-left:     U0 * A^T + U1 * B^T (symmetric)
  //   Top-right:    U1 * D^T
  //   Bottom-right: L1 * D^T            (symmetric)
  Mat3 U0{}, U1{}, L1{};
  for (int i = 0; i < 3; ++i) {
    const double a0 = A[i * 3 + 0], a1 = A[i * 3 + 1], a2 = A[i * 3 + 2];
    const double b0 = B[i * 3 + 0], b1 = B[i * 3 + 1], b2 = B[i * 3 + 2];
    const double d0 = D[i * 3 + 0], d1 = D[i * 3 + 1], d2 = D[i * 3 + 2];
    for (int j = 0; j < 3; ++j) {
      U0[i * 3 + j] = a0 * S[0 * 6 + j] + a1 * S[1 * 6 + j] + a2 * S[2 * 6 + j] +
                      b0 * S[3 * 6 + j] + b1 * S[4 * 6 + j] + b2 * S[5 * 6 + j];
      U1[i * 3 + j] = a0 * S[0 * 6 + (3 + j)] + a1 * S[1 * 6 + (3 + j)] + a2 * S[2 * 6 + (3 + j)] +
                      b0 * S[3 * 6 + (3 + j)] + b1 * S[4 * 6 + (3 + j)] + b2 * S[5 * 6 + (3 + j)];
      L1[i * 3 + j] = d0 * S[3 * 6 + (3 + j)] + d1 * S[4 * 6 + (3 + j)] + d2 * S[5 * 6 + (3 + j)];
    }
  }

  Mat6 out{};
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      const double tl = U0[i * 3 + 0] * A[j * 3 + 0] + U0[i * 3 + 1] * A[j * 3 + 1] +
                        U0[i * 3 + 2] * A[j * 3 + 2] + U1[i * 3 + 0] * B[j * 3 + 0] +
                        U1[i * 3 + 1] * B[j * 3 + 1] + U1[i * 3 + 2] * B[j * 3 + 2];
      out[i * 6 + j] = tl;
      out[j * 6 + i] = tl;

      const double br = L1[i * 3 + 0] * D[j * 3 + 0] + L1[i * 3 + 1] * D[j * 3 + 1] +
                        L1[i * 3 + 2] * D[j * 3 + 2];
      out[(3 + i) * 6 + (3 + j)] = br;
      out[(3 + j) * 6 + (3 + i)] = br;
    }
    for (int j = 0; j < 3; ++j) {
      const double tr = U1[i * 3 + 0] * D[j * 3 + 0] + U1[i * 3 + 1] * D[j * 3 + 1] +
                        U1[i * 3 + 2] * D[j * 3 + 2];
      out[i * 6 + (3 + j)] = tr;
      out[(3 + j) * 6 + i] = tr;
    }
  }
  return out;
}

// Invert a 2x2 symmetric corner covariance [sxx, sxy, syy] into [wxx, wxy, wyy].
inline std::array<double, 3> invert_cov_2x2(const std::array<double, 3>& cov) noexcept {
  const double sxx = std::max(cov[0], 1e-8);
  const double syy = std::max(cov[2], 1e-8);
  const double max_sxy = 0.999 * std::sqrt(sxx * syy);
  const double sxy = std::clamp(cov[1], -max_sxy, max_sxy);
  const double det = sxx * syy - sxy * sxy;
  const double inv_det = 1.0 / std::max(det, 1e-16);
  return {syy * inv_det, -sxy * inv_det, sxx * inv_det};
}

// Rotation angle (radians) between two rotation matrices (fast trace check).
inline double rotation_distance_rad(const Mat3& R1, const Mat3& R2) noexcept {
  const double trace = R1[0] * R2[0] + R1[1] * R2[1] + R1[2] * R2[2] +
                       R1[3] * R2[3] + R1[4] * R2[4] + R1[5] * R2[5] +
                       R1[6] * R2[6] + R1[7] * R2[7] + R1[8] * R2[8];
  const double cos_t = std::clamp(0.5 * (trace - 1.0), -1.0, 1.0);
  return std::acos(cos_t);
}

// Squared Euclidean translation distance (meters^2).
inline double translation_distance_sq(const Vec3& t1, const Vec3& t2) noexcept {
  const double dx = t1[0] - t2[0];
  const double dy = t1[1] - t2[1];
  const double dz = t1[2] - t2[2];
  return dx * dx + dy * dy + dz * dz;
}

// Wrap angle to (-pi, pi].
inline double wrap_angle_pi(double a) noexcept {
  while (a > kPi) a -= 2.0 * kPi;
  while (a <= -kPi) a += 2.0 * kPi;
  return a;
}

// ============================================================================
// IPPE-Square (Collins & Bartoli, IJCV 2014) Closed-Form Fast Implementation
// ============================================================================

struct IppeResult {
  bool valid = false;
  SE3 T1;
  SE3 T2;
};

// Solve optimal translation t for fixed rotation R from N 2D-3D correspondences
// in normalized image coordinates (x_i, y_i) and 3D points p_i.
bool solve_optimal_translation(const Mat3& R,
                               const Vec3* pts_3d,
                               const Vec2* rays_2d,
                               int count,
                               Vec3& t_out) noexcept {
  // M = [[N, 0, -sx], [0, N, -sy], [-sx, -sy, sxx_yy]] has closed-form Schur complement!
  const double n = static_cast<double>(count);
  const double inv_n = 1.0 / n;
  double sx = 0.0, sy = 0.0, sxx_yy = 0.0;
  double rx = 0.0, ry = 0.0, rz = 0.0;

  for (int i = 0; i < count; ++i) {
    const Vec3 q = mat3_vec(R, pts_3d[i]);
    const double x = rays_2d[i][0];
    const double y = rays_2d[i][1];
    const double bx = x * q[2] - q[0];
    const double by = y * q[2] - q[1];

    sx += x;
    sy += y;
    sxx_yy += x * x + y * y;
    rx += bx;
    ry += by;
    rz += -x * bx - y * by;
  }

  const double dz = sxx_yy - (sx * sx + sy * sy) * inv_n;
  if (!(dz > 1e-18)) return false;
  const double tz = (rz + (sx * rx + sy * ry) * inv_n) / dz;
  t_out[0] = (rx + sx * tz) * inv_n;
  t_out[1] = (ry + sy * tz) * inv_n;
  t_out[2] = tz;
  return true;
}

// Compute exact 2x2 SVD of B = U * diag(s1, s2) * V^T with s1 >= |s2|, det(U)=det(V)=+1.
inline void svd_2x2_proper(const std::array<double, 4>& B,
                           std::array<double, 4>& U,
                           double& s1, double& s2,
                           std::array<double, 4>& V) noexcept {
  const double g00 = B[0] * B[0] + B[2] * B[2];
  const double g01 = B[0] * B[1] + B[2] * B[3];
  const double g11 = B[1] * B[1] + B[3] * B[3];

  const double theta = 0.5 * std::atan2(2.0 * g01, g00 - g11);
  const double cv = std::cos(theta);
  const double sv = std::sin(theta);

  double v00 = cv, v01 = -sv;
  double v10 = sv, v11 = cv;

  const double l0 = g00 * v00 * v00 + 2.0 * g01 * v00 * v10 + g11 * v10 * v10;
  const double l1 = g00 * v01 * v01 + 2.0 * g01 * v01 * v11 + g11 * v11 * v11;
  if (l1 > l0) {
    const double nv00 = v01, nv10 = v11;
    const double nv01 = -v00, nv11 = -v10;
    v00 = nv00; v10 = nv10;
    v01 = nv01; v11 = nv11;
  }

  V = {v00, v01, v10, v11};

  const double bv0_x = B[0] * v00 + B[1] * v10;
  const double bv0_y = B[2] * v00 + B[3] * v10;
  const double bv1_x = B[0] * v01 + B[1] * v11;
  const double bv1_y = B[2] * v01 + B[3] * v11;

  s1 = std::sqrt(bv0_x * bv0_x + bv0_y * bv0_y);
  s2 = std::sqrt(bv1_x * bv1_x + bv1_y * bv1_y);

  if (s1 > 1e-15) {
    const double inv_s1 = 1.0 / s1;
    const double u0x = bv0_x * inv_s1;
    const double u0y = bv0_y * inv_s1;
    const double u1x = -u0y;
    const double u1y = u0x;
    if (u1x * bv1_x + u1y * bv1_y < 0.0) {
      s2 = -s2;
    }
    U = {u0x, u1x, u0y, u1y};
  } else {
    U = {1.0, 0.0, 0.0, 1.0};
    s1 = 0.0;
    s2 = 0.0;
  }
}

IppeResult solve_ippe_square(const std::array<Vec2, 4>& norm_corners,
                             double tag_size_m) noexcept {
  IppeResult out;
  const double h = 0.5 * tag_size_m;
  if (!(h > 1e-9)) return out;

  // Closed-form exact homography mapping canonical unit square:
  //   c0=(-1,+1), c1=(+1,+1), c2=(+1,-1), c3=(-1,-1) -> norm_corners[0..3] (with h22=1).
  const double x0 = norm_corners[0][0], y0 = norm_corners[0][1];
  const double x1 = norm_corners[1][0], y1 = norm_corners[1][1];
  const double x2 = norm_corners[2][0], y2 = norm_corners[2][1];
  const double x3 = norm_corners[3][0], y3 = norm_corners[3][1];

  const double a00 = -x0 - x1 + x2 + x3;
  const double a01 =  x0 - x1 - x2 + x3;
  const double b0  = -x0 + x1 - x2 + x3;
  const double a10 = -y0 - y1 + y2 + y3;
  const double a11 =  y0 - y1 - y2 + y3;
  const double b1  = -y0 + y1 - y2 + y3;

  const double detH = a00 * a11 - a01 * a10;
  if (std::abs(detH) < 1e-15) return out;
  const double inv_detH = 1.0 / detH;
  const double hv6 = (a11 * b0 - a01 * b1) * inv_detH;
  const double hv7 = (-a10 * b0 + a00 * b1) * inv_detH;

  // Projective depths w_i = 1 + h20 * u_i + h21 * v_i must be strictly positive.
  const double w0 = 1.0 - hv6 + hv7;
  const double w1 = 1.0 + hv6 + hv7;
  const double w2 = 1.0 + hv6 - hv7;
  const double w3 = 1.0 - hv6 - hv7;
  if (!(w0 > 1e-9 && w1 > 1e-9 && w2 > 1e-9 && w3 > 1e-9)) return out;

  const double X0 = x0 * w0, X1 = x1 * w1, X2 = x2 * w2, X3 = x3 * w3;
  const double Y0 = y0 * w0, Y1 = y1 * w1, Y2 = y2 * w2, Y3 = y3 * w3;

  const double inv_4h = 0.25 / h;
  const double h00 = (-X0 + X1 + X2 - X3) * inv_4h;
  const double h01 = ( X0 + X1 - X2 - X3) * inv_4h;
  const double h02 = ( X0 + X1 + X2 + X3) * 0.25;
  const double h10 = (-Y0 + Y1 + Y2 - Y3) * inv_4h;
  const double h11 = ( Y0 + Y1 - Y2 - Y3) * inv_4h;
  const double h12 = ( Y0 + Y1 + Y2 + Y3) * 0.25;
  const double inv_h = 1.0 / h;
  const double h20 = hv6 * inv_h;
  const double h21 = hv7 * inv_h;

  // Center viewing ray v = (vx, vy, 1)^T and local 2x2 projective Jacobian at (0, 0).
  const double vx = h02;
  const double vy = h12;
  const double J00 = h00 - h20 * vx;
  const double J01 = h01 - h21 * vx;
  const double J10 = h10 - h20 * vy;
  const double J11 = h11 - h21 * vy;

  // Minimal rotation Rv aligning v / ||v|| with +Z = (0, 0, 1)^T.
  const double r2_v = vx * vx + vy * vy;
  const double tn = std::sqrt(r2_v + 1.0);
  Mat3 Rv = mat3_identity();
  if (r2_v > 1e-18) {
    const double inv_tn = 1.0 / tn;
    const double ca = inv_tn;
    const double k = (1.0 - ca) / r2_v;
    const double axy = -vx * vy * k;
    Rv = {
        ca + vy * vy * k,  axy,               -vx * inv_tn,
        axy,               ca + vx * vx * k,  -vy * inv_tn,
        vx * inv_tn,       vy * inv_tn,        ca
    };
  }

  // A_2x2 = [[1, 0, -vx], [0, 1, -vy]] * Rv^T[:, 0:2]
  const double a200 = Rv[0] - vx * Rv[2];
  const double a201 = Rv[3] - vx * Rv[5];
  const double a210 = Rv[1] - vy * Rv[2];
  const double a211 = Rv[4] - vy * Rv[5];
  const double detA = a200 * a211 - a201 * a210;
  if (std::abs(detA) < 1e-12) return out;
  const double inv_detA = 1.0 / detA;

  const double ia00 =  a211 * inv_detA;
  const double ia01 = -a201 * inv_detA;
  const double ia10 = -a210 * inv_detA;
  const double ia11 =  a200 * inv_detA;

  const std::array<double, 4> B = {
      ia00 * J00 + ia01 * J10, ia00 * J01 + ia01 * J11,
      ia10 * J00 + ia11 * J10, ia10 * J01 + ia11 * J11
  };

  std::array<double, 4> U2{}, V2{};
  double s1 = 0.0, s2 = 0.0;
  svd_2x2_proper(B, U2, s1, s2, V2);
  if (!(s1 > 1e-12)) return out;

  const double cos_beta = std::clamp(s2 / s1, -1.0, 1.0);
  const double sin_beta = std::sqrt(std::max(0.0, 1.0 - cos_beta * cos_beta));

  // Block-sparse M = Rv^T * U3:
  //   col 0 = Rv^T * [U2[0], U2[2], 0], col 1 = Rv^T * [U2[1], U2[3], 0], col 2 = Rv^T[:, 2].
  // Note Rv^T[r, c] = Rv[c, r].
  double M[3][3];
  for (int r = 0; r < 3; ++r) {
    const double rvt_r0 = Rv[0 * 3 + r];
    const double rvt_r1 = Rv[1 * 3 + r];
    M[r][0] = rvt_r0 * U2[0] + rvt_r1 * U2[2];
    M[r][1] = rvt_r0 * U2[1] + rvt_r1 * U2[3];
    M[r][2] = Rv[2 * 3 + r];
  }

  // R = M * Rtilde(±beta) * Vt3 where Rtilde = [[1,0,0],[0,c,∓s],[0,±s,c]]
  // and Vt3 = [[V2[0], V2[2], 0], [V2[1], V2[3], 0], [0, 0, 1]].
  const double vt00 = V2[0], vt01 = V2[2], vt10 = V2[1], vt11 = V2[3];
  for (int r = 0; r < 3; ++r) {
    const double m0 = M[r][0];
    const double m1 = M[r][1];
    const double m2 = M[r][2];

    // Hypothesis 1: Rtilde1 = [[1, 0, 0], [0, c, -s], [0, s, c]]
    const double p1_1 = m1 * cos_beta + m2 * sin_beta;
    const double p1_2 = -m1 * sin_beta + m2 * cos_beta;
    out.T1.R[r * 3 + 0] = m0 * vt00 + p1_1 * vt10;
    out.T1.R[r * 3 + 1] = m0 * vt01 + p1_1 * vt11;
    out.T1.R[r * 3 + 2] = p1_2;

    // Hypothesis 2: Rtilde2 = [[1, 0, 0], [0, c, +s], [0, -s, c]]
    const double p2_1 = m1 * cos_beta - m2 * sin_beta;
    const double p2_2 = m1 * sin_beta + m2 * cos_beta;
    out.T2.R[r * 3 + 0] = m0 * vt00 + p2_1 * vt10;
    out.T2.R[r * 3 + 1] = m0 * vt01 + p2_1 * vt11;
    out.T2.R[r * 3 + 2] = p2_2;
  }

  // Factor the ray normal matrix M ONCE for both T1.t and T2.t!
  const double sx = x0 + x1 + x2 + x3;
  const double sy = y0 + y1 + y2 + y3;
  const double sxx_yy = x0 * x0 + y0 * y0 + x1 * x1 + y1 * y1 +
                        x2 * x2 + y2 * y2 + x3 * x3 + y3 * y3;
  const double dz = sxx_yy - 0.25 * (sx * sx + sy * sy);
  if (!(dz > 1e-18)) return out;
  const double inv_dz = 1.0 / dz;

  const auto obj_corners = tag_object_corners(tag_size_m);
  auto solve_t_fast = [&](const Mat3& R, Vec3& t_out) noexcept {
    double rx = 0.0, ry = 0.0, rz = 0.0;
    for (int i = 0; i < 4; ++i) {
      const Vec3 q = mat3_vec(R, obj_corners[static_cast<size_t>(i)]);
      const double xi = norm_corners[static_cast<size_t>(i)][0];
      const double yi = norm_corners[static_cast<size_t>(i)][1];
      const double bx = xi * q[2] - q[0];
      const double by = yi * q[2] - q[1];
      rx += bx;
      ry += by;
      rz += -xi * bx - yi * by;
    }
    const double tz = (rz + 0.25 * (sx * rx + sy * ry)) * inv_dz;
    t_out[0] = 0.25 * (rx + sx * tz);
    t_out[1] = 0.25 * (ry + sy * tz);
    t_out[2] = tz;
  };

  solve_t_fast(out.T1.R, out.T1.t);
  solve_t_fast(out.T2.R, out.T2.t);

  if (!(out.T1.t[2] > 1e-6) && !(out.T2.t[2] > 1e-6)) return out;
  out.valid = true;
  return out;
}

// ============================================================================
// SQPnP (Terzakis & Lourakis, ECCV 2020) Clean-Room Optimized Global PnP
// ============================================================================

struct SqpnpResult {
  bool valid = false;
  SmallVector<SE3, 8> candidates;
};

SqpnpResult solve_sqpnp(std::span<const Vec3> pts_3d,
                        std::span<const Vec2> norm_rays) noexcept {
  SqpnpResult res;
  const size_t N = pts_3d.size();
  if (N < 4 || norm_rays.size() != N) return res;

  // Shift 3D points by centroid for conditioning.
  Vec3 centroid{0.0, 0.0, 0.0};
  for (size_t i = 0; i < N; ++i) {
    centroid[0] += pts_3d[i][0];
    centroid[1] += pts_3d[i][1];
    centroid[2] += pts_3d[i][2];
  }
  const double inv_n = 1.0 / static_cast<double>(N);
  centroid[0] *= inv_n;
  centroid[1] *= inv_n;
  centroid[2] *= inv_n;

  // Accumulate upper triangle of Q_sum (3x3), S (3x9), and upper triangle of Omega (9x9).
  Mat3 Q_sum = mat3_zero();
  std::array<double, 27> S{};
  std::array<double, 81> Omega{};

  for (size_t i = 0; i < N; ++i) {
    const double p0 = pts_3d[i][0] - centroid[0];
    const double p1 = pts_3d[i][1] - centroid[1];
    const double p2 = pts_3d[i][2] - centroid[2];

    const double mx = norm_rays[i][0];
    const double my = norm_rays[i][1];
    const double inv_norm2 = 1.0 / (mx * mx + my * my + 1.0);

    // Q_i = I_3 - u * u^T (symmetric 3x3; u = (mx, my, 1) / sqrt(mx^2 + my^2 + 1)).
    const double q00 = 1.0 - mx * mx * inv_norm2;
    const double q01 = -mx * my * inv_norm2;
    const double q02 = -mx * inv_norm2;
    const double q11 = 1.0 - my * my * inv_norm2;
    const double q12 = -my * inv_norm2;
    const double q22 = 1.0 - inv_norm2;

    Q_sum[0] += q00; Q_sum[1] += q01; Q_sum[2] += q02;
    Q_sum[4] += q11; Q_sum[5] += q12; Q_sum[8] += q22;

    const double Q[3][3] = {{q00, q01, q02}, {q01, q11, q12}, {q02, q12, q22}};
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        const double qrc = Q[r][c];
        S[r * 9 + c * 3 + 0] += qrc * p0;
        S[r * 9 + c * 3 + 1] += qrc * p1;
        S[r * 9 + c * 3 + 2] += qrc * p2;
      }
    }

    const double pp00 = p0 * p0, pp01 = p0 * p1, pp02 = p0 * p2;
    const double pp11 = p1 * p1, pp12 = p1 * p2, pp22 = p2 * p2;

    // Accumulate upper triangle of symmetric 9x9 Omega only.
    for (int a = 0; a < 3; ++a) {
      const int ra = a * 3;
      const double qaa = Q[a][a];
      Omega[(ra + 0) * 9 + (ra + 0)] += qaa * pp00;
      Omega[(ra + 0) * 9 + (ra + 1)] += qaa * pp01;
      Omega[(ra + 0) * 9 + (ra + 2)] += qaa * pp02;
      Omega[(ra + 1) * 9 + (ra + 1)] += qaa * pp11;
      Omega[(ra + 1) * 9 + (ra + 2)] += qaa * pp12;
      Omega[(ra + 2) * 9 + (ra + 2)] += qaa * pp22;

      for (int b = a + 1; b < 3; ++b) {
        const int cb = b * 3;
        const double qab = Q[a][b];
        Omega[(ra + 0) * 9 + (cb + 0)] += qab * pp00;
        Omega[(ra + 0) * 9 + (cb + 1)] += qab * pp01;
        Omega[(ra + 0) * 9 + (cb + 2)] += qab * pp02;
        Omega[(ra + 1) * 9 + (cb + 0)] += qab * pp01;
        Omega[(ra + 1) * 9 + (cb + 1)] += qab * pp11;
        Omega[(ra + 1) * 9 + (cb + 2)] += qab * pp12;
        Omega[(ra + 2) * 9 + (cb + 0)] += qab * pp02;
        Omega[(ra + 2) * 9 + (cb + 1)] += qab * pp12;
        Omega[(ra + 2) * 9 + (cb + 2)] += qab * pp22;
      }
    }
  }
  Q_sum[3] = Q_sum[1]; Q_sum[6] = Q_sum[2]; Q_sum[7] = Q_sum[5];

  Mat3 Q_inv{};
  if (!invert_spd_3x3(Q_sum, Q_inv)) return res;

  // P_mat = -Q_inv * S (3x9)
  std::array<double, 27> P_mat{};
  for (int r = 0; r < 3; ++r) {
    const double q0 = Q_inv[r * 3 + 0];
    const double q1 = Q_inv[r * 3 + 1];
    const double q2 = Q_inv[r * 3 + 2];
    for (int col = 0; col < 9; ++col) {
      P_mat[r * 9 + col] = -(q0 * S[0 * 9 + col] + q1 * S[1 * 9 + col] + q2 * S[2 * 9 + col]);
    }
  }

  // Omega = H + S^T * P_mat (mirror upper triangle once).
  for (int i = 0; i < 9; ++i) {
    for (int j = i; j < 9; ++j) {
      const double val = Omega[i * 9 + j] +
                         S[0 * 9 + i] * P_mat[0 * 9 + j] +
                         S[1 * 9 + i] * P_mat[1 * 9 + j] +
                         S[2 * 9 + i] * P_mat[2 * 9 + j];
      Omega[i * 9 + j] = val;
      Omega[j * 9 + i] = val;
    }
  }

  // Fast Householder tridiagonalization + implicit QL (~6x faster than 9x9 Jacobi).
  std::array<double, 9> evals{};
  std::array<double, 81> Qt{};  // Row e is eigenvector e.
  if (!eigen_symmetric_ql_rows<9>(Omega, evals, Qt)) return res;

  auto eval_energy = [&](const Mat3& R, std::array<double, 9>& Omega_r) noexcept -> double {
    double e = 0.0;
    for (int i = 0; i < 9; ++i) {
      const double* row = &Omega[i * 9];
      const double s = row[0] * R[0] + row[1] * R[1] + row[2] * R[2] +
                       row[3] * R[3] + row[4] * R[4] + row[5] * R[5] +
                       row[6] * R[6] + row[7] * R[7] + row[8] * R[8];
      Omega_r[i] = s;
      e += R[i] * s;
    }
    return e;
  };

  auto refine_so3_sqp = [&](Mat3 R) noexcept -> std::pair<Mat3, double> {
    std::array<double, 9> Or{};
    double cost = eval_energy(R, Or);
    double lambda = 1e-6;

    // SQPnP only seeds LM, so 12 iterations to step < 1e-4 rad is well inside LM's quadratic basin.
    for (int iter = 0; iter < 12; ++iter) {
      // Sparse tangent basis H (9x3):
      //   col 0 = [0, -r2, r1], col 1 = [r2, 0, -r0], col 2 = [-r1, r0, 0]
      const double r00 = R[0], r01 = R[1], r02 = R[2];
      const double r10 = R[3], r11 = R[4], r12 = R[5];
      const double r20 = R[6], r21 = R[7], r22 = R[8];

      // Gradient g = 2 * H^T * Or (skipping zero blocks).
      const Vec3 g{
          2.0 * (-r20 * Or[3] - r21 * Or[4] - r22 * Or[5] + r10 * Or[6] + r11 * Or[7] + r12 * Or[8]),
          2.0 * ( r20 * Or[0] + r21 * Or[1] + r22 * Or[2] - r00 * Or[6] - r01 * Or[7] - r02 * Or[8]),
          2.0 * (-r10 * Or[0] - r11 * Or[1] - r12 * Or[2] + r00 * Or[3] + r01 * Or[4] + r02 * Or[5])
      };
      if (vec3_dot(g, g) < 1e-16) break;

      // OH = Omega * H (skipping the 3 zero entries per column -> 162 muls vs 243).
      double OH[9][3];
      for (int i = 0; i < 9; ++i) {
        const double* row = &Omega[i * 9];
        OH[i][0] = -row[3] * r20 - row[4] * r21 - row[5] * r22 +
                    row[6] * r10 + row[7] * r11 + row[8] * r12;
        OH[i][1] =  row[0] * r20 + row[1] * r21 + row[2] * r22 -
                    row[6] * r00 - row[7] * r01 - row[8] * r02;
        OH[i][2] = -row[0] * r10 - row[1] * r11 - row[2] * r12 +
                    row[3] * r00 + row[4] * r01 + row[5] * r02;
      }

      // 2 * H^T * OH (upper triangle, skipping zero blocks -> 36 muls vs 54).
      auto ht_dot = [&](int a, int b) noexcept -> double {
        if (a == 0) {
          return -r20 * OH[3][b] - r21 * OH[4][b] - r22 * OH[5][b] +
                  r10 * OH[6][b] + r11 * OH[7][b] + r12 * OH[8][b];
        }
        if (a == 1) {
          return  r20 * OH[0][b] + r21 * OH[1][b] + r22 * OH[2][b] -
                  r00 * OH[6][b] - r01 * OH[7][b] - r02 * OH[8][b];
        }
        return -r10 * OH[0][b] - r11 * OH[1][b] - r12 * OH[2][b] +
                r00 * OH[3][b] + r01 * OH[4][b] + r02 * OH[5][b];
      };

      Mat3 Hess{};
      for (int a = 0; a < 3; ++a) {
        for (int b = a; b < 3; ++b) {
          const double v = 2.0 * ht_dot(a, b);
          Hess[a * 3 + b] = v;
          Hess[b * 3 + a] = v;
        }
      }

      // Exact Riemannian curvature correction: (K + K^T) - 2 tr(K) I, K = R * M_Omega^T.
      double K[3][3];
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          K[a][b] = R[a * 3 + 0] * Or[b * 3 + 0] +
                    R[a * 3 + 1] * Or[b * 3 + 1] +
                    R[a * 3 + 2] * Or[b * 3 + 2];
        }
      }
      const double trK = K[0][0] + K[1][1] + K[2][2];
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          Hess[a * 3 + b] += (K[a][b] + K[b][a]);
          if (a == b) Hess[a * 3 + b] -= 2.0 * trK;
        }
      }

      bool accepted = false;
      const Vec3 neg_g{-g[0], -g[1], -g[2]};
      for (int attempt = 0; attempt < 8; ++attempt) {
        Mat3 Hd = Hess;
        Hd[0] += lambda;
        Hd[4] += lambda;
        Hd[8] += lambda;
        Vec3 step{0.0, 0.0, 0.0};
        if (ldlt_solve_impl<3>(Hd, neg_g, step)) {
          const double step_sq = vec3_dot(step, step);
          if (step_sq > 0.25) {
            step = vec3_scale(step, 0.5 / std::sqrt(step_sq));
          }
          const Mat3 R_new = mat3_mul(exp_so3(step), R);
          std::array<double, 9> Or_new{};
          const double new_cost = eval_energy(R_new, Or_new);
          if (new_cost < cost) {
            R = R_new;
            Or = Or_new;
            const double diff = cost - new_cost;
            cost = new_cost;
            lambda = std::max(lambda * 0.25, 1e-10);
            accepted = true;
            if (step_sq < 1e-8 || diff < 1e-8 * (1.0 + cost)) {
              return {R, cost};
            }
            break;
          }
          if (attempt == 0 && step_sq < 1e-10) {
            return {R, cost};
          }
        }
        lambda = std::min(lambda * 8.0, 1e9);
      }
      if (!accepted) break;
    }
    return {R, cost};
  };

  struct ScoredPose {
    SE3 T;
    double cost = 0.0;
  };
  SmallVector<ScoredPose, 8> found;

  // Rayleigh-Ritz lower bound: for any R in SO(3), ||vec(R)||^2 = 3 => E(R) >= 3 * evals[0].
  // When evals[1] >> evals[0] (clear 1D nullspace, non-coplanar), finding a valid positive-depth
  // solution near 3 * evals[0] certifies the global optimum without running 5 more SQPs!
  const double ev0 = std::max(evals[0], 0.0);
  const double gap01 = std::max(0.0, evals[1] - ev0);
  const double global_cert_bound = 3.0 * ev0 + 0.05 * gap01;
  const bool has_clear_1d_nullspace = (evals[1] > 10.0 * std::max(ev0, 1e-8));

  constexpr double kSqrt3 = 1.7320508075688772;
  bool certified_global = false;

  for (int e = 0; e < 4 && !certified_global; ++e) {
    if (e == 3 && !found.empty()) break;

    Mat3 M_pos{};
    const double* ev_row = &Qt[e * 9];
    for (int i = 0; i < 9; ++i) M_pos[i] = kSqrt3 * ev_row[i];

    // Test the sign with det(M) >= 0 FIRST (almost always the true positive-cheirality pose!).
    const double first_sign = (mat3_det(M_pos) >= 0.0) ? 1.0 : -1.0;
    const double signs[2] = {first_sign, -first_sign};

    for (double sign : signs) {
      Mat3 M{};
      if (sign > 0.0) {
        M = M_pos;
      } else {
        for (int i = 0; i < 9; ++i) M[i] = -M_pos[i];
      }
      const Mat3 R0 = project_to_so3(M);
      auto [R_opt, cost] = refine_so3_sqp(R0);

      Vec3 t_tilde{0.0, 0.0, 0.0};
      for (int r = 0; r < 3; ++r) {
        const double* prow = &P_mat[r * 9];
        t_tilde[r] = prow[0] * R_opt[0] + prow[1] * R_opt[1] + prow[2] * R_opt[2] +
                     prow[3] * R_opt[3] + prow[4] * R_opt[4] + prow[5] * R_opt[5] +
                     prow[6] * R_opt[6] + prow[7] * R_opt[7] + prow[8] * R_opt[8];
      }
      SE3 T;
      T.R = R_opt;
      T.t = vec3_sub(t_tilde, mat3_vec(R_opt, centroid));

      // Z-only cheirality check (3 muls per point instead of 9).
      int positive_z = 0;
      const double r6 = T.R[6], r7 = T.R[7], r8 = T.R[8], tz = T.t[2];
      for (size_t i = 0; i < N; ++i) {
        if (r6 * pts_3d[i][0] + r7 * pts_3d[i][1] + r8 * pts_3d[i][2] + tz > 1e-4) {
          ++positive_z;
        }
      }
      if (positive_z * 2 <= static_cast<int>(N)) continue;

      bool dup = false;
      for (auto& existing : found) {
        if (rotation_distance_rad(existing.T.R, T.R) < 0.02 &&
            translation_distance_sq(existing.T.t, T.t) < 4e-4) {
          if (cost < existing.cost) {
            existing.T = T;
            existing.cost = cost;
          }
          dup = true;
          break;
        }
      }
      if (!dup) {
        found.push_back(ScoredPose{T, cost});
      }

      if (has_clear_1d_nullspace && cost <= global_cert_bound) {
        certified_global = true;
        break;
      }
    }
  }

  std::sort(found.begin(), found.end(),
            [](const ScoredPose& a, const ScoredPose& b) { return a.cost < b.cost; });

  for (const auto& sp : found) {
    res.candidates.push_back(sp.T);
  }
  res.valid = !res.candidates.empty();
  return res;
}

// ============================================================================
// Unified Visual + Optional Rolling-Shutter + Optional IMU MAP LM Engine
// ============================================================================

// Compact 72-byte corner factor (down from 272 bytes — 3.8x better L1 cache density).
struct CornerFactor {
  Vec3 p_obj{0.0, 0.0, 0.0};
  double u_obs = 0.0;
  double v_obs = 0.0;
  std::array<double, 3> info_2x2{};  // W = Sigma_u^-1 = [wxx, wxy, wyy]
  uint16_t cam_idx = 0;
  uint16_t tag_index = 0;
  uint8_t has_rs = 0;
  uint8_t _pad[3]{};
};

// Optional per-corner rolling-shutter relative motion (allocated only when RS active).
struct CornerRsData {
  Mat3 R_rs = mat3_identity();
  Vec3 t_rs{0.0, 0.0, 0.0};
};

// Per-camera entry shared across corners (eliminates per-corner T_cam_robot duplication).
struct CameraSlot {
  const CameraModel* camera = nullptr;
  SE3 T_cam_robot = SE3::identity();
};

struct ResolvedImuPrior {
  bool active = false;
  bool has_z_prior = false;
  Mat3 R_field_robot_prior = mat3_identity();
  Mat3 rot_info = mat3_zero();
  double floor_z_m = 0.0;
  double z_info = 0.0;
};

ResolvedImuPrior resolve_imu_prior(const ImuPrior& prior, double timestamp_s) noexcept {
  ResolvedImuPrior out;
  if (prior.mode == ImuPriorMode::None) return out;

  if (prior.mode == ImuPriorMode::OrientationPrior) {
    out.active = true;
    out.R_field_robot_prior = prior.R_field_robot_prior;
    if (prior.gyro_history != nullptr && !prior.gyro_history->empty()) {
      GyroSample gs{};
      if (prior.gyro_history->interpolate(timestamp_s, gs) && gs.has_full_orientation) {
        out.R_field_robot_prior = gs.orientation;
      }
    }
    if (!invert_spd_3x3(prior.rot_cov, out.rot_info)) {
      out.active = false;
    }
    return out;
  }

  // ImuPriorMode::PlanarFloorHeadingPrior
  out.active = true;
  out.has_z_prior = true;
  double yaw = prior.yaw_rad;
  if (prior.gyro_history != nullptr && !prior.gyro_history->empty()) {
    GyroSample gs{};
    if (prior.gyro_history->interpolate(timestamp_s, gs)) {
      yaw = gs.yaw_rad;
    }
  }
  const double cy = std::cos(yaw);
  const double sy = std::sin(yaw);
  const Mat3 Rz = {cy, -sy, 0.0,
                   sy,  cy, 0.0,
                   0.0, 0.0, 1.0};
  out.R_field_robot_prior = mat3_mul(Rz, prior.R_level_reference);
  out.rot_info = mat3_zero();
  const double srp2 = std::max(prior.sigma_roll_pitch_rad * prior.sigma_roll_pitch_rad, 1e-12);
  const double syaw2 = std::max(prior.sigma_yaw_rad * prior.sigma_yaw_rad, 1e-12);
  out.rot_info[0] = 1.0 / srp2;
  out.rot_info[4] = 1.0 / srp2;
  out.rot_info[8] = 1.0 / syaw2;
  out.floor_z_m = prior.floor_z_m;
  out.z_info = 1.0 / std::max(prior.sigma_z_m * prior.sigma_z_m, 1e-12);
  return out;
}

// Compute rolling-shutter relative motion T_cam(t),cam(t0) = exp(-dt * [v; w]^)
// and simultaneously de-skew the unprojected ray to t0 using R_rs^T (zero double unproject!).
inline bool compute_rs_and_deskew_ray(const RollingShutterMotion& rs,
                                      const CameraModel& cam,
                                      double u, double v,
                                      CornerRsData& rs_out,
                                      Vec2& deskewed_ray_out) noexcept {
  const Vec3 ray_t = cam.unproject(u, v);
  if (!rs.active || cam.readout_time_s == 0.0) {
    rs_out.R_rs = mat3_identity();
    rs_out.t_rs = {0.0, 0.0, 0.0};
    deskewed_ray_out = {ray_t[0], ray_t[1]};
    return false;
  }
  const double dt = cam.pixel_time_offset_s(u, v);
  if (std::abs(dt) < 1e-12) {
    rs_out.R_rs = mat3_identity();
    rs_out.t_rs = {0.0, 0.0, 0.0};
    deskewed_ray_out = {ray_t[0], ray_t[1]};
    return false;
  }
  const Vec3 neg_w_dt{-rs.omega_cam[0] * dt, -rs.omega_cam[1] * dt, -rs.omega_cam[2] * dt};
  rs_out.R_rs = exp_so3(neg_w_dt);
  rs_out.t_rs = {-rs.vel_cam[0] * dt, -rs.vel_cam[1] * dt, -rs.vel_cam[2] * dt};

  // R_to_t0 = exp(+omega * dt) = R_rs^T!
  const double rx = rs_out.R_rs[0] * ray_t[0] + rs_out.R_rs[3] * ray_t[1] + rs_out.R_rs[6] * ray_t[2];
  const double ry = rs_out.R_rs[1] * ray_t[0] + rs_out.R_rs[4] * ray_t[1] + rs_out.R_rs[7] * ray_t[2];
  const double rz = rs_out.R_rs[2] * ray_t[0] + rs_out.R_rs[5] * ray_t[1] + rs_out.R_rs[8] * ray_t[2];
  if (rz > 1e-6) {
    const double inv_rz = 1.0 / rz;
    deskewed_ray_out = {rx * inv_rz, ry * inv_rz};
  } else {
    deskewed_ray_out = {ray_t[0], ray_t[1]};
  }
  return true;
}

// Compile-time specialized robust loss evaluation.
template <RobustLoss Loss>
inline void eval_robust_loss_t(double s, double d2, double inv_d2, double delta,
                               double& rho, double& w, bool& downweighted) noexcept {
  if constexpr (Loss == RobustLoss::None) {
    rho = s;
    w = 1.0;
  } else if constexpr (Loss == RobustLoss::Huber) {
    if (s <= d2) {
      rho = s;
      w = 1.0;
    } else {
      const double d = std::sqrt(s);
      rho = 2.0 * delta * d - d2;
      w = delta / d;
      downweighted = true;
    }
  } else {
    // Cauchy
    const double denom = 1.0 + s * inv_d2;
    rho = d2 * std::log(denom);
    w = 1.0 / denom;
    downweighted = true;
  }
}

// IEEE-754 exact rank-2 symmetric normal-equation accumulator:
//   g += J^T * (W * r),   H += J^T * W * J   (upper triangle stored in flat Mat6).
struct NormalEqAccum {
#if GPU_APRILTAGS_USE_NEON_FP64
  float64x2_t g01, g23, g45;
  float64x2_t h0_01, h0_23, h0_45;
  float64x2_t h1_01, h1_23, h1_45;
  float64x2_t h2_23, h2_45;
  float64x2_t h3_23, h3_45;
  float64x2_t h4_45;
  double h55;

  inline NormalEqAccum() noexcept {
    const float64x2_t z = vdupq_n_f64(0.0);
    g01 = z; g23 = z; g45 = z;
    h0_01 = z; h0_23 = z; h0_45 = z;
    h1_01 = z; h1_23 = z; h1_45 = z;
    h2_23 = z; h2_45 = z;
    h3_23 = z; h3_45 = z;
    h4_45 = z;
    h55 = 0.0;
  }

  inline void add_factor(const double j0[6], const double j1[6],
                         double rx, double ry,
                         double wxx, double wxy, double wyy) noexcept {
    const float64x2_t j0_01 = vld1q_f64(&j0[0]);
    const float64x2_t j0_23 = vld1q_f64(&j0[2]);
    const float64x2_t j0_45 = vld1q_f64(&j0[4]);
    const float64x2_t j1_01 = vld1q_f64(&j1[0]);
    const float64x2_t j1_23 = vld1q_f64(&j1[2]);
    const float64x2_t j1_45 = vld1q_f64(&j1[4]);

    const double wr0 = wxx * rx + wxy * ry;
    const double wr1 = wxy * rx + wyy * ry;
    g01 = vfmaq_n_f64(vfmaq_n_f64(g01, j0_01, wr0), j1_01, wr1);
    g23 = vfmaq_n_f64(vfmaq_n_f64(g23, j0_23, wr0), j1_23, wr1);
    g45 = vfmaq_n_f64(vfmaq_n_f64(g45, j0_45, wr0), j1_45, wr1);

    // Row 0
    {
      const double a0 = wxx * j0[0] + wxy * j1[0];
      const double b0 = wxy * j0[0] + wyy * j1[0];
      h0_01 = vfmaq_n_f64(vfmaq_n_f64(h0_01, j0_01, a0), j1_01, b0);
      h0_23 = vfmaq_n_f64(vfmaq_n_f64(h0_23, j0_23, a0), j1_23, b0);
      h0_45 = vfmaq_n_f64(vfmaq_n_f64(h0_45, j0_45, a0), j1_45, b0);
    }
    // Row 1
    {
      const double a1 = wxx * j0[1] + wxy * j1[1];
      const double b1 = wxy * j0[1] + wyy * j1[1];
      h1_01 = vfmaq_n_f64(vfmaq_n_f64(h1_01, j0_01, a1), j1_01, b1);
      h1_23 = vfmaq_n_f64(vfmaq_n_f64(h1_23, j0_23, a1), j1_23, b1);
      h1_45 = vfmaq_n_f64(vfmaq_n_f64(h1_45, j0_45, a1), j1_45, b1);
    }
    // Row 2
    {
      const double a2 = wxx * j0[2] + wxy * j1[2];
      const double b2 = wxy * j0[2] + wyy * j1[2];
      h2_23 = vfmaq_n_f64(vfmaq_n_f64(h2_23, j0_23, a2), j1_23, b2);
      h2_45 = vfmaq_n_f64(vfmaq_n_f64(h2_45, j0_45, a2), j1_45, b2);
    }
    // Row 3
    {
      const double a3 = wxx * j0[3] + wxy * j1[3];
      const double b3 = wxy * j0[3] + wyy * j1[3];
      h3_23 = vfmaq_n_f64(vfmaq_n_f64(h3_23, j0_23, a3), j1_23, b3);
      h3_45 = vfmaq_n_f64(vfmaq_n_f64(h3_45, j0_45, a3), j1_45, b3);
    }
    // Row 4
    {
      const double a4 = wxx * j0[4] + wxy * j1[4];
      const double b4 = wxy * j0[4] + wyy * j1[4];
      h4_45 = vfmaq_n_f64(vfmaq_n_f64(h4_45, j0_45, a4), j1_45, b4);
    }
    // Row 5 (5,5)
    {
      const double a5 = wxx * j0[5] + wxy * j1[5];
      const double b5 = wxy * j0[5] + wyy * j1[5];
      h55 += a5 * j0[5] + b5 * j1[5];
    }
  }

  inline void finish(Mat6& H_out, Vec6& g_out) const noexcept {
    vst1q_f64(&g_out[0], g01);
    vst1q_f64(&g_out[2], g23);
    vst1q_f64(&g_out[4], g45);

    vst1q_f64(&H_out[0 * 6 + 0], h0_01);
    vst1q_f64(&H_out[0 * 6 + 2], h0_23);
    vst1q_f64(&H_out[0 * 6 + 4], h0_45);

    vst1q_f64(&H_out[1 * 6 + 0], h1_01);
    vst1q_f64(&H_out[1 * 6 + 2], h1_23);
    vst1q_f64(&H_out[1 * 6 + 4], h1_45);

    vst1q_f64(&H_out[2 * 6 + 2], h2_23);
    vst1q_f64(&H_out[2 * 6 + 4], h2_45);

    vst1q_f64(&H_out[3 * 6 + 2], h3_23);
    vst1q_f64(&H_out[3 * 6 + 4], h3_45);

    vst1q_f64(&H_out[4 * 6 + 4], h4_45);
    H_out[5 * 6 + 5] = h55;

    for (int i = 0; i < 6; ++i) {
      for (int j = i + 1; j < 6; ++j) {
        H_out[j * 6 + i] = H_out[i * 6 + j];
      }
    }
  }
#else
  Mat6 H = mat6_zero();
  Vec6 g{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  inline void add_factor(const double j0[6], const double j1[6],
                         double rx, double ry,
                         double wxx, double wxy, double wyy) noexcept {
    const double wr0 = wxx * rx + wxy * ry;
    const double wr1 = wxy * rx + wyy * ry;
    for (int i = 0; i < 6; ++i) {
      g[i] += j0[i] * wr0 + j1[i] * wr1;
      const double wj0 = wxx * j0[i] + wxy * j1[i];
      const double wj1 = wxy * j0[i] + wyy * j1[i];
      for (int j = i; j < 6; ++j) {
        H[i * 6 + j] += wj0 * j0[j] + wj1 * j1[j];
      }
    }
  }

  inline void finish(Mat6& H_out, Vec6& g_out) const noexcept {
    H_out = H;
    g_out = g;
    for (int i = 0; i < 6; ++i) {
      for (int j = i + 1; j < 6; ++j) {
        H_out[j * 6 + i] = H_out[i * 6 + j];
      }
    }
  }
#endif
};

// Compile-time model projection helper (ModelTag: 0=None, 1=BC, 2=KB, -1=Mixed).
template <int ModelTag>
inline ProjectionResult project_tagged(const CameraModel& cam, const Vec3& Xc) noexcept {
  if constexpr (ModelTag == 0) return cam.project_model<DistortionModel::None>(Xc);
  else if constexpr (ModelTag == 1) return cam.project_model<DistortionModel::BrownConrady>(Xc);
  else if constexpr (ModelTag == 2) return cam.project_model<DistortionModel::KannalaBrandt>(Xc);
  else return cam.project(Xc);
}

template <int ModelTag>
inline ProjectionWithJacobian project_jac_tagged(const CameraModel& cam, const Vec3& Xc) noexcept {
  if constexpr (ModelTag == 0) return cam.project_model_with_jacobian<DistortionModel::None>(Xc);
  else if constexpr (ModelTag == 1) return cam.project_model_with_jacobian<DistortionModel::BrownConrady>(Xc);
  else if constexpr (ModelTag == 2) return cam.project_model_with_jacobian<DistortionModel::KannalaBrandt>(Xc);
  else return cam.project_with_jacobian(Xc);
}

inline int distortion_model_tag(DistortionModel m) noexcept {
  if (m == DistortionModel::None) return 0;
  if (m == DistortionModel::BrownConrady) return 1;
  return 2;
}

struct LmRefineResult {
  bool valid = false;
  SE3 pose;
  Mat6 fim = mat6_zero();
  Vec3 fim_center{0.0, 0.0, 0.0};  // For robot LM, FIM is already centered at fim_center!
  bool fim_is_centered = false;
  double robust_cost = 0.0;
  double weighted_chi2 = 0.0;
  double reproj_rms_px = 0.0;
  bool any_downweighted = false;
};

// Camera-pose LM evaluator specialized on (ModelTag, HasRS, Loss, ComputeDerivs).
template <int ModelTag, bool HasRS, RobustLoss Loss, bool ComputeDerivs>
bool eval_camera_factors_t(const SE3& T_eval,
                           const CameraModel& cam,
                           std::span<const CornerFactor> factors,
                           const CornerRsData* rs_data,
                           const uint8_t* active_mask,
                           double delta,
                           double& robust_cost_out,
                           double& chi2_out,
                           double& sq_px_out,
                           int& valid_cnt,
                           bool& any_downweighted,
                           Mat6& H_out,
                           Vec6& g_out) noexcept {
  robust_cost_out = 0.0;
  chi2_out = 0.0;
  sq_px_out = 0.0;
  valid_cnt = 0;
  any_downweighted = false;

  const double d2 = delta * delta;
  const double inv_d2 = (d2 > 0.0) ? (1.0 / d2) : 0.0;
  NormalEqAccum accum;

  const size_t nf = factors.size();
  for (size_t idx = 0; idx < nf; ++idx) {
    if (active_mask && !active_mask[idx]) continue;
    const CornerFactor& f = factors[idx];
    const Vec3 X0 = T_eval.transform_point(f.p_obj);
    Vec3 Xc = X0;
    if constexpr (HasRS) {
      if (f.has_rs) {
        Xc = vec3_add(mat3_vec(rs_data[idx].R_rs, X0), rs_data[idx].t_rs);
      }
    }
    if (!(Xc[2] > 1e-4)) return false;

    if constexpr (!ComputeDerivs) {
      const auto pr = project_tagged<ModelTag>(cam, Xc);
      if (!pr.valid) return false;
      const double rx = pr.u - f.u_obs;
      const double ry = pr.v - f.v_obs;
      const double s = f.info_2x2[0] * rx * rx +
                       2.0 * f.info_2x2[1] * rx * ry +
                       f.info_2x2[2] * ry * ry;
      double rho = 0.0, w = 1.0;
      eval_robust_loss_t<Loss>(s, d2, inv_d2, delta, rho, w, any_downweighted);
      robust_cost_out += rho;
      chi2_out += s;
      sq_px_out += rx * rx + ry * ry;
      ++valid_cnt;
    } else {
      const auto pj = project_jac_tagged<ModelTag>(cam, Xc);
      if (!pj.valid) return false;
      const double rx = pj.u - f.u_obs;
      const double ry = pj.v - f.v_obs;
      const double s = f.info_2x2[0] * rx * rx +
                       2.0 * f.info_2x2[1] * rx * ry +
                       f.info_2x2[2] * ry * ry;
      double rho = 0.0, w = 1.0;
      eval_robust_loss_t<Loss>(s, d2, inv_d2, delta, rho, w, any_downweighted);
      robust_cost_out += rho;
      chi2_out += s;
      sq_px_out += rx * rx + ry * ry;
      ++valid_cnt;

      double jp0, jp1, jp2, jp3, jp4, jp5;
      if constexpr (HasRS) {
        if (f.has_rs) {
          const Mat3& Rr = rs_data[idx].R_rs;
          jp0 = pj.jacobian[0] * Rr[0] + pj.jacobian[1] * Rr[3] + pj.jacobian[2] * Rr[6];
          jp1 = pj.jacobian[0] * Rr[1] + pj.jacobian[1] * Rr[4] + pj.jacobian[2] * Rr[7];
          jp2 = pj.jacobian[0] * Rr[2] + pj.jacobian[1] * Rr[5] + pj.jacobian[2] * Rr[8];
          jp3 = pj.jacobian[3] * Rr[0] + pj.jacobian[4] * Rr[3] + pj.jacobian[5] * Rr[6];
          jp4 = pj.jacobian[3] * Rr[1] + pj.jacobian[4] * Rr[4] + pj.jacobian[5] * Rr[7];
          jp5 = pj.jacobian[3] * Rr[2] + pj.jacobian[4] * Rr[5] + pj.jacobian[5] * Rr[8];
        } else {
          jp0 = pj.jacobian[0]; jp1 = pj.jacobian[1]; jp2 = pj.jacobian[2];
          jp3 = pj.jacobian[3]; jp4 = pj.jacobian[4]; jp5 = pj.jacobian[5];
        }
      } else {
        jp0 = pj.jacobian[0]; jp1 = pj.jacobian[1]; jp2 = pj.jacobian[2];
        jp3 = pj.jacobian[3]; jp4 = pj.jacobian[4]; jp5 = pj.jacobian[5];
      }

      // dX0 / dxi = [I_3, -[X0]_x]
      const double j0[6] = {
          jp0, jp1, jp2,
          -jp1 * X0[2] + jp2 * X0[1],
           jp0 * X0[2] - jp2 * X0[0],
          -jp0 * X0[1] + jp1 * X0[0]
      };
      const double j1[6] = {
          jp3, jp4, jp5,
          -jp4 * X0[2] + jp5 * X0[1],
           jp3 * X0[2] - jp5 * X0[0],
          -jp3 * X0[1] + jp4 * X0[0]
      };

      accum.add_factor(j0, j1, rx, ry,
                       w * f.info_2x2[0], w * f.info_2x2[1], w * f.info_2x2[2]);
    }
  }

  if (valid_cnt < 3) return false;
  if constexpr (ComputeDerivs) {
    accum.finish(H_out, g_out);
  }
  return true;
}

// Dispatch helper hoisting ModelTag, HasRS, Loss out of the LM inner loop.
template <int ModelTag, bool HasRS, RobustLoss Loss>
LmRefineResult refine_camera_pose_lm_impl(const SE3& T_init,
                                          const CameraModel& cam,
                                          std::span<const CornerFactor> factors,
                                          const CornerRsData* rs_data,
                                          const uint8_t* active_mask,
                                          int max_iters,
                                          double tol,
                                          double robust_delta) noexcept {
  LmRefineResult out;
  SE3 T = T_init;

  double cost = 0.0, chi2 = 0.0, sq_px = 0.0;
  int valid_cnt = 0;
  bool any_dw = false;
  Mat6 H = mat6_zero();
  Vec6 g{};
  if (!eval_camera_factors_t<ModelTag, HasRS, Loss, true>(
          T, cam, factors, rs_data, active_mask, robust_delta,
          cost, chi2, sq_px, valid_cnt, any_dw, H, g)) {
    return out;
  }

  bool derivs_valid = true;
  double lambda = (Loss == RobustLoss::Cauchy) ? 1e-4 : 1e-6;
  double nu = 2.0;
  const double tol2 = tol * tol;

  for (int iter = 0; iter < max_iters; ++iter) {
    double g_max = 0.0;
    for (double v : g) g_max = std::max(g_max, std::abs(v));
    if (g_max < tol) break;

    bool accepted = false;
    bool converged = false;
    Vec6 neg_g{-g[0], -g[1], -g[2], -g[3], -g[4], -g[5]};

    for (int attempt = 0; attempt < 8; ++attempt) {
      Mat6 Hd = H;
      double diag_add[6];
      for (int i = 0; i < 6; ++i) {
        diag_add[i] = lambda * std::max(Hd[i * 6 + i], 1.0) + 1e-12;
        Hd[i * 6 + i] += diag_add[i];
      }
      Vec6 xi{};
      if (ldlt_solve_impl<6>(Hd, neg_g, xi)) {
        double step_sq = 0.0;
        double pred_red = 0.0;
        for (int i = 0; i < 6; ++i) {
          step_sq += xi[i] * xi[i];
          pred_red += xi[i] * (diag_add[i] * xi[i] - g[i]);
        }

        // Immediate exit at numerical stationary point (eliminates 8-attempt stalls!).
        if (attempt == 0 && (step_sq < tol2 || pred_red < 1e-14 * (1.0 + cost))) {
          converged = true;
          break;
        }

        const SE3 T_cand = exp_se3(xi).compose(T);
        double new_cost = 0.0, new_chi2 = 0.0, new_sq = 0.0;
        int new_cnt = 0;
        bool new_dw = false;
        Mat6 dummy_H{};
        Vec6 dummy_g{};
        if (eval_camera_factors_t<ModelTag, HasRS, Loss, false>(
                T_cand, cam, factors, rs_data, active_mask, robust_delta,
                new_cost, new_chi2, new_sq, new_cnt, new_dw, dummy_H, dummy_g) &&
            new_cost < cost) {
          const double improvement = cost - new_cost;
          T = T_cand;
          cost = new_cost;
          chi2 = new_chi2;
          sq_px = new_sq;
          valid_cnt = new_cnt;
          any_dw = new_dw;
          derivs_valid = false;
          accepted = true;

          // Nielsen gain-ratio damping update.
          const double gain = improvement / std::max(pred_red, 1e-30);
          const double t = 2.0 * gain - 1.0;
          const double scale_l = std::max(1.0 / 3.0, 1.0 - t * t * t);
          lambda = std::max(lambda * scale_l, 1e-10);
          nu = 2.0;

          if (step_sq < tol2 || improvement < 1e-13 * (1.0 + cost)) {
            converged = true;
          }
          break;
        }
      }
      lambda = std::min(lambda * nu, 1e9);
      nu = std::min(nu * 2.0, 16.0);
    }

    if (converged || !accepted) break;
    if (iter < max_iters - 1) {
      if (!eval_camera_factors_t<ModelTag, HasRS, Loss, true>(
              T, cam, factors, rs_data, active_mask, robust_delta,
              cost, chi2, sq_px, valid_cnt, any_dw, H, g)) {
        break;
      }
      derivs_valid = true;
    }
  }

  // Only re-evaluate (H, g) at exit if T changed since the last derivative pass!
  if (!derivs_valid) {
    eval_camera_factors_t<ModelTag, HasRS, Loss, true>(
        T, cam, factors, rs_data, active_mask, robust_delta,
        cost, chi2, sq_px, valid_cnt, any_dw, H, g);
  }

  out.valid = true;
  out.pose = T;
  out.fim = H;
  out.fim_is_centered = false;
  out.robust_cost = cost;
  out.weighted_chi2 = chi2;
  out.reproj_rms_px = (valid_cnt > 0) ? std::sqrt(sq_px / static_cast<double>(valid_cnt)) : 0.0;
  out.any_downweighted = any_dw;
  return out;
}

LmRefineResult refine_camera_pose_lm(const SE3& T_init,
                                     const CameraModel& cam,
                                     std::span<const CornerFactor> factors,
                                     const CornerRsData* rs_data,
                                     bool has_any_rs,
                                     const uint8_t* active_mask,
                                     int max_iters,
                                     double tol,
                                     RobustLoss loss,
                                     double robust_delta) noexcept {
  const int mtag = distortion_model_tag(cam.distortion_model);
  const RobustLoss eff_loss = (robust_delta <= 0.0) ? RobustLoss::None : loss;

  auto dispatch_loss = [&]<int MT, bool HRS>() noexcept -> LmRefineResult {
    switch (eff_loss) {
      case RobustLoss::None:
        return refine_camera_pose_lm_impl<MT, HRS, RobustLoss::None>(
            T_init, cam, factors, rs_data, active_mask, max_iters, tol, robust_delta);
      case RobustLoss::Huber:
        return refine_camera_pose_lm_impl<MT, HRS, RobustLoss::Huber>(
            T_init, cam, factors, rs_data, active_mask, max_iters, tol, robust_delta);
      case RobustLoss::Cauchy:
        return refine_camera_pose_lm_impl<MT, HRS, RobustLoss::Cauchy>(
            T_init, cam, factors, rs_data, active_mask, max_iters, tol, robust_delta);
    }
    return {};
  };

  auto dispatch_rs = [&]<int MT>() noexcept -> LmRefineResult {
    if (has_any_rs) return dispatch_loss.template operator()<MT, true>();
    return dispatch_loss.template operator()<MT, false>();
  };

  if (mtag == 0) return dispatch_rs.template operator()<0>();
  if (mtag == 1) return dispatch_rs.template operator()<1>();
  return dispatch_rs.template operator()<2>();
}

// Robot-pose LM evaluator in centered local coordinates (origin shifted to c = T_fr_init.t):
//   - Precomputes T_cf[cam_idx] ONCE per camera per eval (4 composes vs 44!).
//   - Local points p_loc = p_obj - c stay O(few meters) even at world coords (5000, 5000, 0),
//     eliminating O(||t||^4) Hessian ill-conditioning!
template <int ModelTag, bool HasRS, RobustLoss Loss, bool ComputeDerivs>
bool eval_robot_factors_t(const SE3& T_loc,
                          const Vec3& center_origin,
                          std::span<const CameraSlot> cams,
                          std::span<const CornerFactor> factors,
                          const CornerRsData* rs_data,
                          const uint8_t* active_mask,
                          const ResolvedImuPrior& imu,
                          double delta,
                          double& robust_cost_out,
                          double& chi2_out,
                          double& sq_px_out,
                          int& valid_cnt,
                          bool& any_downweighted,
                          Mat6& H_out,
                          Vec6& g_out) noexcept {
  robust_cost_out = 0.0;
  chi2_out = 0.0;
  sq_px_out = 0.0;
  valid_cnt = 0;
  any_downweighted = false;

  const size_t nc = cams.size();
  const SE3 T_rf_loc = T_loc.inverse();

  // Precompute T_cf_loc = T_cam_robot * T_rf_loc ONCE per camera!
  SmallVector<SE3, 8> T_cf_per_cam;
  T_cf_per_cam.resize(nc);
  for (size_t c = 0; c < nc; ++c) {
    T_cf_per_cam[c] = cams[c].T_cam_robot.compose(T_rf_loc);
  }

  const double d2 = delta * delta;
  const double inv_d2 = (d2 > 0.0) ? (1.0 / d2) : 0.0;
  NormalEqAccum accum;

  const size_t nf = factors.size();
  for (size_t idx = 0; idx < nf; ++idx) {
    if (active_mask && !active_mask[idx]) continue;
    const CornerFactor& f = factors[idx];
    const uint16_t ci = f.cam_idx;
    const SE3& T_cf = T_cf_per_cam[ci];
    const CameraModel& cam = *cams[ci].camera;

    const Vec3 p_loc{f.p_obj[0] - center_origin[0],
                     f.p_obj[1] - center_origin[1],
                     f.p_obj[2] - center_origin[2]};
    const Vec3 X0 = T_cf.transform_point(p_loc);
    Vec3 Xc = X0;
    if constexpr (HasRS) {
      if (f.has_rs) {
        Xc = vec3_add(mat3_vec(rs_data[idx].R_rs, X0), rs_data[idx].t_rs);
      }
    }
    if (!(Xc[2] > 1e-4)) return false;

    if constexpr (!ComputeDerivs) {
      const auto pr = project_tagged<ModelTag>(cam, Xc);
      if (!pr.valid) return false;
      const double rx = pr.u - f.u_obs;
      const double ry = pr.v - f.v_obs;
      const double s = f.info_2x2[0] * rx * rx +
                       2.0 * f.info_2x2[1] * rx * ry +
                       f.info_2x2[2] * ry * ry;
      double rho = 0.0, w = 1.0;
      eval_robust_loss_t<Loss>(s, d2, inv_d2, delta, rho, w, any_downweighted);
      robust_cost_out += rho;
      chi2_out += s;
      sq_px_out += rx * rx + ry * ry;
      ++valid_cnt;
    } else {
      const auto pj = project_jac_tagged<ModelTag>(cam, Xc);
      if (!pj.valid) return false;
      const double rx = pj.u - f.u_obs;
      const double ry = pj.v - f.v_obs;
      const double s = f.info_2x2[0] * rx * rx +
                       2.0 * f.info_2x2[1] * rx * ry +
                       f.info_2x2[2] * ry * ry;
      double rho = 0.0, w = 1.0;
      eval_robust_loss_t<Loss>(s, d2, inv_d2, delta, rho, w, any_downweighted);
      robust_cost_out += rho;
      chi2_out += s;
      sq_px_out += rx * rx + ry * ry;
      ++valid_cnt;

      // Effective rotation from local field frame to rolling-shutter camera frame.
      double m00, m01, m02, m10, m11, m12;
      if constexpr (HasRS) {
        if (f.has_rs) {
          const Mat3 R_eff = mat3_mul(rs_data[idx].R_rs, T_cf.R);
          m00 = pj.jacobian[0] * R_eff[0] + pj.jacobian[1] * R_eff[3] + pj.jacobian[2] * R_eff[6];
          m01 = pj.jacobian[0] * R_eff[1] + pj.jacobian[1] * R_eff[4] + pj.jacobian[2] * R_eff[7];
          m02 = pj.jacobian[0] * R_eff[2] + pj.jacobian[1] * R_eff[5] + pj.jacobian[2] * R_eff[8];
          m10 = pj.jacobian[3] * R_eff[0] + pj.jacobian[4] * R_eff[3] + pj.jacobian[5] * R_eff[6];
          m11 = pj.jacobian[3] * R_eff[1] + pj.jacobian[4] * R_eff[4] + pj.jacobian[5] * R_eff[7];
          m12 = pj.jacobian[3] * R_eff[2] + pj.jacobian[4] * R_eff[5] + pj.jacobian[5] * R_eff[8];
        } else {
          const Mat3& R_eff = T_cf.R;
          m00 = pj.jacobian[0] * R_eff[0] + pj.jacobian[1] * R_eff[3] + pj.jacobian[2] * R_eff[6];
          m01 = pj.jacobian[0] * R_eff[1] + pj.jacobian[1] * R_eff[4] + pj.jacobian[2] * R_eff[7];
          m02 = pj.jacobian[0] * R_eff[2] + pj.jacobian[1] * R_eff[5] + pj.jacobian[2] * R_eff[8];
          m10 = pj.jacobian[3] * R_eff[0] + pj.jacobian[4] * R_eff[3] + pj.jacobian[5] * R_eff[6];
          m11 = pj.jacobian[3] * R_eff[1] + pj.jacobian[4] * R_eff[4] + pj.jacobian[5] * R_eff[7];
          m12 = pj.jacobian[3] * R_eff[2] + pj.jacobian[4] * R_eff[5] + pj.jacobian[5] * R_eff[8];
        }
      } else {
        const Mat3& R_eff = T_cf.R;
        m00 = pj.jacobian[0] * R_eff[0] + pj.jacobian[1] * R_eff[3] + pj.jacobian[2] * R_eff[6];
        m01 = pj.jacobian[0] * R_eff[1] + pj.jacobian[1] * R_eff[4] + pj.jacobian[2] * R_eff[7];
        m02 = pj.jacobian[0] * R_eff[2] + pj.jacobian[1] * R_eff[5] + pj.jacobian[2] * R_eff[8];
        m10 = pj.jacobian[3] * R_eff[0] + pj.jacobian[4] * R_eff[3] + pj.jacobian[5] * R_eff[6];
        m11 = pj.jacobian[3] * R_eff[1] + pj.jacobian[4] * R_eff[4] + pj.jacobian[5] * R_eff[7];
        m12 = pj.jacobian[3] * R_eff[2] + pj.jacobian[4] * R_eff[5] + pj.jacobian[5] * R_eff[8];
      }

      const double px = p_loc[0], py = p_loc[1], pz = p_loc[2];
      const double j0[6] = {
          -m00, -m01, -m02,
           m01 * pz - m02 * py,
          -m00 * pz + m02 * px,
           m00 * py - m01 * px
      };
      const double j1[6] = {
          -m10, -m11, -m12,
           m11 * pz - m12 * py,
          -m10 * pz + m12 * px,
           m10 * py - m11 * px
      };

      accum.add_factor(j0, j1, rx, ry,
                       w * f.info_2x2[0], w * f.info_2x2[1], w * f.info_2x2[2]);
    }
  }

  if (valid_cnt < 3) return false;

  if constexpr (ComputeDerivs) {
    accum.finish(H_out, g_out);
  }

  // Add IMU / Gravity / Heading MAP prior residual & Jacobian in centered local frame.
  if (imu.active) {
    const Mat3 dR = mat3_mul(mat3_transpose(imu.R_field_robot_prior), T_loc.R);
    const Vec3 e_rot = log_so3(dR);
    const Vec3 info_e = mat3_vec(imu.rot_info, e_rot);
    const double rot_chi2 = vec3_dot(e_rot, info_e);
    robust_cost_out += rot_chi2;
    chi2_out += rot_chi2;

    if constexpr (ComputeDerivs) {
      const Vec3 neg_e{-e_rot[0], -e_rot[1], -e_rot[2]};
      const Mat3 Jr_inv = left_jacobian_inv_so3(neg_e);
      const Mat3 Jrot = mat3_mul(Jr_inv, mat3_transpose(T_loc.R));

      const Vec3 g_rot = mat3_vec(mat3_transpose(Jrot), info_e);
      g_out[3] += g_rot[0];
      g_out[4] += g_rot[1];
      g_out[5] += g_rot[2];

      const Mat3 IJ = mat3_mul(imu.rot_info, Jrot);
      const Mat3 H_rot = mat3_mul(mat3_transpose(Jrot), IJ);
      for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
          const double v = H_rot[i * 3 + j];
          H_out[(3 + i) * 6 + (3 + j)] += v;
          if (i != j) H_out[(3 + j) * 6 + (3 + i)] += v;
        }
      }
    }

    if (imu.has_z_prior) {
      const double ez = (T_loc.t[2] + center_origin[2]) - imu.floor_z_m;
      const double z_chi2 = imu.z_info * ez * ez;
      robust_cost_out += z_chi2;
      chi2_out += z_chi2;

      if constexpr (ComputeDerivs) {
        // Under centered left perturbation T_loc' = exp(xi_loc^) * T_loc:
        //   dt'_z / dxi_loc = [0, 0, 1, +T_loc.t[1], -T_loc.t[0], 0]
        const Vec6 jz = detail::z_prior_left_jacobian(T_loc);
        for (int i = 0; i < 6; ++i) {
          if (jz[i] == 0.0) continue;
          const double wj = imu.z_info * jz[i];
          g_out[i] += wj * ez;
          for (int j = i; j < 6; ++j) {
            if (jz[j] == 0.0) continue;
            const double add = wj * jz[j];
            H_out[i * 6 + j] += add;
            if (i != j) H_out[j * 6 + i] += add;
          }
        }
      }
    }
  }

  return true;
}

template <int ModelTag, bool HasRS, RobustLoss Loss>
LmRefineResult refine_robot_pose_lm_impl(const SE3& T_fr_init,
                                         std::span<const CameraSlot> cams,
                                         std::span<const CornerFactor> factors,
                                         const CornerRsData* rs_data,
                                         const uint8_t* active_mask,
                                         const ResolvedImuPrior& imu,
                                         int max_iters,
                                         double tol,
                                         double robust_delta) noexcept {
  LmRefineResult out;
  const Vec3 center_origin = T_fr_init.t;
  SE3 T_loc{T_fr_init.R, {0.0, 0.0, 0.0}};

  double cost = 0.0, chi2 = 0.0, sq_px = 0.0;
  int valid_cnt = 0;
  bool any_dw = false;
  Mat6 H = mat6_zero();
  Vec6 g{};
  if (!eval_robot_factors_t<ModelTag, HasRS, Loss, true>(
          T_loc, center_origin, cams, factors, rs_data, active_mask, imu, robust_delta,
          cost, chi2, sq_px, valid_cnt, any_dw, H, g)) {
    return out;
  }

  bool derivs_valid = true;
  double lambda = (Loss == RobustLoss::Cauchy) ? 1e-4 : 1e-6;
  double nu = 2.0;
  const double tol2 = tol * tol;

  for (int iter = 0; iter < max_iters; ++iter) {
    double g_max = 0.0;
    for (double v : g) g_max = std::max(g_max, std::abs(v));
    if (g_max < tol) break;

    bool accepted = false;
    bool converged = false;
    const Vec6 neg_g{-g[0], -g[1], -g[2], -g[3], -g[4], -g[5]};

    for (int attempt = 0; attempt < 8; ++attempt) {
      Mat6 Hd = H;
      double diag_add[6];
      for (int i = 0; i < 6; ++i) {
        diag_add[i] = lambda * std::max(Hd[i * 6 + i], 1.0) + 1e-12;
        Hd[i * 6 + i] += diag_add[i];
      }
      Vec6 xi{};
      if (ldlt_solve_impl<6>(Hd, neg_g, xi)) {
        double step_sq = 0.0;
        double pred_red = 0.0;
        for (int i = 0; i < 6; ++i) {
          step_sq += xi[i] * xi[i];
          pred_red += xi[i] * (diag_add[i] * xi[i] - g[i]);
        }

        if (attempt == 0 && (step_sq < tol2 || pred_red < 1e-14 * (1.0 + cost))) {
          converged = true;
          break;
        }

        const SE3 T_cand = exp_se3(xi).compose(T_loc);
        double new_cost = 0.0, new_chi2 = 0.0, new_sq = 0.0;
        int new_cnt = 0;
        bool new_dw = false;
        Mat6 dummy_H{};
        Vec6 dummy_g{};
        if (eval_robot_factors_t<ModelTag, HasRS, Loss, false>(
                T_cand, center_origin, cams, factors, rs_data, active_mask, imu, robust_delta,
                new_cost, new_chi2, new_sq, new_cnt, new_dw, dummy_H, dummy_g) &&
            new_cost < cost) {
          const double improvement = cost - new_cost;
          T_loc = T_cand;
          cost = new_cost;
          chi2 = new_chi2;
          sq_px = new_sq;
          valid_cnt = new_cnt;
          any_dw = new_dw;
          derivs_valid = false;
          accepted = true;

          const double gain = improvement / std::max(pred_red, 1e-30);
          const double t = 2.0 * gain - 1.0;
          const double scale_l = std::max(1.0 / 3.0, 1.0 - t * t * t);
          lambda = std::max(lambda * scale_l, 1e-10);
          nu = 2.0;

          if (step_sq < tol2 || improvement < 1e-13 * (1.0 + cost)) {
            converged = true;
          }
          break;
        }
      }
      lambda = std::min(lambda * nu, 1e9);
      nu = std::min(nu * 2.0, 16.0);
    }

    if (converged || !accepted) break;
    if (iter < max_iters - 1) {
      if (!eval_robot_factors_t<ModelTag, HasRS, Loss, true>(
              T_loc, center_origin, cams, factors, rs_data, active_mask, imu, robust_delta,
              cost, chi2, sq_px, valid_cnt, any_dw, H, g)) {
        break;
      }
      derivs_valid = true;
    }
  }

  if (!derivs_valid) {
    eval_robot_factors_t<ModelTag, HasRS, Loss, true>(
        T_loc, center_origin, cams, factors, rs_data, active_mask, imu, robust_delta,
        cost, chi2, sq_px, valid_cnt, any_dw, H, g);
  }

  out.valid = true;
  out.pose.R = T_loc.R;
  out.pose.t = vec3_add(T_loc.t, center_origin);
  out.fim = H;
  out.fim_center = center_origin;
  out.fim_is_centered = true;
  out.robust_cost = cost;
  out.weighted_chi2 = chi2;
  out.reproj_rms_px = (valid_cnt > 0) ? std::sqrt(sq_px / static_cast<double>(valid_cnt)) : 0.0;
  out.any_downweighted = any_dw;
  return out;
}

LmRefineResult refine_robot_pose_lm(const SE3& T_fr_init,
                                    std::span<const CameraSlot> cams,
                                    int common_model_tag,
                                    std::span<const CornerFactor> factors,
                                    const CornerRsData* rs_data,
                                    bool has_any_rs,
                                    const uint8_t* active_mask,
                                    const ResolvedImuPrior& imu,
                                    int max_iters,
                                    double tol,
                                    RobustLoss loss,
                                    double robust_delta) noexcept {
  const RobustLoss eff_loss = (robust_delta <= 0.0) ? RobustLoss::None : loss;

  auto dispatch_loss = [&]<int MT, bool HRS>() noexcept -> LmRefineResult {
    switch (eff_loss) {
      case RobustLoss::None:
        return refine_robot_pose_lm_impl<MT, HRS, RobustLoss::None>(
            T_fr_init, cams, factors, rs_data, active_mask, imu, max_iters, tol, robust_delta);
      case RobustLoss::Huber:
        return refine_robot_pose_lm_impl<MT, HRS, RobustLoss::Huber>(
            T_fr_init, cams, factors, rs_data, active_mask, imu, max_iters, tol, robust_delta);
      case RobustLoss::Cauchy:
        return refine_robot_pose_lm_impl<MT, HRS, RobustLoss::Cauchy>(
            T_fr_init, cams, factors, rs_data, active_mask, imu, max_iters, tol, robust_delta);
    }
    return {};
  };

  auto dispatch_rs = [&]<int MT>() noexcept -> LmRefineResult {
    if (has_any_rs) return dispatch_loss.template operator()<MT, true>();
    return dispatch_loss.template operator()<MT, false>();
  };

  if (common_model_tag == 0) return dispatch_rs.template operator()<0>();
  if (common_model_tag == 1) return dispatch_rs.template operator()<1>();
  if (common_model_tag == 2) return dispatch_rs.template operator()<2>();
  return dispatch_rs.template operator()<-1>();
}

// Invert FIM in left-tangent space, applying condition clamping and correlation_slack
// in a geometrically centered frame shifted by `center_pos` using sparse 54-mul shifts.
Mat6 invert_fim_6x6_centered(const Mat6& fim_left,
                             const Vec3& center_pos,
                             double max_condition_number,
                             double min_eigenvalue,
                             double correlation_slack) noexcept {
  const Mat6 fim_centered = shift_fim_to_center(fim_left, center_pos);
  const Mat6 cov_centered = invert_fim_6x6(
      fim_centered, max_condition_number, min_eigenvalue, correlation_slack);
  return shift_cov_from_center(cov_centered, center_pos);
}

// Invert an already-centered FIM (from refine_robot_pose_lm centered at `fim_center`)
// shifted to the exact converged `target_center` (usually delta ~ 0), then lift to world left-tangent.
Mat6 invert_robot_fim_to_world(const LmRefineResult& r,
                               double max_condition_number,
                               double min_eigenvalue,
                               double correlation_slack) noexcept {
  const Vec3 delta_c = vec3_sub(r.pose.t, r.fim_center);
  const Mat6 fim_at_pose = (vec3_dot(delta_c, delta_c) > 1e-18)
                               ? shift_fim_to_center(r.fim, delta_c)
                               : r.fim;
  const Mat6 cov_centered = invert_fim_6x6(
      fim_at_pose, max_condition_number, min_eigenvalue, correlation_slack);
  return shift_cov_from_center(cov_centered, r.pose.t);
}

// Evaluate bounded MSAC (truncated quadratic) cost of a candidate camera pose.
double score_camera_pose_msac(const SE3& T,
                              const CameraModel& cam,
                              std::span<const CornerFactor> factors,
                              const CornerRsData* rs_data,
                              bool has_any_rs,
                              double cap_sigma = 4.0) noexcept {
  const double cap2 = cap_sigma * cap_sigma;
  double total = 0.0;
  const size_t nf = factors.size();
  for (size_t idx = 0; idx < nf; ++idx) {
    const CornerFactor& f = factors[idx];
    const Vec3 X0 = T.transform_point(f.p_obj);
    const Vec3 Xc = (has_any_rs && f.has_rs)
                        ? vec3_add(mat3_vec(rs_data[idx].R_rs, X0), rs_data[idx].t_rs)
                        : X0;
    if (!(Xc[2] > 1e-4)) {
      total += cap2;
      continue;
    }
    const auto pr = cam.project(Xc);
    if (!pr.valid) {
      total += cap2;
      continue;
    }
    const double rx = pr.u - f.u_obs;
    const double ry = pr.v - f.v_obs;
    const double s = f.info_2x2[0] * rx * rx +
                     2.0 * f.info_2x2[1] * rx * ry +
                     f.info_2x2[2] * ry * ry;
    total += std::min(s, cap2);
  }
  return total;
}

// Coarse pixel-domain MSAC score for ranking unrefined initial seeds (separates
// clean IPPE seeds at ~10-30 px from 180-deg flipped seeds at ~1000+ px regardless
// of corner sigma, while staying bounded against gross outliers).
double score_robot_pose_coarse(const SE3& T_fr,
                               std::span<const CameraSlot> cams,
                               std::span<const CornerFactor> factors,
                               const CornerRsData* rs_data,
                               bool has_any_rs,
                               const ResolvedImuPrior& imu,
                               double cap_px = 80.0) noexcept {
  const double cap2 = cap_px * cap_px;
  double total = 0.0;
  const SE3 T_rf = T_fr.inverse();
  const size_t nc = cams.size();
  SmallVector<SE3, 8> T_cf_per_cam;
  T_cf_per_cam.resize(nc);
  for (size_t c = 0; c < nc; ++c) {
    T_cf_per_cam[c] = cams[c].T_cam_robot.compose(T_rf);
  }

  const size_t nf = factors.size();
  for (size_t idx = 0; idx < nf; ++idx) {
    const CornerFactor& f = factors[idx];
    const uint16_t ci = f.cam_idx;
    const Vec3 X0 = T_cf_per_cam[ci].transform_point(f.p_obj);
    const Vec3 Xc = (has_any_rs && f.has_rs)
                        ? vec3_add(mat3_vec(rs_data[idx].R_rs, X0), rs_data[idx].t_rs)
                        : X0;
    if (!(Xc[2] > 1e-4)) {
      total += cap2;
      continue;
    }
    const auto pr = cams[ci].camera->project(Xc);
    if (!pr.valid) {
      total += cap2;
      continue;
    }
    const double rx = pr.u - f.u_obs;
    const double ry = pr.v - f.v_obs;
    total += std::min(rx * rx + ry * ry, cap2);
  }
  if (imu.active) {
    const Vec3 e_rot = log_so3(mat3_mul(mat3_transpose(imu.R_field_robot_prior), T_fr.R));
    total += std::min(vec3_dot(e_rot, mat3_vec(imu.rot_info, e_rot)), cap2);
    if (imu.has_z_prior) {
      const double ez = T_fr.t[2] - imu.floor_z_m;
      total += std::min(imu.z_info * ez * ez, cap2);
    }
  }
  return total;
}

// Evaluate bounded MSAC + IMU MAP cost of a candidate robot pose (precomputes T_cf per camera!).
double score_robot_pose_msac(const SE3& T_fr,
                             std::span<const CameraSlot> cams,
                             std::span<const CornerFactor> factors,
                             const CornerRsData* rs_data,
                             bool has_any_rs,
                             const ResolvedImuPrior& imu,
                             double cap_sigma = 4.0) noexcept {
  const double cap2 = cap_sigma * cap_sigma;
  double total = 0.0;
  const SE3 T_rf = T_fr.inverse();
  const size_t nc = cams.size();
  SmallVector<SE3, 8> T_cf_per_cam;
  T_cf_per_cam.resize(nc);
  for (size_t c = 0; c < nc; ++c) {
    T_cf_per_cam[c] = cams[c].T_cam_robot.compose(T_rf);
  }

  const size_t nf = factors.size();
  for (size_t idx = 0; idx < nf; ++idx) {
    const CornerFactor& f = factors[idx];
    const uint16_t ci = f.cam_idx;
    const Vec3 X0 = T_cf_per_cam[ci].transform_point(f.p_obj);
    const Vec3 Xc = (has_any_rs && f.has_rs)
                        ? vec3_add(mat3_vec(rs_data[idx].R_rs, X0), rs_data[idx].t_rs)
                        : X0;
    if (!(Xc[2] > 1e-4)) {
      total += cap2;
      continue;
    }
    const auto pr = cams[ci].camera->project(Xc);
    if (!pr.valid) {
      total += cap2;
      continue;
    }
    const double rx = pr.u - f.u_obs;
    const double ry = pr.v - f.v_obs;
    const double s = f.info_2x2[0] * rx * rx +
                     2.0 * f.info_2x2[1] * rx * ry +
                     f.info_2x2[2] * ry * ry;
    total += std::min(s, cap2);
  }
  if (imu.active) {
    const Vec3 e_rot = log_so3(mat3_mul(mat3_transpose(imu.R_field_robot_prior), T_fr.R));
    total += vec3_dot(e_rot, mat3_vec(imu.rot_info, e_rot));
    if (imu.has_z_prior) {
      const double ez = T_fr.t[2] - imu.floor_z_m;
      total += imu.z_info * ez * ez;
    }
  }
  return total;
}

// Find whether a pose already matches an existing mode (so callers avoid inverting FIM on duplicates!).
// Returns index of matching existing mode, or -1 if unique.
int find_matching_mode(const std::vector<PoseHypothesis>& modes,
                       const SE3& pose,
                       double rot_tol_rad,
                       double trans_tol_m) noexcept {
  const double trans_tol_sq = trans_tol_m * trans_tol_m;
  for (size_t i = 0; i < modes.size(); ++i) {
    if (rotation_distance_rad(modes[i].pose.R, pose.R) < rot_tol_rad &&
        translation_distance_sq(modes[i].pose.t, pose.t) < trans_tol_sq) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

}  // namespace

// ============================================================================
// Public Lie Algebra & Linear Algebra Functions
// ============================================================================

Mat3 exp_so3(const Vec3& phi) noexcept {
  const double theta2 = vec3_dot(phi, phi);
  double A = 0.0, B = 0.0;
  if (theta2 < 1e-10) {
    A = 1.0 - theta2 * (1.0 / 6.0) + (theta2 * theta2) * (1.0 / 120.0);
    B = 0.5 - theta2 * (1.0 / 24.0) + (theta2 * theta2) * (1.0 / 720.0);
  } else {
    const double theta = std::sqrt(theta2);
    A = std::sin(theta) / theta;
    B = (1.0 - std::cos(theta)) / theta2;
  }
  const Mat3 W = skew(phi);
  const Mat3 W2 = skew_sq(phi);
  Mat3 R = mat3_identity();
  for (int i = 0; i < 9; ++i) {
    R[i] += A * W[i] + B * W2[i];
  }
  return R;
}

Vec3 log_so3(const Mat3& R) noexcept {
  const double trace = R[0] + R[4] + R[8];
  const Vec3 vee{R[7] - R[5], R[2] - R[6], R[3] - R[1]};

  // Fast path near identity (no acos / sin / sqrt!).
  if (trace > 3.0 - 1e-10) {
    const double theta2 = 0.25 * vec3_dot(vee, vee);
    const double s = 0.5 * (1.0 + theta2 * (1.0 / 6.0));
    return vec3_scale(vee, s);
  }

  const double vee_norm = vec3_norm(vee);
  const double theta = std::atan2(vee_norm, trace - 1.0);

  if (theta < 1e-5) {
    const double s = 0.5 * (1.0 + theta * theta * (1.0 / 6.0));
    return vec3_scale(vee, s);
  }
  if (theta < kPi - 1e-4) {
    const double s = theta / vee_norm;
    return vec3_scale(vee, s);
  }

  // Near theta = pi: extract rotation axis from the largest column of R + I.
  Mat3 RpI = R;
  RpI[0] += 1.0;
  RpI[4] += 1.0;
  RpI[8] += 1.0;
  int best_col = 0;
  double best_norm2 = -1.0;
  for (int c = 0; c < 3; ++c) {
    const double n2 = RpI[0 * 3 + c] * RpI[0 * 3 + c] +
                      RpI[1 * 3 + c] * RpI[1 * 3 + c] +
                      RpI[2 * 3 + c] * RpI[2 * 3 + c];
    if (n2 > best_norm2) {
      best_norm2 = n2;
      best_col = c;
    }
  }
  Vec3 axis{RpI[0 * 3 + best_col], RpI[1 * 3 + best_col], RpI[2 * 3 + best_col]};
  const double n = vec3_norm(axis);
  if (n > 1e-12) {
    axis = vec3_scale(axis, 1.0 / n);
  } else {
    axis = {1.0, 0.0, 0.0};
  }
  if (vec3_dot(axis, vee) < 0.0) {
    axis = vec3_scale(axis, -1.0);
  }
  return vec3_scale(axis, theta);
}

Mat3 left_jacobian_so3(const Vec3& phi) noexcept {
  const double theta2 = vec3_dot(phi, phi);
  double A = 0.0, B = 0.0;
  if (theta2 < 1e-10) {
    A = 0.5 - theta2 * (1.0 / 24.0) + (theta2 * theta2) * (1.0 / 720.0);
    B = (1.0 / 6.0) - theta2 * (1.0 / 120.0) + (theta2 * theta2) * (1.0 / 5040.0);
  } else {
    const double theta = std::sqrt(theta2);
    const double inv_t2 = 1.0 / theta2;
    A = (1.0 - std::cos(theta)) * inv_t2;
    B = (theta - std::sin(theta)) * (inv_t2 / theta);
  }
  const Mat3 W = skew(phi);
  const Mat3 W2 = skew_sq(phi);
  Mat3 J = mat3_identity();
  for (int i = 0; i < 9; ++i) {
    J[i] += A * W[i] + B * W2[i];
  }
  return J;
}

Mat3 left_jacobian_inv_so3(const Vec3& phi) noexcept {
  const double theta2 = vec3_dot(phi, phi);
  double B = 0.0;
  if (theta2 < 1e-10) {
    B = (1.0 / 12.0) + theta2 * (1.0 / 720.0) + (theta2 * theta2) * (1.0 / 30240.0);
  } else {
    const double theta = std::sqrt(theta2);
    const double half_theta = 0.5 * theta;
    const double cot_half = std::cos(half_theta) / std::sin(half_theta);
    B = (1.0 - half_theta * cot_half) / theta2;
  }
  const Mat3 W = skew(phi);
  const Mat3 W2 = skew_sq(phi);
  Mat3 Jinv = mat3_identity();
  for (int i = 0; i < 9; ++i) {
    Jinv[i] += -0.5 * W[i] + B * W2[i];
  }
  return Jinv;
}

// Fused exp_se3: single sqrt, single sin/cos, closed-form symmetric W^2,
// and vector cross-product J_l * rho (no separate 3x3 left_jacobian_so3 construction!).
SE3 exp_se3(const Vec6& xi) noexcept {
  const Vec3 rho{xi[0], xi[1], xi[2]};
  const Vec3 phi{xi[3], xi[4], xi[5]};
  const double theta2 = vec3_dot(phi, phi);

  double A_so3, B_so3, A_jl, B_jl;
  if (theta2 < 1e-10) {
    const double t4 = theta2 * theta2;
    A_so3 = 1.0 - theta2 * (1.0 / 6.0) + t4 * (1.0 / 120.0);
    B_so3 = 0.5 - theta2 * (1.0 / 24.0) + t4 * (1.0 / 720.0);
    A_jl  = B_so3;
    B_jl  = (1.0 / 6.0) - theta2 * (1.0 / 120.0) + t4 * (1.0 / 5040.0);
  } else {
    const double theta = std::sqrt(theta2);
    const double inv_t = 1.0 / theta;
    const double inv_t2 = inv_t * inv_t;
    const double s = std::sin(theta);
    const double c = std::cos(theta);
    A_so3 = s * inv_t;
    B_so3 = (1.0 - c) * inv_t2;
    A_jl  = B_so3;
    B_jl  = (1.0 - A_so3) * inv_t2;
  }

  SE3 T;
  const Mat3 W = skew(phi);
  const Mat3 W2 = skew_sq(phi);
  T.R = mat3_identity();
  for (int i = 0; i < 9; ++i) {
    T.R[i] += A_so3 * W[i] + B_so3 * W2[i];
  }

  // t = J_l(phi) * rho = rho + A_jl * (phi x rho) + B_jl * (phi x (phi x rho))
  const Vec3 pxr = vec3_cross(phi, rho);
  const Vec3 pxpxr = vec3_cross(phi, pxr);
  T.t = {rho[0] + A_jl * pxr[0] + B_jl * pxpxr[0],
         rho[1] + A_jl * pxr[1] + B_jl * pxpxr[1],
         rho[2] + A_jl * pxr[2] + B_jl * pxpxr[2]};
  return T;
}

// Fast log_se3: applies J_l^-1(phi) * t via vector cross products (zero 3x3 matrix alloc).
Vec6 log_se3(const SE3& T) noexcept {
  const Vec3 phi = log_so3(T.R);
  const double theta2 = vec3_dot(phi, phi);
  double B = 0.0;
  if (theta2 < 1e-10) {
    B = (1.0 / 12.0) + theta2 * (1.0 / 720.0) + (theta2 * theta2) * (1.0 / 30240.0);
  } else {
    const double theta = std::sqrt(theta2);
    const double half_theta = 0.5 * theta;
    const double cot_half = std::cos(half_theta) / std::sin(half_theta);
    B = (1.0 - half_theta * cot_half) / theta2;
  }
  const Vec3 pxt = vec3_cross(phi, T.t);
  const Vec3 pxpxt = vec3_cross(phi, pxt);
  return {T.t[0] - 0.5 * pxt[0] + B * pxpxt[0],
          T.t[1] - 0.5 * pxt[1] + B * pxpxt[1],
          T.t[2] - 0.5 * pxt[2] + B * pxpxt[2],
          phi[0], phi[1], phi[2]};
}

Mat6 adjoint(const SE3& T) noexcept {
  const Mat3 txR = mat3_mul(skew(T.t), T.R);
  Mat6 Ad = mat6_zero();
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      Ad[i * 6 + j] = T.R[i * 3 + j];
      Ad[i * 6 + (3 + j)] = txR[i * 3 + j];
      Ad[(3 + i) * 6 + (3 + j)] = T.R[i * 3 + j];
    }
  }
  return Ad;
}

// Block-sparse left_jacobian_inv_se3 (exploits ad = [[Wp, Wr], [0, Wp]]).
Mat6 left_jacobian_inv_se3(const Vec6& xi) noexcept {
  const Vec3 rho{xi[0], xi[1], xi[2]};
  const Vec3 phi{xi[3], xi[4], xi[5]};
  const Mat3 Wp = skew(phi);
  const Mat3 Wr = skew(rho);
  const Mat3 Wp2 = skew_sq(phi);
  // Top-right of ad^2 is Wp * Wr + Wr * Wp.
  const Mat3 WpWr = mat3_mul(Wp, Wr);
  const Mat3 WrWp = mat3_mul(Wr, Wp);

  Mat6 Jinv = mat6_zero();
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      const double diag_blk = ((i == j) ? 1.0 : 0.0) - 0.5 * Wp[i * 3 + j] +
                              (1.0 / 12.0) * Wp2[i * 3 + j];
      const double off_blk = -0.5 * Wr[i * 3 + j] +
                             (1.0 / 12.0) * (WpWr[i * 3 + j] + WrWp[i * 3 + j]);
      Jinv[i * 6 + j] = diag_blk;
      Jinv[i * 6 + (3 + j)] = off_blk;
      Jinv[(3 + i) * 6 + (3 + j)] = diag_blk;
    }
  }
  return Jinv;
}

Mat3 project_to_so3(const Mat3& M) noexcept {
  // Symmetric M^T M (upper triangle + mirror).
  Mat3 MtM{};
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      const double v = M[0 * 3 + i] * M[0 * 3 + j] +
                       M[1 * 3 + i] * M[1 * 3 + j] +
                       M[2 * 3 + i] * M[2 * 3 + j];
      MtM[i * 3 + j] = v;
      MtM[j * 3 + i] = v;
    }
  }

  Vec3 evals{};
  Mat3 V_asc{};
  eigen_symmetric_3x3_fast(MtM, evals, V_asc);

  Vec3 v0{V_asc[2], V_asc[5], V_asc[8]};
  Vec3 v1{V_asc[1], V_asc[4], V_asc[7]};
  Vec3 v2 = vec3_cross(v0, v1);

  Vec3 Mv0 = mat3_vec(M, v0);
  const double s0 = vec3_norm(Mv0);
  const Vec3 u0 = (s0 > 1e-12) ? vec3_scale(Mv0, 1.0 / s0) : Vec3{1.0, 0.0, 0.0};

  Vec3 Mv1 = mat3_vec(M, v1);
  const double dot01 = vec3_dot(u0, Mv1);
  Mv1 = vec3_sub(Mv1, vec3_scale(u0, dot01));
  const double s1 = vec3_norm(Mv1);
  Vec3 u1{};
  if (s1 > 1e-12) {
    u1 = vec3_scale(Mv1, 1.0 / s1);
  } else {
    const Vec3 cand = (std::abs(u0[0]) < 0.9) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
    u1 = vec3_cross(u0, cand);
    u1 = vec3_scale(u1, 1.0 / vec3_norm(u1));
  }
  const Vec3 u2 = vec3_cross(u0, u1);

  Mat3 R{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      R[i * 3 + j] = u0[i] * v0[j] + u1[i] * v1[j] + u2[i] * v2[j];
    }
  }
  return R;
}

bool jacobi_eigen_symmetric_3x3(const Mat3& A, Vec3& evals, Mat3& evecs) noexcept {
  return eigen_symmetric_3x3_fast(A, evals, evecs);
}

bool jacobi_eigen_symmetric_6x6(const Mat6& A, Vec6& evals, Mat6& evecs) noexcept {
  return jacobi_eigen_symmetric_impl<6>(A, evals, evecs);
}

bool jacobi_eigen_symmetric_9x9(const std::array<double, 81>& A,
                                std::array<double, 9>& evals,
                                std::array<double, 81>& evecs) noexcept {
  std::array<double, 81> Qt{};
  if (!eigen_symmetric_ql_rows<9>(A, evals, Qt)) return false;
  for (int col = 0; col < 9; ++col) {
    for (int row = 0; row < 9; ++row) {
      evecs[row * 9 + col] = Qt[col * 9 + row];
    }
  }
  return true;
}

bool cholesky_solve_3x3(const Mat3& A, const Vec3& b, Vec3& x) noexcept {
  return ldlt_solve_impl<3>(A, b, x);
}

bool cholesky_solve_6x6(const Mat6& A, const Vec6& b, Vec6& x) noexcept {
  return ldlt_solve_impl<6>(A, b, x);
}

bool invert_spd_3x3(const Mat3& A, Mat3& A_inv) noexcept {
  const double a00 = A[0];
  const double a01 = 0.5 * (A[1] + A[3]);
  const double a02 = 0.5 * (A[2] + A[6]);
  const double a11 = A[4];
  const double a12 = 0.5 * (A[5] + A[7]);
  const double a22 = A[8];

  const double c00 = a11 * a22 - a12 * a12;
  const double c01 = a12 * a02 - a01 * a22;
  const double c02 = a01 * a12 - a11 * a02;
  const double c11 = a00 * a22 - a02 * a02;
  const double c12 = a01 * a02 - a00 * a12;
  const double c22 = a00 * a11 - a01 * a01;
  const double det = a00 * c00 + a01 * c01 + a02 * c02;

  // Fast closed-form path when Sylvester's SPD criterion + exact Frobenius bounds guarantee
  // zero eigenvalue clamping (lambda_max / lambda_min <= 1e12 and lambda_min >= 1e-18).
  if (a00 > 1e-18 && c22 > 1e-36 && det > 1e-54) {
    const double inv_det = 1.0 / det;
    const double i00 = c00 * inv_det, i01 = c01 * inv_det, i02 = c02 * inv_det;
    const double i11 = c11 * inv_det, i12 = c12 * inv_det, i22 = c22 * inv_det;
    const double normA_sq = a00 * a00 + a11 * a11 + a22 * a22 +
                            2.0 * (a01 * a01 + a02 * a02 + a12 * a12);
    const double normI_sq = i00 * i00 + i11 * i11 + i22 * i22 +
                            2.0 * (i01 * i01 + i02 * i02 + i12 * i12);
    if (std::isfinite(normI_sq) && normA_sq * normI_sq <= 1e24 && normI_sq <= 1e36) {
      A_inv = {i00, i01, i02,
               i01, i11, i12,
               i02, i12, i22};
      return true;
    }
  }

  // Fallback: spectral inversion with exact eigenvalue floor.
  Vec3 evals{};
  Mat3 evecs{};
  eigen_symmetric_3x3_fast(A, evals, evecs);
  if (!(evals[2] > 1e-18)) return false;
  const double floor_val = std::max(evals[2] * 1e-12, 1e-18);
  A_inv = mat3_zero();
  for (int k = 0; k < 3; ++k) {
    const double inv_ev = 1.0 / std::max(evals[k], floor_val);
    for (int i = 0; i < 3; ++i) {
      for (int j = i; j < 3; ++j) {
        A_inv[i * 3 + j] += inv_ev * evecs[i * 3 + k] * evecs[j * 3 + k];
      }
    }
  }
  A_inv[3] = A_inv[1];
  A_inv[6] = A_inv[2];
  A_inv[7] = A_inv[5];
  return true;
}

Mat6 invert_fim_6x6(const Mat6& fim,
                    double max_condition_number,
                    double min_eigenvalue,
                    double correlation_slack) noexcept {
  const double max_cond = std::max(max_condition_number, 1.0);
  Mat6 cov{};

  // Fast path: 6x6 LDL^T inverse with exact Frobenius condition & min-eigenvalue bounds.
  if (!try_invert_spd_6x6_ldlt(fim, max_cond, min_eigenvalue, cov)) {
    // Fallback: spectral inversion with exact eigenvalue clamping.
    Vec6 evals{};
    Mat6 evecs{};
    jacobi_eigen_symmetric_6x6(fim, evals, evecs);

    const double max_eval = std::max(evals[5], min_eigenvalue);
    const double floor_eval = std::max(max_eval / max_cond, min_eigenvalue);

    cov = mat6_zero();
    for (int k = 0; k < 6; ++k) {
      const double inv_ev = 1.0 / std::max(evals[k], floor_eval);
      for (int i = 0; i < 6; ++i) {
        const double vi = evecs[i * 6 + k] * inv_ev;
        for (int j = i; j < 6; ++j) {
          cov[i * 6 + j] += vi * evecs[j * 6 + k];
        }
      }
    }
    for (int i = 0; i < 6; ++i) {
      for (int j = i + 1; j < 6; ++j) {
        cov[j * 6 + i] = cov[i * 6 + j];
      }
    }
  }

  const double slack = std::clamp(correlation_slack, 0.0, 0.99);
  if (slack > 0.0) {
    const double keep = 1.0 - slack;
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        if (i != j) cov[i * 6 + j] *= keep;
      }
    }
  }
  return cov;
}

// ============================================================================
// PoseWithCovariance Mixture Moment-Matching & Nonlinear Mode Propagation
// ============================================================================

void PoseWithCovariance::recompute_mixture(double temperature) noexcept {
  if (modes.empty()) {
    valid = false;
    return;
  }

  if (modes.size() == 2) {
    if (modes[1].weighted_chi2 < modes[0].weighted_chi2) {
      std::swap(modes[0], modes[1]);
    }
  } else if (modes.size() > 2) {
    std::sort(modes.begin(), modes.end(),
              [](const PoseHypothesis& a, const PoseHypothesis& b) {
                return a.weighted_chi2 < b.weighted_chi2;
              });
  }

  const double temp = std::max(temperature, 1e-6);
  const double inv_2temp = -0.5 / temp;
  const double min_chi2 = modes[0].weighted_chi2;
  double sum_w = 0.0;
  for (auto& m : modes) {
    const double dchi2 = std::max(0.0, m.weighted_chi2 - min_chi2);
    m.weight = std::exp(dchi2 * inv_2temp);
    sum_w += m.weight;
  }
  if (sum_w > 0.0) {
    const double inv_sw = 1.0 / sum_w;
    for (auto& m : modes) m.weight *= inv_sw;
  } else {
    modes[0].weight = 1.0;
    for (size_t i = 1; i < modes.size(); ++i) modes[i].weight = 0.0;
  }

  valid = true;
  pose = modes[0].pose;
  reproj_rms_px = modes[0].reproj_rms_px;
  weighted_chi2 = modes[0].weighted_chi2;

  if (modes.size() >= 2) {
    log_likelihood_gap = 0.5 * std::max(0.0, modes[1].weighted_chi2 - modes[0].weighted_chi2);
    if (modes[1].reproj_rms_px > 1e-12) {
      ambiguity_ratio = std::clamp(modes[0].reproj_rms_px / modes[1].reproj_rms_px, 0.0, 1.0);
    } else if (modes[1].weighted_chi2 > 1e-12) {
      ambiguity_ratio = std::clamp(std::sqrt(modes[0].weighted_chi2 / modes[1].weighted_chi2),
                                   0.0, 1.0);
    } else {
      ambiguity_ratio = 1.0;
    }
  } else {
    log_likelihood_gap = std::numeric_limits<double>::infinity();
    ambiguity_ratio = 0.0;
  }

  // Single mode or overwhelmingly dominant mode: fast path.
  if (modes.size() == 1 || modes[0].weight > 1.0 - 1e-12) {
    mixture_pose = modes[0].pose;
    cov = modes[0].cov;
    return;
  }

  // Helper: transport Cov_k via left_jacobian_inv_se3(e) using block-upper-triangular sandwich.
  auto transport_mode_cov = [](const Vec6& e, const Mat6& mode_cov) noexcept -> Mat6 {
    const Vec3 rho{e[0], e[1], e[2]};
    const Vec3 phi{e[3], e[4], e[5]};
    const Mat3 Wp = skew(phi);
    const Mat3 Wr = skew(rho);
    const Mat3 Wp2 = skew_sq(phi);
    const Mat3 WpWr = mat3_mul(Wp, Wr);
    const Mat3 WrWp = mat3_mul(Wr, Wp);
    Mat3 A{}, B{};
    for (int i = 0; i < 9; ++i) {
      const double diag = ((i == 0 || i == 4 || i == 8) ? 1.0 : 0.0) -
                          0.5 * Wp[i] + (1.0 / 12.0) * Wp2[i];
      A[i] = diag;
      B[i] = -0.5 * Wr[i] + (1.0 / 12.0) * (WpWr[i] + WrWp[i]);
    }
    return mat6_sandwich_upper_block(A, B, A, mode_cov);
  };

  // Closed-form 1-step exact Karcher mean for 2 modes!
  //   delta = log(T1 * T0^-1)
  //   mu = exp(w1 * delta) * T0
  //   e0 = log(T0 * mu^-1) = -w1 * delta,  e1 = log(T1 * mu^-1) = +w0 * delta.
  if (modes.size() == 2) {
    const double w0 = modes[0].weight;
    const double w1 = modes[1].weight;
    const Vec6 delta = log_se3(modes[1].pose.compose(modes[0].pose.inverse()));
    Vec6 step{};
    Vec6 e0{}, e1{};
    for (int i = 0; i < 6; ++i) {
      step[i] = w1 * delta[i];
      e0[i] = -step[i];
      e1[i] = w0 * delta[i];
    }
    mixture_pose = exp_se3(step).compose(modes[0].pose);

    const Mat6 c0 = transport_mode_cov(e0, modes[0].cov);
    const Mat6 c1 = transport_mode_cov(e1, modes[1].cov);
    Mat6 mix_cov = mat6_zero();
    for (int i = 0; i < 6; ++i) {
      for (int j = i; j < 6; ++j) {
        const double v = w0 * (c0[i * 6 + j] + e0[i] * e0[j]) +
                         w1 * (c1[i * 6 + j] + e1[i] * e1[j]);
        mix_cov[i * 6 + j] = v;
        mix_cov[j * 6 + i] = v;
      }
    }
    cov = mix_cov;
    return;
  }

  // General N >= 3 modes: intrinsic Fréchet (Karcher) mean on SE(3).
  SE3 mean_T = modes[0].pose;
  for (int iter = 0; iter < 15; ++iter) {
    const SE3 mean_inv = mean_T.inverse();
    Vec6 delta{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (const auto& m : modes) {
      if (m.weight < 1e-15) continue;
      const Vec6 e = log_se3(m.pose.compose(mean_inv));
      for (int i = 0; i < 6; ++i) delta[i] += m.weight * e[i];
    }
    mean_T = exp_se3(delta).compose(mean_T);
    double n2 = 0.0;
    for (double v : delta) n2 += v * v;
    if (n2 < 1e-22) break;
  }
  mixture_pose = mean_T;

  const SE3 mean_inv = mixture_pose.inverse();
  Mat6 mix_cov = mat6_zero();
  for (const auto& m : modes) {
    if (m.weight < 1e-15) continue;
    const Vec6 e = log_se3(m.pose.compose(mean_inv));
    const Mat6 transported = transport_mode_cov(e, m.cov);
    for (int i = 0; i < 6; ++i) {
      for (int j = i; j < 6; ++j) {
        mix_cov[i * 6 + j] += m.weight * (transported[i * 6 + j] + e[i] * e[j]);
      }
    }
  }
  for (int i = 0; i < 6; ++i) {
    for (int j = i + 1; j < 6; ++j) {
      mix_cov[j * 6 + i] = mix_cov[i * 6 + j];
    }
  }
  cov = mix_cov;
}

PoseWithCovariance PoseWithCovariance::transform_by(const SE3& T_left) const noexcept {
  PoseWithCovariance out = *this;
  if (!valid || modes.empty()) return out;
  const Mat3 txR = mat3_mul(skew(T_left.t), T_left.R);
  for (auto& m : out.modes) {
    m.pose = T_left.compose(m.pose);
    m.cov = mat6_sandwich_upper_block(T_left.R, txR, T_left.R, m.cov);
  }
  out.recompute_mixture();
  return out;
}

PoseWithCovariance PoseWithCovariance::compose(const SE3& T_right) const noexcept {
  PoseWithCovariance out = *this;
  if (!valid || modes.empty()) return out;
  for (auto& m : out.modes) {
    m.pose = m.pose.compose(T_right);
  }
  out.recompute_mixture();
  return out;
}

PoseWithCovariance PoseWithCovariance::inverse() const noexcept {
  PoseWithCovariance out = *this;
  if (!valid || modes.empty()) return out;
  for (auto& m : out.modes) {
    m.pose = m.pose.inverse();
    const Mat3 txR = mat3_mul(skew(m.pose.t), m.pose.R);
    m.cov = mat6_sandwich_upper_block(m.pose.R, txR, m.pose.R, m.cov);
  }
  out.recompute_mixture();
  return out;
}

Mat3 PoseWithCovariance::position_yaw_covariance() const noexcept {
  const Vec3& t = modes.empty() ? pose.t : mixture_pose.t;
  // Row 0: [1, 0, 0, 0, +tz, -ty]
  // Row 1: [0, 1, 0, -tz, 0, +tx]
  // Row 2: [0, 0, 0, 0, 0, 1]
  const double tx = t[0], ty = t[1], tz = t[2];
  auto j0_dot = [&](int c) noexcept -> double {
    return cov[0 * 6 + c] + tz * cov[4 * 6 + c] - ty * cov[5 * 6 + c];
  };
  auto j1_dot = [&](int c) noexcept -> double {
    return cov[1 * 6 + c] - tz * cov[3 * 6 + c] + tx * cov[5 * 6 + c];
  };

  const double jc0_0 = j0_dot(0), jc0_1 = j0_dot(1), jc0_3 = j0_dot(3), jc0_4 = j0_dot(4), jc0_5 = j0_dot(5);
  const double jc1_1 = j1_dot(1), jc1_3 = j1_dot(3), jc1_5 = j1_dot(5);

  const double c00 = jc0_0 + tz * jc0_4 - ty * jc0_5;
  const double c01 = jc0_1 - tz * jc0_3 + tx * jc0_5;
  const double c02 = jc0_5;
  const double c11 = jc1_1 - tz * jc1_3 + tx * jc1_5;
  const double c12 = jc1_5;
  const double c22 = cov[5 * 6 + 5];

  return {c00, c01, c02,
          c01, c11, c12,
          c02, c12, c22};
}

namespace detail {
Vec6 z_prior_left_jacobian(const SE3& T) noexcept {
  return {0.0, 0.0, 1.0, +T.t[1], -T.t[0], 0.0};
}
}  // namespace detail

// ============================================================================
// GyroHistory True O(1) Circular Ring Buffer Implementation
// ============================================================================

void GyroHistory::push(const GyroSample& sample) {
  // Fast common path: monotonic / in-order timestamp -> O(1) ring write!
  if (count_ == 0) {
    head_ = 0;
    buf_[0] = sample;
    count_ = 1;
    return;
  }
  if (sample.timestamp_s >= buf_[ring_index(count_ - 1)].timestamp_s) {
    if (count_ < capacity_) {
      buf_[ring_index(count_)] = sample;
      ++count_;
    } else {
      buf_[head_] = sample;
      head_ = (head_ + 1 == capacity_) ? 0 : (head_ + 1);
    }
    return;
  }

  // Out-of-order insertion (rare): binary search logical indices [0, count_).
  size_t lo = 0, hi = count_;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (buf_[ring_index(mid)].timestamp_s < sample.timestamp_s) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }

  if (count_ < capacity_) {
    // Shift [lo..count_-1] up by 1 into logical count_.
    for (size_t i = count_; i > lo; --i) {
      buf_[ring_index(i)] = buf_[ring_index(i - 1)];
    }
    buf_[ring_index(lo)] = sample;
    ++count_;
  } else {
    // Ring is full: if older than oldest entry, drop (matches insert + erase(begin)).
    if (lo == 0) return;
    // Drop oldest (index 0) by shifting [1..lo-1] down to [0..lo-2], placing sample at lo-1.
    for (size_t i = 0; i + 1 < lo; ++i) {
      buf_[ring_index(i)] = buf_[ring_index(i + 1)];
    }
    buf_[ring_index(lo - 1)] = sample;
  }
}

bool GyroHistory::interpolate(double timestamp_s, GyroSample& out) const noexcept {
  if (count_ == 0) return false;
  const GyroSample& first = buf_[head_];
  if (count_ == 1 || timestamp_s <= first.timestamp_s) {
    out = first;
    out.timestamp_s = timestamp_s;
    return true;
  }
  const GyroSample& last = buf_[ring_index(count_ - 1)];
  if (timestamp_s >= last.timestamp_s) {
    out = last;
    out.timestamp_s = timestamp_s;
    return true;
  }

  size_t lo = 0, hi = count_ - 1;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (buf_[ring_index(mid)].timestamp_s < timestamp_s) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const GyroSample& s1 = buf_[ring_index(lo)];
  const GyroSample& s0 = buf_[ring_index(lo - 1)];
  const double dt = s1.timestamp_s - s0.timestamp_s;
  const double alpha = (dt > 1e-12) ? std::clamp((timestamp_s - s0.timestamp_s) / dt, 0.0, 1.0) : 0.0;

  out.timestamp_s = timestamp_s;
  const double dyaw = wrap_angle_pi(s1.yaw_rad - s0.yaw_rad);
  out.yaw_rad = wrap_angle_pi(s0.yaw_rad + alpha * dyaw);

  const double oma = 1.0 - alpha;
  for (int i = 0; i < 3; ++i) {
    out.angular_velocity[i] = oma * s0.angular_velocity[i] + alpha * s1.angular_velocity[i];
  }

  if (s0.has_full_orientation && s1.has_full_orientation) {
    const Vec3 delta_rot = log_so3(mat3_mul(mat3_transpose(s0.orientation), s1.orientation));
    out.orientation = mat3_mul(s0.orientation, exp_so3(vec3_scale(delta_rot, alpha)));
    out.has_full_orientation = true;
  } else {
    out.has_full_orientation = false;
  }
  return true;
}

// ============================================================================
// RollingShutterCorrector (Mode 1: Gyro-Driven & Mode 2: Gyro-Free Fallback)
// ============================================================================

TagObservation RollingShutterCorrector::deskew_gyro(
    const TagObservation& obs,
    const CameraModel& camera,
    const RollingShutterMotion& motion) noexcept {
  if (!motion.active || camera.readout_time_s == 0.0) {
    return obs;
  }
  TagObservation out = obs;
  for (size_t i = 0; i < 4; ++i) {
    const double u = obs.corners[i][0];
    const double v = obs.corners[i][1];
    const double dt = camera.pixel_time_offset_s(u, v);
    if (std::abs(dt) < 1e-12) continue;

    const Vec3 ray_t = camera.unproject(u, v);
    const Mat3 R_to_t0 = exp_so3(vec3_scale(motion.omega_cam, dt));
    const Vec3 ray_t0 = mat3_vec(R_to_t0, ray_t);
    if (ray_t0[2] > 1e-6) {
      const auto pr = camera.project(ray_t0);
      if (pr.valid) {
        out.corners[i][0] = pr.u;
        out.corners[i][1] = pr.v;
      }
    }
  }
  return out;
}

std::vector<TagObservation> RollingShutterCorrector::deskew_gyro_batch(
    const std::vector<TagObservation>& observations,
    const CameraModel& camera,
    const RollingShutterMotion& motion) {
  std::vector<TagObservation> out;
  out.reserve(observations.size());
  for (const auto& obs : observations) {
    out.push_back(deskew_gyro(obs, camera, motion));
  }
  return out;
}

TagObservation RollingShutterCorrector::deskew_gyro_free(const TagObservation& obs,
                                                         const CameraModel& camera) {
  if (camera.readout_time_s == 0.0) {
    return obs;
  }

  const TrackKey key{obs.camera_id, obs.family_id, obs.tag_id};
  TrackState curr;
  curr.timestamp_s = obs.timestamp_s;
  curr.raw_corners = obs.corners;
  for (size_t i = 0; i < 4; ++i) {
    curr.corner_dt_s[i] = camera.pixel_time_offset_s(obs.corners[i][0], obs.corners[i][1]);
  }

  TagObservation out = obs;
  const double max_speed2 = cfg_.max_corner_speed_px_s * cfg_.max_corner_speed_px_s;

  // Single hash lookup via try_emplace (avoids duplicate find + operator[] lookup!).
  auto [it, inserted] = tracks_.try_emplace(key, curr);
  if (!inserted) {
    const TrackState& prev = it->second;
    const double frame_dt = curr.timestamp_s - prev.timestamp_s;
    if (frame_dt >= cfg_.min_track_dt_s && frame_dt <= cfg_.max_track_dt_s) {
      for (size_t i = 0; i < 4; ++i) {
        const double corner_elapsed = frame_dt + (curr.corner_dt_s[i] - prev.corner_dt_s[i]);
        if (corner_elapsed < cfg_.min_track_dt_s) continue;
        const double inv_el = 1.0 / corner_elapsed;
        const double vu = (curr.raw_corners[i][0] - prev.raw_corners[i][0]) * inv_el;
        const double vv = (curr.raw_corners[i][1] - prev.raw_corners[i][1]) * inv_el;
        if (vu * vu + vv * vv <= max_speed2) {
          out.corners[i][0] = curr.raw_corners[i][0] - vu * curr.corner_dt_s[i];
          out.corners[i][1] = curr.raw_corners[i][1] - vv * curr.corner_dt_s[i];
        }
      }
    }
    it->second = curr;
  }

  // Lazy stale-track pruning to prevent unbounded growth over long sessions.
  if (tracks_.size() > 64) {
    for (auto pit = tracks_.begin(); pit != tracks_.end();) {
      if (curr.timestamp_s - pit->second.timestamp_s > cfg_.max_track_dt_s) {
        pit = tracks_.erase(pit);
      } else {
        ++pit;
      }
    }
  }
  return out;
}

std::vector<TagObservation> RollingShutterCorrector::deskew_gyro_free_batch(
    const std::vector<TagObservation>& observations,
    const CameraModel& camera) {
  std::vector<TagObservation> out;
  out.reserve(observations.size());
  for (const auto& obs : observations) {
    out.push_back(deskew_gyro_free(obs, camera));
  }
  return out;
}

// ============================================================================
// Top-Level Solver 1: Single-Tag Planar PnP (IPPE-Square + Anisotropic LM)
// ============================================================================

PoseWithCovariance solve_single_tag(const TagObservation& obs,
                                    const CameraModel& camera,
                                    const SingleTagPoseOptions& opts) {
  PoseWithCovariance result;
  if (!(obs.tag_size_m > 1e-6)) return result;

  const auto obj_corners = tag_object_corners(obs.tag_size_m);
  std::array<Vec2, 4> norm_corners{};
  std::array<CornerFactor, 4> factors{};
  std::array<CornerRsData, 4> rs_data{};
  bool has_any_rs = false;

  // Single pass: unproject once, deskew via R_rs^T (eliminates double unproject + project!).
  for (size_t i = 0; i < 4; ++i) {
    const double u = obs.corners[i][0];
    const double v = obs.corners[i][1];
    const bool rs_i = compute_rs_and_deskew_ray(
        opts.rolling_shutter, camera, u, v, rs_data[i], norm_corners[i]);
    if (rs_i) has_any_rs = true;

    CornerFactor& f = factors[i];
    f.p_obj = obj_corners[i];
    f.u_obs = u;
    f.v_obs = v;
    f.info_2x2 = invert_cov_2x2(obs.effective_corner_cov(static_cast<int>(i)));
    f.cam_idx = 0;
    f.tag_index = 0;
    f.has_rs = rs_i ? 1u : 0u;
  }

  const IppeResult ippe = solve_ippe_square(norm_corners, obs.tag_size_m);
  if (!ippe.valid) return result;

  result.modes.reserve(2);
  const std::array<SE3, 2> seeds = {ippe.T1, ippe.T2};
  for (const auto& seed : seeds) {
    if (!(seed.t[2] > 1e-4)) continue;
    const auto refined = refine_camera_pose_lm(
        seed, camera, factors, has_any_rs ? rs_data.data() : nullptr, has_any_rs,
        nullptr, opts.max_lm_iters, opts.lm_tol, RobustLoss::None, 0.0);
    if (!refined.valid) continue;

    // Check duplicate BEFORE inverting 6x6 FIM!
    const int dup_idx = find_matching_mode(result.modes, refined.pose, 0.02, 0.01);
    if (dup_idx >= 0 && refined.weighted_chi2 >= result.modes[static_cast<size_t>(dup_idx)].weighted_chi2) {
      continue;
    }

    PoseHypothesis hyp;
    hyp.pose = refined.pose;
    hyp.cov = invert_fim_6x6_centered(
        refined.fim, refined.pose.t, 1e10, 1e-12, opts.correlation_slack);
    hyp.reproj_rms_px = refined.reproj_rms_px;
    hyp.weighted_chi2 = refined.weighted_chi2;
    if (dup_idx >= 0) {
      result.modes[static_cast<size_t>(dup_idx)] = hyp;
    } else {
      result.modes.push_back(hyp);
    }
  }

  if (result.modes.empty()) return result;
  result.inlier_tags = 1;
  result.rejected_tags = 0;
  result.recompute_mixture(opts.bimodal_temperature);
  return result;
}

// ============================================================================
// Top-Level Solver 2: Multi-Tag Global PnP (SQPnP + Coplanar Mirror + IRLS LM)
// ============================================================================

PoseWithCovariance solve_multi_tag(const std::vector<TagObservation>& observations,
                                   const TagFieldLayout& layout,
                                   const CameraModel& camera,
                                   const MultiTagPoseOptions& opts) {
  PoseWithCovariance result;
  if (observations.empty() || layout.empty()) return result;

  struct MatchedTag {
    const TagObservation* obs = nullptr;
    const TagFieldEntry* entry = nullptr;
    int first_factor_idx = 0;
  };
  SmallVector<MatchedTag, 16> matched;
  for (const auto& obs : observations) {
    const TagFieldEntry* entry = layout.find(obs.tag_id);
    if (!entry) continue;
    matched.push_back(MatchedTag{&obs, entry, static_cast<int>(matched.size() * 4)});
  }

  if (matched.empty()) return result;

  // Early 1-tag delegate BEFORE unprojecting / building factors!
  if (matched.size() == 1) {
    SingleTagPoseOptions sopts;
    sopts.max_lm_iters = opts.max_lm_iters;
    sopts.lm_tol = opts.lm_tol;
    sopts.correlation_slack = opts.correlation_slack;
    sopts.bimodal_temperature = opts.bimodal_temperature;
    sopts.rolling_shutter = opts.rolling_shutter;
    TagObservation single_obs = *matched[0].obs;
    if (matched[0].entry->tag_size_m > 1e-6) {
      single_obs.tag_size_m = matched[0].entry->tag_size_m;
    }
    PoseWithCovariance cam_tag = solve_single_tag(single_obs, camera, sopts);
    if (!cam_tag.valid) return result;
    return cam_tag.compose(matched[0].entry->T_field_tag.inverse());
  }

  const size_t n_tags = matched.size();
  const size_t n_factors = n_tags * 4;
  SmallVector<CornerFactor, 64> factors;
  SmallVector<CornerRsData, 64> rs_data;
  SmallVector<Vec3, 64> pts_3d;
  SmallVector<Vec2, 64> norm_rays;
  factors.reserve(n_factors);
  pts_3d.reserve(n_factors);
  norm_rays.reserve(n_factors);

  const bool rs_possible = opts.rolling_shutter.active && camera.readout_time_s != 0.0;
  if (rs_possible) rs_data.reserve(n_factors);
  bool has_any_rs = false;

  for (size_t m = 0; m < n_tags; ++m) {
    const TagObservation& obs = *matched[m].obs;
    const TagFieldEntry& entry = *matched[m].entry;
    const double tag_size = (entry.tag_size_m > 1e-6) ? entry.tag_size_m : obs.tag_size_m;
    const auto local_corners = tag_object_corners(tag_size);

    for (int c = 0; c < 4; ++c) {
      const Vec3 p_field = entry.T_field_tag.transform_point(local_corners[static_cast<size_t>(c)]);
      const double u = obs.corners[static_cast<size_t>(c)][0];
      const double v = obs.corners[static_cast<size_t>(c)][1];

      Vec2 ray_2d{};
      bool rs_c = false;
      if (rs_possible) {
        CornerRsData rsd{};
        rs_c = compute_rs_and_deskew_ray(opts.rolling_shutter, camera, u, v, rsd, ray_2d);
        if (rs_c) has_any_rs = true;
        rs_data.push_back(rsd);
      } else {
        const Vec3 ray = camera.unproject(u, v);
        ray_2d = {ray[0], ray[1]};
      }

      pts_3d.push_back(p_field);
      norm_rays.push_back(ray_2d);

      CornerFactor f;
      f.p_obj = p_field;
      f.u_obs = u;
      f.v_obs = v;
      f.info_2x2 = invert_cov_2x2(obs.effective_corner_cov(c));
      f.cam_idx = 0;
      f.tag_index = static_cast<uint16_t>(m);
      f.has_rs = rs_c ? 1u : 0u;
      factors.push_back(f);
    }
  }

  const CornerRsData* rs_ptr = has_any_rs ? rs_data.data() : nullptr;

  auto eval_tag_stats = [&](const SE3& T,
                            const uint8_t* t_active,
                            int& worst_tag_out,
                            double& worst_chi2_out,
                            int& inlier_count_out) noexcept {
    worst_tag_out = -1;
    worst_chi2_out = 0.0;
    inlier_count_out = 0;
    for (size_t m = 0; m < n_tags; ++m) {
      if (t_active && !t_active[m]) continue;
      double tag_chi2 = 0.0;
      const size_t base = static_cast<size_t>(matched[m].first_factor_idx);
      for (size_t c = 0; c < 4; ++c) {
        const size_t idx = base + c;
        const CornerFactor& f = factors[idx];
        const Vec3 X0 = T.transform_point(f.p_obj);
        const Vec3 Xc = (has_any_rs && f.has_rs)
                            ? vec3_add(mat3_vec(rs_ptr[idx].R_rs, X0), rs_ptr[idx].t_rs)
                            : X0;
        if (!(Xc[2] > 1e-4)) {
          tag_chi2 = 1e12;
          break;
        }
        const auto pr = camera.project(Xc);
        if (!pr.valid) {
          tag_chi2 = 1e12;
          break;
        }
        const double rx = pr.u - f.u_obs;
        const double ry = pr.v - f.v_obs;
        tag_chi2 += f.info_2x2[0] * rx * rx +
                    2.0 * f.info_2x2[1] * rx * ry +
                    f.info_2x2[2] * ry * ry;
      }
      if (tag_chi2 <= opts.outlier_tag_chi2_threshold) ++inlier_count_out;
      if (tag_chi2 > worst_chi2_out) {
        worst_chi2_out = tag_chi2;
        worst_tag_out = static_cast<int>(m);
      }
    }
  };

  // Stage 1: Global SQPnP initialization.
  SmallVector<SE3, 32> seeds;
  const SqpnpResult sqpnp = solve_sqpnp(pts_3d.span(), norm_rays.span());
  if (sqpnp.valid) {
    for (const auto& cand : sqpnp.candidates) seeds.push_back(cand);
  }

  SmallVector<uint8_t, 16> tag_active;
  SmallVector<uint8_t, 64> factor_active;
  tag_active.resize(n_tags, 1);
  factor_active.resize(n_factors, 1);
  int active_tag_count = static_cast<int>(n_tags);

  // Fast path: refine best SQPnP seed first; skip IPPE fallback and ML polish when clean!
  bool fast_path_clean = false;
  LmRefineResult primary;
  if (!seeds.empty()) {
    const auto r0 = refine_camera_pose_lm(
        seeds[0], camera, factors.span(), rs_ptr, has_any_rs, nullptr,
        opts.max_lm_iters, opts.lm_tol, opts.robust_loss, opts.robust_delta);
    if (r0.valid) {
      int wt = -1, inl = 0;
      double wc = 0.0;
      eval_tag_stats(r0.pose, tag_active.data(), wt, wc, inl);
      if (wc <= opts.outlier_tag_chi2_threshold) {
        if (!r0.any_downweighted) {
          primary = r0;
        } else {
          primary = refine_camera_pose_lm(
              r0.pose, camera, factors.span(), rs_ptr, has_any_rs, nullptr,
              opts.max_lm_iters, opts.lm_tol, RobustLoss::None, 0.0);
        }
        fast_path_clean = primary.valid;
      } else {
        // Keep Huber-refined pose as a high-quality consensus seed for Cauchy fallback.
        seeds.push_back(r0.pose);
      }
    }
  }

  // Fallback path (outlier detected or SQPnP didn't converge cleanly on all tags).
  if (!fast_path_clean) {
    for (size_t m = 0; m < n_tags; ++m) {
      const size_t base = static_cast<size_t>(matched[m].first_factor_idx);
      const std::array<Vec2, 4> tag_rays = {
          norm_rays[base + 0], norm_rays[base + 1], norm_rays[base + 2], norm_rays[base + 3]};
      const double tag_size = (matched[m].entry->tag_size_m > 1e-6)
                                  ? matched[m].entry->tag_size_m
                                  : matched[m].obs->tag_size_m;
      const IppeResult ippe = solve_ippe_square(tag_rays, tag_size);
      if (ippe.valid) {
        const SE3 T_tag_field = matched[m].entry->T_field_tag.inverse();
        if (ippe.T1.t[2] > 1e-4) seeds.push_back(ippe.T1.compose(T_tag_field));
        if (ippe.T2.t[2] > 1e-4) seeds.push_back(ippe.T2.compose(T_tag_field));
      }
    }
    if (seeds.empty()) return result;

    struct RankedSeed {
      SE3 T;
      double score = 0.0;
    };
    SmallVector<RankedSeed, 32> ranked;
    const double msac_cap = std::max(opts.robust_delta, 3.0);
    for (const auto& s : seeds) {
      const double sc = score_camera_pose_msac(s, camera, factors.span(), rs_ptr, has_any_rs, msac_cap);
      bool dup = false;
      for (auto& ex : ranked) {
        if (rotation_distance_rad(ex.T.R, s.R) < 0.05 &&
            translation_distance_sq(ex.T.t, s.t) < 2.5e-3) {
          if (sc < ex.score) {
            ex.T = s;
            ex.score = sc;
          }
          dup = true;
          break;
        }
      }
      if (!dup) ranked.push_back(RankedSeed{s, sc});
    }
    if (ranked.empty()) return result;

    std::sort(ranked.begin(), ranked.end(),
              [](const RankedSeed& a, const RankedSeed& b) { return a.score < b.score; });

    const RobustLoss screen_loss =
        (opts.enable_outlier_rejection && opts.robust_loss != RobustLoss::None)
            ? RobustLoss::Cauchy
            : opts.robust_loss;

    const size_t max_refine_seeds = std::min<size_t>(ranked.size(), 4);
    LmRefineResult best_irls;
    double best_msac = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < max_refine_seeds; ++i) {
      const auto r = refine_camera_pose_lm(
          ranked[i].T, camera, factors.span(), rs_ptr, has_any_rs, nullptr,
          opts.max_lm_iters, opts.lm_tol, screen_loss, opts.robust_delta);
      if (!r.valid) continue;
      const double sc = (opts.robust_loss == RobustLoss::None)
                            ? r.weighted_chi2
                            : score_camera_pose_msac(
                                  r.pose, camera, factors.span(), rs_ptr, has_any_rs, msac_cap);
      if (sc < best_msac) {
        best_msac = sc;
        best_irls = r;
      }
      // Early stop only if this seed cleanly explains ALL tags (zero outliers!).
      if (opts.enable_outlier_rejection) {
        int wt = -1, inl = 0;
        double wc = 0.0;
        eval_tag_stats(r.pose, tag_active.data(), wt, wc, inl);
        if (inl == static_cast<int>(n_tags)) {
          break;
        }
      }
    }
    if (!best_irls.valid) return result;

    SE3 current_best = best_irls.pose;

    if (opts.enable_outlier_rejection && n_tags >= 2) {
      while (active_tag_count >= 2) {
        int worst_tag = -1, inl = 0;
        double worst_chi2 = 0.0;
        eval_tag_stats(current_best, tag_active.data(), worst_tag, worst_chi2, inl);
        if (worst_tag < 0 || worst_chi2 <= opts.outlier_tag_chi2_threshold) break;

        tag_active[static_cast<size_t>(worst_tag)] = 0;
        const size_t base = static_cast<size_t>(matched[static_cast<size_t>(worst_tag)].first_factor_idx);
        for (size_t c = 0; c < 4; ++c) factor_active[base + c] = 0;
        --active_tag_count;

        // If all remaining active tags are already clean inliers, refine directly with None/Huber!
        int next_wt = -1, next_inl = 0;
        double next_wc = 0.0;
        eval_tag_stats(current_best, tag_active.data(), next_wt, next_wc, next_inl);
        if (next_wc <= opts.outlier_tag_chi2_threshold) {
          break;
        }

        const auto r = refine_camera_pose_lm(
            current_best, camera, factors.span(), rs_ptr, has_any_rs, factor_active.data(),
            opts.max_lm_iters, opts.lm_tol, screen_loss, opts.robust_delta);
        if (r.valid) current_best = r.pose;
      }
    }

    // Polish cleanly on active inliers (skip redundant double polish when no corners downweighted!).
    if (opts.robust_loss != RobustLoss::None) {
      const auto r_rob = refine_camera_pose_lm(
          current_best, camera, factors.span(), rs_ptr, has_any_rs, factor_active.data(),
          opts.max_lm_iters, opts.lm_tol, opts.robust_loss, opts.robust_delta);
      if (r_rob.valid) {
        if (!r_rob.any_downweighted) {
          primary = r_rob;
        } else {
          primary = refine_camera_pose_lm(
              r_rob.pose, camera, factors.span(), rs_ptr, has_any_rs, factor_active.data(),
              opts.max_lm_iters, opts.lm_tol, RobustLoss::None, 0.0);
        }
      }
    }
    if (!primary.valid) {
      primary = refine_camera_pose_lm(
          current_best, camera, factors.span(), rs_ptr, has_any_rs, factor_active.data(),
          opts.max_lm_iters, opts.lm_tol, RobustLoss::None, 0.0);
    }
    if (!primary.valid) return result;
  }

  // Compute centroid of active 3D points (used for centered FIM & coplanar check).
  Vec3 centroid{0.0, 0.0, 0.0};
  int active_corner_cnt = 0;
  for (size_t idx = 0; idx < n_factors; ++idx) {
    if (!factor_active[idx]) continue;
    centroid[0] += pts_3d[idx][0];
    centroid[1] += pts_3d[idx][1];
    centroid[2] += pts_3d[idx][2];
    ++active_corner_cnt;
  }
  if (active_corner_cnt > 0) {
    centroid = vec3_scale(centroid, 1.0 / static_cast<double>(active_corner_cnt));
  }

  result.modes.reserve(2);
  {
    PoseHypothesis hyp;
    hyp.pose = primary.pose;
    const Vec3 center_cam = primary.pose.transform_point(centroid);
    hyp.cov = invert_fim_6x6_centered(
        primary.fim, center_cam, 1e10, 1e-12, opts.correlation_slack);
    hyp.reproj_rms_px = primary.reproj_rms_px;
    hyp.weighted_chi2 = primary.weighted_chi2;
    result.modes.push_back(hyp);
  }

  // Near-coplanar layout check via 3D covariance + mirror-path search.
  if (opts.check_coplanar_ambiguity && active_corner_cnt >= 4) {
    Mat3 C3 = mat3_zero();
    const double inv_n = 1.0 / static_cast<double>(active_corner_cnt);
    for (size_t idx = 0; idx < n_factors; ++idx) {
      if (!factor_active[idx]) continue;
      const double dx = pts_3d[idx][0] - centroid[0];
      const double dy = pts_3d[idx][1] - centroid[1];
      const double dz = pts_3d[idx][2] - centroid[2];
      C3[0] += dx * dx; C3[1] += dx * dy; C3[2] += dx * dz;
      C3[4] += dy * dy; C3[5] += dy * dz; C3[8] += dz * dz;
    }
    C3[0] *= inv_n; C3[1] *= inv_n; C3[2] *= inv_n;
    C3[4] *= inv_n; C3[5] *= inv_n; C3[8] *= inv_n;
    C3[3] = C3[1]; C3[6] = C3[2]; C3[7] = C3[5];

    // Fast det(C3) pre-check: det(C3) = l0*l1*l2 <= (l0/l2) * tr^3;
    // if det >= 1e-3 * tr^3, guaranteed l0 >= 1e-3 * l2 (strictly non-coplanar!).
    const double tr = C3[0] + C3[4] + C3[8];
    const double det_c3 = mat3_det(C3);
    if (tr > 1e-12 && det_c3 < 1e-3 * tr * tr * tr) {
      Vec3 evals{};
      Mat3 evecs{};
      eigen_symmetric_3x3_fast(C3, evals, evecs);

      if (evals[2] > 1e-12 && evals[0] < 1e-3 * evals[2]) {
        SmallVector<Vec3, 64> inlier_pts;
        SmallVector<Vec2, 64> inlier_rays;
        inlier_pts.reserve(static_cast<size_t>(active_corner_cnt));
        inlier_rays.reserve(static_cast<size_t>(active_corner_cnt));
        for (size_t idx = 0; idx < n_factors; ++idx) {
          if (!factor_active[idx]) continue;
          inlier_pts.push_back(pts_3d[idx]);
          inlier_rays.push_back(norm_rays[idx]);
        }

        const Vec3 n_plane{evecs[0], evecs[3], evecs[6]};
        const Vec3 c_cam = primary.pose.transform_point(centroid);
        const double c_norm = vec3_norm(c_cam);
        if (c_norm > 1e-6) {
          const Vec3 v_c = vec3_scale(c_cam, 1.0 / c_norm);
          Mat3 S_cam = mat3_identity();
          Mat3 S_pln = mat3_identity();
          for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
              S_cam[a * 3 + b] -= 2.0 * v_c[a] * v_c[b];
              S_pln[a * 3 + b] -= 2.0 * n_plane[a] * n_plane[b];
            }
          }
          const Mat3 R_mirror = mat3_mul(mat3_mul(S_cam, primary.pose.R), S_pln);
          const Vec3 dphi = log_so3(mat3_mul(mat3_transpose(primary.pose.R), R_mirror));

          // Try tau = 1.0 first; only try tau = 0.5 if tau = 1.0 did NOT find a distinct mode!
          const std::array<double, 2> taus = {1.0, 0.5};
          for (double tau : taus) {
            const Mat3 R_seed = (tau == 1.0)
                                    ? R_mirror
                                    : mat3_mul(primary.pose.R, exp_so3(vec3_scale(dphi, tau)));
            Vec3 t_seed{0.0, 0.0, 0.0};
            if (!solve_optimal_translation(R_seed, inlier_pts.data(), inlier_rays.data(),
                                           static_cast<int>(inlier_pts.size()), t_seed)) {
              continue;
            }
            if (!(t_seed[2] > 1e-4)) continue;
            const auto alt = refine_camera_pose_lm(
                SE3{R_seed, t_seed}, camera, factors.span(), rs_ptr, has_any_rs,
                factor_active.data(), opts.max_lm_iters, opts.lm_tol, RobustLoss::None, 0.0);
            if (!alt.valid) continue;

            // Check duplicate BEFORE inverting 6x6 FIM!
            const int dup_idx = find_matching_mode(result.modes, alt.pose, 0.035, 0.02);
            if (dup_idx >= 0) {
              if (alt.weighted_chi2 < result.modes[static_cast<size_t>(dup_idx)].weighted_chi2) {
                PoseHypothesis hyp;
                hyp.pose = alt.pose;
                hyp.cov = invert_fim_6x6_centered(
                    alt.fim, alt.pose.transform_point(centroid), 1e10, 1e-12, opts.correlation_slack);
                hyp.reproj_rms_px = alt.reproj_rms_px;
                hyp.weighted_chi2 = alt.weighted_chi2;
                result.modes[static_cast<size_t>(dup_idx)] = hyp;
              }
              continue;
            }

            PoseHypothesis hyp;
            hyp.pose = alt.pose;
            hyp.cov = invert_fim_6x6_centered(
                alt.fim, alt.pose.transform_point(centroid), 1e10, 1e-12, opts.correlation_slack);
            hyp.reproj_rms_px = alt.reproj_rms_px;
            hyp.weighted_chi2 = alt.weighted_chi2;
            result.modes.push_back(hyp);
            break;  // Distinct mirror mode found; skip redundant tau = 0.5!
          }
        }
      }
    }
  }

  result.inlier_tags = active_tag_count;
  result.rejected_tags = static_cast<int>(n_tags) - active_tag_count;
  result.recompute_mixture(opts.bimodal_temperature);
  return result;
}

// ============================================================================
// Internal Shared Multi-Camera / IMU Rig Solver (Zero Temp Maps / Heap Allocs)
// ============================================================================

namespace {

struct MatchedRigObs {
  const TagObservation* obs = nullptr;
  SE3 T_field_tag;
  double tag_size_m = 0.1651;
  uint16_t cam_idx = 0;
  int first_factor_idx = 0;
  std::array<Vec2, 4> init_rays{};
  std::array<Vec3, 4> field_pts{};
};

PoseWithCovariance solve_multi_camera_core(std::span<const MatchedRigObs> matched_in,
                                           std::span<const CameraSlot> cams,
                                           std::span<const CornerFactor> factors,
                                           const CornerRsData* rs_ptr,
                                           bool has_any_rs,
                                           double avg_timestamp,
                                           const MultiCameraOptions& opts) {
  PoseWithCovariance result;
  const size_t n_tags = matched_in.size();
  const size_t n_cams = cams.size();
  const size_t n_factors = factors.size();
  if (n_tags == 0 || n_cams == 0 || n_factors < 4) return result;

  // Determine whether all cameras share one distortion model (hoists model switch out of LM).
  int common_model_tag = distortion_model_tag(cams[0].camera->distortion_model);
  for (size_t c = 1; c < n_cams; ++c) {
    if (distortion_model_tag(cams[c].camera->distortion_model) != common_model_tag) {
      common_model_tag = -1;
      break;
    }
  }

  const ResolvedImuPrior imu = resolve_imu_prior(opts.imu_prior, avg_timestamp);

  // Per-camera tag counts on stack (replaces std::unordered_map<int, std::vector<size_t>>).
  SmallVector<int, 8> cam_tag_counts;
  cam_tag_counts.resize(n_cams, 0);
  for (size_t i = 0; i < n_tags; ++i) {
    ++cam_tag_counts[matched_in[i].cam_idx];
  }

  // Helper: linear IMU-rotation-guided seed across all cameras (0.2 us, zero IPPE/SQPnP!).
  auto build_imu_seed = [&](SE3& out_seed) noexcept -> bool {
    if (!imu.active) return false;
    const Mat3 R_rf = mat3_transpose(imu.R_field_robot_prior);
    Mat3 M = mat3_zero();
    Vec3 rhs{0.0, 0.0, 0.0};

    SmallVector<Mat3, 8> R_cf_per_cam;
    R_cf_per_cam.resize(n_cams);
    for (size_t c = 0; c < n_cams; ++c) {
      R_cf_per_cam[c] = mat3_mul(cams[c].T_cam_robot.R, R_rf);
    }

    for (size_t i = 0; i < n_tags; ++i) {
      const auto& mo = matched_in[i];
      const Mat3& R_cf = R_cf_per_cam[mo.cam_idx];
      const Vec3& t_cr = cams[mo.cam_idx].T_cam_robot.t;
      for (size_t c = 0; c < 4; ++c) {
        const Vec3 q = vec3_add(mat3_vec(R_cf, mo.field_pts[c]), t_cr);
        const double x = mo.init_rays[c][0];
        const double y = mo.init_rays[c][1];
        const Vec3 a1{R_cf[0] - x * R_cf[6], R_cf[1] - x * R_cf[7], R_cf[2] - x * R_cf[8]};
        const Vec3 a2{R_cf[3] - y * R_cf[6], R_cf[4] - y * R_cf[7], R_cf[5] - y * R_cf[8]};
        const double b1 = q[0] - x * q[2];
        const double b2 = q[1] - y * q[2];
        for (int r = 0; r < 3; ++r) {
          rhs[r] += a1[r] * b1 + a2[r] * b2;
          for (int k = r; k < 3; ++k) {
            M[r * 3 + k] += a1[r] * a1[k] + a2[r] * a2[k];
          }
        }
      }
    }
    M[3] = M[1]; M[6] = M[2]; M[7] = M[5];
    if (imu.has_z_prior) {
      M[8] += imu.z_info * 1e-4;
      rhs[2] += imu.z_info * 1e-4 * imu.floor_z_m;
    }
    Vec3 t_imu{0.0, 0.0, 0.0};
    if (!ldlt_solve_impl<3>(M, rhs, t_imu)) return false;
    out_seed = SE3{imu.R_field_robot_prior, t_imu};
    return true;
  };

  // Helper: per-tag chi^2 & inlier count (precomputes T_cf once per camera!).
  auto eval_tag_stats = [&](const SE3& T_fr,
                            const uint8_t* t_active,
                            int& worst_tag_out,
                            double& worst_chi2_out,
                            int& inlier_cnt_out) noexcept {
    worst_tag_out = -1;
    worst_chi2_out = 0.0;
    inlier_cnt_out = 0;
    const SE3 T_rf = T_fr.inverse();
    SmallVector<SE3, 8> T_cf_per_cam;
    T_cf_per_cam.resize(n_cams);
    for (size_t c = 0; c < n_cams; ++c) {
      T_cf_per_cam[c] = cams[c].T_cam_robot.compose(T_rf);
    }

    for (size_t m = 0; m < n_tags; ++m) {
      if (t_active && !t_active[m]) continue;
      double tag_chi2 = 0.0;
      const uint16_t ci = matched_in[m].cam_idx;
      const SE3& T_cf = T_cf_per_cam[ci];
      const CameraModel& cam = *cams[ci].camera;
      const size_t base = static_cast<size_t>(matched_in[m].first_factor_idx);
      for (size_t c = 0; c < 4; ++c) {
        const size_t idx = base + c;
        const CornerFactor& f = factors[idx];
        const Vec3 X0 = T_cf.transform_point(f.p_obj);
        const Vec3 Xc = (has_any_rs && f.has_rs)
                            ? vec3_add(mat3_vec(rs_ptr[idx].R_rs, X0), rs_ptr[idx].t_rs)
                            : X0;
        if (!(Xc[2] > 1e-4)) {
          tag_chi2 = 1e12;
          break;
        }
        const auto pr = cam.project(Xc);
        if (!pr.valid) {
          tag_chi2 = 1e12;
          break;
        }
        const double rx = pr.u - f.u_obs;
        const double ry = pr.v - f.v_obs;
        tag_chi2 += f.info_2x2[0] * rx * rx +
                    2.0 * f.info_2x2[1] * rx * ry +
                    f.info_2x2[2] * ry * ry;
      }
      if (tag_chi2 <= opts.outlier_tag_chi2_threshold) ++inlier_cnt_out;
      if (tag_chi2 > worst_chi2_out) {
        worst_chi2_out = tag_chi2;
        worst_tag_out = static_cast<int>(m);
      }
    }
  };

  auto add_mode_from_lm = [&](const LmRefineResult& r, double rot_tol, double trans_tol) {
    if (!r.valid) return;
    const int dup_idx = find_matching_mode(result.modes, r.pose, rot_tol, trans_tol);
    if (dup_idx >= 0 && r.weighted_chi2 >= result.modes[static_cast<size_t>(dup_idx)].weighted_chi2) {
      return;
    }
    PoseHypothesis hyp;
    hyp.pose = r.pose;
    hyp.cov = invert_robot_fim_to_world(r, 1e10, 1e-12, opts.correlation_slack);
    hyp.reproj_rms_px = r.reproj_rms_px;
    hyp.weighted_chi2 = r.weighted_chi2;
    if (dup_idx >= 0) {
      result.modes[static_cast<size_t>(dup_idx)] = hyp;
    } else {
      result.modes.push_back(hyp);
    }
  };

  const double msac_cap = std::max(opts.robust_delta, 3.0);

  // Exact Sylvester criterion: imu.rot_info >= 10 * I (sigma <= ~18.1 deg on all 3 axes).
  const bool imu_tight_3axis = [&]() noexcept -> bool {
    if (!imu.active) return false;
    constexpr double kMinInfo = 10.0;
    const double m00 = imu.rot_info[0] - kMinInfo;
    if (!(m00 >= 0.0)) return false;
    const double m11 = imu.rot_info[4] - kMinInfo;
    const double m22 = imu.rot_info[8] - kMinInfo;
    if (!(m11 >= 0.0 && m22 >= 0.0)) return false;
    const double m01 = imu.rot_info[1];
    const double m02 = imu.rot_info[2];
    const double m12 = imu.rot_info[5];
    const double p2 = m00 * m11 - m01 * m01;
    if (!(p2 >= 0.0)) return false;
    const double det = m00 * (m11 * m22 - m12 * m12)
                     - m01 * (m01 * m22 - m12 * m02)
                     + m02 * (m01 * m12 - m11 * m02);
    return det >= 0.0;
  }();

  // Mathematically safe lower bound on refined IMU rotation chi^2 (excludes unrefined
  // visual MSAC error and unrefined Z depth error, and allows up to 0.10 rad ~5.7 deg
  // seed error via Cauchy-Schwarz: ||W^(1/2) e_ref|| >= ||W^(1/2) e_seed|| - sqrt(tr(W))*0.10).
  const double sqrt_tr_imu_rot =
      imu.active ? std::sqrt(std::max(0.0, imu.rot_info[0] + imu.rot_info[4] + imu.rot_info[8]))
                 : 0.0;
  auto imu_rules_out_seed = [&](const SE3& T_fr, double ref_chi2) noexcept -> bool {
    if (!imu.active) return false;
    const Vec3 e_rot = log_so3(mat3_mul(mat3_transpose(imu.R_field_robot_prior), T_fr.R));
    const double rot_chi2 = vec3_dot(e_rot, mat3_vec(imu.rot_info, e_rot));
    if (imu_tight_3axis) {
      return rot_chi2 > ref_chi2 + 60.0;
    }
    const double q_lb = std::max(0.0, std::sqrt(std::max(0.0, rot_chi2)) - 0.10 * sqrt_tr_imu_rot);
    return q_lb * q_lb > ref_chi2 + 60.0;
  };

  // Multi-camera coarse gate for secondary seeds: rejects 1-camera mirrors on wide-baseline
  // rigs in ~0.1 us (0 extra LM calls), while preserving genuine narrow-baseline bimodal modes.
  auto is_cross_cam_competitive = [&](const SE3& T_fr,
                                      const uint8_t* f_active,
                                      double primary_rms_px) noexcept -> bool {
    if (n_cams < 2) return true;
    const double cam_rms_thresh = std::max(primary_rms_px * 4.0, 12.0);
    const double cam_err2_thresh = cam_rms_thresh * cam_rms_thresh;
    const SE3 T_rf = T_fr.inverse();
    SmallVector<SE3, 8> T_cf_per_cam;
    T_cf_per_cam.resize(n_cams);
    for (size_t c = 0; c < n_cams; ++c) {
      T_cf_per_cam[c] = cams[c].T_cam_robot.compose(T_rf);
    }
    SmallVector<double, 8> cam_err_sq;
    SmallVector<int, 8> cam_cnt;
    cam_err_sq.resize(n_cams, 0.0);
    cam_cnt.resize(n_cams, 0);
    constexpr double kCap2 = 80.0 * 80.0;
    for (size_t idx = 0; idx < n_factors; ++idx) {
      if (f_active && !f_active[idx]) continue;
      const CornerFactor& f = factors[idx];
      const uint16_t ci = f.cam_idx;
      ++cam_cnt[ci];
      const Vec3 X0 = T_cf_per_cam[ci].transform_point(f.p_obj);
      const Vec3 Xc = (has_any_rs && f.has_rs)
                          ? vec3_add(mat3_vec(rs_ptr[idx].R_rs, X0), rs_ptr[idx].t_rs)
                          : X0;
      if (!(Xc[2] > 1e-4)) {
        cam_err_sq[ci] += kCap2;
        continue;
      }
      const auto pr = cams[ci].camera->project(Xc);
      if (!pr.valid) {
        cam_err_sq[ci] += kCap2;
        continue;
      }
      const double rx = pr.u - f.u_obs;
      const double ry = pr.v - f.v_obs;
      cam_err_sq[ci] += std::min(rx * rx + ry * ry, kCap2);
    }
    for (size_t c = 0; c < n_cams; ++c) {
      if (cam_cnt[c] > 0 && cam_err_sq[c] > cam_err2_thresh * static_cast<double>(cam_cnt[c])) {
        return false;
      }
    }
    return true;
  };

  // Exact coplanar Householder reflection check when !imu_tight_3axis and only 1 mode was found.
  // Fast det(C3) pre-check exits in ~0.03 us on all non-coplanar scenes.
  auto try_coplanar_mirror_mode = [&](const LmRefineResult& primary,
                                      const uint8_t* f_active,
                                      const uint8_t* t_active) noexcept {
    if (imu_tight_3axis || result.modes.size() >= 2) return;

    Vec3 centroid{0.0, 0.0, 0.0};
    int total_pts = 0;
    SmallVector<int, 8> active_cam_tags;
    active_cam_tags.resize(n_cams, 0);
    for (size_t i = 0; i < n_tags; ++i) {
      if (t_active && !t_active[i]) continue;
      ++active_cam_tags[matched_in[i].cam_idx];
      for (size_t k = 0; k < 4; ++k) {
        centroid = vec3_add(centroid, matched_in[i].field_pts[k]);
      }
      total_pts += 4;
    }
    if (total_pts < 8) return;
    const double inv_n = 1.0 / static_cast<double>(total_pts);
    centroid = vec3_scale(centroid, inv_n);

    Mat3 C3 = mat3_zero();
    for (size_t i = 0; i < n_tags; ++i) {
      if (t_active && !t_active[i]) continue;
      for (size_t k = 0; k < 4; ++k) {
        const Vec3 d = vec3_sub(matched_in[i].field_pts[k], centroid);
        C3[0] += d[0] * d[0]; C3[1] += d[0] * d[1]; C3[2] += d[0] * d[2];
        C3[4] += d[1] * d[1]; C3[5] += d[1] * d[2];
        C3[8] += d[2] * d[2];
      }
    }
    C3[0] *= inv_n; C3[1] *= inv_n; C3[2] *= inv_n;
    C3[4] *= inv_n; C3[5] *= inv_n; C3[8] *= inv_n;
    C3[3] = C3[1]; C3[6] = C3[2]; C3[7] = C3[5];

    const double tr = C3[0] + C3[4] + C3[8];
    if (!(tr > 1e-12)) return;
    const double det_c3 = C3[0] * (C3[4] * C3[8] - C3[5] * C3[5])
                        - C3[1] * (C3[1] * C3[8] - C3[5] * C3[2])
                        + C3[2] * (C3[1] * C3[5] - C3[4] * C3[2]);
    if (det_c3 > 1e-3 * tr * tr * tr) return;

    Vec3 ev{};
    Mat3 U{};
    eigen_symmetric_3x3_fast(C3, ev, U);
    if (!(ev[2] > 1e-12 && ev[0] < 0.01 * ev[2])) return;

    const Vec3 n_plane{U[0], U[3], U[6]};
    size_t ref_cam = 0;
    for (size_t c = 1; c < n_cams; ++c) {
      if (active_cam_tags[c] > active_cam_tags[ref_cam]) ref_cam = c;
    }
    if (active_cam_tags[ref_cam] == 0) return;

    SmallVector<Vec3, 64> pts_ref;
    SmallVector<Vec2, 64> rays_ref;
    pts_ref.reserve(static_cast<size_t>(active_cam_tags[ref_cam]) * 4);
    rays_ref.reserve(static_cast<size_t>(active_cam_tags[ref_cam]) * 4);
    Vec3 centroid_ref{0.0, 0.0, 0.0};
    for (size_t i = 0; i < n_tags; ++i) {
      if (t_active && !t_active[i]) continue;
      if (matched_in[i].cam_idx != static_cast<uint16_t>(ref_cam)) continue;
      for (size_t k = 0; k < 4; ++k) {
        pts_ref.push_back(matched_in[i].field_pts[k]);
        rays_ref.push_back(matched_in[i].init_rays[k]);
        centroid_ref = vec3_add(centroid_ref, matched_in[i].field_pts[k]);
      }
    }
    centroid_ref = vec3_scale(centroid_ref, 1.0 / static_cast<double>(pts_ref.size()));

    const SE3 T_cf = cams[ref_cam].T_cam_robot.compose(primary.pose.inverse());
    const Vec3 c_cam = T_cf.transform_point(centroid_ref);
    const double c_norm = vec3_norm(c_cam);
    if (!(c_norm > 1e-6)) return;

    const Vec3 v_c = vec3_scale(c_cam, 1.0 / c_norm);
    Mat3 S_cam = mat3_identity();
    Mat3 S_pln = mat3_identity();
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        S_cam[a * 3 + b] -= 2.0 * v_c[a] * v_c[b];
        S_pln[a * 3 + b] -= 2.0 * n_plane[a] * n_plane[b];
      }
    }
    const Mat3 R_cf_mirror = mat3_mul(mat3_mul(S_cam, T_cf.R), S_pln);
    const Vec3 dphi = log_so3(mat3_mul(mat3_transpose(T_cf.R), R_cf_mirror));

    const std::array<double, 2> taus = {1.0, 0.5};
    for (double tau : taus) {
      const Mat3 R_seed_cf = (tau == 1.0)
                                 ? R_cf_mirror
                                 : mat3_mul(T_cf.R, exp_so3(vec3_scale(dphi, tau)));
      Vec3 t_seed_cf{0.0, 0.0, 0.0};
      if (!solve_optimal_translation(R_seed_cf, pts_ref.data(), rays_ref.data(),
                                     static_cast<int>(pts_ref.size()), t_seed_cf)) {
        continue;
      }
      if (!(t_seed_cf[2] > 1e-4)) continue;
      const SE3 T_fr_seed =
          SE3{R_seed_cf, t_seed_cf}.inverse().compose(cams[ref_cam].T_cam_robot);
      if (imu_rules_out_seed(T_fr_seed, primary.weighted_chi2)) continue;
      if (!is_cross_cam_competitive(T_fr_seed, f_active, primary.reproj_rms_px)) {
        if (n_cams >= 2) break;
        continue;
      }
      const auto r_alt = refine_robot_pose_lm(
          T_fr_seed, cams, common_model_tag, factors, rs_ptr, has_any_rs, f_active,
          imu, opts.max_lm_iters, opts.lm_tol, RobustLoss::None, 0.0);
      add_mode_from_lm(r_alt, 0.03, 0.02);
      if (result.modes.size() >= 2) break;
    }
  };

  auto try_secondary_modes = [&](const LmRefineResult& primary,
                                 const uint8_t* f_active,
                                 const uint8_t* t_active,
                                 std::span<const SE3> cand_seeds) noexcept {
    if (imu_tight_3axis) return;
    for (const auto& s : cand_seeds) {
      if (rotation_distance_rad(s.R, primary.pose.R) <= 0.05) continue;
      if (imu_rules_out_seed(s, primary.weighted_chi2)) continue;
      if (!is_cross_cam_competitive(s, f_active, primary.reproj_rms_px)) continue;
      const auto r_alt = refine_robot_pose_lm(
          s, cams, common_model_tag, factors, rs_ptr, has_any_rs, f_active,
          imu, opts.max_lm_iters, opts.lm_tol, RobustLoss::None, 0.0);
      add_mode_from_lm(r_alt, 0.03, 0.02);
      if (result.modes.size() >= 2) break;
    }
    if (result.modes.size() < 2) {
      try_coplanar_mirror_mode(primary, f_active, t_active);
    }
  };

  // ==========================================================================
  // Special Fast Path A: Single Matched Tag (e.g. 1-tag IMU MAP)
  // ==========================================================================
  if (n_tags == 1) {
    SmallVector<SE3, 4> s1_seeds;
    SE3 T_imu{};
    if (build_imu_seed(T_imu)) s1_seeds.push_back(T_imu);

    const auto& mo = matched_in[0];
    const IppeResult ippe = solve_ippe_square(mo.init_rays, mo.tag_size_m);
    if (ippe.valid) {
      for (const SE3& T_ct : {ippe.T1, ippe.T2}) {
        if (!(T_ct.t[2] > 1e-4)) continue;
        s1_seeds.push_back(mo.T_field_tag.compose(T_ct.inverse()).compose(cams[mo.cam_idx].T_cam_robot));
      }
    }
    if (s1_seeds.empty()) return result;

    struct Ranked1 {
      SE3 T;
      double score = 0.0;
    };
    SmallVector<Ranked1, 4> ranked1;
    for (const auto& s : s1_seeds) {
      const double sc = score_robot_pose_msac(s, cams, factors, rs_ptr, has_any_rs, imu, msac_cap);
      bool dup = false;
      for (auto& ex : ranked1) {
        if (rotation_distance_rad(ex.T.R, s.R) < 0.05 &&
            translation_distance_sq(ex.T.t, s.t) < 2.5e-3) {
          if (sc < ex.score) {
            ex.T = s;
            ex.score = sc;
          }
          dup = true;
          break;
        }
      }
      if (!dup) ranked1.push_back(Ranked1{s, sc});
    }
    std::sort(ranked1.begin(), ranked1.end(),
              [](const Ranked1& a, const Ranked1& b) { return a.score < b.score; });

    result.modes.reserve(2);
    const auto r0 = refine_robot_pose_lm(
        ranked1[0].T, cams, common_model_tag, factors, rs_ptr, has_any_rs, nullptr,
        imu, opts.max_lm_iters, opts.lm_tol, RobustLoss::None, 0.0);
    if (!r0.valid) return result;
    add_mode_from_lm(r0, 0.03, 0.02);

    // Refine secondary seeds unless the IMU rotation prior alone rules them out
    // (excludes unrefined visual MSAC error so large robust_delta or small corner sigma
    // never drops a genuinely competing planar mode when IMU is weak or absent).
    for (size_t i = 1; i < ranked1.size(); ++i) {
      if (find_matching_mode(result.modes, ranked1[i].T, 0.05, 0.05) >= 0) {
        continue;
      }
      if (imu_rules_out_seed(ranked1[i].T, r0.weighted_chi2)) {
        continue;
      }
      const auto ri = refine_robot_pose_lm(
          ranked1[i].T, cams, common_model_tag, factors, rs_ptr, has_any_rs, nullptr,
          imu, opts.max_lm_iters, opts.lm_tol, RobustLoss::None, 0.0);
      add_mode_from_lm(ri, 0.03, 0.02);
    }

    if (result.modes.empty()) return result;
    result.inlier_tags = 1;
    result.rejected_tags = 0;
    result.recompute_mixture(opts.bimodal_temperature);
    return result;
  }

  // ==========================================================================
  // Fast Path B: Multi-Tag / Multi-Camera Clean-Inlier Fast Path
  //   Tries 1 cheap seed (linear T_imu when IMU is 3-axis tight, OR single best-camera
  //   SQPnP, OR tag-0 IPPE) and refines ONCE with Huber. If ALL tags across ALL cameras
  //   are clean inliers, skips extra SQPnPs, IPPEs, MSAC sweeps, and Cauchy passes,
  //   while still checking distinct/coplanar secondary modes whenever !imu_tight_3axis.
  // ==========================================================================
  SE3 T_fast{};
  bool has_fast_seed = false;
  int fast_sqpnp_cam = -1;
  bool fast_ippe_tag0 = false;
  SmallVector<SE3, 32> seeds;

  if (imu_tight_3axis && build_imu_seed(T_fast)) {
    has_fast_seed = true;
    seeds.push_back(T_fast);
  } else {
    double best_sc = std::numeric_limits<double>::infinity();
    auto consider_fast_seed = [&](const SE3& T_cand, bool score_now) noexcept {
      seeds.push_back(T_cand);
      if (!score_now) {
        T_fast = T_cand;
        has_fast_seed = true;
        return;
      }
      const double sc = (n_cams >= 2)
                            ? score_robot_pose_coarse(T_cand, cams, factors, rs_ptr, has_any_rs, imu)
                            : score_robot_pose_msac(T_cand, cams, factors, rs_ptr, has_any_rs, imu, msac_cap);
      if (sc < best_sc) {
        best_sc = sc;
        T_fast = T_cand;
        has_fast_seed = true;
      }
    };

    if (imu.active) {
      SE3 T_imu{};
      if (build_imu_seed(T_imu)) {
        consider_fast_seed(T_imu, true);
      }
    }

    // Pick camera with most tags (if >= 2, run just ONE SQPnP on it!).
    int best_cam = -1;
    int best_cnt = 1;
    for (size_t c = 0; c < n_cams; ++c) {
      if (cam_tag_counts[c] > best_cnt) {
        best_cnt = cam_tag_counts[c];
        best_cam = static_cast<int>(c);
      }
    }
    if (best_cam >= 0) {
      fast_sqpnp_cam = best_cam;
      SmallVector<Vec3, 64> pts_c;
      SmallVector<Vec2, 64> rays_c;
      pts_c.reserve(static_cast<size_t>(best_cnt) * 4);
      rays_c.reserve(static_cast<size_t>(best_cnt) * 4);
      for (size_t i = 0; i < n_tags; ++i) {
        if (matched_in[i].cam_idx != static_cast<uint16_t>(best_cam)) continue;
        for (size_t k = 0; k < 4; ++k) {
          pts_c.push_back(matched_in[i].field_pts[k]);
          rays_c.push_back(matched_in[i].init_rays[k]);
        }
      }
      const SqpnpResult sq = solve_sqpnp(pts_c.span(), rays_c.span());
      if (sq.valid) {
        const SE3& T_cr = cams[static_cast<size_t>(best_cam)].T_cam_robot;
        const bool need_score = (sq.candidates.size() > 1) || !seeds.empty();
        for (const auto& T_cf : sq.candidates) {
          consider_fast_seed(T_cf.inverse().compose(T_cr), need_score);
        }
      }
    } else {
      // Every camera sees 1 tag (e.g. 4-camera 4-tag rig): IPPE on tag 0 + cross-cam coarse!
      fast_ippe_tag0 = true;
      const auto& mo = matched_in[0];
      const IppeResult ippe = solve_ippe_square(mo.init_rays, mo.tag_size_m);
      if (ippe.valid) {
        for (const SE3& T_ct : {ippe.T1, ippe.T2}) {
          if (!(T_ct.t[2] > 1e-4)) continue;
          const SE3 T_cand =
              mo.T_field_tag.compose(T_ct.inverse()).compose(cams[mo.cam_idx].T_cam_robot);
          consider_fast_seed(T_cand, true);
        }
      }
    }
  }

  if (has_fast_seed) {
    const auto r0 = refine_robot_pose_lm(
        T_fast, cams, common_model_tag, factors, rs_ptr, has_any_rs, nullptr,
        imu, opts.max_lm_iters, opts.lm_tol, opts.robust_loss, opts.robust_delta);
    if (r0.valid) {
      int wt = -1, inl = 0;
      double wc = 0.0;
      eval_tag_stats(r0.pose, nullptr, wt, wc, inl);
      if (wc <= opts.outlier_tag_chi2_threshold) {
        LmRefineResult primary = r0;
        if (r0.any_downweighted) {
          const auto r_ml = refine_robot_pose_lm(
              r0.pose, cams, common_model_tag, factors, rs_ptr, has_any_rs, nullptr,
              imu, opts.max_lm_iters, opts.lm_tol, RobustLoss::None, 0.0);
          if (r_ml.valid) primary = r_ml;
        }
        result.modes.reserve(imu_tight_3axis ? 1 : 2);
        add_mode_from_lm(primary, 0.03, 0.02);
        if (!result.modes.empty()) {
          try_secondary_modes(primary, nullptr, nullptr, seeds.span());
          result.inlier_tags = static_cast<int>(n_tags);
          result.rejected_tags = 0;
          result.recompute_mixture(opts.bimodal_temperature);
          return result;
        }
      } else {
        // Fast single-outlier recovery when n_tags >= 6: refine r0 with Cauchy; if >= n_tags - 1
        // tags are clean inliers, drop the outlier and polish directly (skips 3x SQPnP + 5x Cauchy!).
        if (opts.enable_outlier_rejection && opts.robust_loss != RobustLoss::None && n_tags >= 6) {
          const auto rc = refine_robot_pose_lm(
              r0.pose, cams, common_model_tag, factors, rs_ptr, has_any_rs, nullptr,
              imu, opts.max_lm_iters, opts.lm_tol, RobustLoss::Cauchy, opts.robust_delta);
          if (rc.valid) {
            int cwt = -1, cinl = 0;
            double cwc = 0.0;
            eval_tag_stats(rc.pose, nullptr, cwt, cwc, cinl);
            if (cwt >= 0 && cinl == static_cast<int>(n_tags) - 1) {
              SmallVector<uint8_t, 16> t_mask;
              SmallVector<uint8_t, 64> f_mask;
              t_mask.resize(n_tags, 1);
              f_mask.resize(n_factors, 1);
              t_mask[static_cast<size_t>(cwt)] = 0;
              const size_t base = static_cast<size_t>(matched_in[static_cast<size_t>(cwt)].first_factor_idx);
              for (size_t c = 0; c < 4; ++c) f_mask[base + c] = 0;
              const auto r_ml = refine_robot_pose_lm(
                  rc.pose, cams, common_model_tag, factors, rs_ptr, has_any_rs, f_mask.data(),
                  imu, opts.max_lm_iters, opts.lm_tol, RobustLoss::None, 0.0);
              if (r_ml.valid) {
                result.modes.reserve(imu_tight_3axis ? 1 : 2);
                add_mode_from_lm(r_ml, 0.03, 0.02);
                if (!result.modes.empty()) {
                  try_secondary_modes(r_ml, f_mask.data(), t_mask.data(), seeds.span());
                  result.inlier_tags = static_cast<int>(n_tags) - 1;
                  result.rejected_tags = 1;
                  result.recompute_mixture(opts.bimodal_temperature);
                  return result;
                }
              }
            }
            seeds.push_back(rc.pose);
          }
        }
        // Keep Huber-refined pose as a strong near-consensus seed for Cauchy outlier screening!
        seeds.push_back(r0.pose);
      }
    }
  }

  // ==========================================================================
  // Full Robust Fallback Path (outliers present or fast seed did not explain all tags)
  // ==========================================================================
  for (size_t i = 0; i < n_tags; ++i) {
    if (fast_ippe_tag0 && i == 0) continue;
    const auto& mo = matched_in[i];
    const IppeResult ippe = solve_ippe_square(mo.init_rays, mo.tag_size_m);
    if (ippe.valid) {
      const SE3& T_cr = cams[mo.cam_idx].T_cam_robot;
      for (const SE3& T_ct : {ippe.T1, ippe.T2}) {
        if (!(T_ct.t[2] > 1e-4)) continue;
        seeds.push_back(mo.T_field_tag.compose(T_ct.inverse()).compose(T_cr));
      }
    }
  }

  for (size_t c = 0; c < n_cams; ++c) {
    if (static_cast<int>(c) == fast_sqpnp_cam || cam_tag_counts[c] < 2) continue;
    SmallVector<Vec3, 64> pts_c;
    SmallVector<Vec2, 64> rays_c;
    pts_c.reserve(static_cast<size_t>(cam_tag_counts[c]) * 4);
    rays_c.reserve(static_cast<size_t>(cam_tag_counts[c]) * 4);
    for (size_t i = 0; i < n_tags; ++i) {
      if (matched_in[i].cam_idx != static_cast<uint16_t>(c)) continue;
      for (size_t k = 0; k < 4; ++k) {
        pts_c.push_back(matched_in[i].field_pts[k]);
        rays_c.push_back(matched_in[i].init_rays[k]);
      }
    }
    const SqpnpResult sq = solve_sqpnp(pts_c.span(), rays_c.span());
    if (sq.valid) {
      const SE3& T_cr = cams[c].T_cam_robot;
      for (const auto& T_cf : sq.candidates) {
        seeds.push_back(T_cf.inverse().compose(T_cr));
      }
    }
  }

  if (seeds.empty()) return result;

  struct RankedSeed {
    SE3 T;
    double score = 0.0;
  };
  SmallVector<RankedSeed, 32> ranked;
  for (const auto& s : seeds) {
    const double sc = score_robot_pose_coarse(s, cams, factors, rs_ptr, has_any_rs, imu);
    bool dup = false;
    for (auto& ex : ranked) {
      if (rotation_distance_rad(ex.T.R, s.R) < 0.05 &&
          translation_distance_sq(ex.T.t, s.t) < 2.5e-3) {
        if (sc < ex.score) {
          ex.T = s;
          ex.score = sc;
        }
        dup = true;
        break;
      }
    }
    if (!dup) ranked.push_back(RankedSeed{s, sc});
  }
  if (ranked.empty()) return result;

  std::sort(ranked.begin(), ranked.end(),
            [](const RankedSeed& a, const RankedSeed& b) { return a.score < b.score; });

  const RobustLoss active_loss = opts.robust_loss;
  const RobustLoss screen_loss =
      (opts.enable_outlier_rejection && active_loss != RobustLoss::None)
          ? RobustLoss::Cauchy
          : active_loss;

  const size_t max_refine = std::min<size_t>(ranked.size(), 6);
  LmRefineResult best_irls;
  double best_msac = std::numeric_limits<double>::infinity();
  SmallVector<SE3, 6> refined_seeds;
  bool found_all_inliers = false;
  SE3 all_inliers_pose{};
  bool checked_distinct_secondary = false;

  for (size_t i = 0; i < max_refine; ++i) {
    if (found_all_inliers) {
      if (rotation_distance_rad(ranked[i].T.R, all_inliers_pose.R) <= 0.05) continue;
      if (imu_rules_out_seed(ranked[i].T, best_irls.weighted_chi2)) continue;
      if (!is_cross_cam_competitive(ranked[i].T, nullptr, best_irls.reproj_rms_px)) continue;
      checked_distinct_secondary = true;
    }
    const auto r = refine_robot_pose_lm(
        ranked[i].T, cams, common_model_tag, factors, rs_ptr, has_any_rs, nullptr,
        imu, opts.max_lm_iters, opts.lm_tol, screen_loss, opts.robust_delta);
    if (!r.valid) continue;
    refined_seeds.push_back(r.pose);
    const double sc = (active_loss == RobustLoss::None)
                          ? r.weighted_chi2
                          : score_robot_pose_msac(
                                r.pose, cams, factors, rs_ptr, has_any_rs, imu, msac_cap);
    if (sc < best_msac) {
      best_msac = sc;
      best_irls = r;
    }
    if (checked_distinct_secondary) break;
    // Early stop once all tags are inliers (immediately if IMU is 3-axis tight;
    // otherwise keep scanning only for a distinct competing secondary mode).
    if (!found_all_inliers && opts.enable_outlier_rejection) {
      int wt = -1, inl = 0;
      double wc = 0.0;
      eval_tag_stats(r.pose, nullptr, wt, wc, inl);
      if (inl == static_cast<int>(n_tags)) {
        if (imu_tight_3axis) break;
        found_all_inliers = true;
        all_inliers_pose = r.pose;
      }
    }
  }
  if (!best_irls.valid) return result;

  // Cross-camera per-tag chi^2 outlier gating & iterative worst-tag drop.
  SmallVector<uint8_t, 16> tag_active;
  SmallVector<uint8_t, 64> factor_active;
  tag_active.resize(n_tags, 1);
  factor_active.resize(n_factors, 1);
  int active_tag_count = static_cast<int>(n_tags);
  SE3 current_best = best_irls.pose;

  if (opts.enable_outlier_rejection) {
    while (active_tag_count >= 2) {
      int worst_tag = -1, inl = 0;
      double worst_chi2 = 0.0;
      eval_tag_stats(current_best, tag_active.data(), worst_tag, worst_chi2, inl);
      if (worst_tag < 0 || worst_chi2 <= opts.outlier_tag_chi2_threshold) break;

      tag_active[static_cast<size_t>(worst_tag)] = 0;
      const size_t base = static_cast<size_t>(matched_in[static_cast<size_t>(worst_tag)].first_factor_idx);
      for (size_t c = 0; c < 4; ++c) factor_active[base + c] = 0;
      --active_tag_count;

      int next_wt = -1, next_inl = 0;
      double next_wc = 0.0;
      eval_tag_stats(current_best, tag_active.data(), next_wt, next_wc, next_inl);
      if (next_wc <= opts.outlier_tag_chi2_threshold) break;

      const auto r = refine_robot_pose_lm(
          current_best, cams, common_model_tag, factors, rs_ptr, has_any_rs, factor_active.data(),
          imu, opts.max_lm_iters, opts.lm_tol, screen_loss, opts.robust_delta);
      if (r.valid) current_best = r.pose;
    }
  }

  // Final pure-inlier MAP refinement for primary + distinct secondary modes.
  result.modes.reserve(2);
  const auto r_primary = refine_robot_pose_lm(
      current_best, cams, common_model_tag, factors, rs_ptr, has_any_rs, factor_active.data(),
      imu, opts.max_lm_iters, opts.lm_tol, RobustLoss::None, 0.0);
  add_mode_from_lm(r_primary, 0.03, 0.02);

  for (const auto& s : refined_seeds) {
    if (rotation_distance_rad(s.R, current_best.R) < 0.05 &&
        translation_distance_sq(s.t, current_best.t) < 9e-4) {
      continue;
    }
    const auto r_alt = refine_robot_pose_lm(
        s, cams, common_model_tag, factors, rs_ptr, has_any_rs, factor_active.data(),
        imu, opts.max_lm_iters, opts.lm_tol, RobustLoss::None, 0.0);
    add_mode_from_lm(r_alt, 0.03, 0.02);
  }
  if (!imu_tight_3axis && result.modes.size() < 2 && active_tag_count >= 2 && r_primary.valid) {
    try_coplanar_mirror_mode(r_primary, factor_active.data(), tag_active.data());
  }

  if (result.modes.empty()) return result;
  result.inlier_tags = active_tag_count;
  result.rejected_tags = static_cast<int>(n_tags) - active_tag_count;
  result.recompute_mixture(opts.bimodal_temperature);
  return result;
}

}  // namespace

// ============================================================================
// Top-Level Solver 3: IMU / Gravity / Heading-Constrained MAP Pose Solver
// ============================================================================

PoseWithCovariance solve_with_imu_prior(const std::vector<TagObservation>& observations,
                                        const TagFieldLayout& layout,
                                        const CameraModel& camera,
                                        const SE3& T_robot_cam,
                                        const ImuPrior& imu_prior,
                                        const MultiTagPoseOptions& opts) {
  if (observations.empty() || layout.empty()) return {};

  // Direct zero-alloc entry into solve_multi_camera_core (no temp CameraRig!).
  const CameraSlot cam_slot{&camera, T_robot_cam.inverse()};
  const std::array<CameraSlot, 1> cams{cam_slot};

  SmallVector<MatchedRigObs, 16> matched;
  SmallVector<CornerFactor, 64> factors;
  SmallVector<CornerRsData, 64> rs_data;
  matched.reserve(observations.size());
  factors.reserve(observations.size() * 4);

  const bool rs_possible = opts.rolling_shutter.active && camera.readout_time_s != 0.0;
  if (rs_possible) rs_data.reserve(observations.size() * 4);
  bool has_any_rs = false;
  double avg_timestamp = 0.0;

  for (const auto& obs : observations) {
    const TagFieldEntry* tag = layout.find(obs.tag_id);
    if (!tag) continue;

    MatchedRigObs mo;
    mo.obs = &obs;
    mo.T_field_tag = tag->T_field_tag;
    mo.tag_size_m = (tag->tag_size_m > 1e-6) ? tag->tag_size_m : obs.tag_size_m;
    mo.cam_idx = 0;
    mo.first_factor_idx = static_cast<int>(factors.size());

    const auto local_corners = tag_object_corners(mo.tag_size_m);
    const uint16_t tag_idx = static_cast<uint16_t>(matched.size());

    for (size_t c = 0; c < 4; ++c) {
      const Vec3 p_field = mo.T_field_tag.transform_point(local_corners[c]);
      const double u = obs.corners[c][0];
      const double v = obs.corners[c][1];
      Vec2 ray_2d{};
      bool rs_c = false;
      if (rs_possible) {
        CornerRsData rsd{};
        rs_c = compute_rs_and_deskew_ray(opts.rolling_shutter, camera, u, v, rsd, ray_2d);
        if (rs_c) has_any_rs = true;
        rs_data.push_back(rsd);
      } else {
        const Vec3 ray = camera.unproject(u, v);
        ray_2d = {ray[0], ray[1]};
      }
      mo.field_pts[c] = p_field;
      mo.init_rays[c] = ray_2d;

      CornerFactor f;
      f.p_obj = p_field;
      f.u_obs = u;
      f.v_obs = v;
      f.info_2x2 = invert_cov_2x2(obs.effective_corner_cov(static_cast<int>(c)));
      f.cam_idx = 0;
      f.tag_index = tag_idx;
      f.has_rs = rs_c ? 1u : 0u;
      factors.push_back(f);
    }
    avg_timestamp += obs.timestamp_s;
    matched.push_back(mo);
  }

  if (matched.empty()) return {};
  avg_timestamp /= static_cast<double>(matched.size());

  MultiCameraOptions mopts;
  mopts.max_lm_iters = opts.max_lm_iters;
  mopts.lm_tol = opts.lm_tol;
  mopts.robust_loss = opts.robust_loss;
  mopts.robust_delta = opts.robust_delta;
  mopts.enable_outlier_rejection = opts.enable_outlier_rejection;
  mopts.outlier_tag_chi2_threshold = opts.outlier_tag_chi2_threshold;
  mopts.correlation_slack = opts.correlation_slack;
  mopts.bimodal_temperature = opts.bimodal_temperature;
  mopts.imu_prior = imu_prior;

  return solve_multi_camera_core(
      matched.span(), cams, factors.span(),
      has_any_rs ? rs_data.data() : nullptr, has_any_rs,
      avg_timestamp, mopts);
}

PoseWithCovariance solve_with_imu_prior(const TagObservation& obs,
                                        const SE3& T_field_tag,
                                        const CameraModel& camera,
                                        const SE3& T_robot_cam,
                                        const ImuPrior& imu_prior,
                                        const MultiTagPoseOptions& opts) {
  // Direct zero-alloc 1-tag stack path (zero temporary TagFieldLayout/CameraRig/vector!).
  const CameraSlot cam_slot{&camera, T_robot_cam.inverse()};
  const std::array<CameraSlot, 1> cams{cam_slot};

  MatchedRigObs mo;
  mo.obs = &obs;
  mo.T_field_tag = T_field_tag;
  mo.tag_size_m = obs.tag_size_m;
  mo.cam_idx = 0;
  mo.first_factor_idx = 0;

  const auto local_corners = tag_object_corners(mo.tag_size_m);
  std::array<CornerFactor, 4> factors{};
  std::array<CornerRsData, 4> rs_data{};
  const bool rs_possible = opts.rolling_shutter.active && camera.readout_time_s != 0.0;
  bool has_any_rs = false;

  for (size_t c = 0; c < 4; ++c) {
    const Vec3 p_field = T_field_tag.transform_point(local_corners[c]);
    const double u = obs.corners[c][0];
    const double v = obs.corners[c][1];
    Vec2 ray_2d{};
    bool rs_c = false;
    if (rs_possible) {
      rs_c = compute_rs_and_deskew_ray(opts.rolling_shutter, camera, u, v, rs_data[c], ray_2d);
      if (rs_c) has_any_rs = true;
    } else {
      const Vec3 ray = camera.unproject(u, v);
      ray_2d = {ray[0], ray[1]};
    }
    mo.field_pts[c] = p_field;
    mo.init_rays[c] = ray_2d;

    CornerFactor& f = factors[c];
    f.p_obj = p_field;
    f.u_obs = u;
    f.v_obs = v;
    f.info_2x2 = invert_cov_2x2(obs.effective_corner_cov(static_cast<int>(c)));
    f.cam_idx = 0;
    f.tag_index = 0;
    f.has_rs = rs_c ? 1u : 0u;
  }

  const std::array<MatchedRigObs, 1> matched_arr{mo};

  MultiCameraOptions mopts;
  mopts.max_lm_iters = opts.max_lm_iters;
  mopts.lm_tol = opts.lm_tol;
  mopts.robust_loss = opts.robust_loss;
  mopts.robust_delta = opts.robust_delta;
  mopts.enable_outlier_rejection = opts.enable_outlier_rejection;
  mopts.outlier_tag_chi2_threshold = opts.outlier_tag_chi2_threshold;
  mopts.correlation_slack = opts.correlation_slack;
  mopts.bimodal_temperature = opts.bimodal_temperature;
  mopts.imu_prior = imu_prior;

  return solve_multi_camera_core(
      matched_arr, cams, factors,
      has_any_rs ? rs_data.data() : nullptr, has_any_rs,
      obs.timestamp_s, mopts);
}

// ============================================================================
// Top-Level Solver 4: Generalized Multi-Camera Rig Solver (+ Optional IMU Prior)
// ============================================================================

PoseWithCovariance solve_multi_camera(const std::vector<TagObservation>& observations,
                                      const TagFieldLayout& layout,
                                      const CameraRig& rig,
                                      const MultiCameraOptions& opts) {
  if (observations.empty() || layout.empty() || rig.empty()) return {};

  SmallVector<int32_t, 8> cam_ids;
  SmallVector<CameraSlot, 8> cams;
  SmallVector<const CameraRigEntry*, 8> cam_entries;
  SmallVector<MatchedRigObs, 16> matched;
  SmallVector<CornerFactor, 64> factors;
  SmallVector<CornerRsData, 64> rs_data;

  matched.reserve(observations.size());
  factors.reserve(observations.size() * 4);

  bool rs_allocated = false;
  bool has_any_rs = false;
  double avg_timestamp = 0.0;

  for (const auto& obs : observations) {
    const TagFieldEntry* tag = layout.find(obs.tag_id);
    if (!tag) continue;

    // Map camera_id -> dense compact cam_idx in O(num_active_cams) on stack.
    uint16_t cam_idx = 0;
    const CameraRigEntry* cam_entry = nullptr;
    bool found_cam = false;
    for (size_t i = 0; i < cam_ids.size(); ++i) {
      if (cam_ids[i] == obs.camera_id) {
        cam_idx = static_cast<uint16_t>(i);
        cam_entry = cam_entries[i];
        found_cam = true;
        break;
      }
    }
    if (!found_cam) {
      cam_entry = rig.find(obs.camera_id);
      if (!cam_entry) continue;
      cam_idx = static_cast<uint16_t>(cams.size());
      cam_ids.push_back(obs.camera_id);
      cam_entries.push_back(cam_entry);
      cams.push_back(CameraSlot{&cam_entry->camera, cam_entry->T_robot_cam.inverse()});
    }

    MatchedRigObs mo;
    mo.obs = &obs;
    mo.T_field_tag = tag->T_field_tag;
    mo.tag_size_m = (tag->tag_size_m > 1e-6) ? tag->tag_size_m : obs.tag_size_m;
    mo.cam_idx = cam_idx;
    mo.first_factor_idx = static_cast<int>(factors.size());

    const auto local_corners = tag_object_corners(mo.tag_size_m);
    const uint16_t tag_idx = static_cast<uint16_t>(matched.size());
    const bool rs_possible =
        cam_entry->rolling_shutter.active && cam_entry->camera.readout_time_s != 0.0;

    if (rs_possible && !rs_allocated) {
      rs_data.resize(factors.size());
      rs_allocated = true;
    }

    for (size_t c = 0; c < 4; ++c) {
      const Vec3 p_field = mo.T_field_tag.transform_point(local_corners[c]);
      const double u = obs.corners[c][0];
      const double v = obs.corners[c][1];
      Vec2 ray_2d{};
      bool rs_c = false;
      if (rs_possible) {
        CornerRsData rsd{};
        rs_c = compute_rs_and_deskew_ray(
            cam_entry->rolling_shutter, cam_entry->camera, u, v, rsd, ray_2d);
        if (rs_c) has_any_rs = true;
        rs_data.push_back(rsd);
      } else {
        const Vec3 ray = cam_entry->camera.unproject(u, v);
        ray_2d = {ray[0], ray[1]};
        if (rs_allocated) rs_data.push_back(CornerRsData{});
      }

      mo.field_pts[c] = p_field;
      mo.init_rays[c] = ray_2d;

      CornerFactor f;
      f.p_obj = p_field;
      f.u_obs = u;
      f.v_obs = v;
      f.info_2x2 = invert_cov_2x2(obs.effective_corner_cov(static_cast<int>(c)));
      f.cam_idx = cam_idx;
      f.tag_index = tag_idx;
      f.has_rs = rs_c ? 1u : 0u;
      factors.push_back(f);
    }

    avg_timestamp += obs.timestamp_s;
    matched.push_back(mo);
  }

  if (matched.empty()) return {};
  avg_timestamp /= static_cast<double>(matched.size());

  return solve_multi_camera_core(
      matched.span(), cams.span(), factors.span(),
      has_any_rs ? rs_data.data() : nullptr, has_any_rs,
      avg_timestamp, opts);
}

}  // namespace gpu_apriltags
