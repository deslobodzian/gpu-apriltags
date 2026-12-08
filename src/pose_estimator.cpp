#include "gpu_apriltags/pose.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

namespace gpu_apriltags {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;

// ============================================================================
// Internal Generic Symmetric Jacobi Eigensolver & Cholesky Solver
// ============================================================================

template <int N>
bool jacobi_eigen_symmetric_impl(const std::array<double, N * N>& A_in,
                                 std::array<double, N>& evals,
                                 std::array<double, N * N>& evecs) noexcept {
  std::array<double, N * N> A = A_in;
  // Symmetrize input for numerical hygiene.
  for (int i = 0; i < N; ++i) {
    for (int j = i + 1; j < N; ++j) {
      const double avg = 0.5 * (A[i * N + j] + A[j * N + i]);
      A[i * N + j] = avg;
      A[j * N + i] = avg;
    }
  }

  // Initialize eigenvectors to identity.
  for (int i = 0; i < N * N; ++i) evecs[i] = 0.0;
  for (int i = 0; i < N; ++i) evecs[i * N + i] = 1.0;

  double scale = 0.0;
  for (int i = 0; i < N; ++i) {
    scale = std::max(scale, std::abs(A[i * N + i]));
  }
  for (int i = 0; i < N; ++i) {
    for (int j = i + 1; j < N; ++j) {
      scale = std::max(scale, std::abs(A[i * N + j]));
    }
  }
  const double tol = std::max(scale, 1.0) * 1e-14;

  constexpr int kMaxSweeps = 40;
  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    double max_off = 0.0;
    for (int p = 0; p < N; ++p) {
      for (int q = p + 1; q < N; ++q) {
        max_off = std::max(max_off, std::abs(A[p * N + q]));
      }
    }
    if (max_off <= tol) break;

    for (int p = 0; p < N; ++p) {
      for (int q = p + 1; q < N; ++q) {
        const double apq = A[p * N + q];
        if (std::abs(apq) <= tol * 0.1) continue;

        const double app = A[p * N + p];
        const double aqq = A[q * N + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
                             ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                             : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        // Update A = G^T A G
        A[p * N + p] = app - t * apq;
        A[q * N + q] = aqq + t * apq;
        A[p * N + q] = 0.0;
        A[q * N + p] = 0.0;

        for (int k = 0; k < N; ++k) {
          if (k == p || k == q) continue;
          const double akp = A[k * N + p];
          const double akq = A[k * N + q];
          const double nkp = c * akp - s * akq;
          const double nkq = s * akp + c * akq;
          A[k * N + p] = nkp;
          A[p * N + k] = nkp;
          A[k * N + q] = nkq;
          A[q * N + k] = nkq;
        }

        // Update eigenvectors V = V G
        for (int k = 0; k < N; ++k) {
          const double vkp = evecs[k * N + p];
          const double vkq = evecs[k * N + q];
          evecs[k * N + p] = c * vkp - s * vkq;
          evecs[k * N + q] = s * vkp + c * vkq;
        }
      }
    }
  }

  for (int i = 0; i < N; ++i) {
    evals[i] = A[i * N + i];
  }

  // Sort eigenvalues ascending and permute eigenvector columns identically.
  for (int i = 0; i < N - 1; ++i) {
    int min_idx = i;
    for (int j = i + 1; j < N; ++j) {
      if (evals[j] < evals[min_idx]) min_idx = j;
    }
    if (min_idx != i) {
      std::swap(evals[i], evals[min_idx]);
      for (int row = 0; row < N; ++row) {
        std::swap(evecs[row * N + i], evecs[row * N + min_idx]);
      }
    }
  }
  return true;
}

template <int N>
bool cholesky_solve_impl(const std::array<double, N * N>& A,
                         const std::array<double, N>& b,
                         std::array<double, N>& x) noexcept {
  std::array<double, N * N> L{};
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j <= i; ++j) {
      double sum = A[i * N + j];
      for (int k = 0; k < j; ++k) {
        sum -= L[i * N + k] * L[j * N + k];
      }
      if (i == j) {
        if (!(sum > 1e-18)) return false;
        L[i * N + i] = std::sqrt(sum);
      } else {
        L[i * N + j] = sum / L[j * N + j];
      }
    }
  }
  std::array<double, N> y{};
  for (int i = 0; i < N; ++i) {
    double sum = b[i];
    for (int k = 0; k < i; ++k) sum -= L[i * N + k] * y[k];
    y[i] = sum / L[i * N + i];
  }
  for (int i = N - 1; i >= 0; --i) {
    double sum = y[i];
    for (int k = i + 1; k < N; ++k) sum -= L[k * N + i] * x[k];
    x[i] = sum / L[i * N + i];
  }
  return true;
}

// Partial-pivoted Gaussian elimination for small 8x8 linear system (homography).
bool solve_linear_8x8(std::array<double, 64> A,
                      std::array<double, 8> b,
                      std::array<double, 8>& x) noexcept {
  for (int col = 0; col < 8; ++col) {
    int pivot = col;
    double best = std::abs(A[col * 8 + col]);
    for (int row = col + 1; row < 8; ++row) {
      const double v = std::abs(A[row * 8 + col]);
      if (v > best) {
        best = v;
        pivot = row;
      }
    }
    if (best < 1e-15) return false;
    if (pivot != col) {
      for (int j = col; j < 8; ++j) {
        std::swap(A[col * 8 + j], A[pivot * 8 + j]);
      }
      std::swap(b[col], b[pivot]);
    }
    const double inv_diag = 1.0 / A[col * 8 + col];
    for (int row = col + 1; row < 8; ++row) {
      const double factor = A[row * 8 + col] * inv_diag;
      for (int j = col + 1; j < 8; ++j) {
        A[row * 8 + j] -= factor * A[col * 8 + j];
      }
      b[row] -= factor * b[col];
    }
  }
  for (int row = 7; row >= 0; --row) {
    double sum = b[row];
    for (int j = row + 1; j < 8; ++j) {
      sum -= A[row * 8 + j] * x[j];
    }
    x[row] = sum / A[row * 8 + row];
  }
  return true;
}

// Invert a 2x2 symmetric corner covariance [sxx, sxy, syy] into [wxx, wxy, wyy].
std::array<double, 3> invert_cov_2x2(const std::array<double, 3>& cov) noexcept {
  const double sxx = std::max(cov[0], 1e-8);
  const double syy = std::max(cov[2], 1e-8);
  // Clamp off-diagonal so correlation |rho| <= 0.999
  const double max_sxy = 0.999 * std::sqrt(sxx * syy);
  const double sxy = std::clamp(cov[1], -max_sxy, max_sxy);
  const double det = sxx * syy - sxy * sxy;
  const double inv_det = 1.0 / std::max(det, 1e-16);
  return {syy * inv_det, -sxy * inv_det, sxx * inv_det};
}

// Evaluate robust loss rho(s) and IRLS weight w = d(rho)/ds for whitened s = r^T W r.
inline void eval_robust_loss(double s, RobustLoss loss, double delta,
                             double& rho, double& w) noexcept {
  if (loss == RobustLoss::None || delta <= 0.0) {
    rho = s;
    w = 1.0;
    return;
  }
  const double d2 = delta * delta;
  if (loss == RobustLoss::Huber) {
    if (s <= d2) {
      rho = s;
      w = 1.0;
    } else {
      const double d = std::sqrt(s);
      rho = 2.0 * delta * d - d2;
      w = delta / d;
    }
    return;
  }
  // Cauchy
  const double denom = 1.0 + s / d2;
  rho = d2 * std::log(denom);
  w = 1.0 / denom;
}

// Rotation angle (radians) between two rotation matrices.
double rotation_distance_rad(const Mat3& R1, const Mat3& R2) noexcept {
  const Mat3 dR = mat3_mul(mat3_transpose(R1), R2);
  return vec3_norm(log_so3(dR));
}

// Euclidean translation distance (meters).
double translation_distance_m(const Vec3& t1, const Vec3& t2) noexcept {
  return vec3_norm(vec3_sub(t1, t2));
}

// Wrap angle to (-pi, pi].
double wrap_angle_pi(double a) noexcept {
  while (a > kPi) a -= 2.0 * kPi;
  while (a <= -kPi) a += 2.0 * kPi;
  return a;
}

// ============================================================================
// IPPE-Square (Collins & Bartoli, IJCV 2014) Clean-Room Implementation
// ============================================================================

struct IppeResult {
  bool valid = false;
  SE3 T1;
  SE3 T2;
};

// Solve optimal translation t for fixed rotation R from 2D-3D correspondences
// in normalized image coordinates (x_i, y_i) and 3D points p_i.
bool solve_optimal_translation(const Mat3& R,
                               const Vec3* pts_3d,
                               const Vec2* rays_2d,
                               int count,
                               Vec3& t_out) noexcept {
  Mat3 M = mat3_zero();
  Vec3 rhs{0.0, 0.0, 0.0};
  for (int i = 0; i < count; ++i) {
    const Vec3 q = mat3_vec(R, pts_3d[i]);
    const double x = rays_2d[i][0];
    const double y = rays_2d[i][1];
    // Equation 1: t_x - x * t_z = x * q_z - q_x
    // Equation 2: t_y - y * t_z = y * q_z - q_y
    const double bx = x * q[2] - q[0];
    const double by = y * q[2] - q[1];

    M[0] += 1.0;
    M[2] += -x;
    M[4] += 1.0;
    M[5] += -y;
    M[6] += -x;
    M[7] += -y;
    M[8] += x * x + y * y;

    rhs[0] += bx;
    rhs[1] += by;
    rhs[2] += -x * bx - y * by;
  }
  return cholesky_solve_3x3(M, rhs, t_out);
}

// Compute exact 2x2 SVD of B = U * diag(s1, s2) * V^T with s1 >= s2 >= 0
// and det(U) = +1, det(V) = +1 (assuming det(B) >= 0).
void svd_2x2_proper(const std::array<double, 4>& B,
                    std::array<double, 4>& U,
                    double& s1, double& s2,
                    std::array<double, 4>& V) noexcept {
  // B^T B = [[g00, g01], [g01, g11]]
  const double g00 = B[0] * B[0] + B[2] * B[2];
  const double g01 = B[0] * B[1] + B[2] * B[3];
  const double g11 = B[1] * B[1] + B[3] * B[3];

  const double theta = 0.5 * std::atan2(2.0 * g01, g00 - g11);
  double cv = std::cos(theta);
  double sv = std::sin(theta);

  // V columns are [cv, sv]^T and [-sv, cv]^T (det(V) = +1).
  double v00 = cv, v01 = -sv;
  double v10 = sv, v11 = cv;

  // Check eigenvalue ordering: lambda0 = v0^T G v0, lambda1 = v1^T G v1
  const double l0 = g00 * v00 * v00 + 2.0 * g01 * v00 * v10 + g11 * v10 * v10;
  const double l1 = g00 * v01 * v01 + 2.0 * g01 * v01 * v11 + g11 * v11 * v11;
  if (l1 > l0) {
    // Swap columns while preserving det(V) = +1: [v1, -v0]
    const double nv00 = v01, nv10 = v11;
    const double nv01 = -v00, nv11 = -v10;
    v00 = nv00; v10 = nv10;
    v01 = nv01; v11 = nv11;
  }

  V = {v00, v01, v10, v11};

  // Compute B * v0 and B * v1
  const double bv0_x = B[0] * v00 + B[1] * v10;
  const double bv0_y = B[2] * v00 + B[3] * v10;
  const double bv1_x = B[0] * v01 + B[1] * v11;
  const double bv1_y = B[2] * v01 + B[3] * v11;

  s1 = std::hypot(bv0_x, bv0_y);
  s2 = std::hypot(bv1_x, bv1_y);

  if (s1 > 1e-15) {
    const double u0x = bv0_x / s1;
    const double u0y = bv0_y / s1;
    // Choose u1 orthogonal to u0 with det(U) = +1: u1 = [-u0y, u0x]
    const double u1x = -u0y;
    const double u1y = u0x;
    // Check sign of u1 . (B * v1): if negative, det(B) < 0; clamp s2 >= 0
    const double dot1 = u1x * bv1_x + u1y * bv1_y;
    if (dot1 < 0.0) {
      // If det(B) < 0, keep proper rotation U and set s2 = -s2 (will be clamped)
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

  // Canonical unit-square coordinates matching AprilTag CCW ordering:
  //   0: (-1, +1) BL, 1: (+1, +1) BR, 2: (+1, -1) TR, 3: (-1, -1) TL
  constexpr double kU[4] = {-1.0, 1.0, 1.0, -1.0};
  constexpr double kV[4] = { 1.0, 1.0, -1.0, -1.0};

  // Solve 8x8 linear system for homography H (with H_22 = 1) mapping [-1, 1]^2 -> (x, y).
  std::array<double, 64> A{};
  std::array<double, 8> b{};
  for (int i = 0; i < 4; ++i) {
    const double u = kU[i];
    const double v = kV[i];
    const double x = norm_corners[i][0];
    const double y = norm_corners[i][1];

    const int r0 = 2 * i;
    A[r0 * 8 + 0] = u;
    A[r0 * 8 + 1] = v;
    A[r0 * 8 + 2] = 1.0;
    A[r0 * 8 + 6] = -u * x;
    A[r0 * 8 + 7] = -v * x;
    b[r0] = x;

    const int r1 = 2 * i + 1;
    A[r1 * 8 + 3] = u;
    A[r1 * 8 + 4] = v;
    A[r1 * 8 + 5] = 1.0;
    A[r1 * 8 + 6] = -u * y;
    A[r1 * 8 + 7] = -v * y;
    b[r1] = y;
  }

  std::array<double, 8> hv{};
  if (!solve_linear_8x8(A, b, hv)) return out;

  // Verify projective depths are strictly positive for all 4 corners.
  for (int i = 0; i < 4; ++i) {
    const double w = hv[6] * kU[i] + hv[7] * kV[i] + 1.0;
    if (!(w > 1e-9)) return out;
  }

  // Rescale homography to metric tag coordinates [-h, h]^2 -> normalized image.
  const double inv_h = 1.0 / h;
  const double h00 = hv[0] * inv_h, h01 = hv[1] * inv_h, h02 = hv[2];
  const double h10 = hv[3] * inv_h, h11 = hv[4] * inv_h, h12 = hv[5];
  const double h20 = hv[6] * inv_h, h21 = hv[7] * inv_h;  // h22 = 1.0

  // Center viewing ray v = (vx, vy, 1)^T and local 2x2 projective Jacobian at (0, 0).
  const double vx = h02;
  const double vy = h12;
  const double J00 = h00 - h20 * vx;
  const double J01 = h01 - h21 * vx;
  const double J10 = h10 - h20 * vy;
  const double J11 = h11 - h21 * vy;

  // Construct minimal rotation Rv aligning v / ||v|| with +Z = (0, 0, 1)^T.
  const double r2_v = vx * vx + vy * vy;
  const double tn = std::sqrt(r2_v + 1.0);
  Mat3 Rv = mat3_identity();
  if (r2_v > 1e-18) {
    const double s = std::sqrt(r2_v);
    const double ax = vy / s;
    const double ay = -vx / s;
    const double ca = 1.0 / tn;
    const double sa = s / tn;
    const double omc = 1.0 - ca;
    Rv = {
        ca + ax * ax * omc,  ax * ay * omc,       ay * sa,
        ax * ay * omc,       ca + ay * ay * omc, -ax * sa,
       -ay * sa,             ax * sa,             ca
    };
  }

  // A_2x2 = [[1, 0, -vx], [0, 1, -vy]] * Rv^T[:, 0:2]
  // Note: Rv^T[row, col] = Rv[col, row]
  const double a00 = Rv[0] - vx * Rv[2];
  const double a01 = Rv[3] - vx * Rv[5];
  const double a10 = Rv[1] - vy * Rv[2];
  const double a11 = Rv[4] - vy * Rv[5];
  const double detA = a00 * a11 - a01 * a10;
  if (std::abs(detA) < 1e-12) return out;
  const double inv_detA = 1.0 / detA;

  // B = A^-1 * J = (1 / t_z) * R_{c, 2x2}
  const double ia00 =  a11 * inv_detA;
  const double ia01 = -a01 * inv_detA;
  const double ia10 = -a10 * inv_detA;
  const double ia11 =  a00 * inv_detA;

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

  // Embed U2, V2^T in SO(3)
  const Mat3 U3 = {U2[0], U2[1], 0.0,
                   U2[2], U2[3], 0.0,
                   0.0,   0.0,   1.0};
  const Mat3 Vt3 = {V2[0], V2[2], 0.0,
                    V2[1], V2[3], 0.0,
                    0.0,   0.0,   1.0};

  const Mat3 Rtilde1 = {1.0, 0.0,       0.0,
                        0.0, cos_beta, -sin_beta,
                        0.0, sin_beta,  cos_beta};
  const Mat3 Rtilde2 = {1.0,  0.0,       0.0,
                        0.0,  cos_beta,  sin_beta,
                        0.0, -sin_beta,  cos_beta};

  const Mat3 RvT = mat3_transpose(Rv);
  const Mat3 RvT_U3 = mat3_mul(RvT, U3);

  out.T1.R = mat3_mul(mat3_mul(RvT_U3, Rtilde1), Vt3);
  out.T2.R = mat3_mul(mat3_mul(RvT_U3, Rtilde2), Vt3);

  const auto obj_corners = tag_object_corners(tag_size_m);
  if (!solve_optimal_translation(out.T1.R, obj_corners.data(), norm_corners.data(), 4, out.T1.t)) {
    return out;
  }
  if (!solve_optimal_translation(out.T2.R, obj_corners.data(), norm_corners.data(), 4, out.T2.t)) {
    return out;
  }

  // Ensure positive center depth
  if (!(out.T1.t[2] > 1e-6) && !(out.T2.t[2] > 1e-6)) return out;
  out.valid = true;
  return out;
}

// ============================================================================
// SQPnP (Terzakis & Lourakis, ECCV 2020) Clean-Room Global PnP Initializer
// ============================================================================

struct SqpnpResult {
  bool valid = false;
  std::vector<SE3> candidates;  // Distinct valid local minima on SE(3), sorted by object-space cost
};

SqpnpResult solve_sqpnp(const std::vector<Vec3>& pts_3d,
                        const std::vector<Vec2>& norm_rays) noexcept {
  SqpnpResult res;
  const size_t N = pts_3d.size();
  if (N < 4 || norm_rays.size() != N) return res;

  // Shift 3D points by centroid for conditioning.
  Vec3 centroid{0.0, 0.0, 0.0};
  for (const auto& p : pts_3d) {
    centroid[0] += p[0];
    centroid[1] += p[1];
    centroid[2] += p[2];
  }
  const double inv_n = 1.0 / static_cast<double>(N);
  centroid[0] *= inv_n;
  centroid[1] *= inv_n;
  centroid[2] *= inv_n;

  // Accumulate Q_sum (3x3), S = sum Q_i A_i (3x9), and H = sum A_i^T Q_i A_i (9x9).
  Mat3 Q_sum = mat3_zero();
  std::array<double, 27> S{};    // 3x9 row-major
  std::array<double, 81> Omega{};  // 9x9 row-major

  for (size_t i = 0; i < N; ++i) {
    const double px = pts_3d[i][0] - centroid[0];
    const double py = pts_3d[i][1] - centroid[1];
    const double pz = pts_3d[i][2] - centroid[2];
    const double p[3] = {px, py, pz};

    const double mx = norm_rays[i][0];
    const double my = norm_rays[i][1];
    const double inv_norm = 1.0 / std::sqrt(mx * mx + my * my + 1.0);
    const double u[3] = {mx * inv_norm, my * inv_norm, inv_norm};

    // Q_i = I_3 - u * u^T
    double Q[3][3];
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        Q[a][b] = ((a == b) ? 1.0 : 0.0) - u[a] * u[b];
        Q_sum[a * 3 + b] += Q[a][b];
      }
    }

    // S += Q_i * A_i, where A_i = diag(p^T, p^T, p^T) (3x9)
    // Entry (row r, col 3*c + k) = Q[r][c] * p[k]
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        const double qrc = Q[r][c];
        S[r * 9 + c * 3 + 0] += qrc * p[0];
        S[r * 9 + c * 3 + 1] += qrc * p[1];
        S[r * 9 + c * 3 + 2] += qrc * p[2];
      }
    }

    // H += A_i^T * Q_i * A_i (9x9 block matrix: block (a, b) = Q[a][b] * (p * p^T))
    double pp[3][3];
    for (int k = 0; k < 3; ++k) {
      for (int l = 0; l < 3; ++l) {
        pp[k][l] = p[k] * p[l];
      }
    }
    for (int a = 0; a < 3; ++a) {
      for (int b = a; b < 3; ++b) {
        const double qab = Q[a][b];
        for (int k = 0; k < 3; ++k) {
          for (int l = 0; l < 3; ++l) {
            const double val = qab * pp[k][l];
            Omega[(a * 3 + k) * 9 + (b * 3 + l)] += val;
            if (a != b) {
              Omega[(b * 3 + l) * 9 + (a * 3 + k)] += val;
            }
          }
        }
      }
    }
  }

  Mat3 Q_inv{};
  if (!invert_spd_3x3(Q_sum, Q_inv)) return res;

  // P_mat = -Q_inv * S (3x9)
  std::array<double, 27> P_mat{};
  for (int r = 0; r < 3; ++r) {
    for (int col = 0; col < 9; ++col) {
      P_mat[r * 9 + col] = -(Q_inv[r * 3 + 0] * S[0 * 9 + col] +
                             Q_inv[r * 3 + 1] * S[1 * 9 + col] +
                             Q_inv[r * 3 + 2] * S[2 * 9 + col]);
    }
  }

  // Omega = H + S^T * P_mat (symmetric 9x9 PSD)
  for (int i = 0; i < 9; ++i) {
    for (int j = i; j < 9; ++j) {
      const double add = S[0 * 9 + i] * P_mat[0 * 9 + j] +
                         S[1 * 9 + i] * P_mat[1 * 9 + j] +
                         S[2 * 9 + i] * P_mat[2 * 9 + j];
      Omega[i * 9 + j] += add;
      if (i != j) Omega[j * 9 + i] += add;
    }
  }

  // Eigendecompose 9x9 Omega
  std::array<double, 9> evals{};
  std::array<double, 81> evecs{};
  if (!jacobi_eigen_symmetric_9x9(Omega, evals, evecs)) return res;

  // Helper: evaluate E(R) = r^T Omega r and run Riemannian SQP on SO(3).
  auto eval_energy = [&](const Mat3& R, std::array<double, 9>& Omega_r) -> double {
    double e = 0.0;
    for (int i = 0; i < 9; ++i) {
      double s = 0.0;
      for (int j = 0; j < 9; ++j) s += Omega[i * 9 + j] * R[j];
      Omega_r[i] = s;
      e += R[i] * s;
    }
    return e;
  };

  auto refine_so3_sqp = [&](Mat3 R) -> std::pair<Mat3, double> {
    std::array<double, 9> Or{};
    double cost = eval_energy(R, Or);
    double lambda = 1e-6;

    for (int iter = 0; iter < 25; ++iter) {
      // Tangent basis H (9x3): col k = vec([e_k]_x * R)
      // [e_0]_x * R = [0; -R_row2; R_row1]
      // [e_1]_x * R = [R_row2; 0; -R_row0]
      // [e_2]_x * R = [-R_row1; R_row0; 0]
      double H[9][3];
      for (int c = 0; c < 3; ++c) {
        H[0 * 3 + c][0] =  0.0;
        H[1 * 3 + c][0] = -R[2 * 3 + c];
        H[2 * 3 + c][0] =  R[1 * 3 + c];

        H[0 * 3 + c][1] =  R[2 * 3 + c];
        H[1 * 3 + c][1] =  0.0;
        H[2 * 3 + c][1] = -R[0 * 3 + c];

        H[0 * 3 + c][2] = -R[1 * 3 + c];
        H[1 * 3 + c][2] =  R[0 * 3 + c];
        H[2 * 3 + c][2] =  0.0;
      }

      // Gradient g = 2 * H^T * Omega * r
      Vec3 g{0.0, 0.0, 0.0};
      for (int k = 0; k < 3; ++k) {
        double s = 0.0;
        for (int i = 0; i < 9; ++i) s += H[i][k] * Or[i];
        g[k] = 2.0 * s;
      }
      if (vec3_norm(g) < 1e-11) break;

      // Exact Riemannian Hessian: 2 H^T Omega H + (K + K^T) - 2 tr(K) I
      // where K = R * M_Omega^T, M_Omega = mat3(Or)
      double OH[9][3];
      for (int i = 0; i < 9; ++i) {
        for (int k = 0; k < 3; ++k) {
          double s = 0.0;
          for (int j = 0; j < 9; ++j) s += Omega[i * 9 + j] * H[j][k];
          OH[i][k] = s;
        }
      }
      Mat3 Hess = mat3_zero();
      for (int a = 0; a < 3; ++a) {
        for (int b = a; b < 3; ++b) {
          double s = 0.0;
          for (int i = 0; i < 9; ++i) s += H[i][a] * OH[i][b];
          Hess[a * 3 + b] = 2.0 * s;
          Hess[b * 3 + a] = 2.0 * s;
        }
      }

      // K = R * M_Omega^T => K[a][b] = sum_c R[a,c] * Or[b,c]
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

      // Damped step (ensure SPD via trial Cholesky with adaptive damping)
      bool accepted = false;
      for (int attempt = 0; attempt < 10; ++attempt) {
        Mat3 Hd = Hess;
        Hd[0] += lambda;
        Hd[4] += lambda;
        Hd[8] += lambda;
        Vec3 step{0.0, 0.0, 0.0};
        const Vec3 neg_g{-g[0], -g[1], -g[2]};
        if (cholesky_solve_3x3(Hd, neg_g, step)) {
          const double step_norm = vec3_norm(step);
          if (step_norm > 0.5) {
            step = vec3_scale(step, 0.5 / step_norm);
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
            if (step_norm < 1e-7 || diff < 1e-11 * (1.0 + cost)) {
              return {R, cost};
            }
            break;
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
  std::vector<ScoredPose> found;

  // Test smallest 3 eigenvectors (both +sqrt(3)*v and -sqrt(3)*v).
  // If none yield a valid cheirality pose, fall back to eigenvector 3.
  constexpr double kSqrt3 = 1.7320508075688772;
  for (int e = 0; e < 4; ++e) {
    if (e == 3 && !found.empty()) break;
    for (double sign : {1.0, -1.0}) {
      Mat3 M{};
      for (int i = 0; i < 9; ++i) {
        M[i] = sign * kSqrt3 * evecs[i * 9 + e];
      }
      const Mat3 R0 = project_to_so3(M);
      auto [R_opt, cost] = refine_so3_sqp(R0);

      // Recover translation t_tilde = P_mat * r, then t = t_tilde - R * centroid
      Vec3 t_tilde{0.0, 0.0, 0.0};
      for (int r = 0; r < 3; ++r) {
        double s = 0.0;
        for (int c = 0; c < 9; ++c) s += P_mat[r * 9 + c] * R_opt[c];
        t_tilde[r] = s;
      }
      SE3 T;
      T.R = R_opt;
      T.t = vec3_sub(t_tilde, mat3_vec(R_opt, centroid));

      // Cheirality check: majority of points must be in front of camera (Z > 0).
      int positive_z = 0;
      for (size_t i = 0; i < N; ++i) {
        if (T.transform_point(pts_3d[i])[2] > 1e-4) ++positive_z;
      }
      if (positive_z * 2 <= static_cast<int>(N)) continue;

      // Deduplicate similar minima
      bool dup = false;
      for (auto& existing : found) {
        if (rotation_distance_rad(existing.T.R, T.R) < 0.02 &&
            translation_distance_m(existing.T.t, T.t) < 0.02) {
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
    }
  }

  std::sort(found.begin(), found.end(),
            [](const ScoredPose& a, const ScoredPose& b) { return a.cost < b.cost; });

  res.candidates.reserve(found.size());
  for (const auto& sp : found) {
    res.candidates.push_back(sp.T);
  }
  res.valid = !res.candidates.empty();
  return res;
}

// ============================================================================
// Unified Visual + Optional Rolling-Shutter + Optional IMU MAP LM Engine
// ============================================================================

struct CornerFactor {
  Vec3 p_obj{0.0, 0.0, 0.0};          // 3D point in object/field frame
  double u_obs = 0.0;
  double v_obs = 0.0;
  std::array<double, 3> info_2x2{};   // W = Sigma_u^-1 = [wxx, wxy, wyy]
  const CameraModel* camera = nullptr;
  SE3 T_cam_robot;                    // Identity if optimizing T_cam_obj directly
  Mat3 R_rs = mat3_identity();        // Rolling-shutter relative rotation R_rel(dt)
  Vec3 t_rs{0.0, 0.0, 0.0};           // Rolling-shutter relative translation t_rel(dt)
  bool has_rs = false;
  int tag_index = 0;
};

struct ResolvedImuPrior {
  bool active = false;
  bool has_z_prior = false;
  Mat3 R_field_robot_prior = mat3_identity();
  Mat3 rot_info = mat3_zero();        // Sigma_rot^-1 (3x3 SPD)
  double floor_z_m = 0.0;
  double z_info = 0.0;                // 1 / sigma_z^2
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
  const Mat3 Rz = exp_so3(Vec3{0.0, 0.0, yaw});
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
void compute_rs_transform(const RollingShutterMotion& rs,
                          const CameraModel& cam,
                          double u, double v,
                          Mat3& R_rs, Vec3& t_rs, bool& has_rs) noexcept {
  if (!rs.active || cam.readout_time_s == 0.0) {
    R_rs = mat3_identity();
    t_rs = {0.0, 0.0, 0.0};
    has_rs = false;
    return;
  }
  const double dt = cam.pixel_time_offset_s(u, v);
  if (std::abs(dt) < 1e-12) {
    R_rs = mat3_identity();
    t_rs = {0.0, 0.0, 0.0};
    has_rs = false;
    return;
  }
  const Vec3 neg_w_dt{-rs.omega_cam[0] * dt, -rs.omega_cam[1] * dt, -rs.omega_cam[2] * dt};
  R_rs = exp_so3(neg_w_dt);
  t_rs = {-rs.vel_cam[0] * dt, -rs.vel_cam[1] * dt, -rs.vel_cam[2] * dt};
  has_rs = true;
}

// Result of refining a pose with LM (either T_cam_obj directly or T_field_robot).
struct LmRefineResult {
  bool valid = false;
  SE3 pose;
  Mat6 fim = mat6_zero();
  double robust_cost = 0.0;
  double weighted_chi2 = 0.0;  // Unweighted-by-robust-kernel Mahalanobis chi2 (+ prior chi2)
  double reproj_rms_px = 0.0;
};

// Optimize T_cam_obj directly (used by single-tag & camera-frame multi-tag).
LmRefineResult refine_camera_pose_lm(const SE3& T_init,
                                     const std::vector<CornerFactor>& factors,
                                     const std::vector<uint8_t>* active_mask,
                                     int max_iters,
                                     double tol,
                                     RobustLoss loss,
                                     double robust_delta) noexcept {
  LmRefineResult out;
  SE3 T = T_init;

  auto evaluate = [&](const SE3& T_eval,
                      bool compute_derivs,
                      double& robust_cost_out,
                      double& chi2_out,
                      double& sq_px_out,
                      int& valid_cnt,
                      Mat6& H_out,
                      Vec6& g_out) -> bool {
    robust_cost_out = 0.0;
    chi2_out = 0.0;
    sq_px_out = 0.0;
    valid_cnt = 0;
    if (compute_derivs) {
      H_out = mat6_zero();
      g_out = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    }

    for (size_t idx = 0; idx < factors.size(); ++idx) {
      if (active_mask && !(*active_mask)[idx]) continue;
      const CornerFactor& f = factors[idx];
      const Vec3 X0 = T_eval.transform_point(f.p_obj);
      const Vec3 Xc = f.has_rs ? vec3_add(mat3_vec(f.R_rs, X0), f.t_rs) : X0;
      if (!(Xc[2] > 1e-4)) return false;

      if (!compute_derivs) {
        const auto pr = f.camera->project(Xc);
        if (!pr.valid) return false;
        const double rx = pr.u - f.u_obs;
        const double ry = pr.v - f.v_obs;
        const double s = f.info_2x2[0] * rx * rx +
                         2.0 * f.info_2x2[1] * rx * ry +
                         f.info_2x2[2] * ry * ry;
        double rho = 0.0, w = 1.0;
        eval_robust_loss(s, loss, robust_delta, rho, w);
        robust_cost_out += rho;
        chi2_out += s;
        sq_px_out += rx * rx + ry * ry;
        ++valid_cnt;
      } else {
        const auto pj = f.camera->project_with_jacobian(Xc);
        if (!pj.valid) return false;
        const double rx = pj.u - f.u_obs;
        const double ry = pj.v - f.v_obs;
        const double s = f.info_2x2[0] * rx * rx +
                         2.0 * f.info_2x2[1] * rx * ry +
                         f.info_2x2[2] * ry * ry;
        double rho = 0.0, w = 1.0;
        eval_robust_loss(s, loss, robust_delta, rho, w);
        robust_cost_out += rho;
        chi2_out += s;
        sq_px_out += rx * rx + ry * ry;
        ++valid_cnt;

        // d(u, v) / d(X0) = J_proj * R_rs
        double Jp0[6];
        if (f.has_rs) {
          for (int row = 0; row < 2; ++row) {
            const double j0 = pj.jacobian[row * 3 + 0];
            const double j1 = pj.jacobian[row * 3 + 1];
            const double j2 = pj.jacobian[row * 3 + 2];
            Jp0[row * 3 + 0] = j0 * f.R_rs[0] + j1 * f.R_rs[3] + j2 * f.R_rs[6];
            Jp0[row * 3 + 1] = j0 * f.R_rs[1] + j1 * f.R_rs[4] + j2 * f.R_rs[7];
            Jp0[row * 3 + 2] = j0 * f.R_rs[2] + j1 * f.R_rs[5] + j2 * f.R_rs[8];
          }
        } else {
          for (int k = 0; k < 6; ++k) Jp0[k] = pj.jacobian[k];
        }

        // dX0 / dxi = [I_3, -[X0]_x]  (2x6 Jacobian J)
        double J[2][6];
        for (int row = 0; row < 2; ++row) {
          const double a = Jp0[row * 3 + 0];
          const double b = Jp0[row * 3 + 1];
          const double c = Jp0[row * 3 + 2];
          J[row][0] = a;
          J[row][1] = b;
          J[row][2] = c;
          // -Jp0 * [X0]_x:
          // [X0]_x = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
          // -row * [X0]_x = [ -(b*z - c*y), -(-a*z + c*x), -(a*y - b*x) ]
          J[row][3] = -b * X0[2] + c * X0[1];
          J[row][4] =  a * X0[2] - c * X0[0];
          J[row][5] = -a * X0[1] + b * X0[0];
        }

        // Weighted normal equations: H += w * J^T W J, g += w * J^T W r
        const double wxx = w * f.info_2x2[0];
        const double wxy = w * f.info_2x2[1];
        const double wyy = w * f.info_2x2[2];

        const double wr0 = wxx * rx + wxy * ry;
        const double wr1 = wxy * rx + wyy * ry;
        for (int i = 0; i < 6; ++i) {
          g_out[i] += J[0][i] * wr0 + J[1][i] * wr1;
          const double wj0 = wxx * J[0][i] + wxy * J[1][i];
          const double wj1 = wxy * J[0][i] + wyy * J[1][i];
          for (int j = i; j < 6; ++j) {
            H_out[i * 6 + j] += wj0 * J[0][j] + wj1 * J[1][j];
          }
        }
      }
    }
    if (compute_derivs) {
      for (int i = 0; i < 6; ++i) {
        for (int j = i + 1; j < 6; ++j) {
          H_out[j * 6 + i] = H_out[i * 6 + j];
        }
      }
    }
    return valid_cnt >= 3;
  };

  double cost = 0.0, chi2 = 0.0, sq_px = 0.0;
  int valid_cnt = 0;
  Mat6 H = mat6_zero();
  Vec6 g{};
  if (!evaluate(T, true, cost, chi2, sq_px, valid_cnt, H, g)) {
    return out;
  }

  double lambda = 1e-4;
  for (int iter = 0; iter < max_iters; ++iter) {
    double g_max = 0.0;
    for (double v : g) g_max = std::max(g_max, std::abs(v));
    if (g_max < tol) break;

    bool accepted = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
      Mat6 Hd = H;
      for (int i = 0; i < 6; ++i) {
        Hd[i * 6 + i] += lambda * std::max(Hd[i * 6 + i], 1.0) + 1e-12;
      }
      Vec6 neg_g{};
      for (int i = 0; i < 6; ++i) neg_g[i] = -g[i];
      Vec6 xi{};
      if (cholesky_solve_6x6(Hd, neg_g, xi)) {
        const SE3 T_cand = exp_se3(xi).compose(T);
        double new_cost = 0.0, new_chi2 = 0.0, new_sq = 0.0;
        int new_cnt = 0;
        Mat6 dummy_H{};
        Vec6 dummy_g{};
        if (evaluate(T_cand, false, new_cost, new_chi2, new_sq, new_cnt, dummy_H, dummy_g) &&
            new_cost < cost) {
          T = T_cand;
          const double improvement = cost - new_cost;
          cost = new_cost;
          chi2 = new_chi2;
          sq_px = new_sq;
          valid_cnt = new_cnt;
          lambda = std::max(lambda * 0.3, 1e-10);
          accepted = true;
          double step_sq = 0.0;
          for (double v : xi) step_sq += v * v;
          if (std::sqrt(step_sq) < tol || improvement < 1e-13 * (1.0 + cost)) {
            iter = max_iters;  // Done
          }
          break;
        }
      }
      lambda = std::min(lambda * 10.0, 1e9);
    }
    if (!accepted) break;
    if (iter < max_iters - 1) {
      if (!evaluate(T, true, cost, chi2, sq_px, valid_cnt, H, g)) break;
    }
  }

  // Final evaluation to compute exact FIM at converged pose (with unit inlier weights).
  evaluate(T, true, cost, chi2, sq_px, valid_cnt, H, g);
  out.valid = true;
  out.pose = T;
  out.fim = H;
  out.robust_cost = cost;
  out.weighted_chi2 = chi2;
  out.reproj_rms_px = (valid_cnt > 0) ? std::sqrt(sq_px / static_cast<double>(valid_cnt)) : 0.0;
  return out;
}

// Optimize T_field_robot directly (used by IMU MAP solver & Multi-Camera Rig solver).
// State perturbation: T_fr' = exp(xi^) * T_fr.
LmRefineResult refine_robot_pose_lm(const SE3& T_fr_init,
                                    const std::vector<CornerFactor>& factors,
                                    const std::vector<uint8_t>* active_mask,
                                    const ResolvedImuPrior& imu,
                                    int max_iters,
                                    double tol,
                                    RobustLoss loss,
                                    double robust_delta) noexcept {
  LmRefineResult out;
  SE3 T_fr = T_fr_init;

  auto evaluate = [&](const SE3& T_eval,
                      bool compute_derivs,
                      double& robust_cost_out,
                      double& chi2_out,
                      double& sq_px_out,
                      int& valid_cnt,
                      Mat6& H_out,
                      Vec6& g_out) -> bool {
    robust_cost_out = 0.0;
    chi2_out = 0.0;
    sq_px_out = 0.0;
    valid_cnt = 0;
    if (compute_derivs) {
      H_out = mat6_zero();
      g_out = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    }

    const SE3 T_rf = T_eval.inverse();

    for (size_t idx = 0; idx < factors.size(); ++idx) {
      if (active_mask && !(*active_mask)[idx]) continue;
      const CornerFactor& f = factors[idx];
      const SE3 T_cf = f.T_cam_robot.compose(T_rf);
      const Vec3 X0 = T_cf.transform_point(f.p_obj);
      const Vec3 Xc = f.has_rs ? vec3_add(mat3_vec(f.R_rs, X0), f.t_rs) : X0;
      if (!(Xc[2] > 1e-4)) return false;

      if (!compute_derivs) {
        const auto pr = f.camera->project(Xc);
        if (!pr.valid) return false;
        const double rx = pr.u - f.u_obs;
        const double ry = pr.v - f.v_obs;
        const double s = f.info_2x2[0] * rx * rx +
                         2.0 * f.info_2x2[1] * rx * ry +
                         f.info_2x2[2] * ry * ry;
        double rho = 0.0, w = 1.0;
        eval_robust_loss(s, loss, robust_delta, rho, w);
        robust_cost_out += rho;
        chi2_out += s;
        sq_px_out += rx * rx + ry * ry;
        ++valid_cnt;
      } else {
        const auto pj = f.camera->project_with_jacobian(Xc);
        if (!pj.valid) return false;
        const double rx = pj.u - f.u_obs;
        const double ry = pj.v - f.v_obs;
        const double s = f.info_2x2[0] * rx * rx +
                         2.0 * f.info_2x2[1] * rx * ry +
                         f.info_2x2[2] * ry * ry;
        double rho = 0.0, w = 1.0;
        eval_robust_loss(s, loss, robust_delta, rho, w);
        robust_cost_out += rho;
        chi2_out += s;
        sq_px_out += rx * rx + ry * ry;
        ++valid_cnt;

        // Effective rotation from field to rolling-shutter camera frame: R_eff = R_rs * R_cf
        const Mat3 R_eff = f.has_rs ? mat3_mul(f.R_rs, T_cf.R) : T_cf.R;

        // d(u, v) / d(p_field_pert) where dX_c / dxi = R_eff * [-I_3, [p_obj]_x]
        // Let M_2x3 = J_proj * R_eff
        double M[2][3];
        for (int row = 0; row < 2; ++row) {
          const double j0 = pj.jacobian[row * 3 + 0];
          const double j1 = pj.jacobian[row * 3 + 1];
          const double j2 = pj.jacobian[row * 3 + 2];
          M[row][0] = j0 * R_eff[0] + j1 * R_eff[3] + j2 * R_eff[6];
          M[row][1] = j0 * R_eff[1] + j1 * R_eff[4] + j2 * R_eff[7];
          M[row][2] = j0 * R_eff[2] + j1 * R_eff[5] + j2 * R_eff[8];
        }

        // J = M * [-I_3, [p_obj]_x]
        // [p]_x = [[0, -pz, py], [pz, 0, -px], [-py, px, 0]]
        const double px = f.p_obj[0], py = f.p_obj[1], pz = f.p_obj[2];
        double J[2][6];
        for (int row = 0; row < 2; ++row) {
          const double a = M[row][0];
          const double b = M[row][1];
          const double c = M[row][2];
          J[row][0] = -a;
          J[row][1] = -b;
          J[row][2] = -c;
          J[row][3] =  b * pz - c * py;
          J[row][4] = -a * pz + c * px;
          J[row][5] =  a * py - b * px;
        }

        const double wxx = w * f.info_2x2[0];
        const double wxy = w * f.info_2x2[1];
        const double wyy = w * f.info_2x2[2];

        const double wr0 = wxx * rx + wxy * ry;
        const double wr1 = wxy * rx + wyy * ry;
        for (int i = 0; i < 6; ++i) {
          g_out[i] += J[0][i] * wr0 + J[1][i] * wr1;
          const double wj0 = wxx * J[0][i] + wxy * J[1][i];
          const double wj1 = wxy * J[0][i] + wyy * J[1][i];
          for (int j = i; j < 6; ++j) {
            H_out[i * 6 + j] += wj0 * J[0][j] + wj1 * J[1][j];
          }
        }
      }
    }

    if (valid_cnt < 3) return false;

    // Add IMU / Gravity / Heading MAP prior residual & Jacobian.
    if (imu.active) {
      // e_rot = log_so3(R_prior^T * R_fr)
      const Mat3 dR = mat3_mul(mat3_transpose(imu.R_field_robot_prior), T_eval.R);
      const Vec3 e_rot = log_so3(dR);
      const Vec3 info_e = mat3_vec(imu.rot_info, e_rot);
      const double rot_chi2 = vec3_dot(e_rot, info_e);
      robust_cost_out += rot_chi2;
      chi2_out += rot_chi2;

      if (compute_derivs) {
        // de_rot / dphi = J_r^-1(e_rot) * R_fr^T = J_l^-1(-e_rot) * R_fr^T
        const Vec3 neg_e{-e_rot[0], -e_rot[1], -e_rot[2]};
        const Mat3 Jr_inv = left_jacobian_inv_so3(neg_e);
        const Mat3 Jrot = mat3_mul(Jr_inv, mat3_transpose(T_eval.R));

        // g_phi += Jrot^T * rot_info * e_rot
        const Vec3 g_rot = mat3_vec(mat3_transpose(Jrot), info_e);
        g_out[3] += g_rot[0];
        g_out[4] += g_rot[1];
        g_out[5] += g_rot[2];

        // H_phi_phi += Jrot^T * rot_info * Jrot
        const Mat3 IJ = mat3_mul(imu.rot_info, Jrot);
        const Mat3 H_rot = mat3_mul(mat3_transpose(Jrot), IJ);
        for (int i = 0; i < 3; ++i) {
          for (int j = i; j < 3; ++j) {
            H_out[(3 + i) * 6 + (3 + j)] += H_rot[i * 3 + j];
          }
        }
      }

      if (imu.has_z_prior) {
        // e_z = t_fr.z - floor_z_m
        // Under left perturbation T' = exp(xi^) * T:
        //   t' = t + rho - [t]_x * phi  =>  dt_z / dxi = [0, 0, 1, +t_y, -t_x, 0]
        const double ez = T_eval.t[2] - imu.floor_z_m;
        const double z_chi2 = imu.z_info * ez * ez;
        robust_cost_out += z_chi2;
        chi2_out += z_chi2;

        if (compute_derivs) {
          const Vec6 jz = detail::z_prior_left_jacobian(T_eval);
          for (int i = 0; i < 6; ++i) {
            g_out[i] += imu.z_info * ez * jz[i];
            for (int j = i; j < 6; ++j) {
              H_out[i * 6 + j] += imu.z_info * jz[i] * jz[j];
            }
          }
        }
      }
    }

    if (compute_derivs) {
      for (int i = 0; i < 6; ++i) {
        for (int j = i + 1; j < 6; ++j) {
          H_out[j * 6 + i] = H_out[i * 6 + j];
        }
      }
    }
    return true;
  };

  double cost = 0.0, chi2 = 0.0, sq_px = 0.0;
  int valid_cnt = 0;
  Mat6 H = mat6_zero();
  Vec6 g{};
  if (!evaluate(T_fr, true, cost, chi2, sq_px, valid_cnt, H, g)) {
    return out;
  }

  double lambda = 1e-4;
  for (int iter = 0; iter < max_iters; ++iter) {
    double g_max = 0.0;
    for (double v : g) g_max = std::max(g_max, std::abs(v));
    if (g_max < tol) break;

    bool accepted = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
      Mat6 Hd = H;
      for (int i = 0; i < 6; ++i) {
        Hd[i * 6 + i] += lambda * std::max(Hd[i * 6 + i], 1.0) + 1e-12;
      }
      Vec6 neg_g{};
      for (int i = 0; i < 6; ++i) neg_g[i] = -g[i];
      Vec6 xi{};
      if (cholesky_solve_6x6(Hd, neg_g, xi)) {
        const SE3 T_cand = exp_se3(xi).compose(T_fr);
        double new_cost = 0.0, new_chi2 = 0.0, new_sq = 0.0;
        int new_cnt = 0;
        Mat6 dummy_H{};
        Vec6 dummy_g{};
        if (evaluate(T_cand, false, new_cost, new_chi2, new_sq, new_cnt, dummy_H, dummy_g) &&
            new_cost < cost) {
          T_fr = T_cand;
          const double improvement = cost - new_cost;
          cost = new_cost;
          chi2 = new_chi2;
          sq_px = new_sq;
          valid_cnt = new_cnt;
          lambda = std::max(lambda * 0.3, 1e-10);
          accepted = true;
          double step_sq = 0.0;
          for (double v : xi) step_sq += v * v;
          if (std::sqrt(step_sq) < tol || improvement < 1e-13 * (1.0 + cost)) {
            iter = max_iters;
          }
          break;
        }
      }
      lambda = std::min(lambda * 10.0, 1e9);
    }
    if (!accepted) break;
    if (iter < max_iters - 1) {
      if (!evaluate(T_fr, true, cost, chi2, sq_px, valid_cnt, H, g)) break;
    }
  }

  evaluate(T_fr, true, cost, chi2, sq_px, valid_cnt, H, g);
  out.valid = true;
  out.pose = T_fr;
  out.fim = H;
  out.robust_cost = cost;
  out.weighted_chi2 = chi2;
  out.reproj_rms_px = (valid_cnt > 0) ? std::sqrt(sq_px / static_cast<double>(valid_cnt)) : 0.0;
  return out;
}

// Invert FIM in left-tangent space, applying condition clamping and
// correlation_slack in a geometrically centered frame shifted by `center_pos`
// (e.g. tag center in camera frame or robot position in field frame) so large
// field translations do not inflate FIM condition numbers (O(||t||^4)) while
// preserving exact kinematic lever-arm coupling Ad(I, center_pos)!
Mat6 invert_fim_6x6_centered(const Mat6& fim_left,
                             const Vec3& center_pos,
                             double max_condition_number,
                             double min_eigenvalue,
                             double correlation_slack) noexcept {
  // Under left perturbation, xi_left = Ad(T_from_center) * xi_centered, so
  // F_centered = Ad(T_from_center)^T * F_left * Ad(T_from_center).
  // Inverting F_centered avoids O(||center_pos||^4) conditioning blow-up.
  const SE3 T_from_center{mat3_identity(), center_pos};
  const Mat6 Ad_from = adjoint(T_from_center);
  const Mat6 fim_centered = mat6_sandwich(mat6_transpose(Ad_from), fim_left);
  const Mat6 cov_centered = invert_fim_6x6(
      fim_centered, max_condition_number, min_eigenvalue, correlation_slack);
  return mat6_sandwich(Ad_from, cov_centered);
}

// Evaluate bounded MSAC (truncated quadratic) cost of a candidate camera pose.
// Bounded influence ensures gross outliers (> 10 sigma) can never hijack seed ranking.
double score_camera_pose_msac(const SE3& T,
                              const std::vector<CornerFactor>& factors,
                              double cap_sigma = 4.0) noexcept {
  const double cap2 = cap_sigma * cap_sigma;
  double total = 0.0;
  for (const auto& f : factors) {
    const Vec3 X0 = T.transform_point(f.p_obj);
    const Vec3 Xc = f.has_rs ? vec3_add(mat3_vec(f.R_rs, X0), f.t_rs) : X0;
    if (!(Xc[2] > 1e-4)) {
      total += cap2;
      continue;
    }
    const auto pr = f.camera->project(Xc);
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

// Evaluate bounded MSAC + IMU MAP cost of a candidate robot pose.
double score_robot_pose_msac(const SE3& T_fr,
                             const std::vector<CornerFactor>& factors,
                             const ResolvedImuPrior& imu,
                             double cap_sigma = 4.0) noexcept {
  const double cap2 = cap_sigma * cap_sigma;
  double total = 0.0;
  const SE3 T_rf = T_fr.inverse();
  for (const auto& f : factors) {
    const SE3 T_cf = f.T_cam_robot.compose(T_rf);
    const Vec3 X0 = T_cf.transform_point(f.p_obj);
    const Vec3 Xc = f.has_rs ? vec3_add(mat3_vec(f.R_rs, X0), f.t_rs) : X0;
    if (!(Xc[2] > 1e-4)) {
      total += cap2;
      continue;
    }
    const auto pr = f.camera->project(Xc);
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

// Deduplicate a list of PoseHypotheses (keeps lower weighted_chi2 for duplicates).
void insert_unique_mode(std::vector<PoseHypothesis>& modes,
                        const PoseHypothesis& cand,
                        double rot_tol_rad = 0.035,
                        double trans_tol_m = 0.02) {
  for (auto& existing : modes) {
    if (rotation_distance_rad(existing.pose.R, cand.pose.R) < rot_tol_rad &&
        translation_distance_m(existing.pose.t, cand.pose.t) < trans_tol_m) {
      if (cand.weighted_chi2 < existing.weighted_chi2) {
        existing = cand;
      }
      return;
    }
  }
  modes.push_back(cand);
}

}  // namespace

// ============================================================================
// Public Lie Algebra & Linear Algebra Functions
// ============================================================================

Mat3 exp_so3(const Vec3& phi) noexcept {
  const double theta2 = vec3_dot(phi, phi);
  const double theta = std::sqrt(theta2);
  double A = 0.0, B = 0.0;
  if (theta < 1e-5) {
    A = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0;
    B = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0;
  } else {
    A = std::sin(theta) / theta;
    B = (1.0 - std::cos(theta)) / theta2;
  }
  const Mat3 W = skew(phi);
  const Mat3 W2 = mat3_mul(W, W);
  Mat3 R = mat3_identity();
  for (int i = 0; i < 9; ++i) {
    R[i] += A * W[i] + B * W2[i];
  }
  return R;
}

Vec3 log_so3(const Mat3& R) noexcept {
  const double trace = R[0] + R[4] + R[8];
  const double cos_theta = std::clamp(0.5 * (trace - 1.0), -1.0, 1.0);
  const double theta = std::acos(cos_theta);
  const Vec3 vee{R[7] - R[5], R[2] - R[6], R[3] - R[1]};

  if (theta < 1e-5) {
    const double s = 0.5 * (1.0 + theta * theta / 6.0);
    return vec3_scale(vee, s);
  }
  if (theta < kPi - 1e-4) {
    const double s = theta / (2.0 * std::sin(theta));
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
  // Choose sign consistent with skew part if non-negligible.
  if (vec3_dot(axis, vee) < 0.0) {
    axis = vec3_scale(axis, -1.0);
  }
  return vec3_scale(axis, theta);
}

Mat3 left_jacobian_so3(const Vec3& phi) noexcept {
  const double theta2 = vec3_dot(phi, phi);
  const double theta = std::sqrt(theta2);
  double A = 0.0, B = 0.0;
  if (theta < 1e-5) {
    A = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0;
    B = 1.0 / 6.0 - theta2 / 120.0 + (theta2 * theta2) / 5040.0;
  } else {
    A = (1.0 - std::cos(theta)) / theta2;
    B = (theta - std::sin(theta)) / (theta2 * theta);
  }
  const Mat3 W = skew(phi);
  const Mat3 W2 = mat3_mul(W, W);
  Mat3 J = mat3_identity();
  for (int i = 0; i < 9; ++i) {
    J[i] += A * W[i] + B * W2[i];
  }
  return J;
}

Mat3 left_jacobian_inv_so3(const Vec3& phi) noexcept {
  const double theta2 = vec3_dot(phi, phi);
  const double theta = std::sqrt(theta2);
  double B = 0.0;
  if (theta < 1e-5) {
    B = 1.0 / 12.0 + theta2 / 720.0 + (theta2 * theta2) / 30240.0;
  } else {
    const double half_theta = 0.5 * theta;
    const double cot_half = std::cos(half_theta) / std::sin(half_theta);
    B = (1.0 - half_theta * cot_half) / theta2;
  }
  const Mat3 W = skew(phi);
  const Mat3 W2 = mat3_mul(W, W);
  Mat3 Jinv = mat3_identity();
  for (int i = 0; i < 9; ++i) {
    Jinv[i] += -0.5 * W[i] + B * W2[i];
  }
  return Jinv;
}

SE3 exp_se3(const Vec6& xi) noexcept {
  const Vec3 rho{xi[0], xi[1], xi[2]};
  const Vec3 phi{xi[3], xi[4], xi[5]};
  SE3 T;
  T.R = exp_so3(phi);
  T.t = mat3_vec(left_jacobian_so3(phi), rho);
  return T;
}

Vec6 log_se3(const SE3& T) noexcept {
  const Vec3 phi = log_so3(T.R);
  const Vec3 rho = mat3_vec(left_jacobian_inv_so3(phi), T.t);
  return {rho[0], rho[1], rho[2], phi[0], phi[1], phi[2]};
}

Mat6 adjoint(const SE3& T) noexcept {
  // Ad(T) = [[R, [t]_x * R], [0, R]] in [rho; phi] ordering.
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

Mat6 left_jacobian_inv_se3(const Vec6& xi) noexcept {
  // ad(xi) = [[ [phi]_x, [rho]_x ], [ 0, [phi]_x ]]
  const Mat3 W_rho = skew(Vec3{xi[0], xi[1], xi[2]});
  const Mat3 W_phi = skew(Vec3{xi[3], xi[4], xi[5]});
  Mat6 ad = mat6_zero();
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      ad[i * 6 + j] = W_phi[i * 3 + j];
      ad[i * 6 + (3 + j)] = W_rho[i * 3 + j];
      ad[(3 + i) * 6 + (3 + j)] = W_phi[i * 3 + j];
    }
  }
  const Mat6 ad2 = mat6_mul(ad, ad);
  Mat6 Jinv = mat6_identity();
  for (int i = 0; i < 36; ++i) {
    Jinv[i] += -0.5 * ad[i] + (1.0 / 12.0) * ad2[i];
  }
  return Jinv;
}

Mat3 project_to_so3(const Mat3& M) noexcept {
  const Mat3 MtM = mat3_mul(mat3_transpose(M), M);
  Vec3 evals{};
  Mat3 V_asc{};
  jacobi_eigen_symmetric_3x3(MtM, evals, V_asc);

  // Columns ordered descending by singular value: v0 = col2, v1 = col1, v2 = col0
  Vec3 v0{V_asc[2], V_asc[5], V_asc[8]};
  Vec3 v1{V_asc[1], V_asc[4], V_asc[7]};
  Vec3 v2 = vec3_cross(v0, v1);  // Guarantees det(V) = +1

  Vec3 Mv0 = mat3_vec(M, v0);
  double s0 = vec3_norm(Mv0);
  Vec3 u0 = (s0 > 1e-12) ? vec3_scale(Mv0, 1.0 / s0) : Vec3{1.0, 0.0, 0.0};

  Vec3 Mv1 = mat3_vec(M, v1);
  // Orthogonalize Mv1 against u0
  const double dot01 = vec3_dot(u0, Mv1);
  Mv1 = vec3_sub(Mv1, vec3_scale(u0, dot01));
  double s1 = vec3_norm(Mv1);
  Vec3 u1{};
  if (s1 > 1e-12) {
    u1 = vec3_scale(Mv1, 1.0 / s1);
  } else {
    // Pick arbitrary unit vector orthogonal to u0
    const Vec3 cand = (std::abs(u0[0]) < 0.9) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
    u1 = vec3_cross(u0, cand);
    u1 = vec3_scale(u1, 1.0 / vec3_norm(u1));
  }
  const Vec3 u2 = vec3_cross(u0, u1);  // Guarantees det(U) = +1

  // R = U * V^T = u0*v0^T + u1*v1^T + u2*v2^T (exact nearest SO(3) matrix!)
  Mat3 R{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      R[i * 3 + j] = u0[i] * v0[j] + u1[i] * v1[j] + u2[i] * v2[j];
    }
  }
  return R;
}

bool jacobi_eigen_symmetric_3x3(const Mat3& A, Vec3& evals, Mat3& evecs) noexcept {
  return jacobi_eigen_symmetric_impl<3>(A, evals, evecs);
}

bool jacobi_eigen_symmetric_6x6(const Mat6& A, Vec6& evals, Mat6& evecs) noexcept {
  return jacobi_eigen_symmetric_impl<6>(A, evals, evecs);
}

bool jacobi_eigen_symmetric_9x9(const std::array<double, 81>& A,
                                std::array<double, 9>& evals,
                                std::array<double, 81>& evecs) noexcept {
  return jacobi_eigen_symmetric_impl<9>(A, evals, evecs);
}

bool cholesky_solve_3x3(const Mat3& A, const Vec3& b, Vec3& x) noexcept {
  return cholesky_solve_impl<3>(A, b, x);
}

bool cholesky_solve_6x6(const Mat6& A, const Vec6& b, Vec6& x) noexcept {
  return cholesky_solve_impl<6>(A, b, x);
}

bool invert_spd_3x3(const Mat3& A, Mat3& A_inv) noexcept {
  Vec3 evals{};
  Mat3 evecs{};
  jacobi_eigen_symmetric_3x3(A, evals, evecs);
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
  for (int i = 0; i < 3; ++i) {
    for (int j = i + 1; j < 3; ++j) A_inv[j * 3 + i] = A_inv[i * 3 + j];
  }
  return true;
}

Mat6 invert_fim_6x6(const Mat6& fim,
                    double max_condition_number,
                    double min_eigenvalue,
                    double correlation_slack) noexcept {
  Vec6 evals{};
  Mat6 evecs{};
  jacobi_eigen_symmetric_6x6(fim, evals, evecs);

  const double max_eval = std::max(evals[5], min_eigenvalue);
  const double floor_eval = std::max(max_eval / std::max(max_condition_number, 1.0),
                                     min_eigenvalue);

  Mat6 cov = mat6_zero();
  for (int k = 0; k < 6; ++k) {
    const double inv_ev = 1.0 / std::max(evals[k], floor_eval);
    for (int i = 0; i < 6; ++i) {
      const double vi = evecs[i * 6 + k];
      for (int j = i; j < 6; ++j) {
        cov[i * 6 + j] += inv_ev * vi * evecs[j * 6 + k];
      }
    }
  }
  for (int i = 0; i < 6; ++i) {
    for (int j = i + 1; j < 6; ++j) {
      cov[j * 6 + i] = cov[i * 6 + j];
    }
  }

  // Gentle off-diagonal correlation regularization:
  //   Sigma_reg = (1 - slack) * Sigma_0 + slack * diag(Sigma_0)
  // Preserves exact marginal variances while preventing overconfident off-diagonal
  // correlations on curved far-range error surfaces.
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

  // Sort modes by ascending weighted_chi2 (primary MAP mode first).
  std::sort(modes.begin(), modes.end(),
            [](const PoseHypothesis& a, const PoseHypothesis& b) {
              return a.weighted_chi2 < b.weighted_chi2;
            });

  const double temp = std::max(temperature, 1e-6);
  const double min_chi2 = modes[0].weighted_chi2;
  double sum_w = 0.0;
  for (auto& m : modes) {
    const double dchi2 = std::max(0.0, m.weighted_chi2 - min_chi2);
    m.weight = std::exp(-0.5 * dchi2 / temp);
    sum_w += m.weight;
  }
  if (sum_w > 0.0) {
    for (auto& m : modes) m.weight /= sum_w;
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

  // Intrinsic Fréchet (Karcher) mean on SE(3) starting from primary mode.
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

  // Moment-matched second-moment covariance in left-tangent space at mixture_pose:
  //   Cov = sum_k w_k * (J_l^-1(e_k) * Cov_k * J_l^-1(e_k)^T + e_k * e_k^T)
  const SE3 mean_inv = mixture_pose.inverse();
  Mat6 mix_cov = mat6_zero();
  for (const auto& m : modes) {
    if (m.weight < 1e-15) continue;
    const Vec6 e = log_se3(m.pose.compose(mean_inv));
    const Mat6 Jinv = left_jacobian_inv_se3(e);
    const Mat6 transported = mat6_sandwich(Jinv, m.cov);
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
  const Mat6 Ad = adjoint(T_left);
  for (auto& m : out.modes) {
    m.pose = T_left.compose(m.pose);
    m.cov = mat6_sandwich(Ad, m.cov);
  }
  out.recompute_mixture();
  return out;
}

PoseWithCovariance PoseWithCovariance::compose(const SE3& T_right) const noexcept {
  PoseWithCovariance out = *this;
  if (!valid || modes.empty()) return out;
  // Left-perturbation covariance is invariant under right multiplication!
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
    const Mat6 Ad_inv = adjoint(m.pose);
    m.cov = mat6_sandwich(Ad_inv, m.cov);
  }
  out.recompute_mixture();
  return out;
}

Mat3 PoseWithCovariance::position_yaw_covariance() const noexcept {
  const Vec3& t = modes.empty() ? pose.t : mixture_pose.t;
  // Under left perturbation xi = [rho; phi], delta_t = rho - [t]_x * phi:
  //   Row 0 (delta_t_x): [1, 0, 0, 0, +t_z, -t_y]
  //   Row 1 (delta_t_y): [0, 1, 0, -t_z, 0, +t_x]
  //   Row 2 (delta_yaw): [0, 0, 0, 0, 0, 1]
  const double J[3][6] = {
      {1.0, 0.0, 0.0, 0.0, +t[2], -t[1]},
      {0.0, 1.0, 0.0, -t[2], 0.0, +t[0]},
      {0.0, 0.0, 0.0, 0.0, 0.0, 1.0},
  };
  Mat3 out = mat3_zero();
  for (int i = 0; i < 3; ++i) {
    double Jcov[6]{};
    for (int k = 0; k < 6; ++k) {
      double s = 0.0;
      for (int m = 0; m < 6; ++m) {
        s += J[i][m] * cov[m * 6 + k];
      }
      Jcov[k] = s;
    }
    for (int j = i; j < 3; ++j) {
      double s = 0.0;
      for (int k = 0; k < 6; ++k) {
        s += Jcov[k] * J[j][k];
      }
      out[i * 3 + j] = s;
      out[j * 3 + i] = s;
    }
  }
  return out;
}

namespace detail {
Vec6 z_prior_left_jacobian(const SE3& T) noexcept {
  return {0.0, 0.0, 1.0, +T.t[1], -T.t[0], 0.0};
}
}  // namespace detail

// ============================================================================
// GyroHistory Ring Buffer Implementation
// ============================================================================

void GyroHistory::push(const GyroSample& sample) {
  if (samples_.empty() || sample.timestamp_s >= samples_.back().timestamp_s) {
    samples_.push_back(sample);
  } else {
    auto it = std::lower_bound(
        samples_.begin(), samples_.end(), sample.timestamp_s,
        [](const GyroSample& s, double t) { return s.timestamp_s < t; });
    samples_.insert(it, sample);
  }
  if (samples_.size() > capacity_) {
    samples_.erase(samples_.begin(),
                   samples_.begin() + static_cast<ptrdiff_t>(samples_.size() - capacity_));
  }
}

bool GyroHistory::interpolate(double timestamp_s, GyroSample& out) const noexcept {
  if (samples_.empty()) return false;
  if (samples_.size() == 1 || timestamp_s <= samples_.front().timestamp_s) {
    out = samples_.front();
    out.timestamp_s = timestamp_s;
    return true;
  }
  if (timestamp_s >= samples_.back().timestamp_s) {
    out = samples_.back();
    out.timestamp_s = timestamp_s;
    return true;
  }

  auto it = std::lower_bound(
      samples_.begin(), samples_.end(), timestamp_s,
      [](const GyroSample& s, double t) { return s.timestamp_s < t; });
  const GyroSample& s1 = *it;
  const GyroSample& s0 = *(it - 1);
  const double dt = s1.timestamp_s - s0.timestamp_s;
  const double alpha = (dt > 1e-12) ? std::clamp((timestamp_s - s0.timestamp_s) / dt, 0.0, 1.0) : 0.0;

  out.timestamp_s = timestamp_s;
  // Unwrap-safe linear yaw interpolation across +/-pi
  const double dyaw = wrap_angle_pi(s1.yaw_rad - s0.yaw_rad);
  out.yaw_rad = wrap_angle_pi(s0.yaw_rad + alpha * dyaw);

  // Linear angular velocity interpolation
  for (int i = 0; i < 3; ++i) {
    out.angular_velocity[i] =
        (1.0 - alpha) * s0.angular_velocity[i] + alpha * s1.angular_velocity[i];
  }

  // Exact SO(3) SLERP if both samples have full orientation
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

    // Unproject corner captured at t = t0 + dt to camera ray at time t,
    // rotate back to mid-frame t0 via R(+omega * dt), and re-project!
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
  auto it = tracks_.find(key);
  if (it != tracks_.end()) {
    const TrackState& prev = it->second;
    const double frame_dt = curr.timestamp_s - prev.timestamp_s;
    if (frame_dt >= cfg_.min_track_dt_s && frame_dt <= cfg_.max_track_dt_s) {
      for (size_t i = 0; i < 4; ++i) {
        // Exact elapsed time between corner i's two exposure instants:
        const double corner_elapsed = frame_dt + (curr.corner_dt_s[i] - prev.corner_dt_s[i]);
        if (corner_elapsed < cfg_.min_track_dt_s) continue;
        const double vu = (curr.raw_corners[i][0] - prev.raw_corners[i][0]) / corner_elapsed;
        const double vv = (curr.raw_corners[i][1] - prev.raw_corners[i][1]) / corner_elapsed;
        const double speed = std::hypot(vu, vv);
        if (speed <= cfg_.max_corner_speed_px_s) {
          // Shift corner from exposure instant (t0 + dt_i) back to mid-frame t0
          out.corners[i][0] = curr.raw_corners[i][0] - vu * curr.corner_dt_s[i];
          out.corners[i][1] = curr.raw_corners[i][1] - vv * curr.corner_dt_s[i];
        }
      }
    }
  }

  tracks_[key] = curr;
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

  // If rolling shutter velocity is provided, deskew rays for IPPE initialization,
  // while embedding exact time-varying T(t(v)) inside the LM residual!
  const TagObservation init_obs =
      (opts.rolling_shutter.active && camera.readout_time_s != 0.0)
          ? RollingShutterCorrector::deskew_gyro(obs, camera, opts.rolling_shutter)
          : obs;

  std::array<Vec2, 4> norm_corners{};
  for (size_t i = 0; i < 4; ++i) {
    const Vec3 ray = camera.unproject(init_obs.corners[i][0], init_obs.corners[i][1]);
    norm_corners[i] = {ray[0], ray[1]};
  }

  const IppeResult ippe = solve_ippe_square(norm_corners, obs.tag_size_m);
  if (!ippe.valid) return result;

  // Build 4 anisotropic corner factors against raw distorted pixels.
  const auto obj_corners = tag_object_corners(obs.tag_size_m);
  std::vector<CornerFactor> factors;
  factors.reserve(4);
  for (int i = 0; i < 4; ++i) {
    CornerFactor f;
    f.p_obj = obj_corners[static_cast<size_t>(i)];
    f.u_obs = obs.corners[static_cast<size_t>(i)][0];
    f.v_obs = obs.corners[static_cast<size_t>(i)][1];
    f.info_2x2 = invert_cov_2x2(obs.effective_corner_cov(i));
    f.camera = &camera;
    f.T_cam_robot = SE3::identity();
    compute_rs_transform(opts.rolling_shutter, camera, f.u_obs, f.v_obs,
                         f.R_rs, f.t_rs, f.has_rs);
    f.tag_index = 0;
    factors.push_back(f);
  }

  const std::array<SE3, 2> seeds = {ippe.T1, ippe.T2};
  for (const auto& seed : seeds) {
    if (!(seed.t[2] > 1e-4)) continue;
    const auto refined = refine_camera_pose_lm(
        seed, factors, nullptr, opts.max_lm_iters, opts.lm_tol, RobustLoss::None, 0.0);
    if (!refined.valid) continue;

    PoseHypothesis hyp;
    hyp.pose = refined.pose;
    hyp.cov = invert_fim_6x6_centered(
        refined.fim, refined.pose.t, 1e10, 1e-12, opts.correlation_slack);
    hyp.reproj_rms_px = refined.reproj_rms_px;
    hyp.weighted_chi2 = refined.weighted_chi2;
    insert_unique_mode(result.modes, hyp, 0.02, 0.01);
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

  // Match observations to field layout and build factors + 3D-2D pairs.
  struct MatchedTag {
    const TagObservation* obs = nullptr;
    const TagFieldEntry* entry = nullptr;
    int first_factor_idx = 0;
  };
  std::vector<MatchedTag> matched;
  std::vector<CornerFactor> factors;
  std::vector<Vec3> pts_3d;
  std::vector<Vec2> norm_rays;

  matched.reserve(observations.size());
  factors.reserve(observations.size() * 4);
  pts_3d.reserve(observations.size() * 4);
  norm_rays.reserve(observations.size() * 4);

  for (const auto& obs : observations) {
    const TagFieldEntry* entry = layout.find(obs.tag_id);
    if (!entry) continue;

    const int tag_idx = static_cast<int>(matched.size());
    matched.push_back(MatchedTag{&obs, entry, static_cast<int>(factors.size())});

    const double tag_size = (entry->tag_size_m > 1e-6) ? entry->tag_size_m : obs.tag_size_m;
    const auto local_corners = tag_object_corners(tag_size);

    const TagObservation init_obs =
        (opts.rolling_shutter.active && camera.readout_time_s != 0.0)
            ? RollingShutterCorrector::deskew_gyro(obs, camera, opts.rolling_shutter)
            : obs;

    for (int c = 0; c < 4; ++c) {
      const Vec3 p_field = entry->T_field_tag.transform_point(local_corners[static_cast<size_t>(c)]);
      const Vec3 ray = camera.unproject(init_obs.corners[static_cast<size_t>(c)][0],
                                        init_obs.corners[static_cast<size_t>(c)][1]);
      pts_3d.push_back(p_field);
      norm_rays.push_back({ray[0], ray[1]});

      CornerFactor f;
      f.p_obj = p_field;
      f.u_obs = obs.corners[static_cast<size_t>(c)][0];
      f.v_obs = obs.corners[static_cast<size_t>(c)][1];
      f.info_2x2 = invert_cov_2x2(obs.effective_corner_cov(c));
      f.camera = &camera;
      f.T_cam_robot = SE3::identity();
      compute_rs_transform(opts.rolling_shutter, camera, f.u_obs, f.v_obs,
                           f.R_rs, f.t_rs, f.has_rs);
      f.tag_index = tag_idx;
      factors.push_back(f);
    }
  }

  if (matched.empty()) return result;

  // Special case: single matched tag delegates cleanly to IPPE-Square!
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
    // T_cam_field = T_cam_tag * T_field_tag^-1
    return cam_tag.compose(matched[0].entry->T_field_tag.inverse());
  }

  // Helper: compute per-tag chi^2 for pose T.
  auto eval_worst_tag_chi2 = [&](const SE3& T,
                                 const std::vector<uint8_t>& t_active,
                                 int& worst_tag_out,
                                 double& worst_chi2_out) {
    worst_tag_out = -1;
    worst_chi2_out = 0.0;
    for (size_t m = 0; m < matched.size(); ++m) {
      if (!t_active[m]) continue;
      double tag_chi2 = 0.0;
      const int base = matched[m].first_factor_idx;
      for (int c = 0; c < 4; ++c) {
        const CornerFactor& f = factors[static_cast<size_t>(base + c)];
        const Vec3 X0 = T.transform_point(f.p_obj);
        const Vec3 Xc = f.has_rs ? vec3_add(mat3_vec(f.R_rs, X0), f.t_rs) : X0;
        if (!(Xc[2] > 1e-4)) {
          tag_chi2 = 1e12;
          break;
        }
        const auto pr = f.camera->project(Xc);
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
      if (tag_chi2 > worst_chi2_out) {
        worst_chi2_out = tag_chi2;
        worst_tag_out = static_cast<int>(m);
      }
    }
  };

  // Stage 1: Global SQPnP initialization.
  std::vector<SE3> seeds;
  const SqpnpResult sqpnp = solve_sqpnp(pts_3d, norm_rays);
  if (sqpnp.valid) {
    for (const auto& cand : sqpnp.candidates) {
      seeds.push_back(cand);
    }
  }

  std::vector<uint8_t> tag_active(matched.size(), 1);
  std::vector<uint8_t> factor_active(factors.size(), 1);
  int active_tag_count = static_cast<int>(matched.size());

  // Fast path: refine best SQPnP seed first; if all tags are clean inliers, skip
  // expensive per-tag IPPE fallback seeds!
  bool fast_path_clean = false;
  LmRefineResult primary;
  if (!seeds.empty()) {
    const auto r0 = refine_camera_pose_lm(
        seeds[0], factors, nullptr, opts.max_lm_iters, opts.lm_tol,
        opts.robust_loss, opts.robust_delta);
    if (r0.valid) {
      int wt = -1;
      double wc = 0.0;
      eval_worst_tag_chi2(r0.pose, tag_active, wt, wc);
      if (wc <= opts.outlier_tag_chi2_threshold) {
        // Every tag is cleanly explained! Polish with unweighted ML if robust loss was active.
        if (opts.robust_loss == RobustLoss::None) {
          primary = r0;
        } else {
          primary = refine_camera_pose_lm(
              r0.pose, factors, nullptr, opts.max_lm_iters, opts.lm_tol,
              RobustLoss::None, 0.0);
        }
        fast_path_clean = primary.valid;
      }
    }
  }

  // Fallback path (outlier detected or SQPnP didn't converge cleanly on all tags):
  // generate per-tag IPPE seeds, rank with bounded MSAC, and screen outliers with
  // redescending Cauchy IRLS so gross outliers can never pull inliers past the gate.
  if (!fast_path_clean) {
    for (size_t m = 0; m < matched.size(); ++m) {
      const int base = matched[m].first_factor_idx;
      std::array<Vec2, 4> tag_rays{};
      for (int c = 0; c < 4; ++c) {
        tag_rays[static_cast<size_t>(c)] = norm_rays[static_cast<size_t>(base + c)];
      }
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
    std::vector<RankedSeed> ranked;
    ranked.reserve(seeds.size());
    const double msac_cap = std::max(opts.robust_delta, 3.0);
    for (const auto& s : seeds) {
      const double sc = score_camera_pose_msac(s, factors, msac_cap);
      bool dup = false;
      for (auto& ex : ranked) {
        if (rotation_distance_rad(ex.T.R, s.R) < 0.05 &&
            translation_distance_m(ex.T.t, s.t) < 0.05) {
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

    // When outlier rejection is enabled, use redescending Cauchy IRLS for initial
    // outlier screening so gross outliers (15+ px) have bounded, vanishing pull.
    const RobustLoss screen_loss =
        (opts.enable_outlier_rejection && opts.robust_loss != RobustLoss::None)
            ? RobustLoss::Cauchy
            : opts.robust_loss;

    const size_t max_refine_seeds = std::min<size_t>(ranked.size(), 4);
    LmRefineResult best_irls;
    double best_msac = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < max_refine_seeds; ++i) {
      const auto r = refine_camera_pose_lm(
          ranked[i].T, factors, nullptr, opts.max_lm_iters, opts.lm_tol,
          screen_loss, opts.robust_delta);
      if (!r.valid) continue;
      const double sc = (opts.robust_loss == RobustLoss::None)
                            ? r.weighted_chi2
                            : score_camera_pose_msac(r.pose, factors, msac_cap);
      if (sc < best_msac) {
        best_msac = sc;
        best_irls = r;
      }
    }
    if (!best_irls.valid) return result;

    SE3 current_best = best_irls.pose;

    if (opts.enable_outlier_rejection && matched.size() >= 2) {
      while (active_tag_count >= 2) {
        int worst_tag = -1;
        double worst_chi2 = 0.0;
        eval_worst_tag_chi2(current_best, tag_active, worst_tag, worst_chi2);

        if (worst_tag < 0 || worst_chi2 <= opts.outlier_tag_chi2_threshold) {
          break;
        }

        tag_active[static_cast<size_t>(worst_tag)] = 0;
        const int base = matched[static_cast<size_t>(worst_tag)].first_factor_idx;
        for (int c = 0; c < 4; ++c) factor_active[static_cast<size_t>(base + c)] = 0;
        --active_tag_count;

        const auto r = refine_camera_pose_lm(
            current_best, factors, &factor_active, opts.max_lm_iters, opts.lm_tol,
            screen_loss, opts.robust_delta);
        if (r.valid) current_best = r.pose;
      }
    }

    // Polish with caller-configured robust loss, then final unweighted ML on clean inliers.
    if (opts.robust_loss != RobustLoss::None) {
      const auto r_rob = refine_camera_pose_lm(
          current_best, factors, &factor_active, opts.max_lm_iters, opts.lm_tol,
          opts.robust_loss, opts.robust_delta);
      if (r_rob.valid) current_best = r_rob.pose;
    }

    primary = refine_camera_pose_lm(
        current_best, factors, &factor_active, opts.max_lm_iters, opts.lm_tol,
        RobustLoss::None, 0.0);
    if (!primary.valid) return result;
  }

  // Compute centroid of active 3D points (used both for centered FIM regularization
  // and for coplanar layout SVD).
  Vec3 centroid{0.0, 0.0, 0.0};
  int active_corner_cnt = 0;
  for (size_t idx = 0; idx < factors.size(); ++idx) {
    if (!factor_active[idx]) continue;
    centroid[0] += pts_3d[idx][0];
    centroid[1] += pts_3d[idx][1];
    centroid[2] += pts_3d[idx][2];
    ++active_corner_cnt;
  }
  if (active_corner_cnt > 0) {
    centroid = vec3_scale(centroid, 1.0 / static_cast<double>(active_corner_cnt));
  }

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

  // Near-coplanar layout check via 3D point covariance SVD & mirror-path search.
  if (opts.check_coplanar_ambiguity && active_corner_cnt >= 4) {
    Mat3 C3 = mat3_zero();
    const double inv_n = 1.0 / static_cast<double>(active_corner_cnt);
    for (size_t idx = 0; idx < factors.size(); ++idx) {
      if (!factor_active[idx]) continue;
      const Vec3 d = vec3_sub(pts_3d[idx], centroid);
      for (int a = 0; a < 3; ++a) {
        for (int b = a; b < 3; ++b) {
          C3[a * 3 + b] += d[a] * d[b] * inv_n;
        }
      }
    }
    C3[3] = C3[1]; C3[6] = C3[2]; C3[7] = C3[5];
    Vec3 evals{};
    Mat3 evecs{};
    jacobi_eigen_symmetric_3x3(C3, evals, evecs);

    if (evals[2] > 1e-12 && evals[0] < 1e-3 * evals[2]) {
      std::vector<Vec3> inlier_pts;
      std::vector<Vec2> inlier_rays;
      inlier_pts.reserve(static_cast<size_t>(active_corner_cnt));
      inlier_rays.reserve(static_cast<size_t>(active_corner_cnt));
      for (size_t idx = 0; idx < factors.size(); ++idx) {
        if (!factor_active[idx]) continue;
        inlier_pts.push_back(pts_3d[idx]);
        inlier_rays.push_back(norm_rays[idx]);
      }

      // Near-coplanar tags! Plane normal is smallest eigenvector (column 0).
      const Vec3 n_plane{evecs[0], evecs[3], evecs[6]};
      const Vec3 c_cam = primary.pose.transform_point(centroid);
      const double c_norm = vec3_norm(c_cam);
      if (c_norm > 1e-6) {
        const Vec3 v_c = vec3_scale(c_cam, 1.0 / c_norm);
        // Householder reflections: R_mirror = (I - 2 v_c v_c^T) R_1 (I - 2 n_p n_p^T)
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

        // Evaluate along geodesic path between primary and mirror poses (tau = 1.0, 0.5).
        const std::array<double, 2> taus = {1.0, 0.5};
        for (double tau : taus) {
          const Mat3 R_seed = mat3_mul(primary.pose.R, exp_so3(vec3_scale(dphi, tau)));
          Vec3 t_seed{0.0, 0.0, 0.0};
          if (!solve_optimal_translation(R_seed, inlier_pts.data(), inlier_rays.data(),
                                         static_cast<int>(inlier_pts.size()), t_seed)) {
            continue;
          }
          if (!(t_seed[2] > 1e-4)) continue;
          const auto alt = refine_camera_pose_lm(
              SE3{R_seed, t_seed}, factors, &factor_active, opts.max_lm_iters, opts.lm_tol,
              RobustLoss::None, 0.0);
          if (!alt.valid) continue;
          PoseHypothesis hyp;
          hyp.pose = alt.pose;
          const Vec3 alt_center_cam = alt.pose.transform_point(centroid);
          hyp.cov = invert_fim_6x6_centered(
              alt.fim, alt_center_cam, 1e10, 1e-12, opts.correlation_slack);
          hyp.reproj_rms_px = alt.reproj_rms_px;
          hyp.weighted_chi2 = alt.weighted_chi2;
          insert_unique_mode(result.modes, hyp, 0.035, 0.02);
        }
      }
    }
  }

  result.inlier_tags = active_tag_count;
  result.rejected_tags = static_cast<int>(matched.size()) - active_tag_count;
  result.recompute_mixture(opts.bimodal_temperature);
  return result;
}

// ============================================================================
// Top-Level Solver 3: IMU / Gravity / Heading-Constrained MAP Pose Solver
// ============================================================================

PoseWithCovariance solve_with_imu_prior(const std::vector<TagObservation>& observations,
                                        const TagFieldLayout& layout,
                                        const CameraModel& camera,
                                        const SE3& T_robot_cam,
                                        const ImuPrior& imu_prior,
                                        const MultiTagPoseOptions& opts) {
  CameraRig rig;
  int32_t cam_id = observations.empty() ? 0 : observations[0].camera_id;
  rig.add_camera(cam_id, camera, T_robot_cam, opts.rolling_shutter);
  // Also ensure any other camera_id in observations maps to this single camera.
  for (const auto& obs : observations) {
    if (!rig.find(obs.camera_id)) {
      rig.add_camera(obs.camera_id, camera, T_robot_cam, opts.rolling_shutter);
    }
  }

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

  return solve_multi_camera(observations, layout, rig, mopts);
}

PoseWithCovariance solve_with_imu_prior(const TagObservation& obs,
                                        const SE3& T_field_tag,
                                        const CameraModel& camera,
                                        const SE3& T_robot_cam,
                                        const ImuPrior& imu_prior,
                                        const MultiTagPoseOptions& opts) {
  TagFieldLayout layout;
  layout.add_tag(obs.tag_id, T_field_tag, obs.tag_size_m);
  return solve_with_imu_prior(std::vector<TagObservation>{obs}, layout, camera,
                              T_robot_cam, imu_prior, opts);
}

// ============================================================================
// Top-Level Solver 4: Generalized Multi-Camera Rig Solver (+ Optional IMU Prior)
// ============================================================================

PoseWithCovariance solve_multi_camera(const std::vector<TagObservation>& observations,
                                      const TagFieldLayout& layout,
                                      const CameraRig& rig,
                                      const MultiCameraOptions& opts) {
  PoseWithCovariance result;
  if (observations.empty() || layout.empty() || rig.empty()) return result;

  struct MatchedObs {
    const TagObservation* obs = nullptr;
    const TagFieldEntry* tag = nullptr;
    const CameraRigEntry* cam_entry = nullptr;
    SE3 T_cam_robot;
    int first_factor_idx = 0;
    std::array<Vec2, 4> init_rays{};
    std::array<Vec3, 4> field_pts{};
  };

  std::vector<MatchedObs> matched;
  std::vector<CornerFactor> factors;
  matched.reserve(observations.size());
  factors.reserve(observations.size() * 4);

  double avg_timestamp = 0.0;
  for (const auto& obs : observations) {
    const TagFieldEntry* tag = layout.find(obs.tag_id);
    const CameraRigEntry* cam_entry = rig.find(obs.camera_id);
    if (!tag || !cam_entry) continue;

    MatchedObs mo;
    mo.obs = &obs;
    mo.tag = tag;
    mo.cam_entry = cam_entry;
    mo.T_cam_robot = cam_entry->T_robot_cam.inverse();
    mo.first_factor_idx = static_cast<int>(factors.size());

    const double tag_size = (tag->tag_size_m > 1e-6) ? tag->tag_size_m : obs.tag_size_m;
    const auto local_corners = tag_object_corners(tag_size);

    const TagObservation init_obs =
        (cam_entry->rolling_shutter.active && cam_entry->camera.readout_time_s != 0.0)
            ? RollingShutterCorrector::deskew_gyro(obs, cam_entry->camera, cam_entry->rolling_shutter)
            : obs;

    const int tag_idx = static_cast<int>(matched.size());
    for (int c = 0; c < 4; ++c) {
      const Vec3 p_field = tag->T_field_tag.transform_point(local_corners[static_cast<size_t>(c)]);
      const Vec3 ray = cam_entry->camera.unproject(init_obs.corners[static_cast<size_t>(c)][0],
                                                   init_obs.corners[static_cast<size_t>(c)][1]);
      mo.field_pts[static_cast<size_t>(c)] = p_field;
      mo.init_rays[static_cast<size_t>(c)] = {ray[0], ray[1]};

      CornerFactor f;
      f.p_obj = p_field;
      f.u_obs = obs.corners[static_cast<size_t>(c)][0];
      f.v_obs = obs.corners[static_cast<size_t>(c)][1];
      f.info_2x2 = invert_cov_2x2(obs.effective_corner_cov(c));
      f.camera = &cam_entry->camera;
      f.T_cam_robot = mo.T_cam_robot;
      compute_rs_transform(cam_entry->rolling_shutter, cam_entry->camera,
                           f.u_obs, f.v_obs, f.R_rs, f.t_rs, f.has_rs);
      f.tag_index = tag_idx;
      factors.push_back(f);
    }
    avg_timestamp += obs.timestamp_s;
    matched.push_back(mo);
  }

  if (matched.empty()) return result;
  avg_timestamp /= static_cast<double>(matched.size());

  const ResolvedImuPrior imu = resolve_imu_prior(opts.imu_prior, avg_timestamp);

  // Build multi-seed list of candidate T_field_robot poses:
  //   1. Per-observation IPPE-Square dual hypotheses (both true & flipped modes!)
  //   2. Per-camera SQPnP when a camera sees >= 2 tags
  //   3. IMU-rotation-guided seed (using R_field_robot_prior + closed-form optimal translation!)
  std::vector<SE3> seeds;

  // Group observations by camera_id for per-camera SQPnP.
  std::unordered_map<int32_t, std::vector<size_t>> cam_groups;
  for (size_t i = 0; i < matched.size(); ++i) {
    cam_groups[matched[i].obs->camera_id].push_back(i);

    const double tag_size = (matched[i].tag->tag_size_m > 1e-6)
                                ? matched[i].tag->tag_size_m
                                : matched[i].obs->tag_size_m;
    const IppeResult ippe = solve_ippe_square(matched[i].init_rays, tag_size);
    if (ippe.valid) {
      // T_field_robot = T_field_tag * T_cam_tag^-1 * T_robot_cam^-1
      for (const SE3& T_ct : {ippe.T1, ippe.T2}) {
        if (!(T_ct.t[2] > 1e-4)) continue;
        const SE3 T_fr = matched[i].tag->T_field_tag
                             .compose(T_ct.inverse())
                             .compose(matched[i].T_cam_robot);
        seeds.push_back(T_fr);
      }
    }
  }

  for (const auto& [cid, indices] : cam_groups) {
    if (indices.size() < 2) continue;
    std::vector<Vec3> pts_c;
    std::vector<Vec2> rays_c;
    pts_c.reserve(indices.size() * 4);
    rays_c.reserve(indices.size() * 4);
    for (size_t idx : indices) {
      for (int c = 0; c < 4; ++c) {
        pts_c.push_back(matched[idx].field_pts[static_cast<size_t>(c)]);
        rays_c.push_back(matched[idx].init_rays[static_cast<size_t>(c)]);
      }
    }
    const SqpnpResult sq = solve_sqpnp(pts_c, rays_c);
    if (sq.valid) {
      const SE3& T_cr = matched[indices[0]].T_cam_robot;
      for (const auto& T_cf : sq.candidates) {
        // T_field_robot = T_cam_field^-1 * T_cam_robot
        seeds.push_back(T_cf.inverse().compose(T_cr));
      }
    }
  }

  // IMU-rotation-guided seed: fix R_fr = R_prior, solve linear optimal t_fr across all cameras!
  if (imu.active) {
    const Mat3 R_rf = mat3_transpose(imu.R_field_robot_prior);
    // For each corner: p_c = R_cr * R_rf * (p_f - t_fr) + t_cr = q - R_cf * t_fr
    // Ray constraint: x * p_c.z - p_c.x = 0,  y * p_c.z - p_c.y = 0
    // => (R_cf[0] - x*R_cf[2]) . t_fr = q.x - x*q.z
    // => (R_cf[1] - y*R_cf[2]) . t_fr = q.y - y*q.z
    Mat3 M = mat3_zero();
    Vec3 rhs{0.0, 0.0, 0.0};
    for (const auto& mo : matched) {
      const Mat3 R_cf = mat3_mul(mo.T_cam_robot.R, R_rf);
      for (int c = 0; c < 4; ++c) {
        const Vec3 q = vec3_add(mat3_vec(R_cf, mo.field_pts[static_cast<size_t>(c)]),
                                mo.T_cam_robot.t);
        const double x = mo.init_rays[static_cast<size_t>(c)][0];
        const double y = mo.init_rays[static_cast<size_t>(c)][1];
        const Vec3 a1{R_cf[0] - x * R_cf[6], R_cf[1] - x * R_cf[7], R_cf[2] - x * R_cf[8]};
        const Vec3 a2{R_cf[3] - y * R_cf[6], R_cf[4] - y * R_cf[7], R_cf[5] - y * R_cf[8]};
        const double b1 = q[0] - x * q[2];
        const double b2 = q[1] - y * q[2];
        for (int r = 0; r < 3; ++r) {
          rhs[r] += a1[r] * b1 + a2[r] * b2;
          for (int k = 0; k < 3; ++k) {
            M[r * 3 + k] += a1[r] * a1[k] + a2[r] * a2[k];
          }
        }
      }
    }
    if (imu.has_z_prior) {
      M[8] += imu.z_info * 1e-4;
      rhs[2] += imu.z_info * 1e-4 * imu.floor_z_m;
    }
    Vec3 t_imu{0.0, 0.0, 0.0};
    if (cholesky_solve_3x3(M, rhs, t_imu)) {
      seeds.push_back(SE3{imu.R_field_robot_prior, t_imu});
    }
  }

  if (seeds.empty()) return result;

  // Deduplicate and rank all seeds by bounded MSAC + IMU MAP cost so gross
  // cross-camera outliers cannot hijack seed ranking.
  struct RankedSeed {
    SE3 T;
    double score = 0.0;
  };
  std::vector<RankedSeed> ranked;
  ranked.reserve(seeds.size());
  const double msac_cap = std::max(opts.robust_delta, 3.0);
  for (const auto& s : seeds) {
    const double sc = score_robot_pose_msac(s, factors, imu, msac_cap);
    bool dup = false;
    for (auto& ex : ranked) {
      if (rotation_distance_rad(ex.T.R, s.R) < 0.05 &&
          translation_distance_m(ex.T.t, s.t) < 0.05) {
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

  // Use None loss when only a single tag is observed (outliers can't be rejected on 1 tag).
  // Use redescending Cauchy IRLS during outlier screening when outlier rejection is enabled.
  const RobustLoss active_loss = (matched.size() >= 2) ? opts.robust_loss : RobustLoss::None;
  const RobustLoss screen_loss =
      (matched.size() >= 2 && opts.enable_outlier_rejection && active_loss != RobustLoss::None)
          ? RobustLoss::Cauchy
          : active_loss;

  // Refine top distinct seeds with IRLS LM.
  const size_t max_refine = std::min<size_t>(ranked.size(), 6);
  LmRefineResult best_irls;
  double best_msac = std::numeric_limits<double>::infinity();
  std::vector<SE3> refined_seeds;
  refined_seeds.reserve(max_refine);

  for (size_t i = 0; i < max_refine; ++i) {
    const auto r = refine_robot_pose_lm(
        ranked[i].T, factors, nullptr, imu, opts.max_lm_iters, opts.lm_tol,
        screen_loss, opts.robust_delta);
    if (r.valid) {
      refined_seeds.push_back(r.pose);
      const double sc = (active_loss == RobustLoss::None)
                            ? r.weighted_chi2
                            : score_robot_pose_msac(r.pose, factors, imu, msac_cap);
      if (sc < best_msac) {
        best_msac = sc;
        best_irls = r;
      }
    }
  }
  if (!best_irls.valid) return result;

  // Cross-camera per-tag chi^2 outlier gating & iterative worst-tag drop.
  std::vector<uint8_t> tag_active(matched.size(), 1);
  std::vector<uint8_t> factor_active(factors.size(), 1);
  int active_tag_count = static_cast<int>(matched.size());
  SE3 current_best = best_irls.pose;

  if (opts.enable_outlier_rejection && matched.size() >= 2) {
    while (active_tag_count >= 2) {
      int worst_tag = -1;
      double worst_chi2 = 0.0;
      const SE3 T_rf = current_best.inverse();
      for (size_t m = 0; m < matched.size(); ++m) {
        if (!tag_active[m]) continue;
        double tag_chi2 = 0.0;
        const int base = matched[m].first_factor_idx;
        const SE3 T_cf = matched[m].T_cam_robot.compose(T_rf);
        for (int c = 0; c < 4; ++c) {
          const CornerFactor& f = factors[static_cast<size_t>(base + c)];
          const Vec3 X0 = T_cf.transform_point(f.p_obj);
          const Vec3 Xc = f.has_rs ? vec3_add(mat3_vec(f.R_rs, X0), f.t_rs) : X0;
          if (!(Xc[2] > 1e-4)) {
            tag_chi2 = 1e12;
            break;
          }
          const auto pr = f.camera->project(Xc);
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
        if (tag_chi2 > worst_chi2) {
          worst_chi2 = tag_chi2;
          worst_tag = static_cast<int>(m);
        }
      }

      if (worst_tag < 0 || worst_chi2 <= opts.outlier_tag_chi2_threshold) {
        break;
      }

      tag_active[static_cast<size_t>(worst_tag)] = 0;
      const int base = matched[static_cast<size_t>(worst_tag)].first_factor_idx;
      for (int c = 0; c < 4; ++c) factor_active[static_cast<size_t>(base + c)] = 0;
      --active_tag_count;

      const auto r = refine_robot_pose_lm(
          current_best, factors, &factor_active, imu, opts.max_lm_iters, opts.lm_tol,
          screen_loss, opts.robust_delta);
      if (r.valid) current_best = r.pose;
    }
  }

  // Final pure-inlier MAP refinement for primary + distinct secondary modes.
  auto add_mode_from_seed = [&](const SE3& seed_T) {
    const auto r = refine_robot_pose_lm(
        seed_T, factors, &factor_active, imu, opts.max_lm_iters, opts.lm_tol,
        RobustLoss::None, 0.0);
    if (!r.valid) return;
    PoseHypothesis hyp;
    hyp.pose = r.pose;
    hyp.cov = invert_fim_6x6_centered(
        r.fim, r.pose.t, 1e10, 1e-12, opts.correlation_slack);
    hyp.reproj_rms_px = r.reproj_rms_px;
    hyp.weighted_chi2 = r.weighted_chi2;
    insert_unique_mode(result.modes, hyp, 0.03, 0.02);
  };

  add_mode_from_seed(current_best);
  for (const auto& s : refined_seeds) {
    if (rotation_distance_rad(s.R, current_best.R) < 0.05 &&
        translation_distance_m(s.t, current_best.t) < 0.03) {
      continue;
    }
    add_mode_from_seed(s);
  }

  if (result.modes.empty()) return result;
  result.inlier_tags = active_tag_count;
  result.rejected_tags = static_cast<int>(matched.size()) - active_tag_count;
  result.recompute_mixture(opts.bimodal_temperature);
  return result;
}

}  // namespace gpu_apriltags
