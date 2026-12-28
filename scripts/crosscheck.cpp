// Independent zero-warning C++17 cross-check for PC-122:
// (1) Exact non-perturbative blackbody boost Legendre projection quadrature
// (2) Exact 3D vector Bayesian posterior & 1,000,000-draw MC check for |d_int|
// (3) Exact RK4 integration of Kodama-Sasaki RD+MD superhorizon isocurvature ODE
// (4) Exact finite-beta Ellis-Baldwin Schechter quadrature
// (5) Exact DESI DR1 3D vector geometry & Schur-complement matrix conditioning
//
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror crosscheck.cpp -o crosscheck

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr double PI = 3.1415926535897932384626433832795;
constexpr double C_KMS = 299792.458;
constexpr double T0_MK = 2725.48;

double legendre_P(int ell, double mu) {
    if (ell == 0) return 1.0;
    if (ell == 1) return mu;
    double p0 = 1.0, p1 = mu;
    for (int k = 1; k < ell; ++k) {
        double p2 = ((2.0 * k + 1.0) * mu * p1 - k * p0) / (k + 1.0);
        p0 = p1;
        p1 = p2;
    }
    return p1;
}

template <typename F>
double composite_gl4(F func, double a, double b, int n_sub) {
    static const double gx[4] = {
        -0.8611363115940526, -0.3399810435848563,
         0.3399810435848563,  0.8611363115940526
    };
    static const double gw[4] = {
        0.3478548451374538, 0.6521451548625461,
        0.6521451548625461, 0.3478548451374538
    };
    double h = (b - a) / n_sub;
    double sum = 0.0;
    for (int i = 0; i < n_sub; ++i) {
        double mid = a + (i + 0.5) * h;
        for (int j = 0; j < 4; ++j) {
            sum += 0.5 * h * gw[j] * func(mid + 0.5 * h * gx[j]);
        }
    }
    return sum;
}

double ks_psi(double y) {
    if (y < 1e-2) {
        return (-y / 8.0) * (1.0 - 0.7 * y + 0.525 * y * y);
    }
    return -(16.0 + 8.0 * y - 2.0 * y * y + y * y * y - 16.0 * std::sqrt(1.0 + y)) /
           (5.0 * y * y * y);
}

double ks_rhs(double y, double psi) {
    return (-((5.0 * y + 6.0) / (1.0 + y)) * psi - y / (1.0 + y)) / (2.0 * y);
}

struct Vec3 {
    double x, y, z;
};

Vec3 lb_to_vec(double amp, double l_deg, double b_deg) {
    double lr = l_deg * PI / 180.0;
    double br = b_deg * PI / 180.0;
    return {amp * std::cos(br) * std::cos(lr),
            amp * std::cos(br) * std::sin(lr),
            amp * std::sin(br)};
}

double dot3(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

double norm3(const Vec3& a) {
    return std::sqrt(dot3(a, a));
}

double ang_sep_deg(double l1, double b1, double l2, double b2) {
    Vec3 u1 = lb_to_vec(1.0, l1, b1);
    Vec3 u2 = lb_to_vec(1.0, l2, b2);
    double d = dot3(u1, u2);
    if (d > 1.0) d = 1.0;
    if (d < -1.0) d = -1.0;
    return std::acos(d) * 180.0 / PI;
}

}  // namespace

int main() {
    // 1. Exact non-perturbative thermodynamic boost Legendre projection (beta = 0.1)
    const double beta = 0.1;
    const double gam = 1.0 / std::sqrt(1.0 - beta * beta);
    auto f_T = [&](double mu) { return 1.0 / (gam * (1.0 - beta * mu)) - 1.0; };
    double a0 = 0.5 * composite_gl4([&](double mu) { return f_T(mu) * legendre_P(0, mu); }, -1.0, 1.0, 64);
    double a1 = 1.5 * composite_gl4([&](double mu) { return f_T(mu) * legendre_P(1, mu); }, -1.0, 1.0, 64);
    double a2 = 2.5 * composite_gl4([&](double mu) { return f_T(mu) * legendre_P(2, mu); }, -1.0, 1.0, 64);
    double a3 = 3.5 * composite_gl4([&](double mu) { return f_T(mu) * legendre_P(3, mu); }, -1.0, 1.0, 64);
    double a1_exact = (3.0 / (2.0 * gam * beta)) * (std::log((1.0 + beta) / (1.0 - beta)) / beta - 2.0);
    double boost_err = std::fabs(a1 - a1_exact);

    // 2. Exact RK4 integration of Kodama-Sasaki ODE in ln(y) from y=1e-4 to y=3400
    double u_cur = std::log(1e-4);
    const double u_end = std::log(0.3111 / (1091.0 * 9.15e-5));
    const int n_rk = 4000;
    const double du = (u_end - u_cur) / n_rk;
    double psi = ks_psi(std::exp(u_cur));
    for (int i = 0; i < n_rk; ++i) {
        double y1 = std::exp(u_cur);
        double k1 = y1 * ks_rhs(y1, psi);
        double y2 = std::exp(u_cur + 0.5 * du);
        double k2 = y2 * ks_rhs(y2, psi + 0.5 * du * k1);
        double k3 = y2 * ks_rhs(y2, psi + 0.5 * du * k2);
        double y4 = std::exp(u_cur + du);
        double k4 = y4 * ks_rhs(y4, psi + du * k3);
        psi += (du / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        u_cur += du;
    }
    double y_dec = std::exp(u_end);
    double psi_dec_exact = ks_psi(y_dec);
    double ks_rk4_err = std::fabs(psi - psi_dec_exact);

    // 3. Finite-beta Ellis-Baldwin monopole integral check (p = 2 + 1.89*(1+1.06) = 5.8934, beta = 0.01)
    const double p_eb = 2.0 + 1.89 * (1.0 + 1.06);
    const double b_eb = 0.01;
    const double g_eb = 1.0 / std::sqrt(1.0 - b_eb * b_eb);
    double m0_eb = 0.5 * composite_gl4(
        [&](double mu) { return std::pow(1.0 / (g_eb * (1.0 - b_eb * mu)), p_eb); },
        -1.0, 1.0, 64);
    double m0_eb_lo = 1.0 + b_eb * b_eb * (p_eb - 2.0) * p_eb / 6.0;

    // 4. Deterministic 1,000,000-draw MC check of SMICA 3D |d_int| 95% credible upper bound
    const double s1 = 0.11;
    const double sA = std::sqrt(99.0 * 99.0 + 13.0 * 13.0);
    const double sD = std::sqrt(140.0 * 140.0 + 13.0 * 13.0);
    const double sL = 2.06e-4 * C_KMS / std::sqrt(3.0);
    const Vec3 d1_vec = lb_to_vec(369.82, 264.021, 48.253);
    const Vec3 bA_vec = lb_to_vec(300.0, 276.0, 51.0);
    const Vec3 bD_vec = lb_to_vec(390.0, 210.0, -2.0);
    const double w1 = 1.0 / (s1 * s1);
    const double wD = 1.0 / (sD * sD);
    const Vec3 mu_vec = {
        (w1 * d1_vec.x + wD * bD_vec.x) / (w1 + wD) - bA_vec.x,
        (w1 * d1_vec.y + wD * bD_vec.y) / (w1 + wD) - bA_vec.y,
        (w1 * d1_vec.z + wD * bD_vec.z) / (w1 + wD) - bA_vec.z
    };
    const double sig_tot_kms = std::sqrt(1.0 / (w1 + wD) + sA * sA + sL * sL);
    const double scale = T0_MK / C_KMS;
    const double mu_mK = norm3(mu_vec) * scale;
    const double sig_mK = sig_tot_kms * scale;

    const std::size_t N_MC = 1000000;
    std::mt19937_64 rng(20261227ULL);
    std::normal_distribution<double> nd(0.0, sig_mK);
    std::vector<float> samples;
    samples.reserve(N_MC);
    for (std::size_t i = 0; i < N_MC; ++i) {
        double dx = mu_mK + nd(rng);
        double dy = nd(rng);
        double dz = nd(rng);
        samples.push_back(static_cast<float>(std::sqrt(dx * dx + dy * dy + dz * dz)));
    }
    std::size_t idx95 = static_cast<std::size_t>(0.95 * static_cast<double>(N_MC));
    std::nth_element(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(idx95), samples.end());
    double mc_q95_mK = static_cast<double>(samples[idx95]);

    // 5. DESI DR1 QSO/LRG/ELG exact angular separation & polar-cap Schur condition number
    double sep_qso = ang_sep_deg(203.19, 17.03, 264.021, 48.253);
    double sep_lrg = ang_sep_deg(158.21, 52.79, 264.021, 48.253);
    double sep_elg = ang_sep_deg(337.03, -73.09, 264.021, 48.253);
    const double fs = 0.34;
    double schur_cond_034 = (3.0 - 2.0 * fs) / fs;

    // 6. Aberrated rest-frame blackbody quadrupole & octupole check at nu = 217 GHz
    //    (d_int = 0.0005, beta = D1 - d_int, D1 = 3.36208e-3 / 2725.48)
    const double nu0_GHz = (1.380649e-23 * 2.72548 / 6.62607015e-34) / 1e9;
    const double x217 = 217.0 / nu0_GHz;
    const double Q217 = (x217 / 2.0) * std::cosh(x217 / 2.0) / std::sinh(x217 / 2.0);
    const double b0_217 = 1.0 / (std::exp(x217) - 1.0);
    const double K_217 = x217 * std::exp(x217) / ((std::exp(x217) - 1.0) * (std::exp(x217) - 1.0));
    const double D1_obs = 3.36208e-3 / 2.72548;
    const double dint_t = 0.0005;
    const double beta_t = D1_obs - dint_t;
    const double gam_t = 1.0 / std::sqrt(1.0 - beta_t * beta_t);
    auto L_aberr = [&](double bv, double dv, double mup) {
        double gv = 1.0 / std::sqrt(1.0 - bv * bv);
        double mur = (mup - bv) / (1.0 - bv * mup);
        double arg = x217 * gv * (1.0 - bv * mup) / (1.0 + dv * mur);
        return (1.0 / (std::exp(arg) - 1.0) - b0_217) / K_217;
    };
    double p2_aberr = 2.5 * composite_gl4(
        [&](double mup) { return L_aberr(beta_t, dint_t, mup) * legendre_P(2, mup); }, -1.0, 1.0, 64);
    double p2_lo = (2.0 / 3.0) * (Q217 * D1_obs * D1_obs - dint_t * dint_t);
    double p2_aberr_err = std::fabs(p2_aberr - p2_lo);
    (void)gam_t;
    const double eps_fd = 1e-9;
    double p2_p = 2.5 * composite_gl4(
        [&](double mup) { return L_aberr(D1_obs - eps_fd, eps_fd, mup) * legendre_P(2, mup); }, -1.0, 1.0, 64);
    double p2_m = 2.5 * composite_gl4(
        [&](double mup) { return L_aberr(D1_obs + eps_fd, -eps_fd, mup) * legendre_P(2, mup); }, -1.0, 1.0, 64);
    double p2_slope_ratio = std::fabs(((p2_p - p2_m) / (2.0 * eps_fd)) / (-(2.0 / 3.0) * D1_obs));

    std::cout << std::setprecision(15);
    std::cout << "{\n";
    std::cout << "  \"boost_beta01_a0\": " << a0 << ",\n";
    std::cout << "  \"boost_beta01_a1\": " << a1 << ",\n";
    std::cout << "  \"boost_beta01_a2\": " << a2 << ",\n";
    std::cout << "  \"boost_beta01_a3\": " << a3 << ",\n";
    std::cout << "  \"boost_beta01_a1_err\": " << boost_err << ",\n";
    std::cout << "  \"ks_y_dec\": " << y_dec << ",\n";
    std::cout << "  \"ks_psi_dec_rk4\": " << psi << ",\n";
    std::cout << "  \"ks_psi_dec_exact\": " << psi_dec_exact << ",\n";
    std::cout << "  \"ks_rk4_err\": " << ks_rk4_err << ",\n";
    std::cout << "  \"eb_beta001_m0\": " << m0_eb << ",\n";
    std::cout << "  \"eb_beta001_m0_lo\": " << m0_eb_lo << ",\n";
    std::cout << "  \"smica_mu_mK\": " << mu_mK << ",\n";
    std::cout << "  \"smica_sig_mK\": " << sig_mK << ",\n";
    std::cout << "  \"smica_mc_q95_mK\": " << mc_q95_mK << ",\n";
    std::cout << "  \"mc_draws\": " << N_MC << ",\n";
    std::cout << "  \"desi_sep_qso_deg\": " << sep_qso << ",\n";
    std::cout << "  \"desi_sep_lrg_deg\": " << sep_lrg << ",\n";
    std::cout << "  \"desi_sep_elg_deg\": " << sep_elg << ",\n";
    std::cout << "  \"schur_cond_fsky034\": " << schur_cond_034 << ",\n";
    std::cout << "  \"aberr_217_p2_dint0005\": " << p2_aberr << ",\n";
    std::cout << "  \"aberr_217_p2_err\": " << p2_aberr_err << ",\n";
    std::cout << "  \"aberr_217_p2_slope_ratio\": " << p2_slope_ratio << "\n";
    std::cout << "}\n";
    return 0;
}
