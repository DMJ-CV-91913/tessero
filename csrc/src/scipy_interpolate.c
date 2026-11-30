/* scipy.interpolate ("interpolate." prefix -> Tessero\Interpolate facade).
 *
 *   interpolate.pchip_interpolate(xi, yi, x)     monotone piecewise-cubic (PCHIP) interpolation
 *   interpolate.PchipInterpolator(x, y, xnew)    PCHIP, evaluated form of the class
 *   interpolate.Akima1DInterpolator(x, y, xnew)  Akima piecewise-cubic
 *   interpolate.CubicSpline(x, y, xnew)          not-a-knot cubic spline
 *   interpolate.CubicHermiteSpline(x, y, dydx, xnew)   cubic Hermite with given derivatives
 *
 * Each builds the per-knot first derivatives d[k] its own way, then evaluates the piecewise cubic in the
 * Hermite basis (algebraically identical to SciPy's PPoly/BPoly forms up to basis-level rounding). The node
 * derivatives replicate SciPy's constructions exactly: PCHIP Fritsch-Carlson, Akima's extended-slope blend,
 * and the not-a-knot tridiagonal system (solved with the shared LAPACK dense solver).
 */
#include "fn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* an integer argument (degree, order, count) as a Python int in [lo, hi], or return its error: SciPy reads these
   through operator.index or "i" argument parsing, so a float is a TypeError, and NaN, the infinities and values
   outside int64 never reach a cast (fn.h) */
#define IP_INT(var, a, lo, hi, name) \
    int64_t var; \
    do { const int rc_ = fn_arg_i64(&(a), 1, (lo), (hi), (name), &var); if (rc_ != TSR_OK) return rc_; } while (0)

extern int sl_dense_solve(double *M, double *b, int64_t n, int64_t nrhs);   /* np_linalg.c (row-major dgesv) */
extern int sl_band_solve(double *ab, double *b, int64_t n, int kl, int ku);    /* np_linalg.c (LAPACK dgbsv) */

static double ip_sign(double v) { return v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0); }

/* Evaluate a piecewise cubic Hermite spline (knots x, values y, node derivatives d) at the points xq. */
static void ip_hermite(const double *x, const double *y, const double *d, int64_t n,
                       const double *xq, int64_t q, double *out)
{
    for (int64_t j = 0; j < q; j++) {
        const double v = xq[j];
        int64_t lo = 0, hi = n;                            /* searchsorted(x, v, side='right') */
        while (lo < hi) { const int64_t mid = (lo + hi) / 2; if (x[mid] <= v) lo = mid + 1; else hi = mid; }
        int64_t idx = lo - 1;
        if (idx < 0) idx = 0; else if (idx > n - 2) idx = n - 2;
        const double h = x[idx + 1] - x[idx], s = (v - x[idx]) / h, s2 = s * s, s3 = s2 * s;
        const double h00 = 2.0 * s3 - 3.0 * s2 + 1.0, h01 = -2.0 * s3 + 3.0 * s2;
        const double h10 = s3 - 2.0 * s2 + s, h11 = s3 - s2;
        out[j] = y[idx] * h00 + y[idx + 1] * h01 + d[idx] * h * h10 + d[idx + 1] * h * h11;
    }
}

/* SciPy PchipInterpolator._edge_case + _find_derivatives: shape-preserving monotone slopes d[0..n-1]. */
static double pchip_edge(double h0, double h1, double m0, double m1)
{
    double d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if (ip_sign(d) != ip_sign(m0)) d = 0.0;
    else if (ip_sign(m0) != ip_sign(m1) && fabs(d) > 3.0 * fabs(m0)) d = 3.0 * m0;
    return d;
}

static int ip_pchip_deriv(const double *x, const double *y, int64_t n, double *d)
{
    double *hk = (double *)malloc((size_t)(n - 1) * sizeof(double));
    double *mk = (double *)malloc((size_t)(n - 1) * sizeof(double));
    if (!hk || !mk) { free(hk); free(mk); return TSR_ENOMEM; }
    for (int64_t k = 0; k < n - 1; k++) { hk[k] = x[k + 1] - x[k]; mk[k] = (y[k + 1] - y[k]) / hk[k]; }
    if (n == 2) { d[0] = mk[0]; d[1] = mk[0]; free(hk); free(mk); return TSR_OK; }
    for (int64_t i = 0; i < n - 2; i++) {
        const int cond = (ip_sign(mk[i + 1]) != ip_sign(mk[i])) || mk[i + 1] == 0.0 || mk[i] == 0.0;
        if (cond) d[i + 1] = 0.0;
        else {
            const double w1 = 2.0 * hk[i + 1] + hk[i], w2 = hk[i + 1] + 2.0 * hk[i];
            d[i + 1] = 1.0 / ((w1 / mk[i] + w2 / mk[i + 1]) / (w1 + w2));
        }
    }
    d[0] = pchip_edge(hk[0], hk[1], mk[0], mk[1]);
    d[n - 1] = pchip_edge(hk[n - 2], hk[n - 3], mk[n - 2], mk[n - 3]);
    free(hk); free(mk);
    return TSR_OK;
}

/* SciPy Akima1DInterpolator (method='akima'): extended slope array with the shape-preserving blend. */
static int ip_akima_deriv(const double *x, const double *y, int64_t n, double *t)
{
    if (n == 2) { const double m = (y[1] - y[0]) / (x[1] - x[0]); t[0] = m; t[1] = m; return TSR_OK; }
    double *M = (double *)malloc((size_t)(n + 3) * sizeof(double));     /* indices 0..n+2 */
    double *dm = (double *)malloc((size_t)(n + 2) * sizeof(double));
    if (!M || !dm) { free(M); free(dm); return TSR_ENOMEM; }
    for (int64_t j = 0; j < n - 1; j++) M[2 + j] = (y[j + 1] - y[j]) / (x[j + 1] - x[j]);
    M[1] = 2.0 * M[2] - M[3]; M[0] = 2.0 * M[1] - M[2];
    M[n + 1] = 2.0 * M[n] - M[n - 1]; M[n + 2] = 2.0 * M[n + 1] - M[n];
    for (int64_t j = 0; j < n + 2; j++) dm[j] = fabs(M[j + 1] - M[j]);
    double mmax = -INFINITY;
    for (int64_t k = 0; k < n; k++) { const double f12 = dm[k] + dm[k + 2]; if (f12 > mmax) mmax = f12; }
    for (int64_t k = 0; k < n; k++) {
        const double f2 = dm[k], f1 = dm[k + 2], f12 = f1 + f2;
        if (f12 > 1e-9 * mmax) t[k] = M[k + 1] + (f2 / f12) * (M[k + 2] - M[k + 1]);
        else t[k] = 0.5 * (M[k] + M[k + 3]);
    }
    free(M); free(dm);
    return TSR_OK;
}

/* SciPy CubicSpline (bc_type='not-a-knot'): node derivatives s[0..n-1] from a tridiagonal system, solved as SciPy
   solves it: solve_banded((1, 1), ...), i.e. LAPACK dgbsv on the band. O(n) time and memory (a dense solve of the same
   system took about 17 s and 800 MB at 10,000 knots). */
static int ip_cubicspline_deriv(const double *x, const double *y, int64_t n, double *s)
{
    double *dx = (double *)malloc((size_t)(n - 1) * sizeof(double));
    double *sl = (double *)malloc((size_t)(n - 1) * sizeof(double));
    if (!dx || !sl) { free(dx); free(sl); return TSR_ENOMEM; }
    for (int64_t i = 0; i < n - 1; i++) { dx[i] = x[i + 1] - x[i]; sl[i] = (y[i + 1] - y[i]) / dx[i]; }
    if (n == 2) { s[0] = sl[0]; s[1] = sl[0]; free(dx); free(sl); return TSR_OK; }
    if (n > (int64_t)INT32_MAX / 4) { free(dx); free(sl); fn_set_error("CubicSpline: too many points"); return TSR_EARG; }
    /* LAPACK band storage, column-major, kl = ku = 1 plus kl rows of fill-in: A(i, j) at AB[(2 + i - j) + 4 j] */
    double *AB = (double *)calloc((size_t)(4 * n), sizeof(double));
    double *b = (double *)malloc((size_t)n * sizeof(double));
    int rc = (!AB || !b) ? TSR_ENOMEM : TSR_OK;
#define A_(i, j) AB[(2 + (i) - (j)) + 4 * (j)]
    if (rc == TSR_OK) {
        if (n == 3) {                                      /* not-a-knot n==3: parabola through the points */
            A_(0, 0) = 1.0; A_(0, 1) = 1.0; b[0] = 2.0 * sl[0];
            A_(1, 0) = dx[1]; A_(1, 1) = 2.0 * (dx[0] + dx[1]); A_(1, 2) = dx[0];
            b[1] = 3.0 * (dx[0] * sl[1] + dx[1] * sl[0]);
            A_(2, 1) = 1.0; A_(2, 2) = 1.0; b[2] = 2.0 * sl[1];
        } else {
            const double d0 = x[2] - x[0];
            A_(0, 0) = dx[1]; A_(0, 1) = d0; b[0] = ((dx[0] + 2.0 * d0) * dx[1] * sl[0] + dx[0] * dx[0] * sl[1]) / d0;
            for (int64_t i = 1; i < n - 1; i++) {
                A_(i, i - 1) = dx[i]; A_(i, i) = 2.0 * (dx[i - 1] + dx[i]); A_(i, i + 1) = dx[i - 1];
                b[i] = 3.0 * (dx[i] * sl[i - 1] + dx[i - 1] * sl[i]);
            }
            const double de = x[n - 1] - x[n - 3];
            A_(n - 1, n - 2) = de; A_(n - 1, n - 1) = dx[n - 3];
            b[n - 1] = (dx[n - 2] * dx[n - 2] * sl[n - 3] + (2.0 * de + dx[n - 2]) * dx[n - 3] * sl[n - 2]) / de;
        }
        const int info = sl_band_solve(AB, b, n, 1, 1);
        if (info == 0) for (int64_t i = 0; i < n; i++) s[i] = b[i];
        else { rc = -1; fn_set_error("CubicSpline: the spline system is singular"); }
    }
#undef A_
    free(AB); free(b); free(dx); free(sl);
    return rc;
}

/* common entry: read x, y (and query), build derivatives via `deriv`, Hermite-evaluate at xnew. `der_given`
   points to an externally supplied derivative array (CubicHermiteSpline) when deriv is NULL. */
static int ip_spline_eval(const tsr_arg *args, tsr_result *res, int (*deriv)(const double *, const double *, int64_t, double *),
                          int has_dydx, const char *name)
{
    const int qi = has_dydx ? 3 : 2;                       /* index of the query array */
    for (int i = 0; i <= qi; i++) if (args[i].kind != 3 || args[i].arr.ndim != 1) { fn_set_error("%s: inputs must be 1-D arrays", name); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], qn = args[qi].arr.shape[0];
    if (args[1].arr.shape[0] != n || (has_dydx && args[2].arr.shape[0] != n)) { fn_set_error("%s: x, y (and dydx) must have the same length", name); return TSR_EARG; }
    if (n < 2) { fn_set_error("%s: need at least two sample points", name); return TSR_EARG; }
    int64_t lx, ly, lq, ld = 0;
    double *x = fn_arg_doubles(&args[0], &lx);
    double *y = x ? fn_arg_doubles(&args[1], &ly) : NULL;
    double *dydx = (y && has_dydx) ? fn_arg_doubles(&args[2], &ld) : NULL;
    double *xq = (y && (!has_dydx || dydx)) ? fn_arg_doubles(&args[qi], &lq) : NULL;
    double *d = xq ? (double *)malloc((size_t)n * sizeof(double)) : NULL;
    double *out = d ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){qn}) : NULL;
    int rc = (!x || !y || (has_dydx && !dydx) || !xq || !d || !out) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        if (has_dydx) memcpy(d, dydx, (size_t)n * sizeof(double));
        else rc = deriv(x, y, n, d);
    }
    if (rc == TSR_OK) ip_hermite(x, y, d, n, xq, qn, out);
    free(d);
    fn_free_doubles(x, lx); fn_free_doubles(y, ly); if (dydx) fn_free_doubles(dydx, ld); fn_free_doubles(xq, lq);
    return rc;
}

static int r_pchip_interpolate(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nargs; (void)nres; return ip_spline_eval(args, res, ip_pchip_deriv, 0, "pchip_interpolate"); }

static int r_pchip_class(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nargs; (void)nres; return ip_spline_eval(args, res, ip_pchip_deriv, 0, "PchipInterpolator"); }

static int r_akima(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nargs; (void)nres; return ip_spline_eval(args, res, ip_akima_deriv, 0, "Akima1DInterpolator"); }

static int r_cubicspline(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nargs; (void)nres; return ip_spline_eval(args, res, ip_cubicspline_deriv, 0, "CubicSpline"); }

static int r_cubic_hermite(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nargs; (void)nres; return ip_spline_eval(args, res, NULL, 1, "CubicHermiteSpline"); }

/* barycentric_interpolate(xi, yi, x): barycentric Lagrange interpolation (scipy.interpolate, der=0). The global
   scale of the weights cancels in the barycentric quotient, so the evaluated values match SciPy's scaled form. */
static int r_barycentric(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    for (int i = 0; i < 3; i++) if (args[i].kind != 3 || args[i].arr.ndim != 1) { fn_set_error("barycentric_interpolate: xi, yi and x must be 1-D arrays"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], q = args[2].arr.shape[0];
    if (args[1].arr.shape[0] != n) { fn_set_error("barycentric_interpolate: xi and yi must have the same length"); return TSR_EARG; }
    if (n < 1) { fn_set_error("barycentric_interpolate: need at least one sample point"); return TSR_EARG; }
    int64_t lx, ly, lq;
    double *x = fn_arg_doubles(&args[0], &lx), *y = x ? fn_arg_doubles(&args[1], &ly) : NULL, *xq = y ? fn_arg_doubles(&args[2], &lq) : NULL;
    double *w = xq ? (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double)) : NULL;
    double *out = w ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){q}) : NULL;
    int rc = (!x || !y || !xq || !w || !out) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        for (int64_t j = 0; j < n; j++) { double p = 1.0; for (int64_t k = 0; k < n; k++) if (k != j) p *= (x[j] - x[k]); w[j] = 1.0 / p; }
        for (int64_t t = 0; t < q; t++) {
            const double v = xq[t];
            int64_t hit = -1;
            for (int64_t j = 0; j < n; j++) if (v == x[j]) { hit = j; break; }
            if (hit >= 0) out[t] = y[hit];
            else { double num = 0.0, den = 0.0; for (int64_t j = 0; j < n; j++) { const double c = w[j] / (v - x[j]); num += c * y[j]; den += c; } out[t] = num / den; }
        }
    }
    free(w); fn_free_doubles(x, lx); fn_free_doubles(y, ly); fn_free_doubles(xq, lq);
    return rc;
}

/* krogh_interpolate(xi, yi, x): polynomial interpolation via Newton divided differences (scipy.interpolate,
   der=0). The interpolating polynomial is unique, so the values match SciPy's KroghInterpolator. */
static int r_krogh(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    for (int i = 0; i < 3; i++) if (args[i].kind != 3 || args[i].arr.ndim != 1) { fn_set_error("krogh_interpolate: xi, yi and x must be 1-D arrays"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], q = args[2].arr.shape[0];
    if (args[1].arr.shape[0] != n) { fn_set_error("krogh_interpolate: xi and yi must have the same length"); return TSR_EARG; }
    if (n < 1) { fn_set_error("krogh_interpolate: need at least one sample point"); return TSR_EARG; }
    int64_t lx, ly, lq;
    double *x = fn_arg_doubles(&args[0], &lx), *y = x ? fn_arg_doubles(&args[1], &ly) : NULL, *xq = y ? fn_arg_doubles(&args[2], &lq) : NULL;
    double *c = xq ? (double *)malloc((size_t)n * sizeof(double)) : NULL;
    double *out = c ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){q}) : NULL;
    int rc = (!x || !y || !xq || !c || !out) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        for (int64_t i = 0; i < n; i++) c[i] = y[i];                          /* Newton divided differences */
        for (int64_t j = 1; j < n; j++) for (int64_t i = n - 1; i >= j; i--) c[i] = (c[i] - c[i - 1]) / (x[i] - x[i - j]);
        for (int64_t t = 0; t < q; t++) { const double v = xq[t]; double p = c[n - 1]; for (int64_t k = n - 2; k >= 0; k--) p = p * (v - x[k]) + c[k]; out[t] = p; }
    }
    free(c); fn_free_doubles(x, lx); fn_free_doubles(y, ly); fn_free_doubles(xq, lq);
    return rc;
}

/* Evaluate a spline in B-spline form (knots t, coefficients c, degree k) at x via the de Boor recurrence --
   shared by BSpline and splev. Args are (t, c, k, x). */
static int ip_bspline_eval(const tsr_arg *args, tsr_result *res, const char *name)
{
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1 ||
        args[3].kind != 3 || args[3].arr.ndim != 1) { fn_set_error("%s: t, c and x must be 1-D arrays", name); return TSR_EARG; }
    if (args[2].kind != 1) { fn_set_error("%s: k must be an integer degree", name); return TSR_EARG; }
    const int64_t nt = args[0].arr.shape[0], nc = args[1].arr.shape[0], q = args[3].arr.shape[0];
    IP_INT(k64, args[2], INT32_MIN, INT32_MAX, name);
    const int k = (int)k64;
    if (k < 0 || nc < k + 1 || nt < nc + k + 1) { fn_set_error("%s: inconsistent (t, c, k) sizes", name); return TSR_EARG; }
    int64_t lt, lc, lq;
    double *t = fn_arg_doubles(&args[0], &lt), *c = t ? fn_arg_doubles(&args[1], &lc) : NULL, *xq = c ? fn_arg_doubles(&args[3], &lq) : NULL;
    double *out = xq ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){q}) : NULL;
    double *d = out ? (double *)malloc((size_t)(k + 1) * sizeof(double)) : NULL;
    int rc = (!t || !c || !xq || !out || !d) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        const int64_t n = nc;                              /* number of coefficients; domain [t[k], t[n]] */
        for (int64_t e = 0; e < q; e++) {
            const double x = xq[e];
            int64_t mu = k;                                /* knot interval: t[mu] <= x < t[mu+1], clamped to [k, n-1] */
            while (mu < n - 1 && t[mu + 1] <= x) mu++;
            for (int j = 0; j <= k; j++) d[j] = c[mu - k + j];
            for (int r = 1; r <= k; r++)
                for (int j = k; j >= r; j--) {
                    const double denom = t[j + mu - r + 1] - t[j + mu - k];
                    const double a = denom != 0.0 ? (x - t[j + mu - k]) / denom : 0.0;
                    d[j] = (1.0 - a) * d[j - 1] + a * d[j];
                }
            out[e] = d[k];
        }
    }
    free(d); fn_free_doubles(t, lt); fn_free_doubles(c, lc); fn_free_doubles(xq, lq);
    return rc;
}

/* BSpline(t, c, k, x) / splev(t, c, k, x): evaluate a B-spline via de Boor (scipy.interpolate.BSpline / splev). */
static int r_bspline(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nargs; (void)nres; return ip_bspline_eval(args, res, "BSpline"); }

static int r_splev(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nargs; (void)nres; return ip_bspline_eval(args, res, "splev"); }

/* pade(an, m, n=None): Pade [m/n] rational approximant from Taylor coefficients an (scipy.interpolate.pade).
   Builds C = [eye(N+1, n+1) | Bkj], solves C @ pq = an, returns numerator p and denominator q coefficients in
   highest-degree-first order (as numpy.poly1d.coeffs). N = m+n. */
static int r_pade(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("pade: an must be a 1-D array"); return TSR_EARG; }
    if (args[1].kind != 1) { fn_set_error("pade: m must be an integer"); return TSR_EARG; }
    IP_INT(m, args[1], INT32_MIN, INT32_MAX, "pade: m");
    const int64_t L = args[0].arr.shape[0];
    int64_t n = L - 1 - m;
    if (nargs > 2 && args[2].kind == 1) { IP_INT(n2, args[2], INT32_MIN, INT32_MAX, "pade: n"); n = n2; }
    if (m < 0 || n < 0) { fn_set_error("pade: m and n must be nonnegative"); return TSR_EARG; }
    const int64_t N = m + n;
    if (N > L - 1) { fn_set_error("pade: m + n must be smaller than len(an)"); return TSR_EARG; }
    int64_t la; double *an = fn_arg_doubles(&args[0], &la);
    if (!an) return TSR_ENOMEM;
    const int64_t S = N + 1;
    double *C = (double *)calloc((size_t)(S * S), sizeof(double));
    double *b = (double *)malloc((size_t)S * sizeof(double));
    int rc = (!C || !b) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        for (int64_t i = 0; i <= n; i++) C[i * S + i] = 1.0;                  /* Akj = eye(S, n+1) */
        for (int64_t row = 1; row <= N; row++) {                             /* Bkj (columns n+1..n+m) */
            const int64_t cmax = (row <= m) ? row : m;
            for (int64_t cc = 0; cc < cmax; cc++) C[row * S + (n + 1 + cc)] = -an[row - 1 - cc];
        }
        for (int64_t i = 0; i < S; i++) b[i] = an[i];
        rc = sl_dense_solve(C, b, S, 1);
        if (rc != TSR_OK) fn_set_error("pade: the Pade linear system is singular");
    }
    if (rc == TSR_OK) {
        double *rp = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n + 1});
        double *rq = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){m + 1});
        if (!rp || !rq) rc = TSR_ENOMEM;
        else {
            for (int64_t i = 0; i <= n; i++) rp[i] = b[n - i];                /* p[::-1] */
            for (int64_t i = 0; i <= m; i++) { const int64_t j = m - i; rq[i] = (j == 0) ? 1.0 : b[n + j]; }  /* q[::-1], q=[1, pq[n+1:]] */
        }
    }
    free(C); free(b); fn_free_doubles(an, la);
    return rc;
}

/* make_interp_spline(x, y, k, xnew): interpolating spline evaluated at xnew (scipy.interpolate.make_interp_spline,
   default bc). k=1 is piecewise linear; k=3 is the not-a-knot cubic (same spline as CubicSpline, evaluated via
   its node derivatives). Other degrees are not supported here. */
static int r_make_interp_spline(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1 ||
        args[3].kind != 3 || args[3].arr.ndim != 1) { fn_set_error("make_interp_spline: x, y and xnew must be 1-D arrays"); return TSR_EARG; }
    if (args[2].kind != 1) { fn_set_error("make_interp_spline: k must be an integer degree"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], q = args[3].arr.shape[0];
    IP_INT(k64, args[2], INT32_MIN, INT32_MAX, "make_interp_spline: k");
    const int k = (int)k64;
    if (args[1].arr.shape[0] != n) { fn_set_error("make_interp_spline: x and y must have the same length"); return TSR_EARG; }
    if (n < 2) { fn_set_error("make_interp_spline: need at least two sample points"); return TSR_EARG; }
    if (k != 1 && k != 3) { fn_set_error("make_interp_spline: only k=1 and k=3 are supported"); return TSR_EARG; }
    int64_t lx, ly, lq;
    double *x = fn_arg_doubles(&args[0], &lx), *y = x ? fn_arg_doubles(&args[1], &ly) : NULL, *xq = y ? fn_arg_doubles(&args[3], &lq) : NULL;
    double *d = (xq && k == 3) ? (double *)malloc((size_t)n * sizeof(double)) : NULL;
    double *out = (xq && (k == 1 || d)) ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){q}) : NULL;
    int rc = (!x || !y || !xq || !out || (k == 3 && !d)) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        if (k == 3) { rc = ip_cubicspline_deriv(x, y, n, d); if (rc == TSR_OK) ip_hermite(x, y, d, n, xq, q, out); }
        else for (int64_t j = 0; j < q; j++) {              /* k == 1: piecewise linear */
            const double v = xq[j];
            int64_t lo = 0, hi = n; while (lo < hi) { const int64_t mid = (lo + hi) / 2; if (x[mid] <= v) lo = mid + 1; else hi = mid; }
            int64_t idx = lo - 1; if (idx < 0) idx = 0; else if (idx > n - 2) idx = n - 2;
            out[j] = y[idx] + (y[idx + 1] - y[idx]) * (v - x[idx]) / (x[idx + 1] - x[idx]);
        }
    }
    free(d); fn_free_doubles(x, lx); fn_free_doubles(y, ly); fn_free_doubles(xq, lq);
    return rc;
}

/* splder / splantider repeat an O(len(t)) pass n times; SciPy runs any n, but n * len(t) beyond this is refused
   rather than run (the work, not the memory, is out of reach) */
#define SPL_WORK ((int64_t)1 << 28)

/* k and n of splder / splantider: Python ints (a float k is a TypeError in SciPy's slicing) */
static int spl_kn(const tsr_arg *args, int nargs, const char *fname, int64_t *k, int64_t *n)
{
    char what[40];
    snprintf(what, sizeof what, "%s: k", fname);
    int rc = fn_arg_i64(&args[2], 1, 0, INT32_MAX, what, k);
    *n = 1;
    if (rc == TSR_OK && nargs > 3 && args[3].kind != 0) {
        snprintf(what, sizeof what, "%s: n", fname);
        rc = fn_arg_i64(&args[3], 1, -INT32_MAX, INT32_MAX, what, n);
    }
    return rc;
}

/* the same (t, c, k) with order m: SciPy's splder(tck, -m) is splantider(tck, m) and vice versa */
static int spl_flip(int (*fn)(const void *, const tsr_arg *, int, tsr_result *, int), const void *ctx,
                    const tsr_arg *args, int64_t m, tsr_result *res, int nres)
{
    tsr_arg a2[4] = {args[0], args[1], args[2], args[2]};
    memset(&a2[3], 0, sizeof a2[3]);
    a2[3].kind = 1; a2[3].flags = 1; a2[3].ival = m; a2[3].num = (double)m;
    return fn(ctx, a2, 4, res, nres);
}

/* order 0: (t, c, k) unchanged, as SciPy returns them */
static int spl_identity(const tsr_arg *args, int64_t k, tsr_result *res)
{
    int64_t lt, lc;
    double *t = fn_arg_doubles(&args[0], &lt), *c = t ? fn_arg_doubles(&args[1], &lc) : NULL;
    double *rt = c ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){lt}) : NULL;
    double *rcc = rt ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){lc}) : NULL;
    int rc = rcc ? TSR_OK : TSR_ENOMEM;
    if (rc == TSR_OK) { memcpy(rt, t, (size_t)lt * sizeof(double)); memcpy(rcc, c, (size_t)lc * sizeof(double)); fn_result_int(&res[2], k); }
    if (t) fn_free_doubles(t, lt);
    if (c) fn_free_doubles(c, lc);
    return rc;
}

static int r_splantider(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres);

/* splder(t, c, k, n=1): derivative of a B-spline in FITPACK (t, c, k) form (scipy.interpolate.splder). c is the
   FITPACK-padded coefficient array (length len(t)). Each pass: c' = (c[1:]-c[:-1])*k/(t[k+1:-1]-t[1:-k-1]) padded
   with k zeros, knots t[1:-1], degree k-1. Returns (t, c, k). n < 0 is splantider(tck, -n), as in SciPy. */
static int r_splder(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("splder: t and c must be 1-D arrays"); return TSR_EARG; }
    int64_t kk, nn;
    int rc = spl_kn(args, nargs, "splder", &kk, &nn);
    if (rc != TSR_OK) return rc;
    if (nn < 0) return spl_flip(r_splantider, ctx, args, -nn, res, nres);
    if (nn > kk) { fn_set_error("Order of derivative (n = %lld) must be <= order of spline (k = %lld)", (long long)nn, (long long)kk); return TSR_EARG; }
    if (nn == 0) return spl_identity(args, kk, res);
    const int64_t nt = args[0].arr.shape[0], ncf = args[1].arr.shape[0];
    /* the last pass reads t[k+1 .. len(t)-2] with its own (shorter) t and smaller k: nt - k - n - 1 >= 0; the first
       pass reads c[0 .. nt-k-2] */
    if (nt - kk - nn - 1 < 0 || ncf < nt - kk - 1) { fn_set_error("splder: inconsistent (t, c, k) sizes"); return TSR_EARG; }
    if ((double)nn * (double)nt > (double)SPL_WORK) { fn_set_error("splder: n * len(t) is too large"); return TSR_EARG; }
    int64_t lt, lc;
    double *t0 = fn_arg_doubles(&args[0], &lt), *c0 = t0 ? fn_arg_doubles(&args[1], &lc) : NULL;
    double *tcur = c0 ? (double *)malloc((size_t)nt * sizeof(double)) : NULL;
    double *ccur = tcur ? (double *)malloc((size_t)ncf * sizeof(double)) : NULL;
    rc = ccur ? TSR_OK : TSR_ENOMEM;
    int64_t tn = nt;
    if (rc == TSR_OK) {
        memcpy(tcur, t0, (size_t)nt * sizeof(double));
        memcpy(ccur, c0, (size_t)ncf * sizeof(double));
        for (int64_t j = 0; j < nn && rc == TSR_OK; j++) {
            const int64_t ld = tn - kk - 2;                /* core length, >= 0 by the size check */
            double *cnew = (double *)malloc((size_t)(tn - 2 > 0 ? tn - 2 : 1) * sizeof(double));
            if (!cnew) { rc = TSR_ENOMEM; break; }
            for (int64_t i = 0; i < ld; i++) {
                const double dt = tcur[kk + 1 + i] - tcur[1 + i];
                if (dt == 0.0) {                           /* SciPy: np.errstate(divide/invalid='raise') */
                    fn_set_error("The spline has internal repeated knots and is not differentiable %lld times", (long long)nn);
                    rc = TSR_EARG;
                    break;
                }
                cnew[i] = (ccur[1 + i] - ccur[i]) * (double)kk / dt;
            }
            if (rc != TSR_OK) { free(cnew); break; }
            for (int64_t i = ld; i < tn - 2; i++) cnew[i] = 0.0;   /* pad with k zeros */
            for (int64_t i = 0; i < tn - 2; i++) tcur[i] = tcur[i + 1];   /* t[1:-1] */
            tn -= 2; free(ccur); ccur = cnew; kk -= 1;
        }
    }
    if (rc == TSR_OK) {
        double *rt = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){tn});
        double *rcc = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){tn});
        if (!rt || !rcc) rc = TSR_ENOMEM;
        else { memcpy(rt, tcur, (size_t)tn * sizeof(double)); memcpy(rcc, ccur, (size_t)tn * sizeof(double)); fn_result_int(&res[2], kk); }
    }
    free(tcur); free(ccur);
    if (t0) fn_free_doubles(t0, lt);
    if (c0) fn_free_doubles(c0, lc);
    return rc;
}

/* splantider(t, c, k, n=1): antiderivative of a B-spline (scipy.interpolate.splantider). Inverse of splder:
   c_new = [0, cumsum(c[:-k-1]*(t[k+1:]-t[:-k-1]))/(k+1), (last) x (k+2)], knots [t[0], t, t[-1]], degree k+1.
   n < 0 is splder(tck, -n), as in SciPy. The first pass reads c[:len(t)-k-1]: a shorter c broadcasts only when
   it has one element (NumPy), and with no core at all SciPy's c[-1] is an IndexError. */
static int r_splantider(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("splantider: t and c must be 1-D arrays"); return TSR_EARG; }
    int64_t kk, nn;
    int rc = spl_kn(args, nargs, "splantider", &kk, &nn);
    if (rc != TSR_OK) return rc;
    if (nn < 0) return spl_flip(r_splder, ctx, args, -nn, res, nres);
    if (nn == 0) return spl_identity(args, kk, res);
    const int64_t nt = args[0].arr.shape[0], ncf = args[1].arr.shape[0], ld0 = nt - kk - 1;
    if (ld0 <= 0) { fn_set_error("index -1 is out of bounds for axis 0 with size 0"); return TSR_EINDEX; }
    if (ncf < ld0 && ncf != 1) { fn_set_error("operands could not be broadcast together with shapes (%lld,) (%lld,)", (long long)ncf, (long long)ld0); return TSR_EARG; }
    if ((double)nn * ((double)nt + (double)nn) > (double)SPL_WORK) { fn_set_error("splantider: n * len(t) is too large"); return TSR_EARG; }
    int64_t lt, lc;
    double *t0 = fn_arg_doubles(&args[0], &lt), *c0 = t0 ? fn_arg_doubles(&args[1], &lc) : NULL;
    double *tcur = c0 ? (double *)malloc((size_t)nt * sizeof(double)) : NULL;
    double *ccur = tcur ? (double *)malloc((size_t)ncf * sizeof(double)) : NULL;
    rc = ccur ? TSR_OK : TSR_ENOMEM;
    int64_t tn = nt;
    if (rc == TSR_OK) {
        memcpy(tcur, t0, (size_t)nt * sizeof(double));
        memcpy(ccur, c0, (size_t)ncf * sizeof(double));
        for (int64_t j = 0; j < nn && rc == TSR_OK; j++) {
            const int64_t ld = tn - kk - 1;                /* core length: ld0 on the first pass, then one more each */
            const int64_t cs = (j == 0 && ncf < ld) ? 0 : 1;   /* a one-element c broadcasts on the first pass */
            double *cnew = (double *)malloc((size_t)(tn + 2) * sizeof(double));
            double *tnew = (double *)malloc((size_t)(tn + 2) * sizeof(double));
            if (!cnew || !tnew) { free(cnew); free(tnew); rc = TSR_ENOMEM; break; }
            cnew[0] = 0.0; double acc = 0.0;
            for (int64_t i = 0; i < ld; i++) { const double dt = tcur[kk + 1 + i] - tcur[i]; acc += ccur[cs * i] * dt; cnew[1 + i] = acc / (double)(kk + 1); }
            const double last = cnew[ld];
            for (int64_t i = 0; i < kk + 2; i++) cnew[1 + ld + i] = last;
            tnew[0] = tcur[0];
            for (int64_t i = 0; i < tn; i++) tnew[1 + i] = tcur[i];
            tnew[tn + 1] = tcur[tn - 1];
            free(tcur); free(ccur); tcur = tnew; ccur = cnew; tn += 2; kk += 1;
        }
    }
    if (rc == TSR_OK) {
        double *rt = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){tn});
        double *rcc = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){tn});
        if (!rt || !rcc) rc = TSR_ENOMEM;
        else { memcpy(rt, tcur, (size_t)tn * sizeof(double)); memcpy(rcc, ccur, (size_t)tn * sizeof(double)); fn_result_int(&res[2], kk); }
    }
    free(tcur); free(ccur);
    if (t0) fn_free_doubles(t0, lt);
    if (c0) fn_free_doubles(c0, lc);
    return rc;
}

/* splint(a, b, t, c, k): definite integral of a B-spline over [a, b] (scipy.interpolate.splint). Matches FITPACK,
   which silently takes the spline to be zero outside the base interval [t[k], t[n]] (n = len(t)-k-1) -- i.e. it is
   BSpline.integrate with extrapolate=False. Clamp the limits to the base interval; if the clamped interval is empty
   the integral is zero. Otherwise build the order-1 antiderivative (the splantider recurrence) and difference it at
   the two ends via de Boor. Scalar output. */
static int r_splint(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 1 || args[1].kind != 1) { fn_set_error("splint: a and b must be numbers"); return TSR_EARG; }
    if (args[2].kind != 3 || args[2].arr.ndim != 1 || args[3].kind != 3 || args[3].arr.ndim != 1) { fn_set_error("splint: t and c must be 1-D arrays"); return TSR_EARG; }
    if (args[4].kind != 1) { fn_set_error("splint: k must be an integer degree"); return TSR_EARG; }
    IP_INT(k64, args[4], INT32_MIN, INT32_MAX, "splint: k");
    const int k = (int)k64;
    const int64_t nt = args[2].arr.shape[0], n = nt - k - 1;   /* n coefficients; base interval [t[k], t[n]] */
    if (k < 0 || n < 1 || args[3].arr.shape[0] < n) { fn_set_error("splint: inconsistent (t, c, k) sizes"); return TSR_EARG; }
    double a = (args[0].flags & 1) ? (double)args[0].ival : args[0].num;
    double b = (args[1].flags & 1) ? (double)args[1].ival : args[1].num;
    double sign = 1.0;
    if (b < a) { const double tmp = a; a = b; b = tmp; sign = -1.0; }
    int64_t lt, lc;
    double *t = fn_arg_doubles(&args[2], &lt), *c = t ? fn_arg_doubles(&args[3], &lc) : NULL;
    double *ta = NULL, *ca = NULL, *d = NULL;
    int rc = (!t || !c) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        if (a < t[k]) a = t[k];
        if (b > t[n]) b = t[n];
        if (a >= b) { fn_result_num(&res[0], 0.0); }           /* clamped interval empty -> zero outside base interval */
        else {
            const int64_t nta = nt + 2; const int ka = k + 1;  /* antiderivative: knots ta, coeffs ca, degree k+1 */
            ta = (double *)malloc((size_t)nta * sizeof(double));
            ca = (double *)malloc((size_t)nta * sizeof(double));
            d = (double *)malloc((size_t)(ka + 1) * sizeof(double));
            if (!ta || !ca || !d) rc = TSR_ENOMEM;
            else {
                ta[0] = t[0];
                for (int64_t i = 0; i < nt; i++) ta[1 + i] = t[i];
                ta[nt + 1] = t[nt - 1];
                ca[0] = 0.0; double acc = 0.0;
                for (int64_t i = 0; i < n; i++) { const double dt = t[k + 1 + i] - t[i]; acc += c[i] * dt; ca[1 + i] = acc / (double)(k + 1); }
                for (int64_t i = 0; i < k + 2; i++) ca[1 + n + i] = ca[n];   /* pad with k+2 copies of the last */
                const int64_t na = nta - ka - 1;               /* antiderivative coefficient count = n + 1 */
                const double xs[2] = {a, b}; double F[2];
                for (int e = 0; e < 2; e++) {
                    const double x = xs[e];
                    int64_t mu = ka; while (mu < na - 1 && ta[mu + 1] <= x) mu++;
                    for (int j = 0; j <= ka; j++) d[j] = ca[mu - ka + j];
                    for (int r = 1; r <= ka; r++)
                        for (int j = ka; j >= r; j--) {
                            const double denom = ta[j + mu - r + 1] - ta[j + mu - ka];
                            const double aa = denom != 0.0 ? (x - ta[j + mu - ka]) / denom : 0.0;
                            d[j] = (1.0 - aa) * d[j - 1] + aa * d[j];
                        }
                    F[e] = d[ka];
                }
                fn_result_num(&res[0], sign * (F[1] - F[0]));
            }
        }
    }
    free(ta); free(ca); free(d); fn_free_doubles(t, lt); fn_free_doubles(c, lc);
    return rc;
}

/* de Boor evaluation of a B-spline (knots t, nc coefficients, degree k) at a scalar x; x is clamped to the active
   interval exactly as ip_bspline_eval. k <= 3 here (sproot is cubic). */
/* de Boor with caller scratch d[k+1]; ip_deboor_scalar is the k <= 7 form with a stack buffer */
static double ip_deboor_buf(const double *t, const double *c, int64_t nc, int k, double x, double *d)
{
    int64_t mu = k; while (mu < nc - 1 && t[mu + 1] <= x) mu++;
    for (int j = 0; j <= k; j++) d[j] = c[mu - k + j];
    for (int r = 1; r <= k; r++)
        for (int j = k; j >= r; j--) {
            const double denom = t[j + mu - r + 1] - t[j + mu - k];
            const double a = denom != 0.0 ? (x - t[j + mu - k]) / denom : 0.0;
            d[j] = (1.0 - a) * d[j - 1] + a * d[j];
        }
    return d[k];
}
static double ip_deboor_scalar(const double *t, const double *c, int64_t nc, int k, double x)
{
    double d[8];
    return ip_deboor_buf(t, c, nc, k, x, d);
}

static double ip_cub_eval(const double *a, double u) { return ((a[3] * u + a[2]) * u + a[1]) * u + a[0]; }
static double ip_cub_der(const double *a, double u) { return (3.0 * a[3] * u + 2.0 * a[2]) * u + a[1]; }

/* find a root of the cubic a[] (power basis a0..a3) in [lo, hi] when it brackets a sign change: bisect to a tight
   bracket, then a few Newton steps. Returns 1 and sets *out, else 0. The right endpoint is left to the next
   interval (so a root at a shared knot is reported once). */
static int ip_bracket_root(const double *a, double lo, double hi, double *out)
{
    const double flo = ip_cub_eval(a, lo), fhi = ip_cub_eval(a, hi);
    if (flo == 0.0) { *out = lo; return 1; }
    if (fhi == 0.0) return 0;
    if (flo * fhi > 0.0) return 0;
    double aa = lo, bb = hi, fa = flo, m = lo;
    for (int it = 0; it < 80; it++) {
        m = 0.5 * (aa + bb); const double fm = ip_cub_eval(a, m);
        if (fa * fm <= 0.0) bb = m; else { aa = m; fa = fm; }
        if (bb - aa < 1e-15 * (fabs(m) + 1.0)) break;
    }
    double x = 0.5 * (aa + bb);
    for (int it = 0; it < 4; it++) {
        const double f = ip_cub_eval(a, x), df = ip_cub_der(a, x);
        if (df != 0.0) { const double nx = x - f / df; if (nx >= lo && nx <= hi) x = nx; }
    }
    *out = x; return 1;
}

static int ip_cmp_double(const void *A, const void *B)
{ const double x = *(const double *)A, y = *(const double *)B; return x < y ? -1 : (x > y ? 1 : 0); }

/* sproot(t, c, k, mest=10): roots of a cubic (k=3) B-spline (scipy.interpolate.sproot). On each knot interval
   [t[i], t[i+1]] the spline is one cubic; recover its power-basis coefficients by evaluating at 4 interior points
   (exact, since it is cubic there) and solving a 4x4 Vandermonde via the shared dense solver, then isolate roots
   by the cubic's critical points and bracket each sign change. Roots are returned sorted ascending, at most mest
   of them (FITPACK's cap). Matches scipy to ~1e-14 for simple transversal roots not coincident with a knot. */
static int r_sproot(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("sproot: t and c must be 1-D arrays"); return TSR_EARG; }
    if (args[2].kind != 1) { fn_set_error("sproot: k must be an integer degree"); return TSR_EARG; }
    IP_INT(k64, args[2], INT32_MIN, INT32_MAX, "sproot: k");
    const int k = (int)k64;
    if (k != 3) { fn_set_error("sproot works only for cubic (k=3) splines"); return TSR_EARG; }
    const int64_t nt = args[0].arr.shape[0];
    if (nt < 8) { fn_set_error("sproot: the number of knots must be >= 8"); return TSR_EARG; }
    const int64_t nc = nt - k - 1;
    if (args[1].arr.shape[0] < nc) { fn_set_error("sproot: inconsistent (t, c, k) sizes"); return TSR_EARG; }
    int64_t mest = 10;
    if (nargs > 3 && args[3].kind == 1) { IP_INT(m2, args[3], INT64_MIN, INT64_MAX, "sproot: mest"); mest = m2; }
    int64_t lt, lc;
    double *t = fn_arg_doubles(&args[0], &lt), *c = t ? fn_arg_doubles(&args[1], &lc) : NULL;
    const int64_t n4 = nt - 4, cap = 3 * (n4 - 3) + 8;      /* at most 3 roots per interval */
    double *zeros = (t && c) ? (double *)malloc((size_t)(cap > 0 ? cap : 1) * sizeof(double)) : NULL;
    int rc = (!t || !c || !zeros) ? TSR_ENOMEM : TSR_OK;
    int64_t m = 0;
    for (int64_t i = 3; i < n4 && rc == TSR_OK; i++) {
        const double lo_x = t[i], hi_x = t[i + 1];
        if (hi_x <= lo_x) continue;
        const double xm = 0.5 * (lo_x + hi_x), h = hi_x - lo_x;
        double M[16], b[4];
        for (int r = 0; r < 4; r++) {
            const double u = (lo_x + h * (r + 0.5) / 4.0) - xm, y = ip_deboor_scalar(t, c, nc, k, xm + u);
            double p = 1.0;
            for (int col = 0; col < 4; col++) { M[r * 4 + col] = p; p *= u; }
            b[r] = y;
        }
        rc = sl_dense_solve(M, b, 4, 1);
        if (rc != TSR_OK) { fn_set_error("sproot: failed to form the local cubic"); break; }
        const double a[4] = {b[0], b[1], b[2], b[3]}, lo = lo_x - xm, hi = hi_x - xm;
        double pts[4]; int npts = 0; pts[npts++] = lo;        /* break [lo, hi] at the cubic's critical points */
        const double A = 3.0 * a[3], B = 2.0 * a[2], C = a[1];
        if (fabs(A) < 1e-14 * (fabs(B) + fabs(C) + 1.0)) {
            if (fabs(B) > 0.0) { const double r0 = -C / B; if (r0 > lo && r0 < hi) pts[npts++] = r0; }
        } else {
            const double disc = B * B - 4.0 * A * C;
            if (disc > 0.0) {
                const double s = sqrt(disc), r1 = (-B + s) / (2.0 * A), r2 = (-B - s) / (2.0 * A);
                if (r1 > lo && r1 < hi) pts[npts++] = r1;
                if (r2 > lo && r2 < hi) pts[npts++] = r2;
            }
        }
        pts[npts++] = hi;
        qsort(pts, (size_t)npts, sizeof(double), ip_cmp_double);
        for (int s = 0; s + 1 < npts; s++) {
            double u;
            if (ip_bracket_root(a, pts[s], pts[s + 1], &u)) {
                const double x = xm + u;
                if (x >= lo_x - 1e-12 && x < hi_x - 1e-12 && m < cap) zeros[m++] = x;
            }
        }
    }
    if (rc == TSR_OK) {
        qsort(zeros, (size_t)m, sizeof(double), ip_cmp_double);
        int64_t w = 0;                                        /* dedup a root reported from both sides of a knot */
        for (int64_t j = 0; j < m; j++) if (w == 0 || zeros[j] - zeros[w - 1] > 1e-9) zeros[w++] = zeros[j];
        m = (w > mest) ? mest : w;
        double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){m});
        if (!out) rc = TSR_ENOMEM; else for (int64_t j = 0; j < m; j++) out[j] = zeros[j];
    }
    free(zeros); fn_free_doubles(t, lt); fn_free_doubles(c, lc);
    return rc;
}

/* lagrange(x, w): Lagrange interpolating polynomial through (x, w) returned as numpy.poly1d coefficients
   (highest-degree first), via scipy's Newton-basis summation p = Σ_j w[j]·Π_{k≠j}(X-x[k])/(x[j]-x[k]). Each basis
   product is accumulated by polynomial convolution. Numerically unstable for many points (as scipy warns); exact
   for generic degree-(M-1) data. */
static int r_lagrange(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("lagrange: x and w must be 1-D arrays"); return TSR_EARG; }
    const int64_t M = args[0].arr.shape[0];
    if (args[1].arr.shape[0] != M) { fn_set_error("lagrange: x and w must have the same length"); return TSR_EARG; }
    if (M < 1) { fn_set_error("lagrange: need at least one point"); return TSR_EARG; }
    int64_t lx, lw;
    double *x = fn_arg_doubles(&args[0], &lx), *w = x ? fn_arg_doubles(&args[1], &lw) : NULL;
    double *p = x ? (double *)calloc((size_t)M, sizeof(double)) : NULL;   /* lowest-first accumulator, degree <= M-1 */
    double *pt = p ? (double *)malloc((size_t)M * sizeof(double)) : NULL; /* lowest-first running basis product */
    int rc = (!x || !w || !p || !pt) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        for (int64_t j = 0; j < M; j++) {
            pt[0] = w[j]; int64_t deg = 0;                               /* pt = [w[j]] */
            for (int64_t k = 0; k < M; k++) {
                if (k == j) continue;
                const double fac = x[j] - x[k], c0 = -x[k] / fac, c1 = 1.0 / fac;   /* factor (X - x[k])/fac */
                for (int64_t i = deg + 1; i >= 0; i--) {                 /* pt = convolve(pt, [c0, c1]) in place */
                    double v = (i <= deg) ? pt[i] * c0 : 0.0;
                    if (i >= 1) v += pt[i - 1] * c1;
                    pt[i] = v;
                }
                deg++;
            }
            for (int64_t i = 0; i <= deg; i++) p[i] += pt[i];            /* p += pt */
        }
        double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){M});
        if (!out) rc = TSR_ENOMEM;
        else for (int64_t i = 0; i < M; i++) out[i] = p[M - 1 - i];      /* reverse to highest-first (poly1d order) */
    }
    free(p); free(pt); fn_free_doubles(x, lx); fn_free_doubles(w, lw);
    return rc;
}

/* RegularGridInterpolator(points, values, xi) / interpn(points, values, xi): multilinear ('linear') interpolation
   on a regular (rectilinear) n-D grid (scipy.interpolate.RegularGridInterpolator / interpn). points is a sequence
   of n strictly-increasing 1-D coordinate arrays (one per axis); values is the n-D sample array on that grid; xi
   is an (m, n) array of in-bounds query points. Per axis d the query lands in [g[i], g[i+1]] with normalized
   distance y=(x-g[i])/(g[i+1]-g[i]) (i = searchsorted(g, x)-1, clamped); the result sums values over the 2^n
   hypercube corners, each weighted by the product of (1-y) at the lower node and y at the upper node. Returns (m,). */
static int r_rgi(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 5 || args[0].count < 1) { fn_set_error("interpn: points must be a sequence of 1-D coordinate arrays"); return TSR_EARG; }
    const int64_t n = args[0].count;
    if (n > 20) { fn_set_error("interpn: too many grid dimensions"); return TSR_EARG; }
    if (args[1].kind != 3 || args[1].arr.ndim != n) { fn_set_error("interpn: values must be an n-D array matching points"); return TSR_EARG; }
    if (args[2].kind != 3 || args[2].arr.ndim != 2 || args[2].arr.shape[1] != n) { fn_set_error("interpn: xi must be an (m, n) array"); return TSR_EARG; }
    const int64_t m = args[2].arr.shape[0];
    double **grid = (double **)calloc((size_t)n, sizeof(double *));
    int64_t *glen = (int64_t *)calloc((size_t)n, sizeof(int64_t));   /* grid length per axis (= values shape[d]) */
    int64_t *gfl = (int64_t *)calloc((size_t)n, sizeof(int64_t));    /* fn_free_doubles length per grid */
    int64_t *stride = (int64_t *)calloc((size_t)n, sizeof(int64_t));
    int64_t *idx = (int64_t *)calloc((size_t)n, sizeof(int64_t));
    double *yv = (double *)calloc((size_t)n, sizeof(double));
    int64_t lv, lx;
    double *values = fn_arg_doubles(&args[1], &lv), *xi = values ? fn_arg_doubles(&args[2], &lx) : NULL;
    int rc = (!grid || !glen || !gfl || !stride || !idx || !yv || !values || !xi) ? TSR_ENOMEM : TSR_OK;
    for (int64_t d = 0; d < n && rc == TSR_OK; d++) {
        const tsr_arg *it = &args[0].items[d];
        if (it->kind != 3 || it->arr.ndim != 1) { fn_set_error("interpn: each points[d] must be a 1-D array"); rc = TSR_EARG; break; }
        glen[d] = it->arr.shape[0];
        if (glen[d] != args[1].arr.shape[d]) { fn_set_error("interpn: values shape does not match points"); rc = TSR_EARG; break; }
        if (glen[d] < 2) { fn_set_error("interpn: each grid axis needs at least 2 points"); rc = TSR_EARG; break; }
        grid[d] = fn_arg_doubles(it, &gfl[d]);
        if (!grid[d]) { rc = TSR_ENOMEM; break; }
    }
    if (rc == TSR_OK) {
        stride[n - 1] = 1;
        for (int64_t d = n - 2; d >= 0; d--) stride[d] = stride[d + 1] * glen[d + 1];
        double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){m});
        if (!out) rc = TSR_ENOMEM;
        else for (int64_t q = 0; q < m; q++) {
            for (int64_t d = 0; d < n; d++) {
                const double x = xi[q * n + d], *g = grid[d]; const int64_t L = glen[d];
                int64_t lo = 0, hi = L; while (lo < hi) { const int64_t mid = (lo + hi) / 2; if (g[mid] < x) lo = mid + 1; else hi = mid; }
                int64_t i = lo - 1; if (i < 0) i = 0; else if (i > L - 2) i = L - 2;   /* searchsorted(g, x)-1, clamped */
                idx[d] = i; yv[d] = (x - g[i]) / (g[i + 1] - g[i]);
            }
            double acc = 0.0;
            for (int64_t b = 0; b < ((int64_t)1 << n); b++) {
                double w = 1.0; int64_t fi = 0;
                for (int64_t d = 0; d < n; d++) {
                    const int64_t bit = (b >> d) & 1;
                    w *= bit ? yv[d] : (1.0 - yv[d]);
                    fi += (idx[d] + bit) * stride[d];
                }
                acc += w * values[fi];
            }
            out[q] = acc;
        }
    }
    for (int64_t d = 0; d < n; d++) if (grid && grid[d]) fn_free_doubles(grid[d], gfl[d]);
    free(grid); free(glen); free(gfl); free(stride); free(idx); free(yv);
    fn_free_doubles(values, lv); fn_free_doubles(xi, lx);
    return rc;
}

/* make_lsq_spline(x, y, t, k, xnew): least-squares B-spline fit with the given knot vector t and degree k,
   evaluated at xnew (scipy.interpolate.make_lsq_spline). Builds the normal equations A^T A c = A^T y of the
   collocation matrix (A[i,j] = B_j(x[i]), accumulated from the k+1 nonzero basis values at each x via the
   standard basis-function recurrence), solves for the coefficients with the shared dense solver, then evaluates
   the resulting B-spline at xnew. */
static int r_make_lsq_spline(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1 ||
        args[2].kind != 3 || args[2].arr.ndim != 1 || args[4].kind != 3 || args[4].arr.ndim != 1) { fn_set_error("make_lsq_spline: x, y, t and xnew must be 1-D arrays"); return TSR_EARG; }
    if (args[3].kind != 1) { fn_set_error("make_lsq_spline: k must be an integer degree"); return TSR_EARG; }
    IP_INT(k64, args[3], INT32_MIN, INT32_MAX, "make_lsq_spline: k");
    const int k = (int)k64;
    if (k < 1 || k > 7) { fn_set_error("make_lsq_spline: degree k must be between 1 and 7"); return TSR_EARG; }
    const int64_t m = args[0].arr.shape[0], nt = args[2].arr.shape[0], q = args[4].arr.shape[0], n = nt - k - 1;
    if (args[1].arr.shape[0] != m) { fn_set_error("make_lsq_spline: x and y must have the same length"); return TSR_EARG; }
    if (n < 1 || m < n) { fn_set_error("make_lsq_spline: need at least len(t)-k-1 data points"); return TSR_EARG; }
    int64_t lx, ly, lt, lq;
    double *x = fn_arg_doubles(&args[0], &lx), *y = x ? fn_arg_doubles(&args[1], &ly) : NULL,
           *t = y ? fn_arg_doubles(&args[2], &lt) : NULL, *xq = t ? fn_arg_doubles(&args[4], &lq) : NULL;
    double *AtA = (double *)calloc((size_t)(n * n), sizeof(double)), *Aty = (double *)calloc((size_t)n, sizeof(double));
    double *N = (double *)malloc((size_t)(k + 1) * sizeof(double));
    double *left = (double *)malloc((size_t)(k + 1) * sizeof(double)), *right = (double *)malloc((size_t)(k + 1) * sizeof(double));
    int rc = (!x || !y || !t || !xq || !AtA || !Aty || !N || !left || !right) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        for (int64_t i = 0; i < m; i++) {
            const double xi = x[i];
            int64_t mu = k; while (mu < n - 1 && t[mu + 1] <= xi) mu++;
            N[0] = 1.0;                                        /* k+1 nonzero basis values B_{mu-k..mu}(xi) */
            for (int rr = 1; rr <= k; rr++) {
                left[rr] = xi - t[mu + 1 - rr]; right[rr] = t[mu + rr] - xi;
                double saved = 0.0;
                for (int ii = 0; ii < rr; ii++) {
                    const double denom = right[ii + 1] + left[rr - ii], temp = denom != 0.0 ? N[ii] / denom : 0.0;
                    N[ii] = saved + right[ii + 1] * temp;
                    saved = left[rr - ii] * temp;
                }
                N[rr] = saved;
            }
            for (int rr = 0; rr <= k; rr++) {
                const int64_t jr = mu - k + rr;
                Aty[jr] += N[rr] * y[i];
                for (int s = 0; s <= k; s++) AtA[jr * n + (mu - k + s)] += N[rr] * N[s];
            }
        }
        rc = sl_dense_solve(AtA, Aty, n, 1);                   /* Aty <- least-squares coefficients c */
        if (rc != TSR_OK) fn_set_error("make_lsq_spline: the least-squares normal equations are singular");
    }
    if (rc == TSR_OK) {
        double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){q});
        if (!out) rc = TSR_ENOMEM;
        else for (int64_t e = 0; e < q; e++) out[e] = ip_deboor_scalar(t, Aty, n, k, xq[e]);
    }
    free(AtA); free(Aty); free(N); free(left); free(right);
    fn_free_doubles(x, lx); fn_free_doubles(y, ly); fn_free_doubles(t, lt); fn_free_doubles(xq, lq);
    return rc;
}

static double rbf_kernel(int tps, double r) { return tps ? (r == 0.0 ? 0.0 : r * r * log(r)) : -r; }

/* RBFInterpolator(y, d, xi, kernel='thin_plate_spline'): radial basis function interpolation evaluated at xi
   (scipy.interpolate.RBFInterpolator). Supports the scale-invariant polynomial kernels 'thin_plate_spline'
   (default, degree-1 polynomial tail) and 'linear' (degree-0) with the default smoothing=0 and epsilon=1 -- the
   ill-conditioned / epsilon-dependent kernels are rejected. Solves the augmented saddle system
   [[K, P],[P^T, 0]] @ [w; v] = [d; 0] (K = kernel matrix on the observation points, P = polynomial tail on the
   shifted/scaled points) via the shared dense solver, then evaluates at xi. Scalar-valued d only. */
static int r_rbf(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 2 || args[1].kind != 3 || args[1].arr.ndim != 1 ||
        args[2].kind != 3 || args[2].arr.ndim != 2) { fn_set_error("RBFInterpolator: y and xi must be 2-D arrays and d 1-D"); return TSR_EARG; }
    const int64_t p = args[0].arr.shape[0], ndim = args[0].arr.shape[1], m = args[2].arr.shape[0];
    if (args[1].arr.shape[0] != p || args[2].arr.shape[1] != ndim) { fn_set_error("RBFInterpolator: inconsistent y/d/xi shapes"); return TSR_EARG; }
    const char *kname = (nargs > 3 && args[3].kind == 2 && args[3].str) ? args[3].str : "thin_plate_spline";
    int tps;
    if (strcmp(kname, "thin_plate_spline") == 0) tps = 1;
    else if (strcmp(kname, "linear") == 0) tps = 0;
    else { fn_set_error("RBFInterpolator: only the 'thin_plate_spline' and 'linear' kernels are supported here"); return TSR_EARG; }
    const int deg = tps ? 1 : 0;
    const int64_t r = 1 + (deg ? ndim : 0), N = p + r;
    int64_t ly, ld, lx;
    double *y = fn_arg_doubles(&args[0], &ly), *d = y ? fn_arg_doubles(&args[1], &ld) : NULL, *xi = d ? fn_arg_doubles(&args[2], &lx) : NULL;
    double *shift = (double *)calloc((size_t)(ndim ? ndim : 1), sizeof(double));
    double *scale = (double *)calloc((size_t)(ndim ? ndim : 1), sizeof(double));
    double *lhs = (double *)calloc((size_t)(N * N), sizeof(double));
    double *rhs = (double *)calloc((size_t)N, sizeof(double));
    int rc = (!y || !d || !xi || !shift || !scale || !lhs || !rhs) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        for (int64_t c = 0; c < ndim; c++) {
            double mn = y[c], mx = y[c];
            for (int64_t i = 1; i < p; i++) { const double v = y[i * ndim + c]; if (v < mn) mn = v; if (v > mx) mx = v; }
            shift[c] = (mx + mn) / 2.0; scale[c] = (mx - mn) / 2.0; if (scale[c] == 0.0) scale[c] = 1.0;
        }
        for (int64_t i = 0; i < p; i++) {                               /* lhs row-major N x N: [[K, P],[P^T, 0]] */
            for (int64_t j = 0; j < p; j++) {
                double ss = 0.0;
                for (int64_t c = 0; c < ndim; c++) { const double dv = y[i * ndim + c] - y[j * ndim + c]; ss += dv * dv; }
                lhs[i * N + j] = rbf_kernel(tps, sqrt(ss));
            }
            lhs[i * N + p] = 1.0;                                       /* constant polynomial term */
            if (deg) for (int64_t c = 0; c < ndim; c++) lhs[i * N + p + 1 + c] = (y[i * ndim + c] - shift[c]) / scale[c];
            for (int64_t jj = 0; jj < r; jj++) lhs[(p + jj) * N + i] = lhs[i * N + p + jj];   /* P^T block */
            rhs[i] = d[i];
        }
        rc = sl_dense_solve(lhs, rhs, N, 1);                           /* rhs <- coefficients [w; v] */
        if (rc != TSR_OK) fn_set_error("RBFInterpolator: the RBF interpolation system is singular");
    }
    if (rc == TSR_OK) {
        double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){m});
        if (!out) rc = TSR_ENOMEM;
        else for (int64_t q = 0; q < m; q++) {
            double acc = 0.0;
            for (int64_t j = 0; j < p; j++) {
                double ss = 0.0;
                for (int64_t c = 0; c < ndim; c++) { const double dv = xi[q * ndim + c] - y[j * ndim + c]; ss += dv * dv; }
                acc += rbf_kernel(tps, sqrt(ss)) * rhs[j];
            }
            acc += rhs[p];
            if (deg) for (int64_t c = 0; c < ndim; c++) acc += rhs[p + 1 + c] * ((xi[q * ndim + c] - shift[c]) / scale[c]);
            out[q] = acc;
        }
    }
    free(shift); free(scale); free(lhs); free(rhs);
    fn_free_doubles(y, ly); fn_free_doubles(d, ld); fn_free_doubles(xi, lx);
    return rc;
}

/* locate the interval of a piecewise polynomial: the i with x[i] <= v < x[i+1], clamped to [0, m-1] so the
   edge pieces extrapolate (SciPy's PPoly/BPoly default extrapolate=True). x has m+1 breakpoints. */
static int64_t pp_interval(const double *x, int64_t m, double v)
{
    int64_t lo = 0, hi = m;                                   /* search among m+1 breakpoints -> interval in [0, m-1] */
    while (lo < hi) { int64_t mid = (lo + hi) / 2; if (x[mid + 1] <= v) lo = mid + 1; else hi = mid; }
    return lo < 0 ? 0 : (lo > m - 1 ? m - 1 : lo);
}
/* SciPy's _PPolyBase checks on (c, x), shared by PPoly and BPoly: x is 1-D with at least 2 breakpoints, c has
   at least one coefficient row and one column per interval, and x is monotonic (NaN fails it). Every evaluation
   below indexes x[i], x[i+1] and c[a*m + i] with i in [0, m-1], which these make in bounds. */
static int pp_check(const tsr_arg *c, const tsr_arg *x, const double *xv)
{
    if (x->arr.ndim != 1) { fn_set_error("x must be 1-dimensional"); return TSR_EARG; }
    const int64_t nx = x->arr.shape[0];
    if (nx < 2) { fn_set_error("at least 2 breakpoints are needed"); return TSR_EARG; }
    if (c->arr.shape[0] == 0) { fn_set_error("polynomial must be at least of order 0"); return TSR_EARG; }
    if (c->arr.shape[1] != nx - 1) { fn_set_error("number of coefficients != len(x)-1"); return TSR_EARG; }
    int up = 1, down = 1;
    for (int64_t i = 0; i + 1 < nx; i++) { const double d = xv[i + 1] - xv[i]; if (!(d >= 0)) up = 0; if (!(d <= 0)) down = 0; }
    if (!up && !down) { fn_set_error("`x` must be strictly increasing or decreasing."); return TSR_EARG; }
    return TSR_OK;
}
/* PPoly(c, x)(xnew): piecewise polynomial, c shape (k+1, m) local power basis (descending), breakpoints x. */
static int r_ppoly(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 2 || args[1].kind != 3 || args[2].kind != 3) { fn_set_error("PPoly: c must be 2-D, x and xnew 1-D arrays"); return TSR_EARG; }
    const int64_t k1 = args[0].arr.shape[0], m = args[0].arr.shape[1];
    int64_t lc, lx, lq; double *c = fn_arg_doubles(&args[0], &lc), *x = c ? fn_arg_doubles(&args[1], &lx) : NULL;
    if (x) { const int prc = pp_check(&args[0], &args[1], x); if (prc != TSR_OK) { fn_free_doubles(c, lc); fn_free_doubles(x, lx); return prc; } }
    double *xq = x ? fn_arg_doubles(&args[2], &lq) : NULL;
    double *out = xq ? (double *)fn_result_array(&res[0], TSR_F64, args[2].arr.ndim, args[2].arr.shape) : NULL;
    int rc = (!c || !x || !xq || !out) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) for (int64_t t = 0; t < lq; t++) {
        int64_t i = pp_interval(x, m, xq[t]); double s = xq[t] - x[i], v = 0.0;
        for (int64_t j = 0; j < k1; j++) v = v * s + c[j * m + i];
        out[t] = v;
    }
    fn_free_doubles(c, lc); fn_free_doubles(x, lx); fn_free_doubles(xq, lq);
    return rc;
}
/* BPoly(c, x)(xnew): piecewise Bernstein polynomial, c shape (k+1, m), breakpoints x. */
static int r_bpoly(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 2 || args[1].kind != 3 || args[2].kind != 3) { fn_set_error("BPoly: c must be 2-D, x and xnew 1-D arrays"); return TSR_EARG; }
    const int64_t k1 = args[0].arr.shape[0], m = args[0].arr.shape[1], k = k1 - 1;
    int64_t lc, lx, lq; double *c = fn_arg_doubles(&args[0], &lc), *x = c ? fn_arg_doubles(&args[1], &lx) : NULL;
    if (x) { const int prc = pp_check(&args[0], &args[1], x); if (prc != TSR_OK) { fn_free_doubles(c, lc); fn_free_doubles(x, lx); return prc; } }
    double *xq = x ? fn_arg_doubles(&args[2], &lq) : NULL;
    double *binom = xq ? (double *)malloc((size_t)k1 * sizeof(double)) : NULL;
    double *out = binom ? (double *)fn_result_array(&res[0], TSR_F64, args[2].arr.ndim, args[2].arr.shape) : NULL;
    int rc = (!c || !x || !xq || !binom || !out) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        binom[0] = 1.0; for (int64_t a = 1; a <= k; a++) binom[a] = binom[a - 1] * (double)(k - a + 1) / (double)a;
        for (int64_t t = 0; t < lq; t++) {
            int64_t i = pp_interval(x, m, xq[t]); double s = (xq[t] - x[i]) / (x[i + 1] - x[i]), v = 0.0;
            for (int64_t a = 0; a <= k; a++) v += c[a * m + i] * binom[a] * pow(s, (double)a) * pow(1.0 - s, (double)(k - a));
            out[t] = v;
        }
    }
    free(binom); fn_free_doubles(c, lc); fn_free_doubles(x, lx); fn_free_doubles(xq, lq);
    return rc;
}

/* FloaterHormannInterpolator(xi, yi, d)(x): barycentric rational interpolation, Floater-Hormann weights. */
static int r_floater_hormann(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    for (int i = 0; i < 3; i++) if (args[i].kind != 3 || args[i].arr.ndim != 1) { fn_set_error("FloaterHormannInterpolator: xi, yi, x must be 1-D arrays"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], q = args[2].arr.shape[0];
    int64_t d = 3;
    if (nargs > 3 && args[3].kind == 1) { IP_INT(d2, args[3], INT64_MIN, INT64_MAX, "FloaterHormannInterpolator: d"); d = d2; }
    if (d > n - 1) d = n - 1;
    if (args[1].arr.shape[0] != n) { fn_set_error("FloaterHormannInterpolator: xi and yi must have the same length"); return TSR_EARG; }
    if (d < 0) d = 0;
    int64_t lx, ly, lq; double *x = fn_arg_doubles(&args[0], &lx), *y = x ? fn_arg_doubles(&args[1], &ly) : NULL, *xq = y ? fn_arg_doubles(&args[2], &lq) : NULL;
    double *w = xq ? (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double)) : NULL;
    double *out = w ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){q}) : NULL;
    int rc = (!x || !y || !xq || !w || !out) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        for (int64_t kk = 0; kk < n; kk++) {
            double wk = 0.0;
            for (int64_t i = (kk - d > 0 ? kk - d : 0); i < (kk + 1 < n - d ? kk + 1 : n - d); i++) {
                double p = 1.0; for (int64_t j = i; j <= i + d; j++) if (j != kk) p *= fabs(x[kk] - x[j]);
                wk += 1.0 / p;
            }
            w[kk] = wk * (((kk - d) & 1) ? -1.0 : 1.0);
        }
        for (int64_t t = 0; t < q; t++) {
            const double v = xq[t]; int64_t hit = -1;
            for (int64_t j = 0; j < n; j++) if (v == x[j]) { hit = j; break; }
            if (hit >= 0) out[t] = y[hit];
            else { double num = 0.0, den = 0.0; for (int64_t j = 0; j < n; j++) { const double c = w[j] / (v - x[j]); num += c * y[j]; den += c; } out[t] = num / den; }
        }
    }
    free(w); fn_free_doubles(x, lx); fn_free_doubles(y, ly); fn_free_doubles(xq, lq);
    return rc;
}
/* FITPACK's knot interval for insert: the first l in [k, n-k-2] with x < t[l+1] (or the last one), refused when x
   is outside [t[k], t[n-k-1]] or the interval is empty (insert.f: ier = 10, SciPy's "Invalid input data") */
static int64_t ip_insert_interval(const double *t, int64_t n, int k, double x)
{
    const int64_t last = n - k - 2;
    if (last < k || x < t[k] || x > t[n - k - 1]) return -1;
    int64_t l = k;
    while (!(x < t[l + 1]) && l < last) l++;
    return t[l] >= t[l + 1] ? -1 : l;
}

/* insert(x, (t, c, k), m): Boehm knot insertion, inserting x into the B-spline m times. Outputs (t, c, k). */
static int r_insert(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 1 || args[1].kind != 3 || args[1].arr.ndim != 1 || args[2].kind != 3 || args[2].arr.ndim != 1 || args[3].kind != 1) { fn_set_error("insert: x scalar, t and c 1-D arrays, k int"); return TSR_EARG; }
    const double xv = (args[0].flags & 1) ? (double)args[0].ival : args[0].num;
    IP_INT(k64, args[3], 0, INT32_MAX, "insert: k");
    const int k = (int)k64;
    int64_t m = 1;
    if (nargs > 4 && args[4].kind == 1) { IP_INT(m2, args[4], 0, INT32_MAX, "insert: m"); m = m2; }
    const int64_t nt = args[1].arr.shape[0], ncf = args[2].arr.shape[0];
    if (nt < 2 * k64 + 2 || ncf < nt - k - 1) { fn_set_error("insert: inconsistent (t, c, k) sizes"); return TSR_EARG; }
    if ((double)m * ((double)nt + (double)m) > (double)SPL_WORK) { fn_set_error("insert: m * len(t) is too large"); return TSR_EARG; }
    int64_t lt, lc; double *t0 = fn_arg_doubles(&args[1], &lt), *c0 = t0 ? fn_arg_doubles(&args[2], &lc) : NULL;
    int64_t tn = lt, cn = lc;
    double *tcur = c0 ? (double *)malloc((size_t)(lt + m) * sizeof(double)) : NULL;
    double *ccur = tcur ? (double *)malloc((size_t)(lc + m) * sizeof(double)) : NULL;
    int rc = ccur ? TSR_OK : TSR_ENOMEM;
    if (rc == TSR_OK) {
        memcpy(tcur, t0, (size_t)lt * sizeof(double)); memcpy(ccur, c0, (size_t)lc * sizeof(double));
        for (int64_t it = 0; it < m && rc == TSR_OK; it++) {
            const int64_t l = ip_insert_interval(tcur, tn, k, xv);
            if (l < 0) { fn_set_error("Invalid input data"); rc = TSR_EARG; break; }
            double *nc = (double *)malloc((size_t)(cn + 1) * sizeof(double));
            if (!nc) { rc = TSR_ENOMEM; break; }
            for (int64_t i = 0; i < l - k + 1; i++) nc[i] = ccur[i];
            for (int64_t i = l - k + 1; i <= l; i++) { double a = (xv - tcur[i]) / (tcur[i + k] - tcur[i]); nc[i] = (1.0 - a) * ccur[i - 1] + a * ccur[i]; }
            for (int64_t i = l + 1; i < cn + 1; i++) nc[i] = ccur[i - 1];
            for (int64_t i = tn; i > l + 1; i--) tcur[i] = tcur[i - 1];
            tcur[l + 1] = xv; tn += 1; cn += 1;
            free(ccur); ccur = nc;
        }
    }
    if (rc == TSR_OK) {
        const int64_t cm = tn - k - 1;                        /* meaningful coefficients; SciPy leaves the trailing k+1 as FITPACK scratch */
        double *rt = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){tn});
        double *rcc = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){cm});
        if (!rt || !rcc) rc = TSR_ENOMEM;
        else { memcpy(rt, tcur, (size_t)tn * sizeof(double)); memcpy(rcc, ccur, (size_t)cm * sizeof(double)); fn_result_int(&res[2], (int64_t)k); }
    }
    free(tcur); free(ccur);
    if (t0) fn_free_doubles(t0, lt);
    if (c0) fn_free_doubles(c0, lc);
    return rc;
}
/* spalde(t, c, k, x): all derivatives 0..k of the B-spline at each x; result row t is [f, f', ..., f^(k)]. Each x
   must lie in the base interval [t[k], t[n-k-1]] (SciPy's ValueError otherwise). */
static int r_spalde(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1 || args[2].kind != 1 || args[3].kind != 3 || args[3].arr.ndim != 1) { fn_set_error("spalde: t, c 1-D arrays, k int, x 1-D array"); return TSR_EARG; }
    IP_INT(k64, args[2], 0, INT32_MAX, "spalde: k");
    const int k = (int)k64;
    const int64_t nt = args[0].arr.shape[0], ncf0 = args[1].arr.shape[0], q = args[3].arr.shape[0];
    /* k derivative passes leave nt - 2k knots and nt - 2k - 1 >= 1 coefficients for degree 0 */
    if (nt < 2 * k64 + 2 || ncf0 < nt - k - 1) { fn_set_error("spalde: inconsistent (t, c, k) sizes"); return TSR_EARG; }
    if ((double)q * (double)(k + 1) * (double)(k + 1) + (double)k * (double)nt > (double)SPL_WORK) { fn_set_error("spalde: too much work for len(x) and k"); return TSR_EARG; }
    int64_t lt, lc, lq; double *t0 = fn_arg_doubles(&args[0], &lt), *c0 = t0 ? fn_arg_doubles(&args[1], &lc) : NULL, *xq = c0 ? fn_arg_doubles(&args[3], &lq) : NULL;
    int rc = xq ? TSR_OK : TSR_ENOMEM;
    for (int64_t e = 0; e < q && rc == TSR_OK; e++)
        if (!(t0[k] <= xq[e] && xq[e] <= t0[nt - k - 1])) { fn_set_error("Invalid input data. t(k)<=x<=t(n-k+1) must hold."); rc = TSR_EARG; }
    double *tcur = rc == TSR_OK ? (double *)malloc((size_t)nt * sizeof(double)) : NULL;
    double *ccur = tcur ? (double *)malloc((size_t)(lc > nt ? lc : nt) * sizeof(double)) : NULL;
    double *d = ccur ? (double *)malloc((size_t)(k + 1) * sizeof(double)) : NULL;
    double *out = d ? (double *)fn_result_array(&res[0], TSR_F64, 2, (int64_t[]){q, k + 1}) : NULL;
    if (rc == TSR_OK && !out) rc = TSR_ENOMEM;
    if (rc == TSR_OK) {
        memcpy(tcur, t0, (size_t)nt * sizeof(double)); memcpy(ccur, c0, (size_t)lc * sizeof(double));
        int64_t tn = nt; int kk = k;
        for (int nu = 0; nu <= k; nu++) {
            const int64_t ncf = tn - kk - 1;                  /* coefficients of the current derivative spline */
            for (int64_t e = 0; e < q; e++) out[e * (k + 1) + nu] = ip_deboor_buf(tcur, ccur, ncf, kk, xq[e], d);
            if (nu < k) {                                     /* differentiate once more (as in splder) */
                const int64_t ld = tn - kk - 2;
                double *cnew = (double *)malloc((size_t)(ld > 0 ? ld : 1) * sizeof(double));
                if (!cnew) { rc = TSR_ENOMEM; break; }
                for (int64_t i = 0; i < ld; i++) { const double dt = tcur[kk + 1 + i] - tcur[1 + i]; cnew[i] = (ccur[1 + i] - ccur[i]) * (double)kk / dt; }
                for (int64_t i = 0; i < tn - 2; i++) tcur[i] = tcur[i + 1];
                tn -= 2; kk -= 1; memcpy(ccur, cnew, (size_t)ld * sizeof(double)); free(cnew);
            }
        }
    }
    free(tcur); free(ccur); free(d);
    if (t0) fn_free_doubles(t0, lt);
    if (c0) fn_free_doubles(c0, lc);
    if (xq) fn_free_doubles(xq, lq);
    return rc;
}

/* NdPPoly(c, (xb, yb))(xi): 2-D tensor piecewise polynomial, c shape (kx+1, ky+1, mx, my), nested Horner. The
   breakpoints have mx+1 and my+1 entries and xi is (n, 2). */
static int r_ndppoly(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 4 || args[1].kind != 3 || args[1].arr.ndim != 1 || args[2].kind != 3 || args[2].arr.ndim != 1 || args[3].kind != 3 || args[3].arr.ndim != 2) { fn_set_error("NdPPoly: c 4-D, xb/yb 1-D, xi (n,2)"); return TSR_EARG; }
    const int64_t kx1 = args[0].arr.shape[0], ky1 = args[0].arr.shape[1], mx = args[0].arr.shape[2], my = args[0].arr.shape[3], n = args[3].arr.shape[0];
    if (mx < 1 || my < 1 || args[1].arr.shape[0] != mx + 1 || args[2].arr.shape[0] != my + 1) { fn_set_error("NdPPoly: the breakpoints must have c.shape[2]+1 and c.shape[3]+1 entries"); return TSR_EARG; }
    if (args[3].arr.shape[1] != 2) { fn_set_error("NdPPoly: xi must have shape (n, 2)"); return TSR_EARG; }
    int64_t lc, lxb, lyb, lxi;
    double *c = fn_arg_doubles(&args[0], &lc), *xb = c ? fn_arg_doubles(&args[1], &lxb) : NULL, *yb = xb ? fn_arg_doubles(&args[2], &lyb) : NULL, *xi = yb ? fn_arg_doubles(&args[3], &lxi) : NULL;
    double *out = xi ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n}) : NULL;
    int rc = out ? TSR_OK : TSR_ENOMEM;
    if (rc == TSR_OK) for (int64_t t = 0; t < n; t++) {
        const double px = xi[t * 2], py = xi[t * 2 + 1];
        int64_t ix = pp_interval(xb, mx, px), iy = pp_interval(yb, my, py);
        double sx = px - xb[ix], sy = py - yb[iy], v = 0.0;
        for (int64_t a = 0; a < kx1; a++) { double w = 0.0; for (int64_t b = 0; b < ky1; b++) w = w * sy + c[((a * ky1 + b) * mx + ix) * my + iy]; v = v * sx + w; }
        out[t] = v;
    }
    if (c) fn_free_doubles(c, lc);
    if (xb) fn_free_doubles(xb, lxb);
    if (yb) fn_free_doubles(yb, lyb);
    if (xi) fn_free_doubles(xi, lxi);
    return rc;
}
/* NdBSpline((tx, ty), c, (kx, ky))(xi): 2-D tensor B-spline, c shape (ncx, ncy); de Boor along x then y. Each
   knot vector has at least c.shape[d] + k + 1 entries and xi is (n, 2). */
static int r_ndbspline(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1 || args[2].kind != 3 || args[2].arr.ndim != 2 || args[3].kind != 1 || args[4].kind != 1 || args[5].kind != 3 || args[5].arr.ndim != 2) { fn_set_error("NdBSpline: tx, ty 1-D, c (ncx,ncy), kx, ky ints, xi (n,2)"); return TSR_EARG; }
    IP_INT(kx64, args[3], 0, INT32_MAX, "NdBSpline: kx");
    IP_INT(ky64, args[4], 0, INT32_MAX, "NdBSpline: ky");
    const int kx = (int)kx64, ky = (int)ky64;
    const int64_t ncx = args[2].arr.shape[0], ncy = args[2].arr.shape[1], n = args[5].arr.shape[0];
    if (ncx < kx64 + 1 || ncy < ky64 + 1 || args[0].arr.shape[0] < ncx + kx64 + 1 || args[1].arr.shape[0] < ncy + ky64 + 1) { fn_set_error("NdBSpline: inconsistent (t, c, k) sizes"); return TSR_EARG; }
    if (args[5].arr.shape[1] != 2) { fn_set_error("NdBSpline: xi must have shape (n, 2)"); return TSR_EARG; }
    int64_t ltx, lty, lc, lxi;
    double *tx = fn_arg_doubles(&args[0], &ltx), *ty = tx ? fn_arg_doubles(&args[1], &lty) : NULL, *c = ty ? fn_arg_doubles(&args[2], &lc) : NULL, *xi = c ? fn_arg_doubles(&args[5], &lxi) : NULL;
    double *colx = xi ? (double *)malloc((size_t)ncx * sizeof(double)) : NULL, *g = colx ? (double *)malloc((size_t)ncy * sizeof(double)) : NULL;
    double *dx = g ? (double *)malloc((size_t)(kx + 1) * sizeof(double)) : NULL, *dy = dx ? (double *)malloc((size_t)(ky + 1) * sizeof(double)) : NULL;
    double *out = dy ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n}) : NULL;
    int rc = out ? TSR_OK : TSR_ENOMEM;
    if (rc == TSR_OK) for (int64_t t = 0; t < n; t++) {
        const double px = xi[t * 2], py = xi[t * 2 + 1];
        for (int64_t j = 0; j < ncy; j++) { for (int64_t i = 0; i < ncx; i++) colx[i] = c[i * ncy + j]; g[j] = ip_deboor_buf(tx, colx, ncx, kx, px, dx); }
        out[t] = ip_deboor_buf(ty, g, ncy, ky, py, dy);
    }
    free(colx); free(g); free(dx); free(dy);
    if (tx) fn_free_doubles(tx, ltx);
    if (ty) fn_free_doubles(ty, lty);
    if (c) fn_free_doubles(c, lc);
    if (xi) fn_free_doubles(xi, lxi);
    return rc;
}

/* ============================================================================
 * FITPACK auto-knot smoothing splines (scipy.interpolate smoothing family).
 *
 * These routines wrap the vendored, f2c-translated Dierckx FITPACK sources in
 * third_party/scipy/fitpack/ (curfit/fpcurf for 1-D; surfit/fpsurf for 2-D
 * scattered; sphere/fpsphe for the sphere; regrid/fpregr for the rect grid).
 * f2c preserves Fortran source-level FP accumulation order, so outputs are
 * BIT-EXACT vs scipy gfortran-built _dfitpack across the whole smoothing
 * regime, active p-root iteration included (see pkg14 de-risk: curfit 28/28,
 * surfit 16/16, sphere 3/3, regrid 6/6 bit-exact).
 *
 * Append these functions + ROUTINE() entries into scipy_interpolate.c (before
 * the closing }; of DEFS).  f2c integer/doublereal come via f2c.h.
 * ==========================================================================*/
#include "../third_party/scipy/fitpack/f2c.h"
#define FP_MAXI(a,b) ((a)>(b)?(a):(b))

extern int curfit_(integer*,integer*,doublereal*,doublereal*,doublereal*,
    doublereal*,doublereal*,integer*,doublereal*,integer*,integer*,
    doublereal*,doublereal*,doublereal*,doublereal*,integer*,integer*,integer*);
extern int surfit_(integer*,integer*,doublereal*,doublereal*,doublereal*,doublereal*,
    doublereal*,doublereal*,doublereal*,doublereal*,integer*,integer*,doublereal*,
    integer*,integer*,integer*,doublereal*,integer*,doublereal*,integer*,doublereal*,
    doublereal*,doublereal*,doublereal*,integer*,doublereal*,integer*,integer*,integer*,integer*);
extern int sphere_(integer*,integer*,doublereal*,doublereal*,doublereal*,doublereal*,
    doublereal*,integer*,integer*,doublereal*,integer*,doublereal*,integer*,doublereal*,
    doublereal*,doublereal*,doublereal*,integer*,doublereal*,integer*,integer*,integer*,integer*);
extern int regrid_(integer*,integer*,doublereal*,integer*,doublereal*,doublereal*,
    doublereal*,doublereal*,doublereal*,doublereal*,integer*,integer*,doublereal*,
    integer*,integer*,integer*,integer*,doublereal*,integer*,doublereal*,doublereal*,
    doublereal*,doublereal*,integer*,integer*,integer*,integer*);
extern int spgrid_(integer*,integer*,integer*,doublereal*,integer*,doublereal*,
    doublereal*,doublereal*,doublereal*,doublereal*,integer*,integer*,integer*,
    doublereal*,integer*,doublereal*,doublereal*,doublereal*,doublereal*,integer*,
    integer*,integer*,integer*);

/* interpolate.splrep -- curfit cold start.  Args: x,y,w,k,s -> Outs: t,c */
static int r_fitpack_curfit(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 ||
        args[1].kind != 3 || args[1].arr.ndim != 1 ||
        args[2].kind != 3 || args[2].arr.ndim != 1) { fn_set_error("splrep: x, y and w must be 1-D arrays"); return TSR_EARG; }
    if (args[3].kind != 1) { fn_set_error("splrep: k must be an integer degree"); return TSR_EARG; }
    IP_INT(k64, args[3], INT32_MIN, INT32_MAX, "splrep: k");
    const int k = (int)k64;
    if (k < 1 || k > 5) { fn_set_error("splrep: degree k must be between 1 and 5"); return TSR_EARG; }
    const double s = args[4].num;
    if (s < 0.0) { fn_set_error("splrep: smoothing factor s must be non-negative"); return TSR_EARG; }
    const int64_t m = args[0].arr.shape[0];
    if (args[1].arr.shape[0] != m || args[2].arr.shape[0] != m) { fn_set_error("splrep: x, y and w must have the same length"); return TSR_EARG; }
    if (m <= k) { fn_set_error("splrep: need more than k data points"); return TSR_EARG; }
    int64_t lx, ly, lw;
    double *x = fn_arg_doubles(&args[0], &lx);
    double *y = x ? fn_arg_doubles(&args[1], &ly) : NULL;
    double *w = y ? fn_arg_doubles(&args[2], &lw) : NULL;
    const integer nest = (integer)(m + k + 1);
    const integer lwrk = (integer)(m * (k + 1) + nest * (7 + 3 * k));
    double *t = (double *)calloc((size_t)nest, sizeof(double));
    double *c = (double *)calloc((size_t)nest, sizeof(double));
    double *wrk = (double *)calloc((size_t)lwrk, sizeof(double));
    integer *iwrk = (integer *)calloc((size_t)nest, sizeof(integer));
    int rc = (!x || !y || !w || !t || !c || !wrk || !iwrk) ? TSR_ENOMEM : TSR_OK;
    integer iopt = 0, mm = (integer)m, kk = (integer)k, nn = 0, ier = 0, lwk = lwrk, ne = nest;
    double xb = x ? x[0] : 0.0, xe = x ? x[m - 1] : 0.0, S = s, fp = 0.0;
    if (rc == TSR_OK) {
        curfit_(&iopt, &mm, x, y, w, &xb, &xe, &kk, &S, &ne, &nn, t, c, &fp, wrk, &lwk, iwrk, &ier);
        if (ier >= 10) { fn_set_error("splrep: FITPACK curfit reported invalid input (ier>=10)"); rc = TSR_EARG; }
    }
    if (rc == TSR_OK) {
        const int64_t ncoef = (int64_t)nn - k - 1;
        double *rt = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){ (int64_t)nn });
        double *rc_ = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){ ncoef });
        if (!rt || !rc_) rc = TSR_ENOMEM;
        else { for (int64_t i = 0; i < nn; i++) rt[i] = t[i];
               for (int64_t i = 0; i < ncoef; i++) rc_[i] = c[i]; }
    }
    free(t); free(c); free(wrk); free(iwrk);
    fn_free_doubles(x, lx); fn_free_doubles(y, ly); fn_free_doubles(w, lw);
    return rc;
}

/* interpolate.bisplrep -- surfit cold start.  Args: x,y,z,w,kx,ky,s,eps -> Outs: tx,ty,c */
static int r_fitpack_surfit(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[1].kind != 3 || args[2].kind != 3 || args[3].kind != 3) { fn_set_error("bisplrep: x, y, z and w must be 1-D arrays"); return TSR_EARG; }
    if (args[4].kind != 1 || args[5].kind != 1) { fn_set_error("bisplrep: kx and ky must be integers"); return TSR_EARG; }
    IP_INT(kx64, args[4], INT32_MIN, INT32_MAX, "bisplrep: kx");
    IP_INT(ky64, args[5], INT32_MIN, INT32_MAX, "bisplrep: ky");
    const int kx = (int)kx64, ky = (int)ky64;
    if (kx < 1 || kx > 5 || ky < 1 || ky > 5) { fn_set_error("bisplrep: kx, ky must be in 1..5"); return TSR_EARG; }
    const double s = args[6].num, eps = args[7].num;
    if (s < 0.0) { fn_set_error("bisplrep: s must be non-negative"); return TSR_EARG; }
    if (!(eps > 0.0 && eps < 1.0)) { fn_set_error("bisplrep: eps must be in (0,1)"); return TSR_EARG; }
    const int64_t m = args[0].arr.shape[0];
    if (args[1].arr.shape[0] != m || args[2].arr.shape[0] != m || args[3].arr.shape[0] != m) { fn_set_error("bisplrep: x, y, z, w must have the same length"); return TSR_EARG; }
    if (m < (int64_t)(kx + 1) * (ky + 1)) { fn_set_error("bisplrep: need at least (kx+1)*(ky+1) points"); return TSR_EARG; }
    int64_t lx, ly, lz, lw;
    double *x = fn_arg_doubles(&args[0], &lx);
    double *y = x ? fn_arg_doubles(&args[1], &ly) : NULL;
    double *z = y ? fn_arg_doubles(&args[2], &lz) : NULL;
    double *w = z ? fn_arg_doubles(&args[3], &lw) : NULL;
    int ims = (int)(m / 2); double sq = sqrt((double)ims);
    integer nxest = (integer)FP_MAXI(kx + 1 + (int)sq, 2 * (kx + 1));
    integer nyest = (integer)FP_MAXI(ky + 1 + (int)sq, 2 * (ky + 1));
    integer nmax = nxest > nyest ? nxest : nyest;
    integer u = nxest - kx - 1, v = nyest - ky - 1, km = (kx > ky ? kx : ky) + 1, ne = nmax;
    integer bx = kx * v + ky + 1, by = ky * u + kx + 1, b1, b2;
    if (bx <= by) { b1 = bx; b2 = bx + v - ky; } else { b1 = by; b2 = by + u - kx; }
    integer lwrk1 = u * v * (2 + b1 + b2) + 2 * (u + v + km * ((integer)m + ne) + ne - kx - ky) + b2 + 1;
    integer lwrk2 = u * v * (b2 + 1) + b2;
    integer kwrk = (integer)m + (nxest - 2 * kx - 1) * (nyest - 2 * ky - 1);
    double *tx = (double *)calloc((size_t)nmax, sizeof(double));
    double *ty = (double *)calloc((size_t)nmax, sizeof(double));
    double *c  = (double *)calloc((size_t)(u * v), sizeof(double));
    double *wrk1 = (double *)calloc((size_t)lwrk1, sizeof(double));
    double *wrk2 = (double *)calloc((size_t)lwrk2, sizeof(double));
    integer *iwrk = (integer *)calloc((size_t)kwrk, sizeof(integer));
    int rc = (!x || !y || !z || !w || !tx || !ty || !c || !wrk1 || !wrk2 || !iwrk) ? TSR_ENOMEM : TSR_OK;
    integer iopt = 0, mm = (integer)m, KX = kx, KY = ky, nx = 0, ny = 0, ier = 0;
    double xb = 0, xe = 0, yb = 0, ye = 0, S = s, EPS = eps, fp = 0;
    if (rc == TSR_OK) {
        xb = xe = x[0]; yb = ye = y[0];
        for (int64_t i = 0; i < m; i++) { if (x[i] < xb) xb = x[i]; if (x[i] > xe) xe = x[i]; if (y[i] < yb) yb = y[i]; if (y[i] > ye) ye = y[i]; }
        surfit_(&iopt, &mm, x, y, z, w, &xb, &xe, &yb, &ye, &KX, &KY, &S, &nxest, &nyest, &nmax, &EPS,
                &nx, tx, &ny, ty, c, &fp, wrk1, &lwrk1, wrk2, &lwrk2, iwrk, &kwrk, &ier);
        if (ier >= 10) { fn_set_error("bisplrep: FITPACK surfit reported invalid input/workspace (ier>=10)"); rc = TSR_EARG; }
    }
    if (rc == TSR_OK) {
        const int64_t nc = (int64_t)(nx - kx - 1) * (ny - ky - 1);
        double *rtx = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){ (int64_t)nx });
        double *rty = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){ (int64_t)ny });
        double *rc_ = (double *)fn_result_array(&res[2], TSR_F64, 1, (int64_t[]){ nc });
        if (!rtx || !rty || !rc_) rc = TSR_ENOMEM;
        else { for (int64_t i = 0; i < nx; i++) rtx[i] = tx[i];
               for (int64_t i = 0; i < ny; i++) rty[i] = ty[i];
               for (int64_t i = 0; i < nc; i++) rc_[i] = c[i]; }
    }
    free(tx); free(ty); free(c); free(wrk1); free(wrk2); free(iwrk);
    fn_free_doubles(x, lx); fn_free_doubles(y, ly); fn_free_doubles(z, lz); fn_free_doubles(w, lw);
    return rc;
}

/* interpolate.spherfit -- sphere smoothing (SmoothSphereBivariateSpline).
   Args: teta,phi,r,w,s,eps -> Outs: tt,tp,c */
static int r_fitpack_sphere(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[1].kind != 3 || args[2].kind != 3 || args[3].kind != 3) { fn_set_error("spherfit: teta, phi, r and w must be 1-D arrays"); return TSR_EARG; }
    const double s = args[4].num, eps = args[5].num;
    if (s < 0.0) { fn_set_error("spherfit: s must be non-negative"); return TSR_EARG; }
    const int64_t m = args[0].arr.shape[0];
    if (args[1].arr.shape[0] != m || args[2].arr.shape[0] != m || args[3].arr.shape[0] != m) { fn_set_error("spherfit: teta, phi, r, w must have the same length"); return TSR_EARG; }
    int64_t lt_, lp_, lr_, lw_;
    double *teta = fn_arg_doubles(&args[0], &lt_);
    double *phi  = teta ? fn_arg_doubles(&args[1], &lp_) : NULL;
    double *r    = phi  ? fn_arg_doubles(&args[2], &lr_) : NULL;
    double *w    = r    ? fn_arg_doubles(&args[3], &lw_) : NULL;
    integer ntest = (integer)(8 + (int)sqrt(m / 2.0)), npest = (integer)(8 + (int)sqrt(m / 2.0));
    integer u = ntest - 7, v = npest - 7;
    integer lwrk1 = 185 + 52 * v + 10 * u + 14 * u * v + 8 * (u - 1) * v * v + 8 * (integer)m;
    integer lwrk2 = 48 + 21 * v + 7 * u * v + 4 * (u - 1) * v * v;
    integer kwrk = (integer)m + (ntest - 7) * (npest - 7);
    double *tt = (double *)calloc((size_t)ntest, sizeof(double));
    double *tp = (double *)calloc((size_t)npest, sizeof(double));
    double *c  = (double *)calloc((size_t)((ntest - 4) * (npest - 4)), sizeof(double));
    double *wrk1 = (double *)calloc((size_t)lwrk1, sizeof(double));
    double *wrk2 = (double *)calloc((size_t)lwrk2, sizeof(double));
    integer *iwrk = (integer *)calloc((size_t)kwrk, sizeof(integer));
    int rc = (!teta || !phi || !r || !w || !tt || !tp || !c || !wrk1 || !wrk2 || !iwrk) ? TSR_ENOMEM : TSR_OK;
    integer iopt = 0, mm = (integer)m, nt = 0, np = 0, ier = 0;
    double S = s, EPS = eps, fp = 0;
    if (rc == TSR_OK) {
        sphere_(&iopt, &mm, teta, phi, r, w, &S, &ntest, &npest, &EPS, &nt, tt, &np, tp, c, &fp, wrk1, &lwrk1, wrk2, &lwrk2, iwrk, &kwrk, &ier);
        if (ier >= 10) { fn_set_error("spherfit: FITPACK sphere reported invalid input/workspace (ier>=10)"); rc = TSR_EARG; }
    }
    if (rc == TSR_OK) {
        const int64_t nc = (int64_t)(nt - 4) * (np - 4);
        double *rtt = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){ (int64_t)nt });
        double *rtp = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){ (int64_t)np });
        double *rc_ = (double *)fn_result_array(&res[2], TSR_F64, 1, (int64_t[]){ nc });
        if (!rtt || !rtp || !rc_) rc = TSR_ENOMEM;
        else { for (int64_t i = 0; i < nt; i++) rtt[i] = tt[i];
               for (int64_t i = 0; i < np; i++) rtp[i] = tp[i];
               for (int64_t i = 0; i < nc; i++) rc_[i] = c[i]; }
    }
    free(tt); free(tp); free(c); free(wrk1); free(wrk2); free(iwrk);
    fn_free_doubles(teta, lt_); fn_free_doubles(phi, lp_); fn_free_doubles(r, lr_); fn_free_doubles(w, lw_);
    return rc;
}

/* interpolate.regrid -- rectangular-grid smoothing (RectBivariateSpline s>0).
   Args: x,y,z,kx,ky,s -> Outs: tx,ty,c   (z is the mx*my raveled grid, C order)
   Built and verified (regrid 6/6 bit-exact, header above) but not yet in DEFS, so it is marked unused. */
#if defined(__GNUC__)
__attribute__((unused))
#endif
static int r_fitpack_regrid(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[1].kind != 3 || args[2].kind != 3) { fn_set_error("regrid: x, y and z must be arrays"); return TSR_EARG; }
    if (args[3].kind != 1 || args[4].kind != 1) { fn_set_error("regrid: kx and ky must be integers"); return TSR_EARG; }
    IP_INT(kx64, args[3], INT32_MIN, INT32_MAX, "regrid: kx");
    IP_INT(ky64, args[4], INT32_MIN, INT32_MAX, "regrid: ky");
    const int kx = (int)kx64, ky = (int)ky64;
    if (kx < 1 || kx > 5 || ky < 1 || ky > 5) { fn_set_error("regrid: kx, ky must be in 1..5"); return TSR_EARG; }
    const double s = args[5].num;
    if (s < 0.0) { fn_set_error("regrid: s must be non-negative"); return TSR_EARG; }
    const int64_t mx = args[0].arr.shape[0], my = args[1].arr.shape[0];
    if (args[2].arr.shape[0] != mx * my) { fn_set_error("regrid: z must have length mx*my"); return TSR_EARG; }
    int64_t lx, ly, lz;
    double *x = fn_arg_doubles(&args[0], &lx);
    double *y = x ? fn_arg_doubles(&args[1], &ly) : NULL;
    double *z = y ? fn_arg_doubles(&args[2], &lz) : NULL;
    integer nxest = (integer)(mx + kx + 1), nyest = (integer)(my + ky + 1);
    integer uu = (integer)FP_MAXI(my, nxest);
    integer lwrk = 4 + nxest * ((integer)my + 2 * kx + 5) + nyest * (2 * ky + 5) + (integer)mx * (kx + 1) + (integer)my * (ky + 1) + uu;
    integer kwrk = 3 + (integer)mx + (integer)my + nxest + nyest;
    double *tx = (double *)calloc((size_t)nxest, sizeof(double));
    double *ty = (double *)calloc((size_t)nyest, sizeof(double));
    double *c  = (double *)calloc((size_t)((nxest - kx - 1) * (nyest - ky - 1)), sizeof(double));
    double *wrk = (double *)calloc((size_t)lwrk, sizeof(double));
    integer *iwrk = (integer *)calloc((size_t)kwrk, sizeof(integer));
    int rc = (!x || !y || !z || !tx || !ty || !c || !wrk || !iwrk) ? TSR_ENOMEM : TSR_OK;
    integer iopt = 0, MX = (integer)mx, MY = (integer)my, KX = kx, KY = ky, maxit = 20, nx = 0, ny = 0, ier = 0;
    double xb = x ? x[0] : 0, xe = x ? x[mx - 1] : 0, yb = y ? y[0] : 0, ye = y ? y[my - 1] : 0, S = s, fp = 0;
    if (rc == TSR_OK) {
        regrid_(&iopt, &MX, x, &MY, y, z, &xb, &xe, &yb, &ye, &KX, &KY, &S, &nxest, &nyest, &maxit,
                &nx, tx, &ny, ty, c, &fp, wrk, &lwrk, iwrk, &kwrk, &ier);
        if (ier >= 10) { fn_set_error("regrid: FITPACK regrid reported invalid input/workspace (ier>=10)"); rc = TSR_EARG; }
    }
    if (rc == TSR_OK) {
        const int64_t nc = (int64_t)(nx - kx - 1) * (ny - ky - 1);
        double *rtx = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){ (int64_t)nx });
        double *rty = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){ (int64_t)ny });
        double *rc_ = (double *)fn_result_array(&res[2], TSR_F64, 1, (int64_t[]){ nc });
        if (!rtx || !rty || !rc_) rc = TSR_ENOMEM;
        else { for (int64_t i = 0; i < nx; i++) rtx[i] = tx[i];
               for (int64_t i = 0; i < ny; i++) rty[i] = ty[i];
               for (int64_t i = 0; i < nc; i++) rc_[i] = c[i]; }
    }
    free(tx); free(ty); free(c); free(wrk); free(iwrk);
    fn_free_doubles(x, lx); fn_free_doubles(y, ly); fn_free_doubles(z, lz);
    return rc;
}


/* interpolate.spherfit_lsq -- sphere least-squares with GIVEN knots (LSQSphereBivariateSpline).
   Args: teta, phi, r, w, tt, tp, eps -> Outs: c   (sphere_ iopt=-1; tt/tp are the padded knot vectors) */
static int r_fitpack_spherfit_lsq(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[1].kind != 3 || args[2].kind != 3 || args[3].kind != 3 || args[4].kind != 3 || args[5].kind != 3) { fn_set_error("spherfit_lsq: teta, phi, r, w, tt, tp must be 1-D arrays"); return TSR_EARG; }
    const double eps = args[6].num;
    if (!(eps > 0.0 && eps < 1.0)) { fn_set_error("spherfit_lsq: eps must be in (0,1)"); return TSR_EARG; }
    const int64_t m = args[0].arr.shape[0];
    if (args[1].arr.shape[0] != m || args[2].arr.shape[0] != m || args[3].arr.shape[0] != m) { fn_set_error("spherfit_lsq: teta, phi, r, w must have the same length"); return TSR_EARG; }
    const int64_t nt_in = args[4].arr.shape[0], np_in = args[5].arr.shape[0];
    if (nt_in < 8 || np_in < 8) { fn_set_error("spherfit_lsq: need at least 8 knots in each direction"); return TSR_EARG; }
    int64_t lt_, lp_, lr_, lw_, ltt_, ltp_;
    double *teta = fn_arg_doubles(&args[0], &lt_);
    double *phi  = teta ? fn_arg_doubles(&args[1], &lp_) : NULL;
    double *r    = phi  ? fn_arg_doubles(&args[2], &lr_) : NULL;
    double *w    = r    ? fn_arg_doubles(&args[3], &lw_) : NULL;
    double *ttin = w    ? fn_arg_doubles(&args[4], &ltt_) : NULL;
    double *tpin = ttin ? fn_arg_doubles(&args[5], &ltp_) : NULL;
    integer ntest = (integer)nt_in, npest = (integer)np_in;
    integer u = ntest - 7, v = npest - 7;
    integer lwrk1 = 185 + 52 * v + 10 * u + 14 * u * v + 8 * (u - 1) * v * v + 8 * (integer)m;
    integer lwrk2 = 48 + 21 * v + 7 * u * v + 4 * (u - 1) * v * v;
    integer kwrk = (integer)m + (ntest - 7) * (npest - 7);
    double *tt = (double *)calloc((size_t)ntest, sizeof(double));
    double *tp = (double *)calloc((size_t)npest, sizeof(double));
    double *c  = (double *)calloc((size_t)((ntest - 4) * (npest - 4)), sizeof(double));
    double *wrk1 = (double *)calloc((size_t)lwrk1, sizeof(double));
    double *wrk2 = (double *)calloc((size_t)lwrk2, sizeof(double));
    integer *iwrk = (integer *)calloc((size_t)kwrk, sizeof(integer));
    int rc = (!teta || !phi || !r || !w || !ttin || !tpin || !tt || !tp || !c || !wrk1 || !wrk2 || !iwrk) ? TSR_ENOMEM : TSR_OK;
    integer iopt = -1, mm = (integer)m, nt = (integer)nt_in, np = (integer)np_in, ier = 0;
    double S = 0.0, EPS = eps, fp = 0;
    if (rc == TSR_OK) {
        for (int64_t i = 0; i < nt_in; i++) tt[i] = ttin[i];
        for (int64_t i = 0; i < np_in; i++) tp[i] = tpin[i];
        sphere_(&iopt, &mm, teta, phi, r, w, &S, &ntest, &npest, &EPS, &nt, tt, &np, tp, c, &fp, wrk1, &lwrk1, wrk2, &lwrk2, iwrk, &kwrk, &ier);
        if (ier >= 10) { fn_set_error("spherfit_lsq: FITPACK sphere reported invalid input/workspace (ier>=10)"); rc = TSR_EARG; }
    }
    if (rc == TSR_OK) {
        const int64_t nc = (int64_t)(nt - 4) * (np - 4);
        double *rtt = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){ (int64_t)nt });
        double *rtp = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){ (int64_t)np });
        double *rc_ = (double *)fn_result_array(&res[2], TSR_F64, 1, (int64_t[]){ nc });
        if (!rtt || !rtp || !rc_) rc = TSR_ENOMEM;
        else { for (int64_t i = 0; i < nt; i++) rtt[i] = tt[i];
               for (int64_t i = 0; i < np; i++) rtp[i] = tp[i];
               for (int64_t i = 0; i < nc; i++) rc_[i] = c[i]; }
    }
    free(tt); free(tp); free(c); free(wrk1); free(wrk2); free(iwrk);
    fn_free_doubles(teta, lt_); fn_free_doubles(phi, lp_); fn_free_doubles(r, lr_); fn_free_doubles(w, lw_); fn_free_doubles(ttin, ltt_); fn_free_doubles(tpin, ltp_);
    return rc;
}

/* interpolate.spgrid -- smoothing spline on a rectangular grid over a sphere (RectSphereBivariateSpline).
   Args: u, v, r, s -> Outs: tu, tv, c   (spgrid_; iopt=[0,0,0], ider=[-1,0,-1,0], poles not given => r0=r1=0,
   matching scipy's RectSphereBivariateSpline default). u=colatitude grid in (0,pi), v=longitude grid, r=mu*mv
   grid values raveled C-order. */
static int r_fitpack_spgrid(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[1].kind != 3 || args[2].kind != 3) { fn_set_error("spgrid: u, v and r must be arrays"); return TSR_EARG; }
    const double s = args[3].num;
    if (s < 0.0) { fn_set_error("spgrid: s must be non-negative"); return TSR_EARG; }
    const int64_t mu = args[0].arr.shape[0], mv = args[1].arr.shape[0];
    if (args[2].arr.shape[0] != mu * mv) { fn_set_error("spgrid: r must have length mu*mv"); return TSR_EARG; }
    int64_t lu_, lv_, lr_;
    double *u = fn_arg_doubles(&args[0], &lu_);
    double *v = u ? fn_arg_doubles(&args[1], &lv_) : NULL;
    double *r = v ? fn_arg_doubles(&args[2], &lr_) : NULL;
    integer nuest = (integer)(mu + 8), nvest = (integer)(mv + 7);
    integer mmu = (integer)mu, mmv = (integer)mv;
    integer lwrk = 12 + nuest * (mmv + nvest + 3) + nvest * 24 + 4 * mmu + 8 * mmv + FP_MAXI(mmv + nvest, nuest);
    integer kwrk = 5 + mmu + mmv + nuest + nvest;
    double *tu = (double *)calloc((size_t)nuest, sizeof(double));
    double *tv = (double *)calloc((size_t)nvest, sizeof(double));
    double *c  = (double *)calloc((size_t)((nuest - 4) * (nvest - 4)), sizeof(double));
    double *wrk = (double *)calloc((size_t)lwrk, sizeof(double));
    integer *iwrk = (integer *)calloc((size_t)kwrk, sizeof(integer));
    int rc = (!u || !v || !r || !tu || !tv || !c || !wrk || !iwrk) ? TSR_ENOMEM : TSR_OK;
    integer iopt[3] = { 0, 0, 0 }, ider[4] = { -1, 0, -1, 0 };
    integer nu = 0, nv = 0, ier = 0;
    double r0 = 0.0, r1 = 0.0, S = s, fp = 0;
    if (rc == TSR_OK) {
        spgrid_(iopt, ider, &mmu, u, &mmv, v, r, &r0, &r1, &S, &nuest, &nvest, &nu, tu, &nv, tv, c, &fp,
                wrk, &lwrk, iwrk, &kwrk, &ier);
        if (ier > 0) { fn_set_error("spgrid: FITPACK spgrid reported invalid input/workspace (ier>0)"); rc = TSR_EARG; }
    }
    if (rc == TSR_OK) {
        const int64_t nc = (int64_t)(nu - 4) * (nv - 4);
        double *rtu = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){ (int64_t)nu });
        double *rtv = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){ (int64_t)nv });
        double *rc_ = (double *)fn_result_array(&res[2], TSR_F64, 1, (int64_t[]){ nc });
        if (!rtu || !rtv || !rc_) rc = TSR_ENOMEM;
        else { for (int64_t i = 0; i < nu; i++) rtu[i] = tu[i];
               for (int64_t i = 0; i < nv; i++) rtv[i] = tv[i];
               for (int64_t i = 0; i < nc; i++) rc_[i] = c[i]; }
    }
    free(tu); free(tv); free(c); free(wrk); free(iwrk);
    fn_free_doubles(u, lu_); fn_free_doubles(v, lv_); fn_free_doubles(r, lr_);
    return rc;
}

static const fn_def DEFS[] = {
    ROUTINE("interpolate.pchip_interpolate", 1, "xi, yi, x", "y", r_pchip_interpolate, NULL, "Monotone piecewise-cubic (PCHIP) interpolation evaluated at x (scipy.interpolate.pchip_interpolate)."),
    ROUTINE("interpolate.PchipInterpolator", 1, "x, y, xnew", "y", r_pchip_class, NULL, "PCHIP monotone cubic interpolation evaluated at xnew (scipy.interpolate.PchipInterpolator)."),
    ROUTINE("interpolate.Akima1DInterpolator", 1, "x, y, xnew", "y", r_akima, NULL, "Akima piecewise-cubic interpolation evaluated at xnew (scipy.interpolate.Akima1DInterpolator)."),
    ROUTINE("interpolate.CubicSpline", 1, "x, y, xnew", "y", r_cubicspline, NULL, "Not-a-knot cubic spline evaluated at xnew (scipy.interpolate.CubicSpline)."),
    ROUTINE("interpolate.CubicHermiteSpline", 1, "x, y, dydx, xnew", "y", r_cubic_hermite, NULL, "Cubic Hermite spline with given derivatives evaluated at xnew (scipy.interpolate.CubicHermiteSpline)."),
    ROUTINE("interpolate.barycentric_interpolate", 1, "xi, yi, x", "y", r_barycentric, NULL, "Barycentric Lagrange polynomial interpolation evaluated at x (scipy.interpolate.barycentric_interpolate)."),
    ROUTINE("interpolate.krogh_interpolate", 1, "xi, yi, x", "y", r_krogh, NULL, "Polynomial interpolation (Newton divided differences) evaluated at x (scipy.interpolate.krogh_interpolate)."),
    ROUTINE("interpolate.BSpline", 1, "t, c, k, x", "y", r_bspline, NULL, "Evaluate a B-spline (knots t, coefficients c, degree k) at x via de Boor's algorithm (scipy.interpolate.BSpline)."),
    ROUTINE("interpolate.pade", 2, "an, m, n=None", "p, q", r_pade, NULL, "Pade rational approximant (numerator p, denominator q) from Taylor coefficients (scipy.interpolate.pade)."),
    ROUTINE("interpolate.make_interp_spline", 1, "x, y, k, xnew", "y", r_make_interp_spline, NULL, "Interpolating spline (k=1 linear or k=3 not-a-knot cubic) evaluated at xnew (scipy.interpolate.make_interp_spline)."),
    ROUTINE("interpolate.splev", 1, "t, c, k, x", "y", r_splev, NULL, "Evaluate a B-spline (knots t, coefficients c, degree k) at x via de Boor's algorithm (scipy.interpolate.splev)."),
    ROUTINE("interpolate.splder", 3, "t, c, k, n=1", "t, c, k", r_splder, NULL, "Derivative of a B-spline in (t, c, k) form (scipy.interpolate.splder)."),
    ROUTINE("interpolate.splantider", 3, "t, c, k, n=1", "t, c, k", r_splantider, NULL, "Antiderivative of a B-spline in (t, c, k) form (scipy.interpolate.splantider)."),
    ROUTINE("interpolate.splint", 1, "a, b, t, c, k", "integral", r_splint, NULL, "Definite integral of a B-spline over [a, b], taking the spline as zero outside its base interval (scipy.interpolate.splint)."),
    ROUTINE("interpolate.sproot", 1, "t, c, k, mest=10", "zeros", r_sproot, NULL, "Roots of a cubic (k=3) B-spline, sorted ascending, at most mest of them (scipy.interpolate.sproot)."),
    ROUTINE("interpolate.lagrange", 1, "x, w", "c", r_lagrange, NULL, "Lagrange interpolating polynomial through (x, w) as poly1d coefficients, highest-degree first (scipy.interpolate.lagrange)."),
    ROUTINE("interpolate.RegularGridInterpolator", 1, "points[], values, xi", "y", r_rgi, NULL, "Multilinear interpolation on a regular n-D grid, evaluated at xi (scipy.interpolate.RegularGridInterpolator)."),
    ROUTINE("interpolate.interpn", 1, "points[], values, xi", "y", r_rgi, NULL, "Multilinear interpolation on a regular n-D grid at points xi (scipy.interpolate.interpn)."),
    ROUTINE("interpolate.RBFInterpolator", 1, "y, d, xi, kernel='thin_plate_spline'", "out", r_rbf, NULL, "Radial basis function interpolation (thin_plate_spline or linear kernel) evaluated at xi (scipy.interpolate.RBFInterpolator)."),
    ROUTINE("interpolate.make_lsq_spline", 1, "x, y, t, k, xnew", "out", r_make_lsq_spline, NULL, "Least-squares B-spline fit with given knots t and degree k, evaluated at xnew (scipy.interpolate.make_lsq_spline)."),
    ROUTINE("interpolate.BarycentricInterpolator", 1, "xi, yi, x", "y", r_barycentric, NULL, "Barycentric Lagrange interpolation evaluated at x (scipy.interpolate.BarycentricInterpolator)."),
    ROUTINE("interpolate.KroghInterpolator", 1, "xi, yi, x", "y", r_krogh, NULL, "Polynomial interpolation (Newton divided differences) evaluated at x (scipy.interpolate.KroghInterpolator)."),
    ROUTINE("interpolate.PPoly", 1, "c, x, xnew", "y", r_ppoly, NULL, "Piecewise polynomial (local power basis) evaluated at xnew (scipy.interpolate.PPoly)."),
    ROUTINE("interpolate.BPoly", 1, "c, x, xnew", "y", r_bpoly, NULL, "Piecewise Bernstein polynomial evaluated at xnew (scipy.interpolate.BPoly)."),
    ROUTINE("interpolate.FloaterHormannInterpolator", 1, "xi, yi, x, d=3", "y", r_floater_hormann, NULL, "Floater-Hormann barycentric rational interpolation evaluated at x (scipy.interpolate.FloaterHormannInterpolator)."),
    ROUTINE("interpolate.insert", 3, "x, t, c, k, m=1", "t, c, k", r_insert, NULL, "Insert a knot into a B-spline m times by Boehm's algorithm (scipy.interpolate.insert)."),
    ROUTINE("interpolate.spalde", 1, "t, c, k, x", "d", r_spalde, NULL, "All derivatives 0..k of a B-spline at each x (scipy.interpolate.spalde)."),
    ROUTINE("interpolate.NdPPoly", 1, "c, xb, yb, xi", "y", r_ndppoly, NULL, "2-D tensor piecewise polynomial evaluated at points xi (scipy.interpolate.NdPPoly)."),
    ROUTINE("interpolate.NdBSpline", 1, "tx, ty, c, kx, ky, xi", "y", r_ndbspline, NULL, "2-D tensor B-spline evaluated at points xi (scipy.interpolate.NdBSpline)."),
    ROUTINE("interpolate.splrep", 2, "x, y, w, k, s", "t, c", r_fitpack_curfit, NULL, "FITPACK auto-knot smoothing spline (curfit): knots t and coefficients c for degree k, smoothing s>=0 (scipy.interpolate.splrep / UnivariateSpline)."),
    ROUTINE("interpolate.bisplrep", 3, "x, y, z, w, kx, ky, s, eps", "tx, ty, c", r_fitpack_surfit, NULL, "FITPACK auto-knot bivariate smoothing spline (surfit): knots tx, ty and coefficients c for degrees kx, ky, smoothing s>=0 (scipy.interpolate.bisplrep / SmoothBivariateSpline)."),
    ROUTINE("interpolate.spherfit", 3, "teta, phi, r, w, s, eps", "tt, tp, c", r_fitpack_sphere, NULL, "FITPACK sphere smoothing spline (sphere): knots tt, tp and coefficients c for smoothing s>=0 (scipy.interpolate.SmoothSphereBivariateSpline)."),
    ROUTINE("interpolate.spherfit_lsq", 3, "teta, phi, r, w, tt, tp, eps", "tt, tp, c", r_fitpack_spherfit_lsq, NULL, "FITPACK sphere least-squares spline with given knots tt, tp: coefficients c (scipy.interpolate.LSQSphereBivariateSpline)."),
    ROUTINE("interpolate.spgrid", 3, "u, v, r, s", "tu, tv, c", r_fitpack_spgrid, NULL, "FITPACK smoothing spline on a rectangular grid over a sphere: knots tu, tv and coefficients c (scipy.interpolate.RectSphereBivariateSpline)."),
};

const fn_table TSR_SCIPY_INTERPOLATE_TABLE = {DEFS, (int)(sizeof DEFS / sizeof DEFS[0])};
