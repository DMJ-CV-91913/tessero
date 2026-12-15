/* scipy.signal: 1-D convolve and lfilter (real float64, direct computation), plus the closed-form
 * scipy.signal.windows (the "windows." prefix -> Tessero\SignalWindows facade).
 *
 *   convolve(a, v, mode='full')  full/same/valid convolution of two 1-D sequences
 *   lfilter(b, a, x)             IIR/FIR filter via the difference equation, zero initial state
 *   windows.<name>(M, ..., sym=True)   a length-M window (hann, hamming, blackman, boxcar, triang, ...)
 */
#include "fn.h"

#include <complex.h>
#include <float.h>
#include <lapacke.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { CONV_FULL, CONV_SAME, CONV_VALID };

static int gesolve(int n, double *A, double *b);   /* small dense solver, defined below */
extern int tsr_fft(int64_t n, int64_t rows, int inverse, const double *in, double *out);   /* core FFT (fft.c) */
extern int tsr_rfft(int64_t n, int64_t rows, const double *in, double *out);                /* real FFT -> n/2+1 bins */
extern int tsr_irfft(int64_t n, int64_t rows, const double *in, double *out);               /* inverse real FFT (1/n) */
extern int fft_axis_run(int64_t outer, int64_t len, int64_t inner, int inverse, const double *in, int real_in, double *out); /* fft.c */

/* ---- integer-valued arguments. The C cast of a double to an integer is undefined for NaN, the infinities and
   values outside the type, so no routine here casts an argument directly: sig_i64 / sig_i32 convert a number
   argument (an integer exactly; a float truncated toward zero, as Python's int()) and map NaN, the infinities
   and out-of-range values to INT64_MIN / INT32_MIN. That sentinel is below every lower bound the routines
   check for a size, order, count or index, so an invalid argument takes the routine's error path. Sizes taken
   from arguments are additionally bounded before they reach an allocation (sig_alloc_ok). */
static inline int64_t sig_i64(const tsr_arg *a)
{
    if (a->kind == 1 && (a->flags & 1)) return a->ival;
    const double v = a->num;
    return (v >= -9223372036854775808.0 && v < 9223372036854775808.0) ? (int64_t)v : INT64_MIN;
}
static inline int sig_i32(const tsr_arg *a)
{
    const int64_t v = sig_i64(a);
    return (v >= INT32_MIN && v <= INT32_MAX) ? (int)v : INT32_MIN;
}
/* a double that is about to become a size or index (not an argument itself): the same mapping */
static inline int64_t sig_d2i64(double v) { return (v >= -9223372036854775808.0 && v < 9223372036854775808.0) ? (int64_t)v : INT64_MIN; }
/* 1 when `count` elements of `elsize` bytes (a size derived from an argument) may be allocated: non-negative,
   no overflow, and within the budget or the machine (tsr_fits); else 0 with "<who>: ... too large" set */
static int sig_alloc_ok(int64_t count, int64_t elsize, const char *who)
{
    const int64_t b = tsr_bytes_n(count, elsize, 0);
    if (b >= 0 && tsr_fits((double)b)) return 1;
    fn_set_error("%s: the requested size is too large", who);
    return 0;
}
/* a filter order computed in floating point (SciPy: int(ceil(x))): NaN and the infinities are Python's errors;
   an order outside int is refused. TSR_OK and *ord, or TSR_EARG. */
static int sig_order_of(double x, const char *who, int *ord)
{
    const double c = ceil(x);
    if (c != c) { fn_set_error("%s: cannot convert float NaN to integer", who); return TSR_EARG; }
    if (!(c >= -2147483648.0 && c <= 2147483647.0)) { fn_set_error("%s: the filter order %g is out of range", who, c); return TSR_EARG; }
    *ord = (int)c;
    return TSR_OK;
}

/* the segment parameters of the Welch-type estimators, as SciPy's _spectral_helper checks them: nperseg >= 1,
   noverlap < nperseg (and not so negative that the step overflows), nfft >= nperseg; then every per-segment
   buffer (a few times nfft doubles) must be allocatable. TSR_OK or the error. */
static int sig_seg_params(const char *who, int64_t nperseg, int64_t noverlap, int64_t nfft)
{
    if (nperseg < 1) { fn_set_error("%s: nperseg must be a positive integer", who); return TSR_EARG; }
    if (noverlap >= nperseg) { fn_set_error("%s: noverlap must be less than nperseg.", who); return TSR_EARG; }
    if (noverlap < -(INT64_MAX / 4)) { fn_set_error("%s: noverlap is out of range", who); return TSR_EARG; }
    if (nfft < nperseg) { fn_set_error("%s: nfft must be greater than or equal to nperseg.", who); return TSR_EARG; }
    if (!sig_alloc_ok(nfft, 8 * sizeof(double), who)) return TSR_ENOMEM;
    return TSR_OK;
}

static int parse_mode(const tsr_arg *a, int *mode)
{
    if (!a || a->kind == 0) { *mode = CONV_FULL; return TSR_OK; }
    if (a->kind != 2 || !a->str) { fn_set_error("convolve: mode must be a string"); return TSR_EARG; }
    if (strcmp(a->str, "full") == 0) { *mode = CONV_FULL; return TSR_OK; }
    if (strcmp(a->str, "same") == 0) { *mode = CONV_SAME; return TSR_OK; }
    if (strcmp(a->str, "valid") == 0) { *mode = CONV_VALID; return TSR_OK; }
    fn_set_error("convolve: mode '%s' is not supported", a->str);
    return TSR_EARG;
}

/* convolve(a, v, mode='full'): 1-D convolution */
static int r_convolve(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("convolve: a and v must be 1-D arrays"); return TSR_EARG; }
    int mode, rc; if ((rc = parse_mode(nargs > 2 ? &args[2] : NULL, &mode)) < 0) return rc;
    const int64_t M = args[0].arr.shape[0], N = args[1].arr.shape[0];
    /* SciPy: an empty v is an error, an empty a too except in 'same' mode (an empty result) */
    if (N == 0 || (M == 0 && mode != CONV_SAME)) { fn_set_error("convolve: %s cannot be empty", N == 0 ? "v" : "a"); return TSR_EARG; }
    int64_t ta, tv; double *a = fn_arg_doubles(&args[0], &ta); if (!a) return TSR_ENOMEM;
    double *v = fn_arg_doubles(&args[1], &tv); if (!v) { fn_free_doubles(a, ta); return TSR_ENOMEM; }
    const int64_t L = (M > 0 && N > 0) ? M + N - 1 : 0;
    double *full = (double *)calloc((size_t)(L > 0 ? L : 1), sizeof(double));
    if (!full) { fn_free_doubles(a, ta); fn_free_doubles(v, tv); return TSR_ENOMEM; }
    for (int64_t j = 0; j < M; j++)
        for (int64_t k = 0; k < N; k++) full[j + k] += a[j] * v[k];
    int64_t start, len;
    if (mode == CONV_FULL) { start = 0; len = L; }
    else if (mode == CONV_SAME) { start = (N - 1) / 2; len = M; }
    else { const int64_t mn = M < N ? M : N, mx = M > N ? M : N; start = mn - 1; len = mx - mn + 1; }   /* valid */
    if (len < 0) len = 0;
    int64_t osh[1] = {len};
    double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, osh);
    if (!out) { free(full); fn_free_doubles(a, ta); fn_free_doubles(v, tv); return TSR_ENOMEM; }
    for (int64_t i = 0; i < len; i++) out[i] = full[start + i];
    free(full);
    fn_free_doubles(a, ta); fn_free_doubles(v, tv);
    return TSR_OK;
}

/* lfilter(b, a, x): y[n] = (sum_k b[k] x[n-k] - sum_{k>=1} a[k] y[n-k]) / a[0], zero initial conditions */
static int r_lfilter(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1 ||
        args[2].kind != 3 || args[2].arr.ndim != 1) { fn_set_error("lfilter: b, a and x must be 1-D arrays"); return TSR_EARG; }
    const int64_t nb = args[0].arr.shape[0], na = args[1].arr.shape[0], L = args[2].arr.shape[0];
    int64_t tb, taa, tx;
    double *b = fn_arg_doubles(&args[0], &tb); if (!b) return TSR_ENOMEM;
    double *a = fn_arg_doubles(&args[1], &taa); if (!a) { fn_free_doubles(b, tb); return TSR_ENOMEM; }
    /* x is read where it is when it is a contiguous float64 array (no 8 MB copy for 1M samples) */
    double *xown = NULL;
    const double *x = fn_arg_f64_view(&args[2], &tx);
    if (!x) x = xown = fn_arg_doubles(&args[2], &tx);
    if (!x) { fn_free_doubles(b, tb); fn_free_doubles(a, taa); return TSR_ENOMEM; }
    if (na < 1 || a[0] == 0.0) { fn_free_doubles(b, tb); fn_free_doubles(a, taa); fn_free_doubles(xown, tx); fn_set_error("lfilter: a[0] must be nonzero"); return TSR_EARG; }
    int64_t osh[1] = {L};
    double *y = (double *)fn_result_array(&res[0], TSR_F64, 1, osh);
    if (!y) { fn_free_doubles(b, tb); fn_free_doubles(a, taa); fn_free_doubles(xown, tx); return TSR_ENOMEM; }
    const double a0 = a[0];
    /* the first K - 1 outputs reach before x[0] and y[0] and skip those terms; from n = K - 1 on every term exists,
       so the loop runs without the index tests (the same terms in the same order). With a[0] == 1 the division is
       dropped: acc / 1.0 is acc exactly, and it sat on the y[n-1] -> y[n] dependency chain. */
    const int64_t K = nb > na ? nb : na, head = K - 1 < L ? K - 1 : L;
    for (int64_t n = 0; n < head; n++) {
        double acc = 0.0;
        for (int64_t k = 0; k < nb; k++) if (n - k >= 0) acc += b[k] * x[n - k];
        for (int64_t k = 1; k < na; k++) if (n - k >= 0) acc -= a[k] * y[n - k];
        y[n] = acc / a0;
    }
    if (a0 == 1.0) {
        for (int64_t n = head; n < L; n++) {
            double acc = 0.0;
            for (int64_t k = 0; k < nb; k++) acc += b[k] * x[n - k];
            for (int64_t k = 1; k < na; k++) acc -= a[k] * y[n - k];
            y[n] = acc;
        }
    } else {
        for (int64_t n = head; n < L; n++) {
            double acc = 0.0;
            for (int64_t k = 0; k < nb; k++) acc += b[k] * x[n - k];
            for (int64_t k = 1; k < na; k++) acc -= a[k] * y[n - k];
            y[n] = acc / a0;
        }
    }
    fn_free_doubles(b, tb); fn_free_doubles(a, taa); fn_free_doubles(xown, tx);
    return TSR_OK;
}

/* freqz(b, a, worN=512, whole=False): the frequency response H(e^jw) of a digital filter at worN points
   w = [0, lastpoint) (lastpoint = 2*pi if whole else pi). Returns (w, h); h is complex (scipy.signal.freqz). */
static int r_freqz(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("freqz: b and a must be 1-D arrays"); return TSR_EARG; }
    const int64_t N = (nargs > 2 && args[2].kind == 1) ? sig_i64(&args[2]) : 512;
    const int whole = (nargs > 3 && (args[3].kind == 1 || args[3].kind == 4)) ? args[3].num != 0 : 0;
    if (N <= 0) { fn_set_error("freqz: worN must be positive"); return TSR_EARG; }
    const int64_t nb = args[0].arr.shape[0], na = args[1].arr.shape[0];
    if (nb < 1 || na < 1) { fn_set_error("freqz: b and a must be non-empty"); return TSR_EARG; }
    int64_t tb, ta; double *b = fn_arg_doubles(&args[0], &tb); if (!b) return TSR_ENOMEM;
    double *a = fn_arg_doubles(&args[1], &ta); if (!a) { fn_free_doubles(b, tb); return TSR_ENOMEM; }
    int64_t sh[1] = {N};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    double *h = w ? (double *)fn_result_array(&res[1], TSR_C128, 1, sh) : NULL;   /* interleaved re, im */
    if (!w || !h) { fn_free_doubles(b, tb); fn_free_doubles(a, ta); return TSR_ENOMEM; }
    const double last = whole ? 2.0 * M_PI : M_PI;
    const double step = last / (double)N;                    /* match numpy.linspace(0, last, N, endpoint=False): w[j] = j*step */
    for (int64_t j = 0; j < N; j++) {
        const double wj = (double)j * step;
        w[j] = wj;
        const double complex zm1 = cos(wj) - I * sin(wj);    /* = exp(-i*wj), matching numpy's cos/sin complex exp */
        double complex num = b[nb - 1], den = a[na - 1];     /* Horner, as numpy.polynomial.polyval (matches scipy.freqz) */
        for (int64_t k = nb - 2; k >= 0; k--) num = b[k] + num * zm1;
        for (int64_t k = na - 2; k >= 0; k--) den = a[k] + den * zm1;
        /* complex division via Smith's method with reciprocal-multiply, matching numpy's npy_cdivide */
        const double nr = creal(num), ni = cimag(num), dr = creal(den), di = cimag(den);
        double hr, hi;
        if (fabs(dr) >= fabs(di)) { const double rat = di / dr, scl = 1.0 / (dr + di * rat); hr = (nr + ni * rat) * scl; hi = (ni - nr * rat) * scl; }
        else { const double rat = dr / di, scl = 1.0 / (dr * rat + di); hr = (nr * rat + ni) * scl; hi = (ni * rat - nr) * scl; }
        h[2 * j] = hr; h[2 * j + 1] = hi;
    }
    fn_free_doubles(b, tb); fn_free_doubles(a, ta);
    return TSR_OK;
}

/* ------------------------------------------------------------------ IIR filter design (zpk/ba) ----- */

/* polynomial coefficients (highest degree first) from complex roots, by sequential multiplication (numpy.poly). */
static void cpoly(const double complex *roots, int nr, double complex *out)
{
    for (int i = 0; i <= nr; i++) out[i] = 0;
    out[0] = 1.0;
    for (int i = 0; i < nr; i++)
        for (int j = i + 1; j >= 1; j--) out[j] = out[j] - roots[i] * out[j - 1];
}

/* zpk -> (b, a): b = k*poly(z), a = poly(p); the imaginary parts cancel for conjugate-symmetric roots
   (numpy.poly takes the real part), so we emit real coefficients. Caller allocates b[nz+1], a[np_+1].
   Orders up to ZPK_STACK-1 use stack scratch and cannot fail; returns TSR_OK or TSR_ENOMEM. */
#define ZPK_STACK 66
static int zpk2tf_real(const double complex *z, int nz, const double complex *p, int np_, double k, double *b, double *a)
{
    double complex sb[ZPK_STACK], sa[ZPK_STACK];
    double complex *cb = nz < ZPK_STACK ? sb : (double complex *)malloc((size_t)(nz + 1) * sizeof(double complex));
    double complex *ca = np_ < ZPK_STACK ? sa : (double complex *)malloc((size_t)(np_ + 1) * sizeof(double complex));
    if (!cb || !ca) {
        if (cb != sb) free(cb);
        if (ca != sa) free(ca);
        return TSR_ENOMEM;
    }
    cpoly(z, nz, cb);
    cpoly(p, np_, ca);
    for (int i = 0; i <= nz; i++) b[i] = k * creal(cb[i]);
    for (int i = 0; i <= np_; i++) a[i] = creal(ca[i]);
    if (cb != sb) free(cb);
    if (ca != sa) free(ca);
    return TSR_OK;
}

/* read a 1-D array argument (real or complex128) into a freshly-allocated double complex buffer */
/* one element of a numeric array as a complex value */
static inline double complex read_c1(int dtype, const char *pp)
{
    switch (dtype) {
    case TSR_C128: return *(const double *)pp + I * (*(const double *)(pp + 8));
    case TSR_F64: return *(const double *)pp;
    case TSR_F32: return *(const float *)pp;
    case TSR_I64: return (double)*(const int64_t *)pp;
    case TSR_I32: return (double)*(const int32_t *)pp;
    case TSR_U8: case TSR_BOOL: return (double)*(const uint8_t *)pp;
    default: return 0;
    }
}
/* an N-d array (ndim >= 2) flattened in C order through every dimension's stride, as numpy's ravel */
static void read_carr_nd(const tsr_array *x, int64_t sz, double complex *out)
{
    int64_t idx[TSR_MAXDIM] = {0};
    for (int64_t i = 0; i < sz; i++) {
        const char *pp = (const char *)x->data + x->offset;
        for (int32_t d = 0; d < x->ndim; d++) pp += idx[d] * x->strides[d];
        out[i] = read_c1(x->dtype, pp);
        for (int32_t d = x->ndim - 1; d >= 0; d--) { if (++idx[d] < x->shape[d]) break; idx[d] = 0; }
    }
}
static double complex *read_carr(const tsr_arg *arg, int64_t *n)
{
    if (arg->kind != 3) { *n = 0; return NULL; }
    const tsr_array *x = &arg->arr;
    const int64_t sz = tsr_shape_size(x->ndim, x->shape);
    if (sz < 0 || x->ndim > TSR_MAXDIM) { *n = 0; return NULL; }
    *n = sz;
    double complex *out = (double complex *)malloc((size_t)(sz > 0 ? sz : 1) * sizeof(double complex));
    if (!out) return NULL;
    if (x->ndim > 1) { read_carr_nd(x, sz, out); return out; }
    const int64_t st0 = x->ndim == 1 ? x->strides[0] : 0;     /* 0-d and 1-D, the usual case: one stride */
    const char *base = (const char *)x->data + x->offset;
    for (int64_t i = 0; i < sz; i++) out[i] = read_c1(x->dtype, base + i * st0);
    return out;
}

/* zpk2tf(z, p, k): transfer-function coefficients from zeros, poles and gain (scipy.signal.zpk2tf). */
static int r_zpk2tf(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t nz, np_;
    double complex *z = read_carr(&args[0], &nz); if (!z) return TSR_ENOMEM;
    double complex *p = read_carr(&args[1], &np_); if (!p) { free(z); return TSR_ENOMEM; }
    const double k = (nargs > 2 && args[2].kind == 1) ? args[2].num : 1.0;
    double *b = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nz + 1});
    double *a = b ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){np_ + 1}) : NULL;
    if (!b || !a) { free(z); free(p); return TSR_ENOMEM; }
    const int rc = zpk2tf_real(z, (int)nz, p, (int)np_, k, b, a);
    free(z); free(p);
    return rc;
}

/* ---- zpk2sos (scipy.signal.zpk2sos, pairing='nearest', analog=False) ---- */
static double *sig_polyroots(const double *p, int64_t m, int64_t *nz);          /* defined below (used by tf2sos) */
static int sig_normalize(const double *b, int64_t nb, const double *a, int64_t na, double **b2, int64_t *nb2, double **a2, int64_t *na2);
#define ZS_TOL (100.0 * DBL_EPSILON)
#define ZS_ISREAL(x) (cimag(x) == 0.0)

static int zs_cmp_real(const void *a, const void *b)
{
    double ra = creal(*(const double complex *)a), rb = creal(*(const double complex *)b);
    return (ra < rb) ? -1 : (ra > rb ? 1 : 0);
}

/* split `in` (n elems) into conjugate-pair representatives (positive imag, sorted by real then |imag|)
   followed by reals (ascending), into out[] (capacity n); returns total count and sets *pnc to the number
   of complex representatives. Returns -1 if a complex value has no matching conjugate (mirrors _cplxreal). */
static int zs_cplxreal(const double complex *in, int n, double complex *out, int *pnc)
{
    *pnc = 0;
    if (n == 0) return 0;
    double complex *t = (double complex *)malloc((size_t)n * sizeof(double complex));
    double complex *zp = (double complex *)malloc((size_t)n * sizeof(double complex));
    double complex *zn = (double complex *)malloc((size_t)n * sizeof(double complex));
    double complex *zr = (double complex *)malloc((size_t)n * sizeof(double complex));
    if (!t || !zp || !zn || !zr) { free(t); free(zp); free(zn); free(zr); return -2; }
    memcpy(t, in, (size_t)n * sizeof(double complex));
    qsort(t, (size_t)n, sizeof(double complex), zs_cmp_real);
    int np = 0, nn = 0, nr = 0;
    for (int i = 0; i < n; i++) {
        double complex x = t[i];
        if (fabs(cimag(x)) <= ZS_TOL * cabs(x)) zr[nr++] = creal(x);
        else if (cimag(x) > 0) zp[np++] = x;
        else zn[nn++] = x;
    }
    free(t);
    int ret = -1;
    if (np == nn) {
        int i = 0;                                            /* sort each equal-real run by |imag| asc */
        while (i < np) {
            int j = i + 1;
            while (j < np && fabs(creal(zp[j]) - creal(zp[j - 1])) <= ZS_TOL * cabs(zp[j - 1])) j++;
            for (int a = i + 1; a < j; a++) { double complex kv = zp[a]; int b = a - 1; while (b >= i && fabs(cimag(zp[b])) > fabs(cimag(kv))) { zp[b + 1] = zp[b]; b--; } zp[b + 1] = kv; }
            for (int a = i + 1; a < j; a++) { double complex kv = zn[a]; int b = a - 1; while (b >= i && fabs(cimag(zn[b])) > fabs(cimag(kv))) { zn[b + 1] = zn[b]; b--; } zn[b + 1] = kv; }
            i = j;
        }
        int ok = 1;
        for (int k = 0; k < np; k++) if (cabs(zp[k] - conj(zn[k])) > ZS_TOL * cabs(zn[k])) { ok = 0; break; }
        if (ok) {
            int cnt = 0;
            for (int k = 0; k < np; k++) out[cnt++] = (zp[k] + conj(zn[k])) / 2.0;
            for (int k = 0; k < nr; k++) out[cnt++] = zr[k];
            *pnc = np;
            ret = cnt;
        }
    }
    free(zp); free(zn); free(zr);
    return ret;
}

static int zs_idx_worst(const double complex *p, int n)     /* argmin |1-|p||, ties -> lowest index */
{
    int best = 0; double bd = fabs(1.0 - cabs(p[0]));
    for (int i = 1; i < n; i++) { double d = fabs(1.0 - cabs(p[i])); if (d < bd) { bd = d; best = i; } }
    return best;
}

/* nearest index in fro[0..n) to `to` matching which (0 any, 1 real, 2 complex); ties -> lowest index. */
static int zs_nearest(const double complex *fro, int n, double complex to, int which)
{
    int best = -1; double bd = 0.0;
    for (int i = 0; i < n; i++) {
        if (which == 1 && !ZS_ISREAL(fro[i])) continue;
        if (which == 2 && ZS_ISREAL(fro[i])) continue;
        double d = cabs(fro[i] - to);
        if (best < 0 || d < bd) { bd = d; best = i; }
    }
    return best;
}

static void zs_del(double complex *a, int *n, int idx) { for (int i = idx; i < *n - 1; i++) a[i] = a[i + 1]; (*n)--; }
static int zs_countreal(const double complex *a, int n) { int c = 0; for (int i = 0; i < n; i++) if (ZS_ISREAL(a[i])) c++; return c; }

/* one second-order section from up to two zeros/poles (_single_zpksos): b=poly(zz), a=poly(pp), placed
   right-aligned into row[0..5] (zeros in [0:3], poles in [3:6]). */
static void zs_section(const double complex *zz, int nz, const double complex *pp, int np, double *row)
{
    double b[3], a[3];
    (void)zpk2tf_real(zz, nz, pp, np, 1.0, b, a);        /* order <= 2: stack scratch, cannot fail */
    for (int i = 0; i < 6; i++) row[i] = 0.0;
    for (int i = 0; i <= nz; i++) row[2 - nz + i] = b[i];
    for (int i = 0; i <= np; i++) row[5 - np + i] = a[i];
}

/* core of zpk2sos on complex root arrays (does not take ownership of zin/pin). */
static int zpk2sos_core(const double complex *zin, int64_t nz0, const double complex *pin, int64_t np0, double k, tsr_result *res)
{
    if (nz0 == 0 && np0 == 0) {
        double *o = (double *)fn_result_array(&res[0], TSR_F64, 2, (int64_t[]){1, 6});
        if (!o) return TSR_ENOMEM;
        o[0] = k; o[1] = 0; o[2] = 0; o[3] = 1; o[4] = 0; o[5] = 0;
        return TSR_OK;
    }
    int rc = TSR_OK;
    int L = (int)(nz0 > np0 ? nz0 : np0);
    int cap = L + (L % 2 == 1 ? 1 : 0);                      /* pad to equal, even length */
    double complex *zpad = (double complex *)calloc((size_t)(cap ? cap : 1), sizeof(double complex));
    double complex *ppad = (double complex *)calloc((size_t)(cap ? cap : 1), sizeof(double complex));
    double complex *zc = (double complex *)malloc((size_t)(cap ? cap : 1) * sizeof(double complex));
    double complex *pc = (double complex *)malloc((size_t)(cap ? cap : 1) * sizeof(double complex));
    if (!zpad || !ppad || !zc || !pc) { rc = TSR_ENOMEM; goto done; }
    for (int64_t i = 0; i < nz0; i++) zpad[i] = zin[i];
    for (int64_t i = 0; i < np0; i++) ppad[i] = pin[i];
    int nzc, npc;
    int zn = zs_cplxreal(zpad, cap, zc, &nzc);
    int pn = zs_cplxreal(ppad, cap, pc, &npc);
    if (zn < 0 || pn < 0) { fn_set_error("zpk2sos: complex value has no matching conjugate"); rc = TSR_EARG; goto done; }
    int n_sections = (cap + 1) / 2;
    double *out = (double *)fn_result_array(&res[0], TSR_F64, 2, (int64_t[]){n_sections, 6});
    if (!out) { rc = TSR_ENOMEM; goto done; }
    for (int si = n_sections - 1; si >= 0; si--) {
        if (pn <= 0) { fn_set_error("zpk2sos: cannot pair the poles into sections"); rc = TSR_EARG; goto done; }
        int p1i = zs_idx_worst(pc, pn);
        double complex p1 = pc[p1i]; zs_del(pc, &pn, p1i);
        double *row = &out[si * 6];
        double complex zz[2], pp[2];
        if (ZS_ISREAL(p1) && zs_countreal(pc, pn) == 0) {
            int z1i = zs_nearest(zc, zn, p1, 1);             /* last real pole: pair nearest real zero */
            zz[1] = 0.0; pp[0] = p1; pp[1] = 0.0;
            if (z1i >= 0) { zz[0] = zc[z1i]; zs_del(zc, &zn, z1i); }
            else zz[0] = 0.0;
            zs_section(zz, 2, pp, 2, row);                   /* [z1,0], [p1,0] */
        } else if (pn + 1 == zn && !ZS_ISREAL(p1) && zs_countreal(pc, pn) == 1 && zs_countreal(zc, zn) == 1) {
            int z1i = zs_nearest(zc, zn, p1, 2);             /* must pair with a complex zero */
            if (z1i < 0) { fn_set_error("zpk2sos: cannot pair the zeros into sections"); rc = TSR_EARG; goto done; }
            double complex z1 = zc[z1i]; zs_del(zc, &zn, z1i);
            zz[0] = z1; zz[1] = conj(z1); pp[0] = p1; pp[1] = conj(p1);
            zs_section(zz, 2, pp, 2, row);
        } else {
            double complex p2;
            if (ZS_ISREAL(p1)) {                             /* worst remaining real pole */
                int bi = -1; double bd = 0.0;
                for (int i = 0; i < pn; i++) if (ZS_ISREAL(pc[i])) { double d = fabs(1.0 - cabs(pc[i])); if (bi < 0 || d < bd) { bd = d; bi = i; } }
                if (bi < 0) { fn_set_error("zpk2sos: cannot pair the poles into sections"); rc = TSR_EARG; goto done; }
                p2 = pc[bi]; zs_del(pc, &pn, bi);
            } else p2 = conj(p1);
            pp[0] = p1; pp[1] = p2;
            if (zn > 0) {
                int z1i = zs_nearest(zc, zn, p1, 0);
                double complex z1 = zc[z1i]; zs_del(zc, &zn, z1i);
                if (!ZS_ISREAL(z1)) { zz[0] = z1; zz[1] = conj(z1); zs_section(zz, 2, pp, 2, row); }
                else if (zn > 0) {
                    int z2i = zs_nearest(zc, zn, p1, 1);
                    if (z2i < 0) { fn_set_error("zpk2sos: cannot pair the zeros into sections"); rc = TSR_EARG; goto done; }   /* SciPy asserts a real z2 */
                    zz[0] = z1; zz[1] = zc[z2i]; zs_del(zc, &zn, z2i);
                    zs_section(zz, 2, pp, 2, row);
                } else { zz[0] = z1; zs_section(zz, 1, pp, 2, row); }
            } else zs_section(zz, 0, pp, 2, row);            /* no zeros: b = [1] */
        }
    }
    out[0] *= k; out[1] *= k; out[2] *= k;                   /* gain into the first section */
done:
    free(zpad); free(ppad); free(zc); free(pc);
    return rc;
}

static int r_zpk2sos(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t nz0, np0;
    double complex *zin = read_carr(&args[0], &nz0); if (!zin) return TSR_ENOMEM;
    double complex *pin = read_carr(&args[1], &np0); if (!pin) { free(zin); return TSR_ENOMEM; }
    const double k = (nargs > 2 && args[2].kind == 1) ? args[2].num : 1.0;
    int rc = zpk2sos_core(zin, nz0, pin, np0, k, res);
    free(zin); free(pin);
    return rc;
}

/* tf2sos(b, a, pairing=None, analog=False): second-order sections from transfer-function coefficients
   (scipy.signal.tf2sos) = zpk2sos(*tf2zpk(b, a)). */
static int r_tf2sos(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 3 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("tf2sos: b and a must be arrays (a 1-D)"); return TSR_EARG; }
    int64_t nb, na; double *b = fn_arg_doubles(&args[0], &nb); if (!b) return TSR_ENOMEM;
    double *a = fn_arg_doubles(&args[1], &na); if (!a) { fn_free_doubles(b, nb); return TSR_ENOMEM; }
    if (nb < 1 || na < 1) { fn_free_doubles(b, nb); fn_free_doubles(a, na); fn_set_error("tf2sos: b and a must be non-empty"); return TSR_EARG; }
    double *b2 = NULL, *a2 = NULL; int64_t nb2 = 0, na2 = 0;
    int rc = TSR_OK;
    if (sig_normalize(b, nb, a, na, &b2, &nb2, &a2, &na2) != 0) { fn_set_error("tf2sos: normalize failed"); fn_free_doubles(b, nb); fn_free_doubles(a, na); return TSR_EARG; }
    const double k = b2[0];
    for (int64_t i = 0; i < nb2; i++) b2[i] /= k;
    int64_t nz = 0, npz = 0;
    double *zr = sig_polyroots(b2, nb2, &nz);
    double *pr = sig_polyroots(a2, na2, &npz);
    if (nz < 0 || npz < 0) { fn_set_error("tf2sos: root solve failed"); rc = TSR_EARG; }
    else {
        double complex *zc = (double complex *)malloc((size_t)(nz ? nz : 1) * sizeof(double complex));
        double complex *pc = (double complex *)malloc((size_t)(npz ? npz : 1) * sizeof(double complex));
        if (!zc || !pc) rc = TSR_ENOMEM;
        else {
            for (int64_t i = 0; i < nz; i++) zc[i] = zr[2 * i] + I * zr[2 * i + 1];
            for (int64_t i = 0; i < npz; i++) pc[i] = pr[2 * i] + I * pr[2 * i + 1];
            rc = zpk2sos_core(zc, nz, pc, npz, k, res);
        }
        free(zc); free(pc);
    }
    free(zr); free(pr); free(b2); free(a2);
    fn_free_doubles(b, nb); fn_free_doubles(a, na);
    return rc;
}

/* iirnotch / iirpeak: second-order notch/peak IIR design (scipy.signal, assuming a -3 dB bandwidth so the
   gb terms simplify to beta = tan(bw/2)). Writes b[3], a[3]. */
static void sig_notch_peak(double w0, double Q, double fs, int peak, double *b, double *a)
{
    double w = 2.0 * w0 / fs;
    double bw = w / Q;
    bw = bw * M_PI; w = w * M_PI;
    const double beta = tan(bw / 2.0);
    const double gain = 1.0 / (1.0 + beta);
    if (!peak) { b[0] = gain * 1.0; b[1] = gain * (-2.0 * cos(w)); b[2] = gain * 1.0; }
    else       { b[0] = (1.0 - gain) * 1.0; b[1] = 0.0; b[2] = (1.0 - gain) * (-1.0); }
    a[0] = 1.0; a[1] = -2.0 * gain * cos(w); a[2] = 2.0 * gain - 1.0;
}

static int sig_notch_peak_routine(const tsr_arg *args, int nargs, tsr_result *res, int peak, const char *name)
{
    if (args[0].kind != 1 || args[1].kind != 1) { fn_set_error("%s: w0 and Q must be numbers", name); return TSR_EARG; }
    const double w0 = args[0].num, Q = args[1].num;
    const double fs = (nargs > 2 && args[2].kind == 1) ? args[2].num : 2.0;
    const double w0n = 2.0 * w0 / fs;
    if (w0n < 0.0 || w0n > 1.0) { fn_set_error("%s: w0 should be such that 0 < w0 < 1", name); return TSR_EARG; }
    double *b = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){3});
    double *a = b ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){3}) : NULL;
    if (!b || !a) return TSR_ENOMEM;
    sig_notch_peak(w0, Q, fs, peak, b, a);
    return TSR_OK;
}

static int r_iirnotch(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nres; return sig_notch_peak_routine(args, nargs, res, 0, "iirnotch"); }

static int r_iirpeak(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nres; return sig_notch_peak_routine(args, nargs, res, 1, "iirpeak"); }

/* iircomb(w0, Q, ftype='notch', fs=2.0, pass_zero=False): notching/peaking comb filter (scipy.signal.iircomb),
   order N=round(fs/w0); b = [bx, 0..., sgn*cx], a = [1, 0..., sgn*ax] with the -3 dB closed form. */
static int r_iircomb(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 1 || args[1].kind != 1) { fn_set_error("iircomb: w0 and Q must be numbers"); return TSR_EARG; }
    const double w0in = args[0].num, Q = args[1].num;
    const char *ftype = (nargs > 2 && args[2].kind == 2 && args[2].str) ? args[2].str : "notch";
    const double fs = (nargs > 3 && args[3].kind == 1) ? args[3].num : 2.0;
    const int pass_zero = (nargs > 4 && (args[4].kind == 4 || args[4].kind == 1)) ? (args[4].num != 0) : 0;
    int peak;
    if (!strcmp(ftype, "notch")) peak = 0; else if (!strcmp(ftype, "peak")) peak = 1; else { fn_set_error("iircomb: ftype must be either notch or peak"); return TSR_EARG; }
    if (!(w0in > 0.0 && w0in < fs / 2.0)) { fn_set_error("iircomb: w0 must be between 0 and fs/2 (Nyquist)"); return TSR_EARG; }
    const double Nd = rint(fs / w0in);
    if (!(Nd >= 1.0 && Nd < 9.2e18)) { fn_set_error("iircomb: invalid order"); return TSR_EARG; }
    const int64_t N = (int64_t)Nd;
    if (!sig_alloc_ok(N + 1, 2 * sizeof(double), "iircomb")) return TSR_ENOMEM;
    if (fabs(w0in - fs / (double)N) / fs > 1e-14) { fn_set_error("iircomb: fs must be divisible by w0"); return TSR_EARG; }
    const double w0 = (2.0 * M_PI * w0in) / fs, w_delta = w0 / Q;
    const double G0 = peak ? 0.0 : 1.0, G = peak ? 1.0 : 0.0;
    const double beta = tan((double)N * w_delta / 4.0);
    const double ax = (1.0 - beta) / (1.0 + beta), bx = (G0 + G * beta) / (1.0 + beta), cx = (G0 - G * beta) / (1.0 + beta);
    const double sgn = ((peak && pass_zero) || (!peak && !pass_zero)) ? -1.0 : 1.0;
    double *b = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){N + 1});
    double *a = b ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){N + 1}) : NULL;
    if (!b || !a) return TSR_ENOMEM;
    for (int64_t i = 0; i <= N; i++) { b[i] = 0.0; a[i] = 0.0; }
    b[0] = bx; b[N] = sgn * cx; a[0] = 1.0; a[N] = sgn * ax;
    return TSR_OK;
}

/* butter(N, Wn, btype='low', output='ba'): digital Butterworth filter (scipy.signal.butter); lowpass/highpass,
   output 'ba'. Analog prototype -> frequency transform -> bilinear -> transfer function, matching scipy. */
/* The IIR designs return (b, a) only: an output= other than 'ba' is refused, not silently answered with (b, a). The
   output argument sits at index idx of the routine's signature. */
static int iir_output_ba(const tsr_arg *args, int nargs, int idx, const char *name)
{
    if (nargs <= idx || args[idx].kind != 2 || !args[idx].str || !strcmp(args[idx].str, "ba")) return TSR_OK;
    fn_set_error("%s: output='%s' is not supported (only 'ba'; for second-order sections convert with tf2sos(b, a))", name, args[idx].str);
    return TSR_EARG;
}

static int r_butter(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (iir_output_ba(args, nargs, 4, "butter") != TSR_OK) return TSR_EARG;
    const int64_t N = (args[0].kind == 1) ? sig_i64(&args[0]) : 0;
    if (N < 1 || N > 64) { fn_set_error("butter: order N must be between 1 and 64"); return TSR_EARG; }
    if (!(args[1].kind == 1)) { fn_set_error("butter: only a scalar Wn (lowpass/highpass) is supported"); return TSR_EARG; }
    const double Wn = args[1].num;
    int hp = 0;
    if (nargs > 2 && args[2].kind == 2 && args[2].str) {
        if (strcmp(args[2].str, "high") == 0 || strcmp(args[2].str, "highpass") == 0) hp = 1;
        else if (!(strcmp(args[2].str, "low") == 0 || strcmp(args[2].str, "lowpass") == 0)) { fn_set_error("butter: only lowpass/highpass are supported"); return TSR_EARG; }
    }
    /* buttap: analog prototype poles on the unit circle, no zeros, gain 1 */
    double complex *p = (double complex *)malloc((size_t)N * sizeof(double complex));
    double complex *z = (double complex *)malloc((size_t)(N + 1) * sizeof(double complex));   /* room for appended zeros */
    if (!p || !z) { free(p); free(z); return TSR_ENOMEM; }
    for (int64_t i = 0; i < N; i++) { const double m = (double)(-N + 1 + 2 * i); p[i] = -cexp(I * M_PI * m / (2.0 * (double)N)); }
    double k = 1.0;
    const double fs = 2.0, warped = 2.0 * fs * tan(M_PI * Wn / fs);
    int nz = 0;
    if (!hp) {                                               /* lp2lp: scale poles, no zeros */
        for (int64_t i = 0; i < N; i++) p[i] *= warped;
        for (int64_t i = 0; i < N; i++) k *= warped;         /* k *= warped**degree, degree=N */
    } else {                                                 /* lp2hp: poles -> warped/p, N zeros at origin */
        double complex pprod = 1.0;
        for (int64_t i = 0; i < N; i++) pprod *= -p[i];
        k *= creal(1.0 / pprod);                             /* k * real(prod(-z)/prod(-p)), prod(-z)=1 */
        for (int64_t i = 0; i < N; i++) p[i] = warped / p[i];
        for (int64_t i = 0; i < N; i++) z[i] = 0.0;
        nz = (int)N;
    }
    /* bilinear_zpk(fs=2): fs2=4; Mobius transform; append (degree) zeros at -1; scale gain */
    const double fs2 = 2.0 * fs;
    double complex num = 1.0, den = 1.0;                     /* prod(fs2 - z)/prod(fs2 - p) using pre-bilinear z,p */
    for (int i = 0; i < nz; i++) num *= (fs2 - z[i]);
    for (int64_t i = 0; i < N; i++) den *= (fs2 - p[i]);
    k *= creal(num / den);
    for (int i = 0; i < nz; i++) z[i] = (fs2 + z[i]) / (fs2 - z[i]);
    for (int64_t i = 0; i < N; i++) p[i] = (fs2 + p[i]) / (fs2 - p[i]);
    const int degree = (int)N - nz;
    for (int i = 0; i < degree; i++) z[nz + i] = -1.0;       /* zeros at -1 (Nyquist) */
    nz += degree;
    /* zpk2tf, emitted as a (b, a) 2-sequence */
    double *bb = (double *)malloc((size_t)(nz + 1) * sizeof(double));
    double *aa = (double *)malloc((size_t)(N + 1) * sizeof(double));
    int rc = TSR_OK;
    if (!bb || !aa) { rc = TSR_ENOMEM; goto done; }
    if ((rc = zpk2tf_real(z, nz, p, (int)N, k, bb, aa)) != TSR_OK) goto done;
    {
        double *ob = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nz + 1});
        double *oa = ob ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){N + 1}) : NULL;
        if (!ob || !oa) { rc = TSR_ENOMEM; goto done; }
        for (int i = 0; i <= nz; i++) ob[i] = bb[i];
        for (int64_t i = 0; i <= N; i++) oa[i] = aa[i];
    }
done:
    free(p); free(z); free(bb); free(aa);
    return rc;
}

/* Common digital IIR pipeline from an analog lowpass prototype (poles p[0..N-1], prototype zeros z0[0..nz0-1],
   gain k): frequency transform (lp2lp / lp2hp) with pre-warping, bilinear (fs=2), then zpk2tf -> (b, a).
   Takes ownership of p (frees it); z0 is read-only (may be NULL when nz0==0). Emits (b, a) to res[0], res[1]. */
static int iir_lp_proto_to_ba_z(double complex *z0, int nz0, double complex *p, int N, double k, int hp, double Wn, tsr_result *res)
{
    const double fs = 2.0, warped = 2.0 * fs * tan(M_PI * Wn / fs);
    const int degree = N - nz0;                              /* len(p) - len(z) of the prototype */
    double complex *z = (double complex *)malloc((size_t)(N + 1) * sizeof(double complex));
    int nz = 0, rc = TSR_OK;
    double *bb = NULL, *aa = NULL;
    if (!z) { rc = TSR_ENOMEM; goto done; }
    if (!hp) {                                               /* lp2lp: scale zeros and poles by warped */
        for (int i = 0; i < nz0; i++) z[i] = warped * z0[i];
        for (int i = 0; i < N; i++) p[i] *= warped;
        for (int i = 0; i < degree; i++) k *= warped;        /* k *= warped**degree */
        nz = nz0;
    } else {                                                 /* lp2hp: zeros/poles -> warped/root, append `degree` zeros at origin */
        double complex zp = 1.0, pp = 1.0;
        for (int i = 0; i < nz0; i++) zp *= -z0[i];
        for (int i = 0; i < N; i++) pp *= -p[i];
        k *= creal(zp / pp);
        for (int i = 0; i < nz0; i++) z[i] = warped / z0[i];
        for (int i = 0; i < N; i++) p[i] = warped / p[i];
        for (int i = 0; i < degree; i++) z[nz0 + i] = 0.0;
        nz = nz0 + degree;
    }
    const double fs2 = 2.0 * fs;
    double complex num = 1.0, den = 1.0;
    for (int i = 0; i < nz; i++) num *= (fs2 - z[i]);
    for (int i = 0; i < N; i++) den *= (fs2 - p[i]);
    k *= creal(num / den);
    for (int i = 0; i < nz; i++) z[i] = (fs2 + z[i]) / (fs2 - z[i]);
    for (int i = 0; i < N; i++) p[i] = (fs2 + p[i]) / (fs2 - p[i]);
    const int bdeg = N - nz;                                 /* bilinear appends this many zeros at -1 */
    for (int i = 0; i < bdeg; i++) z[nz + i] = -1.0;
    nz += bdeg;
    bb = (double *)malloc((size_t)(nz + 1) * sizeof(double));
    aa = (double *)malloc((size_t)(N + 1) * sizeof(double));
    if (!bb || !aa) { rc = TSR_ENOMEM; goto done; }
    if ((rc = zpk2tf_real(z, nz, p, N, k, bb, aa)) != TSR_OK) goto done;
    {
        double *ob = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nz + 1});
        double *oa = ob ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){N + 1}) : NULL;
        if (!ob || !oa) { rc = TSR_ENOMEM; goto done; }
        for (int i = 0; i <= nz; i++) ob[i] = bb[i];
        for (int i = 0; i <= N; i++) oa[i] = aa[i];
    }
done:
    free(p); free(z); free(bb); free(aa);
    return rc;
}

/* cheby1(N, rp, Wn, btype='low'): Chebyshev type I IIR filter, digital lowpass/highpass, output 'ba'
   (scipy.signal.cheby1). Analog prototype cheb1ap (equiripple passband), then the shared digital pipeline. */
static int r_cheby1(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (iir_output_ba(args, nargs, 5, "cheby1") != TSR_OK) return TSR_EARG;
    const int N = (args[0].kind == 1) ? sig_i32(&args[0]) : 0;
    if (N < 1 || N > 64) { fn_set_error("cheby1: order N must be between 1 and 64"); return TSR_EARG; }
    if (!(args[1].kind == 1) || !(args[2].kind == 1)) { fn_set_error("cheby1: rp and a scalar Wn are required"); return TSR_EARG; }
    const double rp = args[1].num, Wn = args[2].num;
    int hp = 0;
    if (nargs > 3 && args[3].kind == 2 && args[3].str) {
        if (strcmp(args[3].str, "high") == 0 || strcmp(args[3].str, "highpass") == 0) hp = 1;
        else if (!(strcmp(args[3].str, "low") == 0 || strcmp(args[3].str, "lowpass") == 0)) { fn_set_error("cheby1: only lowpass/highpass are supported"); return TSR_EARG; }
    }
    const double eps = sqrt(pow(10.0, 0.1 * rp) - 1.0);
    const double mu = asinh(1.0 / eps) / (double)N;
    double complex *p = (double complex *)malloc((size_t)N * sizeof(double complex));
    if (!p) return TSR_ENOMEM;
    for (int i = 0; i < N; i++) { const double theta = M_PI * (double)(-N + 1 + 2 * i) / (2.0 * (double)N); p[i] = -csinh(mu + I * theta); }
    double complex kp = 1.0; for (int i = 0; i < N; i++) kp *= -p[i];
    double k = creal(kp);
    if (N % 2 == 0) k /= sqrt(1.0 + eps * eps);
    return iir_lp_proto_to_ba_z(NULL, 0, p, N, k, hp, Wn, &res[0]);
}

/* cheby2(N, rs, Wn, btype='low'): Chebyshev type II IIR filter, digital lowpass/highpass, output 'ba'
   (scipy.signal.cheby2). Analog prototype cheb2ap (equiripple stopband; has zeros), then the shared pipeline. */
static int r_cheby2(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (iir_output_ba(args, nargs, 5, "cheby2") != TSR_OK) return TSR_EARG;
    const int N = (args[0].kind == 1) ? sig_i32(&args[0]) : 0;
    if (N < 1 || N > 64) { fn_set_error("cheby2: order N must be between 1 and 64"); return TSR_EARG; }
    if (!(args[1].kind == 1) || !(args[2].kind == 1)) { fn_set_error("cheby2: rs and a scalar Wn are required"); return TSR_EARG; }
    const double rs = args[1].num, Wn = args[2].num;
    int hp = 0;
    if (nargs > 3 && args[3].kind == 2 && args[3].str) {
        if (strcmp(args[3].str, "high") == 0 || strcmp(args[3].str, "highpass") == 0) hp = 1;
        else if (!(strcmp(args[3].str, "low") == 0 || strcmp(args[3].str, "lowpass") == 0)) { fn_set_error("cheby2: only lowpass/highpass are supported"); return TSR_EARG; }
    }
    const double de = 1.0 / sqrt(pow(10.0, 0.1 * rs) - 1.0);
    const double mu = asinh(1.0 / de) / (double)N;
    /* zeros: 1j / sin(m*pi/(2N)) for m excluding 0 when N is odd */
    const int nz0 = (N % 2) ? N - 1 : N;
    double complex *z0 = (double complex *)malloc((size_t)(nz0 > 0 ? nz0 : 1) * sizeof(double complex));
    double complex *p = (double complex *)malloc((size_t)N * sizeof(double complex));
    if (!z0 || !p) { free(z0); free(p); return TSR_ENOMEM; }
    int zi = 0;
    for (int i = 0; i < N; i++) {
        const int m = -N + 1 + 2 * i;
        if (m == 0) continue;                                /* skip the zero at infinity for odd N */
        z0[zi++] = I / sin((double)m * M_PI / (2.0 * (double)N));   /* scipy: -conj(1j/sin) = +1j/sin (sin real) */
    }
    for (int i = 0; i < N; i++) {
        const double theta = M_PI * (double)(-N + 1 + 2 * i) / (2.0 * (double)N);
        const double complex pp = -cexp(I * theta);
        const double complex ps = sinh(mu) * creal(pp) + I * cosh(mu) * cimag(pp);
        p[i] = 1.0 / ps;
    }
    double complex zp = 1.0, pp2 = 1.0;
    for (int i = 0; i < nz0; i++) zp *= -z0[i];
    for (int i = 0; i < N; i++) pp2 *= -p[i];
    double k = creal(pp2 / zp);
    int rc = iir_lp_proto_to_ba_z(z0, nz0, p, N, k, hp, Wn, &res[0]);   /* frees p */
    free(z0);
    return rc;
}

/* sosfilt(sos, x): cascade of second-order sections (biquads) in transposed direct form II, zero initial
   state (scipy.signal.sosfilt; 1-D real). sos is (n_sections, 6): [b0,b1,b2,a0,a1,a2] per row. */
static int r_sosfilt(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 2 || args[0].arr.shape[1] != 6) { fn_set_error("sosfilt: sos must be an (n_sections, 6) array"); return TSR_EARG; }
    if (args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("sosfilt: x must be a 1-D array"); return TSR_EARG; }
    const int64_t nsec = args[0].arr.shape[0], n = args[1].arr.shape[0];
    int64_t tsos, tx;
    double *sos = fn_arg_doubles(&args[0], &tsos); if (!sos) return TSR_ENOMEM;
    double *x = fn_arg_doubles(&args[1], &tx); if (!x) { fn_free_doubles(sos, tsos); return TSR_ENOMEM; }
    int64_t sh[1] = {n};
    double *y = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!y) { fn_free_doubles(sos, tsos); fn_free_doubles(x, tx); return TSR_ENOMEM; }
    for (int64_t i = 0; i < n; i++) y[i] = x[i];
    /* up to four sections per pass, each sample through all of them: section s sees the same inputs in the same order
       as in a pass of its own (the same values), but the sections of neighbouring samples overlap in the pipeline
       instead of each pass waiting on one recurrence */
    for (int64_t s0 = 0; s0 < nsec; s0 += 4) {
        const int ns = nsec - s0 < 4 ? (int)(nsec - s0) : 4;
        double b0[4], b1[4], b2[4], a1[4], a2[4], w1[4] = {0.0, 0.0, 0.0, 0.0}, w2[4] = {0.0, 0.0, 0.0, 0.0};
        for (int k = 0; k < ns; k++) {
            const double *c = sos + (s0 + k) * 6, a0 = c[3];
            b0[k] = c[0] / a0; b1[k] = c[1] / a0; b2[k] = c[2] / a0; a1[k] = c[4] / a0; a2[k] = c[5] / a0;
        }
#define SOS_SECTION(K) do {                                   /* transposed direct form II */  \
            const double yi = b0[K] * v + w1[K];                                               \
            w1[K] = b1[K] * v - a1[K] * yi + w2[K];                                            \
            w2[K] = b2[K] * v - a2[K] * yi;                                                    \
            v = yi;                                                                            \
        } while (0)
        if (ns == 4)
            for (int64_t i = 0; i < n; i++) { double v = y[i]; SOS_SECTION(0); SOS_SECTION(1); SOS_SECTION(2); SOS_SECTION(3); y[i] = v; }
        else
            for (int64_t i = 0; i < n; i++) { double v = y[i]; for (int k = 0; k < ns; k++) SOS_SECTION(k); y[i] = v; }
#undef SOS_SECTION
    }
    fn_free_doubles(sos, tsos); fn_free_doubles(x, tx);
    return TSR_OK;
}

/* df2t_filter_dir for a fixed K (inlined with a constant): the coefficients and the state in locals (registers) instead of
   memory that every output store might alias, the same expressions in the same order. Sample i is x[i * st] and goes
   to out[i * st] (st = -1: the filter runs backwards through the buffers, as on a reversed copy) */
static inline __attribute__((always_inline)) void df2t_k(const double *b, const double *a, const int K, const double *x,
                                                         int64_t n, double *z, double *out, const int64_t st)
{
    double bb[9], aa[9], zz[9];
    for (int j = 0; j < K; j++) { bb[j] = b[j]; aa[j] = a[j]; }
    for (int j = 0; j < K - 1; j++) zz[j] = z[j];
    for (int64_t i = 0; i < n; i++) {
        const double xi = x[i * st];
        const double yi = bb[0] * xi + (K > 1 ? zz[0] : 0.0);
        for (int j = 0; j < K - 2; j++) zz[j] = bb[j + 1] * xi + zz[j + 1] - aa[j + 1] * yi;
        if (K > 1) zz[K - 2] = bb[K - 1] * xi - aa[K - 1] * yi;
        out[i * st] = yi;
    }
    for (int j = 0; j < K - 1; j++) z[j] = zz[j];
}

/* Transposed-direct-form-II IIR filter: y[i] from b[0..K-1], a[0..K-1] (a[0]==1), state z[0..K-2] updated.
   backward: the samples from x[n - 1] down to x[0], into out[n - 1] down to out[0]. */
static void df2t_filter_dir(const double *b, const double *a, int K, const double *x, int64_t n, double *z, double *out,
                            int backward)
{
    const int64_t st = backward ? -1 : 1;
    const double *xs = backward ? x + n - 1 : x;
    double *os = backward ? out + n - 1 : out;
    switch (K) {
    case 1: df2t_k(b, a, 1, xs, n, z, os, st); return;
    case 2: df2t_k(b, a, 2, xs, n, z, os, st); return;
    case 3: df2t_k(b, a, 3, xs, n, z, os, st); return;
    case 4: df2t_k(b, a, 4, xs, n, z, os, st); return;
    case 5: df2t_k(b, a, 5, xs, n, z, os, st); return;
    case 6: df2t_k(b, a, 6, xs, n, z, os, st); return;
    case 7: df2t_k(b, a, 7, xs, n, z, os, st); return;
    case 8: df2t_k(b, a, 8, xs, n, z, os, st); return;
    case 9: df2t_k(b, a, 9, xs, n, z, os, st); return;
    default: break;
    }
    for (int64_t i = 0; i < n; i++) {
        const double xi = xs[i * st];
        const double yi = b[0] * xi + (K > 1 ? z[0] : 0.0);
        for (int j = 0; j < K - 2; j++) z[j] = b[j + 1] * xi + z[j + 1] - a[j + 1] * yi;
        if (K > 1) z[K - 2] = b[K - 1] * xi - a[K - 1] * yi;
        os[i * st] = yi;
    }
}

/* Steady-state initial conditions zi[0..K-2] for lfilter (scipy.signal.lfilter_zi): zi solves
   (I - companion(a)^T) zi = b[1:] - a[1:]*b[0], with a, b normalised by a[0] and zero-padded to length K. */
static int lfilter_zi_into(const double *bin, int64_t nb, const double *ain, int64_t na, int K, double *zi)
{
    if (nb < 1 || na < 1) { fn_set_error("lfilter_zi: b and a must be non-empty"); return TSR_EARG; }
    const double a0 = ain[0];
    double *a = (double *)calloc((size_t)K, sizeof(double));
    double *b = (double *)calloc((size_t)K, sizeof(double));
    if (!a || !b) { free(a); free(b); return TSR_ENOMEM; }
    for (int64_t i = 0; i < na; i++) a[i] = ain[i] / a0;
    for (int64_t i = 0; i < nb; i++) b[i] = bin[i] / a0;
    const int m = K - 1;
    if (m <= 0) { free(a); free(b); return TSR_OK; }
    double *M = (double *)calloc((size_t)m * m, sizeof(double));
    double *B = (double *)calloc((size_t)m, sizeof(double));
    if (!M || !B) { free(a); free(b); free(M); free(B); return TSR_ENOMEM; }
    for (int r = 0; r < m; r++) M[r * m + r] = 1.0;           /* I */
    for (int j = 0; j < m; j++) M[j * m + 0] += a[j + 1];     /* - companion^T first column (-a[1:]) */
    for (int i = 1; i < m; i++) M[(i - 1) * m + i] -= 1.0;    /* - companion^T superdiagonal */
    for (int j = 0; j < m; j++) B[j] = b[j + 1] - a[j + 1] * b[0];
    int rc = gesolve(m, M, B);
    if (rc == 0) for (int j = 0; j < m; j++) zi[j] = B[j];
    free(a); free(b); free(M); free(B);
    return rc < 0 ? TSR_EARG : TSR_OK;
}

/* lfilter_zi(b, a): the steady-state step-response initial conditions (scipy.signal.lfilter_zi). */
static int r_lfilter_zi(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("lfilter_zi: b and a must be 1-D arrays"); return TSR_EARG; }
    const int64_t nb = args[0].arr.shape[0], na = args[1].arr.shape[0];
    const int K = (int)(na > nb ? na : nb);
    int64_t tb, ta; double *b = fn_arg_doubles(&args[0], &tb); if (!b) return TSR_ENOMEM;
    double *a = fn_arg_doubles(&args[1], &ta); if (!a) { fn_free_doubles(b, tb); return TSR_ENOMEM; }
    int64_t sh[1] = {K - 1 > 0 ? K - 1 : 0};
    double *zi = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    int rc = (zi || sh[0] == 0) ? lfilter_zi_into(b, nb, a, na, K, zi) : TSR_ENOMEM;
    fn_free_doubles(b, tb); fn_free_doubles(a, ta);
    return rc;
}

/* filtfilt(b, a, x): zero-phase forward-backward filtering with odd padding (scipy.signal.filtfilt;
   padtype='odd', padlen=3*max(len(a),len(b)), method='pad'). 1-D real. */
static int r_filtfilt(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1 || args[2].kind != 3 || args[2].arr.ndim != 1) { fn_set_error("filtfilt: b, a and x must be 1-D arrays"); return TSR_EARG; }
    const int64_t nb = args[0].arr.shape[0], na = args[1].arr.shape[0], n = args[2].arr.shape[0];
    if (nb < 1 || na < 1) { fn_set_error("filtfilt: b and a must be non-empty"); return TSR_EARG; }
    const int K = (int)(na > nb ? na : nb);
    const int64_t edge = 3 * K;
    if (n <= edge) { fn_set_error("filtfilt: the length of the input vector x must be greater than padlen, which is %lld", (long long)edge); return TSR_EARG; }
    int64_t tb, ta, tx;
    double *bi = fn_arg_doubles(&args[0], &tb); if (!bi) return TSR_ENOMEM;
    double *ai = fn_arg_doubles(&args[1], &ta); if (!ai) { fn_free_doubles(bi, tb); return TSR_ENOMEM; }
    double *xown = NULL; const double *x = fn_arg_f64_view(&args[2], &tx);   /* in place when contiguous float64 */
    if (!x) { x = xown = fn_arg_doubles(&args[2], &tx); if (!x) { fn_free_doubles(bi, tb); fn_free_doubles(ai, ta); return TSR_ENOMEM; } }
    const double a0 = ai[0];
    double *b = (double *)calloc((size_t)K, sizeof(double));
    double *a = (double *)calloc((size_t)K, sizeof(double));
    double *zi = (double *)calloc((size_t)(K > 1 ? K - 1 : 1), sizeof(double));
    const int64_t next = n + 2 * edge;
    double *ext = (double *)malloc((size_t)next * sizeof(double));
    double *yf = (double *)malloc((size_t)next * sizeof(double));
    double *z = (double *)malloc((size_t)(K > 1 ? K - 1 : 1) * sizeof(double));
    int rc = TSR_OK;
    if (!b || !a || !zi || !ext || !yf || !z) { rc = TSR_ENOMEM; goto done; }
    for (int64_t i = 0; i < nb; i++) b[i] = bi[i] / a0;
    for (int64_t i = 0; i < na; i++) a[i] = ai[i] / a0;
    if ((rc = lfilter_zi_into(bi, nb, ai, na, K, zi)) < 0) goto done;
    for (int64_t k = 0; k < edge; k++) ext[k] = 2.0 * x[0] - x[edge - k];           /* odd left */
    for (int64_t i = 0; i < n; i++) ext[edge + i] = x[i];
    for (int64_t k = 0; k < edge; k++) ext[edge + n + k] = 2.0 * x[n - 1] - x[n - 2 - k];  /* odd right */
    for (int j = 0; j < K - 1; j++) z[j] = zi[j] * ext[0];                           /* forward */
    df2t_filter_dir(b, a, K, ext, next, z, yf, 0);
    /* backward: the filter runs from yf[next - 1] down (as on a reversed copy), its outputs stored in place order */
    for (int j = 0; j < K - 1; j++) z[j] = zi[j] * yf[next - 1];
    df2t_filter_dir(b, a, K, yf, next, z, ext, 1);                                   /* reuse ext as output buffer */
    int64_t sh[1] = {n};
    double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!out) { rc = TSR_ENOMEM; goto done; }
    memcpy(out, ext + edge, (size_t)n * sizeof(double));                            /* trim the padding */
done:
    fn_free_doubles(bi, tb); fn_free_doubles(ai, ta); fn_free_doubles(xown, tx);
    free(b); free(a); free(zi); free(ext); free(yf); free(z);
    return rc;
}

/* Apply a cascade of biquads (transposed DF2-II) to x -> out, with optional per-section state zi[2*nsec]
   (initial state in, final state out, when non-NULL). Section coefficients are normalised by a0. */
static void sosfilt_apply(const double *sos, int64_t nsec, const double *x, int64_t n, double *zi, double *out)
{
    for (int64_t i = 0; i < n; i++) out[i] = x[i];
    for (int64_t s = 0; s < nsec; s++) {
        const double a0 = sos[s * 6 + 3];
        const double b0 = sos[s * 6 + 0] / a0, b1 = sos[s * 6 + 1] / a0, b2 = sos[s * 6 + 2] / a0;
        const double a1 = sos[s * 6 + 4] / a0, a2 = sos[s * 6 + 5] / a0;
        double w1 = zi ? zi[s * 2 + 0] : 0.0, w2 = zi ? zi[s * 2 + 1] : 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double xi = out[i];
            const double yi = b0 * xi + w1;
            w1 = b1 * xi - a1 * yi + w2;
            w2 = b2 * xi - a2 * yi;
            out[i] = yi;
        }
        if (zi) { zi[s * 2 + 0] = w1; zi[s * 2 + 1] = w2; }
    }
}

/* sosfilt_zi(sos): per-section steady-state initial conditions (scipy.signal.sosfilt_zi), shape (n_sections, 2);
   each section's lfilter_zi scaled by the cumulative DC gain of the preceding sections. */
static int r_sosfilt_zi(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 2 || args[0].arr.shape[1] != 6) { fn_set_error("sosfilt_zi: sos must be an (n_sections, 6) array"); return TSR_EARG; }
    const int64_t nsec = args[0].arr.shape[0];
    int64_t tsos; double *sos = fn_arg_doubles(&args[0], &tsos); if (!sos) return TSR_ENOMEM;
    double *out = (double *)fn_result_array(&res[0], TSR_F64, 2, (int64_t[]){nsec, 2});
    if (!out) { fn_free_doubles(sos, tsos); return TSR_ENOMEM; }
    double scale = 1.0; int rc = TSR_OK;
    for (int64_t s = 0; s < nsec && rc == TSR_OK; s++) {
        const double *b = &sos[s * 6 + 0], *a = &sos[s * 6 + 3];
        double zi2[2] = {0, 0};
        rc = lfilter_zi_into(b, 3, a, 3, 3, zi2);
        out[s * 2 + 0] = scale * zi2[0];
        out[s * 2 + 1] = scale * zi2[1];
        scale *= (b[0] + b[1] + b[2]) / (a[0] + a[1] + a[2]);
    }
    fn_free_doubles(sos, tsos);
    return rc;
}

/* sosfiltfilt(sos, x): zero-phase forward-backward SOS filtering with odd padding (scipy.signal.sosfiltfilt). */
static int r_sosfiltfilt(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 2 || args[0].arr.shape[1] != 6) { fn_set_error("sosfiltfilt: sos must be an (n_sections, 6) array"); return TSR_EARG; }
    if (args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("sosfiltfilt: x must be a 1-D array"); return TSR_EARG; }
    const int64_t nsec = args[0].arr.shape[0], n = args[1].arr.shape[0];
    int64_t tsos, tx;
    double *sos = fn_arg_doubles(&args[0], &tsos); if (!sos) return TSR_ENOMEM;
    double *x = fn_arg_doubles(&args[1], &tx); if (!x) { fn_free_doubles(sos, tsos); return TSR_ENOMEM; }
    int z2 = 0, z5 = 0;
    for (int64_t s = 0; s < nsec; s++) { if (sos[s * 6 + 2] == 0.0) z2++; if (sos[s * 6 + 5] == 0.0) z5++; }
    const int64_t ntaps = 2 * nsec + 1 - (z2 < z5 ? z2 : z5);
    const int64_t edge = 3 * ntaps, next = n + 2 * edge;
    double *zi = (double *)calloc((size_t)(nsec * 2 > 0 ? nsec * 2 : 1), sizeof(double));
    double *st = (double *)malloc((size_t)(nsec * 2 > 0 ? nsec * 2 : 1) * sizeof(double));
    double *ext = (double *)malloc((size_t)next * sizeof(double));
    double *yf = (double *)malloc((size_t)next * sizeof(double));
    int rc = TSR_OK;
    if (n <= edge) { fn_set_error("sosfiltfilt: the length of x must be greater than padlen (%lld)", (long long)edge); rc = TSR_EARG; goto done; }
    if (!zi || !st || !ext || !yf) { rc = TSR_ENOMEM; goto done; }
    { double scale = 1.0;                                     /* sosfilt_zi inline */
      for (int64_t s = 0; s < nsec && rc == TSR_OK; s++) {
          const double *b = &sos[s * 6 + 0], *a = &sos[s * 6 + 3];
          double zi2[2] = {0, 0};
          rc = lfilter_zi_into(b, 3, a, 3, 3, zi2);
          zi[s * 2 + 0] = scale * zi2[0]; zi[s * 2 + 1] = scale * zi2[1];
          scale *= (b[0] + b[1] + b[2]) / (a[0] + a[1] + a[2]);
      } }
    if (rc < 0) goto done;
    for (int64_t k = 0; k < edge; k++) ext[k] = 2.0 * x[0] - x[edge - k];
    for (int64_t i = 0; i < n; i++) ext[edge + i] = x[i];
    for (int64_t k = 0; k < edge; k++) ext[edge + n + k] = 2.0 * x[n - 1] - x[n - 2 - k];
    for (int64_t j = 0; j < nsec * 2; j++) st[j] = zi[j] * ext[0];       /* forward */
    sosfilt_apply(sos, nsec, ext, next, st, yf);
    for (int64_t i = 0; i < next / 2; i++) { double t = yf[i]; yf[i] = yf[next - 1 - i]; yf[next - 1 - i] = t; }
    for (int64_t j = 0; j < nsec * 2; j++) st[j] = zi[j] * yf[0];        /* backward on reversed */
    sosfilt_apply(sos, nsec, yf, next, st, ext);                         /* reuse ext as output */
    {
        int64_t sh[1] = {n};
        double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
        if (!out) { rc = TSR_ENOMEM; goto done; }
        for (int64_t i = 0; i < n; i++) out[i] = ext[next - 1 - (edge + i)];
    }
done:
    fn_free_doubles(sos, tsos); fn_free_doubles(x, tx);
    free(zi); free(st); free(ext); free(yf);
    return rc;
}

/* Multiply-add of nb (1 or 4) consecutive in1 values aj into the full result: aj[i] * src[k] adds to dst[i + k]
   (src: one in2 row of L values). Each cell receives its terms in ascending i, rounded after every multiply and every
   add exactly as one aj at a time would round them: contraction into FMA is off, so the SIMD clones (AVX2, AVX-512)
   and the baseline give the same bits. Four at a time load and store each cell once instead of four times. */
#if defined(__x86_64__) && defined(__GLIBC__) && defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 12) && !defined(TSR_NO_CLONES)
#  define CONV_NOCONTRACT __attribute__((optimize("fp-contract=off")))
#else
#  define CONV_NOCONTRACT
#endif
TSR_CLONES CONV_NOCONTRACT
static void conv_acc(double *restrict dst, const double *restrict src, int64_t L, const double *aj, int nb)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (nb == 1 || L < 4) {
        for (int i = 0; i < nb; i++) {
            const double a = aj[i];
            double *restrict d = dst + i;
            for (int64_t k = 0; k < L; k++) d[k] = d[k] + a * src[k];
        }
        return;
    }
    const double a0 = aj[0], a1 = aj[1], a2 = aj[2], a3 = aj[3];
    for (int64_t x = 0; x < 3; x++)                       /* the head: the terms whose src index is >= 0 */
        for (int i = 0; i <= x; i++) dst[x] = dst[x] + aj[i] * src[x - i];
    for (int64_t x = 3; x < L; x++) {                     /* all four terms */
        double t = dst[x];
        t = t + a0 * src[x];
        t = t + a1 * src[x - 1];
        t = t + a2 * src[x - 2];
        t = t + a3 * src[x - 3];
        dst[x] = t;
    }
    for (int64_t x = L; x < L + 3; x++)                   /* the tail: the terms whose src index is < L */
        for (int i = (int)(x - L + 1); i < 4; i++) dst[x] = dst[x] + aj[i] * src[x - i];
}

/* The smallest even 2^a 3^b 5^c >= n: the transform lengths with dedicated butterflies (scipy pads its real
   transforms to such a fast length too). */
static int64_t conv_fast_len(int64_t n)
{
    int64_t best = 0;
    for (int64_t p5 = 1; p5 < 2 * n; p5 *= 5)
        for (int64_t p = p5; p < 2 * n; p *= 3) {
            int64_t m = 2 * p;
            while (m < n) m *= 2;
            if (best == 0 || m < best) best = m;
        }
    return best;
}

/* fftconvolve / oaconvolve take the FFT path once the direct sum's multiply-adds (n1 * n2) exceed CONV_FFT_RATIO
   P log2 P, P the padded size: about where the two take the same time on the benchmark host (direct about 0.14 ns
   per multiply-add with the AVX2 clones). Below it the direct sum is kept, so small inputs keep their exact sums. */
#define CONV_FFT_RATIO 20.0
static int conv_fft_worth(int64_t n1, int64_t n2, const int64_t *f, int32_t nd)
{
    double P = 1.0;
    for (int32_t d = 0; d < nd; d++) P *= (double)conv_fast_len(f[d]);
    return (double)n1 * (double)n2 > CONV_FFT_RATIO * P * log2(P > 2.0 ? P : 2.0);
}

/* The full convolution of a (shape s1) and v (shape s2) through FFTs, as scipy.signal.fftconvolve computes it: both
   zero-padded to fast lengths, a real transform along the last axis and complex ones along the others, the
   spectra multiplied, transformed back, and the full result (shape f) read out of the padded one. */
static int conv_fft_full(const double *a, const int64_t *s1, const double *v, const int64_t *s2, int32_t nd,
                         const int64_t *f, double *full)
{
    int64_t N[TSR_MAXDIM], P = 1, rows = 1;
    for (int32_t d = 0; d < nd; d++) { N[d] = conv_fast_len(f[d]); P *= N[d]; if (d < nd - 1) rows *= N[d]; }
    const int64_t NL = N[nd - 1], h = NL / 2 + 1, C = rows * h;
    double *R = (double *)calloc((size_t)P, sizeof(double));
    double *X = (double *)malloc((size_t)(2 * C) * sizeof(double));
    double *Y = (double *)malloc((size_t)(2 * C) * sizeof(double));
    int rc = (R && X && Y) ? TSR_OK : TSR_ENOMEM;
    for (int pass = 0; pass < 2 && rc == TSR_OK; pass++) {
        const double *src = pass ? v : a;
        const int64_t *s = pass ? s2 : s1;
        double *Z = pass ? Y : X;
        if (pass) memset(R, 0, (size_t)P * sizeof(double));
        int64_t srows = 1; for (int32_t d = 0; d < nd - 1; d++) srows *= s[d];
        int64_t J[TSR_MAXDIM]; for (int32_t d = 0; d < nd; d++) J[d] = 0;
        for (int64_t r = 0; r < srows; r++) {                 /* each row of src into its place in the padded array */
            int64_t off = 0, st = NL;
            for (int32_t d = nd - 2; d >= 0; d--) { off += J[d] * st; st *= N[d]; }
            memcpy(R + off, src + r * s[nd - 1], (size_t)s[nd - 1] * sizeof(double));
            for (int32_t d = nd - 2; d >= 0; d--) { if (++J[d] < s[d]) break; J[d] = 0; }
        }
        rc = tsr_rfft(NL, rows, R, Z);
        for (int32_t d = 0; d < nd - 1 && rc == TSR_OK; d++) {
            int64_t outer = 1, inner = h;
            for (int32_t e = 0; e < d; e++) outer *= N[e];
            for (int32_t e = d + 1; e < nd - 1; e++) inner *= N[e];
            rc = fft_axis_run(outer, N[d], inner, 0, Z, 0, Z);
        }
    }
    if (rc == TSR_OK) {
        for (int64_t i = 0; i < C; i++) {
            const double xr = X[2 * i], xi = X[2 * i + 1], yr = Y[2 * i], yi = Y[2 * i + 1];
            X[2 * i] = xr * yr - xi * yi;
            X[2 * i + 1] = xr * yi + xi * yr;
        }
        for (int32_t d = nd - 2; d >= 0 && rc == TSR_OK; d--) {
            int64_t outer = 1, inner = h;
            for (int32_t e = 0; e < d; e++) outer *= N[e];
            for (int32_t e = d + 1; e < nd - 1; e++) inner *= N[e];
            rc = fft_axis_run(outer, N[d], inner, 1, X, 0, X);
        }
        if (rc == TSR_OK) rc = tsr_irfft(NL, rows, X, R);
    }
    if (rc == TSR_OK) {
        int64_t frows = 1; for (int32_t d = 0; d < nd - 1; d++) frows *= f[d];
        int64_t J[TSR_MAXDIM]; for (int32_t d = 0; d < nd; d++) J[d] = 0;
        for (int64_t r = 0; r < frows; r++) {
            int64_t off = 0, st = NL;
            for (int32_t d = nd - 2; d >= 0; d--) { off += J[d] * st; st *= N[d]; }
            memcpy(full + r * f[nd - 1], R + off, (size_t)f[nd - 1] * sizeof(double));
            for (int32_t d = nd - 2; d >= 0; d--) { if (++J[d] < f[d]) break; J[d] = 0; }
        }
    }
    free(R); free(X); free(Y);
    return rc;
}

/* N-D convolution / correlation, sliced per mode: by direct computation, or for fftconvolve / oaconvolve (use_fft)
   on large inputs through the FFT, as SciPy computes them (conv_fft_worth). correlate is convolve with the second
   input reversed in every axis (real inputs; the conjugate is a no-op). Real float64. */
/* corr2d_same: use scipy's correlate2d 'same' centering (offset s2/2) instead of the convolve/ correlate
   centering ((f-s1)/2); the two differ by one for even kernel dimensions. */
static int nd_convolve(const tsr_arg *A, const tsr_arg *V, int mode, int reverse_v, int corr2d_same, int use_fft, const char *who, tsr_result *res)
{
    if (A->kind != 3 || V->kind != 3) { fn_set_error("%s: inputs must be arrays", who); return TSR_EARG; }
    const int32_t nd = A->arr.ndim;
    if (V->arr.ndim != nd) { fn_set_error("%s: inputs must have the same number of dimensions", who); return TSR_EARG; }
    if (nd < 1 || nd > TSR_MAXDIM) { fn_set_error("%s: unsupported dimensionality", who); return TSR_EARG; }
    int64_t s1[TSR_MAXDIM], s2[TSR_MAXDIM], f[TSR_MAXDIM], fst[TSR_MAXDIM];
    int64_t fullsize = 1;
    for (int32_t d = 0; d < nd; d++) {
        s1[d] = A->arr.shape[d]; s2[d] = V->arr.shape[d];
        f[d] = (s1[d] > 0 && s2[d] > 0) ? s1[d] + s2[d] - 1 : 0;
        fullsize *= f[d];
    }
    { int64_t acc = 1; for (int32_t d = nd - 1; d >= 0; d--) { fst[d] = acc; acc *= f[d]; } }
    /* SciPy: an empty in2 is an error, an empty in1 too except in 'same' mode (an empty result): with an empty
       axis the full result has no cells for the 'same' window to read */
    int64_t na_ = 1, nv_ = 1; for (int32_t d = 0; d < nd; d++) { na_ *= s1[d]; nv_ *= s2[d]; }
    if (nv_ == 0 || (na_ == 0 && mode != CONV_SAME)) { fn_set_error("%s: %s array argument cannot be empty", who, nv_ == 0 ? "second" : "first"); return TSR_EARG; }

    int64_t n1, n2;
    double *a = fn_arg_doubles(A, &n1); if (!a) { fn_set_error("%s: in1 must be a real numeric array", who); return TSR_ENOMEM; }
    double *v = fn_arg_doubles(V, &n2); if (!v) { fn_free_doubles(a, n1); fn_set_error("%s: in2 must be a real numeric array", who); return TSR_ENOMEM; }
    double *full = (double *)calloc((size_t)(fullsize > 0 ? fullsize : 1), sizeof(double));
    if (!full) { fn_free_doubles(a, n1); fn_free_doubles(v, n2); return TSR_ENOMEM; }

    /* in2 reversed in every axis is its flat C-order array reversed. Each in2 row (the last axis) adds to a contiguous
       run of full, so the innermost loop is a plain multiply-add over that run; every cell still receives its terms in
       the order of (in1 element, in2 element), as a loop over single cells would add them. */
    if (use_fft && !reverse_v && fullsize > 0 && conv_fft_worth(n1, n2, f, nd)) {
        int rcf = conv_fft_full(a, s1, v, s2, nd, f, full);
        if (rcf != TSR_OK) { free(full); fn_free_doubles(a, n1); fn_free_doubles(v, n2); return rcf; }
        goto slice;
    }
    double *vv = v;
    if (reverse_v) {
        vv = (double *)malloc((size_t)n2 * sizeof(double));
        if (!vv) { free(full); fn_free_doubles(a, n1); fn_free_doubles(v, n2); return TSR_ENOMEM; }
        for (int64_t i = 0; i < n2; i++) vv[i] = v[n2 - 1 - i];
    }
    /* Four consecutive in1 values of one row go together when none is zero (a zero adds nothing, as before, so a NaN
       or Inf of in2 does not reach those cells). The cells one in2 row reaches from four neighbours lie within L + 3 of
       each other, and the next in2 row starts f[nd-1] >= L + 3 cells later, so no cell hears from two rows of a block:
       each still receives its terms in in1 order. */
    const int64_t L = s2[nd - 1], rows = n2 / L, R = s1[nd - 1];
    int64_t J[TSR_MAXDIM]; for (int32_t d = 0; d < nd; d++) J[d] = 0;
    for (int64_t ja = 0; ja < n1;) {
        const int nb = (J[nd - 1] + 4 <= R && a[ja] != 0.0 && a[ja + 1] != 0.0 && a[ja + 2] != 0.0 && a[ja + 3] != 0.0) ? 4 : 1;
        if (a[ja] != 0.0 && fullsize > 0) {
            int64_t K[TSR_MAXDIM]; for (int32_t d = 0; d < nd; d++) K[d] = 0;
            for (int64_t kr = 0; kr < rows; kr++) {
                int64_t off = J[nd - 1];
                for (int32_t d = 0; d < nd - 1; d++) off += (J[d] + K[d]) * fst[d];
                conv_acc(full + off, vv + kr * L, L, a + ja, nb);
                for (int32_t d = nd - 2; d >= 0; d--) { if (++K[d] < s2[d]) break; K[d] = 0; }
            }
        }
        ja += nb;
        J[nd - 1] += nb - 1;                              /* a block stays within its row: at most its last value */
        for (int32_t d = nd - 1; d >= 0; d--) { if (++J[d] < s1[d]) break; J[d] = 0; }
    }
    if (vv != v) free(vv);

slice:;
    int64_t osh[TSR_MAXDIM], ost[TSR_MAXDIM];
    for (int32_t d = 0; d < nd; d++) {
        if (mode == CONV_FULL) { osh[d] = f[d]; ost[d] = 0; }
        else if (mode == CONV_SAME) { osh[d] = s1[d]; ost[d] = corr2d_same ? s2[d] / 2 : (f[d] - s1[d]) / 2; }
        else {                                                /* valid: in1 must be >= in2 in every axis */
            if (s1[d] < s2[d]) { free(full); fn_free_doubles(a, n1); fn_free_doubles(v, n2);
                fn_set_error("%s: for 'valid' mode, in1 must be at least as large as in2 in every dimension", who); return TSR_EARG; }
            osh[d] = s1[d] - s2[d] + 1; ost[d] = s2[d] - 1;
        }
    }
    double *out = (double *)fn_result_array(res, TSR_F64, nd, osh);
    if (!out) { free(full); fn_free_doubles(a, n1); fn_free_doubles(v, n2); return TSR_ENOMEM; }
    int64_t osize = 1; for (int32_t d = 0; d < nd; d++) osize *= osh[d];
    int64_t O[TSR_MAXDIM]; for (int32_t d = 0; d < nd; d++) O[d] = 0;
    for (int64_t i = 0; i < osize; i++) {
        int64_t off = 0; for (int32_t d = 0; d < nd; d++) off += (O[d] + ost[d]) * fst[d];
        out[i] = full[off];
        for (int32_t d = nd - 1; d >= 0; d--) { if (++O[d] < osh[d]) break; O[d] = 0; }
    }
    free(full); fn_free_doubles(a, n1); fn_free_doubles(v, n2);
    return TSR_OK;
}

/* reject a non-None axes argument (we convolve over all axes) */
static int no_axes(const tsr_arg *args, int nargs, int idx, const char *who)
{
    if (idx < nargs && args[idx].kind != 0) { fn_set_error("%s: the axes argument is not supported", who); return TSR_EARG; }
    return TSR_OK;
}

/* fftconvolve(in1, in2, mode='full', axes=None): N-D convolution (scipy.signal.fftconvolve) */
static int r_fftconvolve(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int mode, rc; if ((rc = parse_mode(nargs > 2 ? &args[2] : NULL, &mode)) < 0) return rc;
    if ((rc = no_axes(args, nargs, 3, "fftconvolve")) < 0) return rc;
    return nd_convolve(&args[0], &args[1], mode, 0, 0, 1, "fftconvolve", &res[0]);
}

/* oaconvolve(in1, in2, mode='full', axes=None): overlap-add convolution; same result as fftconvolve */
static int r_oaconvolve(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int mode, rc; if ((rc = parse_mode(nargs > 2 ? &args[2] : NULL, &mode)) < 0) return rc;
    if ((rc = no_axes(args, nargs, 3, "oaconvolve")) < 0) return rc;
    return nd_convolve(&args[0], &args[1], mode, 0, 0, 1, "oaconvolve", &res[0]);
}

/* correlate(in1, in2, mode='full', method='auto'): N-D cross-correlation (scipy.signal.correlate) */
static int r_correlate(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int mode, rc; if ((rc = parse_mode(nargs > 2 ? &args[2] : NULL, &mode)) < 0) return rc;
    return nd_convolve(&args[0], &args[1], mode, 1, 0, 0, "correlate", &res[0]);
}

/* -------------------------------------------------- detrend / savgol (least-squares helpers) ----- */

/* Solve the n-by-n dense system A x = b in place (A row-major, destroyed; b holds x on return) by
   Gaussian elimination with partial pivoting. Returns 0, or -1 if singular. Small n (<= polyorder+1). */
static int gesolve(int n, double *A, double *b)
{
    for (int c = 0; c < n; c++) {
        int piv = c; double best = fabs(A[c * n + c]);
        for (int r = c + 1; r < n; r++) { double v = fabs(A[r * n + c]); if (v > best) { best = v; piv = r; } }
        if (best == 0.0) return -1;
        if (piv != c) { for (int k = 0; k < n; k++) { double t = A[c * n + k]; A[c * n + k] = A[piv * n + k]; A[piv * n + k] = t; } double t = b[c]; b[c] = b[piv]; b[piv] = t; }
        const double d = A[c * n + c];
        for (int r = 0; r < n; r++) {
            if (r == c) continue;
            const double f = A[r * n + c] / d;
            if (f == 0.0) continue;
            for (int k = c; k < n; k++) A[r * n + k] -= f * A[c * n + k];
            b[r] -= f * b[c];
        }
    }
    for (int i = 0; i < n; i++) b[i] /= A[i * n + i];
    return 0;
}

/* savgol_coeffs(window_length, polyorder, deriv, delta, pos, use='conv') into out[window_length].
   Minimum-norm least-squares solution of the underdetermined A c = y, A[r][j] = x[j]**r, via LAPACK dgelsd
   (SVD) — the same routine scipy's lstsq uses, so the result matches scipy bit-for-bit. */
static int savgol_coeffs_into(int64_t wl, int64_t po, int64_t deriv, double delta, double pos, int use_conv, double *out)
{
    if (wl <= 0 || po < 0 || po >= wl) { fn_set_error("savgol_coeffs: require 0 <= polyorder < window_length"); return TSR_EARG; }
    if (deriv < 0) { fn_set_error("savgol_coeffs: deriv must be non-negative"); return TSR_EARG; }
    if (deriv > po) { for (int64_t j = 0; j < wl; j++) out[j] = 0.0; return TSR_OK; }   /* SciPy: zeros(window_length) */
    if (!TSR_LA_FIT("savgol_coeffs", wl, po + 1)) return TSR_EARG;
    if (!sig_alloc_ok(tsr_count_mul(po + 1, wl), sizeof(double), "savgol_coeffs")) return TSR_ENOMEM;
    const int p = (int)po + 1;                                /* rows of A (polynomial terms); cols = wl */
    double fact = 1.0; for (int64_t k = 2; k <= deriv; k++) fact *= (double)k;
    double dp = 1.0; for (int64_t k = 0; k < deriv; k++) dp *= delta;
    double *A = (double *)malloc((size_t)p * (size_t)wl * sizeof(double));
    double *b = (double *)calloc((size_t)wl, sizeof(double)); /* RHS sized max(m,n) = wl */
    double *s = (double *)malloc((size_t)p * sizeof(double));
    if (!A || !b || !s) { free(A); free(b); free(s); return TSR_ENOMEM; }
    for (int r = 0; r < p; r++)
        for (int64_t j = 0; j < wl; j++) {
            double xj = use_conv ? (-pos + (double)(wl - 1 - j)) : (-pos + (double)j);
            A[r * wl + j] = pow(xj, (double)r);
        }
    if (deriv < p) b[deriv] = fact / dp;
    lapack_int rank = 0;
    lapack_int info = LAPACKE_dgelsd(LAPACK_ROW_MAJOR, p, (lapack_int)wl, 1, A, (lapack_int)wl, b, 1, s, -1.0, &rank);
    if (info != 0) { free(A); free(b); free(s); fn_set_error("savgol_coeffs: least-squares solve failed"); return TSR_EARG; }
    for (int64_t j = 0; j < wl; j++) out[j] = b[j];
    free(A); free(b); free(s);
    return TSR_OK;
}

static int64_t win_len(const tsr_arg *args, int nargs, int *err);   /* defined in the windows section below */

/* r_savgol_coeffs(window_length, polyorder, deriv=0, delta=1.0, pos=None, use='conv') */
static int r_savgol_coeffs(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t wl = win_len(args, nargs, &err); if (err) return TSR_EARG;   /* reuse the length parser */
    int64_t po = (nargs > 1 && args[1].kind == 1) ? sig_i64(&args[1]) : 0;
    int64_t deriv = (nargs > 2 && args[2].kind == 1) ? sig_i64(&args[2]) : 0;
    double delta = (nargs > 3 && args[3].kind == 1) ? args[3].num : 1.0;
    int64_t halflen = wl / 2, rem = wl % 2;
    double pos = (nargs > 4 && args[4].kind == 1) ? args[4].num : (rem == 0 ? (double)halflen - 0.5 : (double)halflen);
    int use_conv = 1;
    if (nargs > 5 && args[5].kind == 2 && args[5].str && strcmp(args[5].str, "dot") == 0) use_conv = 0;
    int64_t sh[1] = {wl};
    double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!out) return TSR_ENOMEM;
    return savgol_coeffs_into(wl, po, deriv, delta, pos, use_conv, out);
}

/* boundary index fold for savgol_filter convolution modes (mirror/nearest/wrap); constant -> -1 sentinel */
enum { SG_MIRROR, SG_CONSTANT, SG_NEAREST, SG_WRAP };
static int64_t sg_fold(int64_t p, int64_t n, int mode)
{
    if (n <= 0) return -1;
    if (p >= 0 && p < n) return p;
    switch (mode) {
    case SG_NEAREST: return p < 0 ? 0 : n - 1;
    case SG_WRAP:    { int64_t m = p % n; return m < 0 ? m + n : m; }
    case SG_CONSTANT: return -1;
    default: {                                                /* mirror: (d c b | a b c d), period 2n-2 */
        if (n == 1) return 0;
        int64_t period = 2 * (n - 1);
        int64_t m = p % period; if (m < 0) m += period;
        return m >= n ? period - m : m;
    }
    }
}

/* least-squares polynomial fit (degree po) to wl points (t=0..wl-1, values v), replicating numpy.polyfit
   exactly: descending Vandermonde, per-column L2 scaling, rcond = len*eps, LAPACK dgelsd. Writes ascending
   coefficients a[0..po] (a[m] = coefficient of t**m). For savgol_filter mode='interp' edge handling. */
static int poly_lsfit(int64_t wl, int64_t po, const double *v, double *a)
{
    const int p = (int)po + 1;                                /* columns; rows = wl (overdetermined) */
    double *W = (double *)malloc((size_t)wl * (size_t)p * sizeof(double));
    double *b = (double *)malloc((size_t)wl * sizeof(double)); /* RHS sized max(m,n) = wl */
    double *s = (double *)malloc((size_t)p * sizeof(double));
    double *scale = (double *)malloc((size_t)p * sizeof(double));
    if (!W || !b || !s || !scale) { free(W); free(b); free(s); free(scale); return TSR_ENOMEM; }
    for (int k = 0; k < p; k++) {                             /* descending column k -> power (po-k); scale by its L2 norm */
        double sq = 0.0; for (int64_t t = 0; t < wl; t++) { double e = pow((double)t, (double)(po - k)); sq += e * e; }
        scale[k] = sq > 0.0 ? sqrt(sq) : 1.0;
    }
    for (int64_t t = 0; t < wl; t++) { for (int k = 0; k < p; k++) W[t * p + k] = pow((double)t, (double)(po - k)) / scale[k]; b[t] = v[t]; }
    lapack_int rank = 0;
    lapack_int info = LAPACKE_dgelsd(LAPACK_ROW_MAJOR, (lapack_int)wl, p, 1, W, p, b, 1, s, (double)wl * DBL_EPSILON, &rank);
    if (info == 0) for (int k = 0; k < p; k++) a[po - k] = b[k] / scale[k];   /* descending -> ascending */
    free(W); free(b); free(s); free(scale);
    return info == 0 ? TSR_OK : TSR_EARG;
}

/* evaluate the deriv-th derivative of an ascending-coeff polynomial a[0..po] at t, divided by delta**deriv */
static double poly_deriv_val(const double *a, int64_t po, int64_t deriv, double t, double delta)
{
    double acc = 0.0;
    for (int64_t m = 0; m + deriv <= po; m++) {
        double coef = a[m + deriv];
        for (int64_t q = 0; q < deriv; q++) coef *= (double)(m + deriv - q);   /* (m+deriv)!/m! */
        acc += coef * pow(t, (double)m);
    }
    double dp = 1.0; for (int64_t k = 0; k < deriv; k++) dp *= delta;
    return acc / dp;
}

/* the savgol outputs y[i0..i1) whose window lies inside x: y[i] = 0.0 + coef[0] x[i+half] + coef[1] x[i+half-1] + ...,
   added in that order as the per-output loop adds them, but tap by tap across a block of outputs (vectorizable;
   contraction into FMA off, so the SIMD clones round as the baseline does) */
TSR_CLONES CONV_NOCONTRACT
static void sg_interior(double *restrict y, const double *restrict x, int64_t i0, int64_t i1, int64_t half,
                        const double *restrict coef, int64_t wl)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    for (int64_t b0 = i0; b0 < i1; b0 += 512) {
        const int64_t b1 = b0 + 512 < i1 ? b0 + 512 : i1;
        for (int64_t i = b0; i < b1; i++) y[i] = 0.0;
        for (int64_t k = 0; k < wl; k++) {
            const double c = coef[k];
            const double *restrict xs = x + half - k;
            for (int64_t i = b0; i < b1; i++) y[i] = y[i] + c * xs[i];
        }
    }
}

/* savgol_filter(x, window_length, polyorder, deriv=0, delta=1.0, axis=-1, mode='interp', cval=0.0): 1-D real.
   Interior by convolving with savgol_coeffs; edges by a local polynomial fit when mode='interp'. */
static int r_savgol_filter(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("savgol_filter: x must be a 1-D array"); return TSR_EARG; }
    int64_t wl = (nargs > 1 && args[1].kind == 1) ? sig_i64(&args[1]) : 0;
    int64_t po = (nargs > 2 && args[2].kind == 1) ? sig_i64(&args[2]) : 0;
    int64_t deriv = (nargs > 3 && args[3].kind == 1) ? sig_i64(&args[3]) : 0;
    double delta = (nargs > 4 && args[4].kind == 1) ? args[4].num : 1.0;
    const char *modes = (nargs > 6 && args[6].kind == 2 && args[6].str) ? args[6].str : "interp";
    double cval = (nargs > 7 && args[7].kind == 1) ? args[7].num : 0.0;
    if (wl <= 0 || po < 0 || po >= wl) { fn_set_error("savgol_filter: require 0 <= polyorder < window_length"); return TSR_EARG; }
    int interp = 0, fmode = SG_MIRROR;
    if (strcmp(modes, "interp") == 0) interp = 1;
    else if (strcmp(modes, "mirror") == 0) fmode = SG_MIRROR;
    else if (strcmp(modes, "nearest") == 0) fmode = SG_NEAREST;
    else if (strcmp(modes, "wrap") == 0) fmode = SG_WRAP;
    else if (strcmp(modes, "constant") == 0) fmode = SG_CONSTANT;
    else { fn_set_error("savgol_filter: mode '%s' is not supported", modes); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0];
    if (interp && wl > n) { fn_set_error("savgol_filter: window_length must be <= size of x for mode='interp'"); return TSR_EARG; }
    int64_t tx; double *x = fn_arg_doubles(&args[0], &tx); if (!x) return TSR_ENOMEM;
    double *coef = (double *)malloc((size_t)wl * sizeof(double));
    if (!coef) { fn_free_doubles(x, tx); return TSR_ENOMEM; }
    int rc = savgol_coeffs_into(wl, po, deriv, delta, (wl % 2 == 0 ? (double)(wl / 2) - 0.5 : (double)(wl / 2)), 1, coef);
    if (rc < 0) { fn_free_doubles(x, tx); free(coef); return rc; }
    int64_t sh[1] = {n};
    double *y = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!y) { fn_free_doubles(x, tx); free(coef); return TSR_ENOMEM; }
    const int64_t half = wl / 2;
    /* outputs i with every tap inside x: i + half - (wl - 1) >= 0 and i + half <= n - 1 */
    const int64_t lo = wl - 1 - half, hi = n - half;
    if (lo < hi) sg_interior(y, x, lo, hi, half, coef, wl);
    for (int64_t i = 0; i < n; i++) {
        if (i == lo && lo < hi) { i = hi - 1; continue; }
        double acc = 0.0;
        for (int64_t k = 0; k < wl; k++) {
            int64_t src = i + half - k;
            if (interp) { if (src < 0 || src >= n) { src = -1; } }      /* interp: interior uses 'constant' (edges overwritten) */
            else src = sg_fold(src, n, fmode);
            acc += coef[k] * (src < 0 ? (interp ? 0.0 : cval) : x[src]);
        }
        y[i] = acc;
    }
    if (interp && wl > 1) {
        double *a = (double *)malloc((size_t)(po + 1) * sizeof(double));
        double *v = (double *)malloc((size_t)wl * sizeof(double));
        if (!a || !v) { fn_free_doubles(x, tx); free(coef); free(a); free(v); return TSR_ENOMEM; }
        /* first edge: fit x[0..wl-1], set y[0..half-1] */
        for (int64_t t = 0; t < wl; t++) v[t] = x[t];
        if ((rc = poly_lsfit(wl, po, v, a)) == TSR_OK)
            for (int64_t i = 0; i < half; i++) y[i] = poly_deriv_val(a, po, deriv, (double)i, delta);
        /* last edge: fit x[n-wl..n-1], set y[n-half..n-1] */
        if (rc == TSR_OK) {
            for (int64_t t = 0; t < wl; t++) v[t] = x[n - wl + t];
            if ((rc = poly_lsfit(wl, po, v, a)) == TSR_OK)
                for (int64_t i = n - half; i < n; i++) y[i] = poly_deriv_val(a, po, deriv, (double)(i - (n - wl)), delta);
        }
        free(a); free(v);
        if (rc < 0) { fn_free_doubles(x, tx); free(coef); return rc; }
    }
    fn_free_doubles(x, tx); free(coef);
    return TSR_OK;
}

/* detrend(data, axis=-1, type='linear', bp=0): remove a constant or piecewise-linear least-squares trend
   along one axis (scipy.signal.detrend). Real float64; bp as a scalar or 1-D array of break indices. */
static int r_detrend(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3) { fn_set_error("detrend: data must be an array"); return TSR_EARG; }
    const int32_t nd = args[0].arr.ndim;
    if (nd < 1) { fn_set_error("detrend: data must have at least one dimension"); return TSR_EARG; }
    int64_t ax = (nargs > 1 && args[1].kind == 1) ? sig_i64(&args[1]) : -1;
    if (ax < 0) ax += nd;
    if (ax < 0 || ax >= nd) { fn_set_error("detrend: axis out of range"); return TSR_EARG; }
    int linear = 1;
    if (nargs > 2 && args[2].kind == 2 && args[2].str) {
        if (strcmp(args[2].str, "constant") == 0 || strcmp(args[2].str, "c") == 0) linear = 0;
        else if (!(strcmp(args[2].str, "linear") == 0 || strcmp(args[2].str, "l") == 0)) { fn_set_error("detrend: type must be 'linear' or 'constant'"); return TSR_EARG; }
    }
    const int64_t N = args[0].arr.shape[ax];
    /* break points: 0 and N always; plus a scalar or 1-D array argument */
    int64_t bpbuf[64]; int nbp = 0; bpbuf[nbp++] = 0;
    if (nargs > 3 && args[3].kind == 3 && args[3].arr.ndim >= 1) {
        int64_t tb; double *bv = fn_arg_doubles(&args[3], &tb);
        if (bv) { for (int64_t i = 0; i < tb && nbp < 62; i++) { int64_t b = sig_d2i64(bv[i]); if (b > 0 && b < N) bpbuf[nbp++] = b; } fn_free_doubles(bv, tb); }
    } else if (nargs > 3 && args[3].kind == 1 && args[3].num != 0) {
        int64_t b = sig_i64(&args[3]); if (b > 0 && b < N) bpbuf[nbp++] = b;
    }
    bpbuf[nbp++] = N;
    /* sort/unique the break points */
    for (int i = 1; i < nbp; i++) for (int j = i; j > 0 && bpbuf[j] < bpbuf[j - 1]; j--) { int64_t t = bpbuf[j]; bpbuf[j] = bpbuf[j - 1]; bpbuf[j - 1] = t; }
    int uq = 0; for (int i = 0; i < nbp; i++) if (i == 0 || bpbuf[i] != bpbuf[uq - 1]) bpbuf[uq++] = bpbuf[i]; nbp = uq;

    int64_t tin; double *in = fn_arg_doubles(&args[0], &tin); if (!in) return TSR_ENOMEM;
    double *out = (double *)fn_result_array(&res[0], TSR_F64, nd, args[0].arr.shape);
    if (!out) { fn_free_doubles(in, tin); return TSR_ENOMEM; }
    const int64_t total = tin;
    memcpy(out, in, (size_t)total * sizeof(double));
    /* row-major strides; iterate every lane along `ax` */
    int64_t stride[TSR_MAXDIM], acc = 1;
    for (int32_t d = nd - 1; d >= 0; d--) { stride[d] = acc; acc *= args[0].arr.shape[d]; }
    const int64_t axstr = stride[ax];
    const int64_t nlanes = total / (N > 0 ? N : 1);
    int64_t idx[TSR_MAXDIM]; for (int32_t d = 0; d < nd; d++) idx[d] = 0;
    for (int64_t lane = 0; lane < nlanes; lane++) {
        int64_t base = 0; for (int32_t d = 0; d < nd; d++) if (d != ax) base += idx[d] * stride[d];
        for (int seg = 0; seg + 1 < nbp; seg++) {
            const int64_t s0 = bpbuf[seg], s1 = bpbuf[seg + 1], Np = s1 - s0;
            if (Np <= 0) continue;
            if (!linear) {
                double mean = 0.0; for (int64_t i = 0; i < Np; i++) mean += out[base + (s0 + i) * axstr];
                mean /= (double)Np;
                for (int64_t i = 0; i < Np; i++) out[base + (s0 + i) * axstr] -= mean;
            } else {
                /* least-squares fit of columns [t, 1], t = (i+1)/Np, then subtract (2x2 normal equations) */
                double s_tt = 0, s_t = 0, s_1 = (double)Np, s_ty = 0, s_y = 0;
                for (int64_t i = 0; i < Np; i++) { double t = (double)(i + 1) / (double)Np, yv = out[base + (s0 + i) * axstr]; s_tt += t * t; s_t += t; s_ty += t * yv; s_y += yv; }
                double A[4] = {s_tt, s_t, s_t, s_1}, b[2] = {s_ty, s_y};
                if (gesolve(2, A, b) == 0) for (int64_t i = 0; i < Np; i++) { double t = (double)(i + 1) / (double)Np; out[base + (s0 + i) * axstr] -= b[0] * t + b[1]; }
            }
        }
        for (int32_t d = nd - 1; d >= 0; d--) { if (d == ax) continue; if (++idx[d] < args[0].arr.shape[d]) break; idx[d] = 0; }
    }
    fn_free_doubles(in, tin);
    return TSR_OK;
}

/* ----------------------------------------------------------------- scipy.signal.windows ----- */
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* The window length M (argument 0). Negative M is an error; stored through *err. */
static int64_t win_len(const tsr_arg *args, int nargs, int *err)
{
    *err = 0;
    if (nargs < 1) { *err = 1; return 0; }
    const tsr_arg *a = &args[0];
    int64_t M = (a->kind == 1) ? sig_i64(a) : -1;
    if (M < 0) { fn_set_error("window length M must be a non-negative integer"); *err = 1; }
    /* the window itself (M doubles) must be allocatable; this also keeps M + 1 and M * 8 defined below */
    else if (!tsr_fits((double)M * 8.0)) { fn_set_error("window length M is too large"); *err = 1; }
    return M;
}

/* sym flag (default True) at argument index `idx`. */
static int win_sym(const tsr_arg *args, int nargs, int idx)
{
    if (idx >= nargs) return 1;
    const tsr_arg *a = &args[idx];
    if (a->kind == 0) return 1;                      /* None/omitted -> default True */
    if (a->kind == 4 || a->kind == 1) return a->num != 0;
    return 1;
}

/* Trivial length guard (scipy _len_guards): handles M<=1, returning 1 when it filled the result. */
static int win_guard(int64_t M, tsr_result *res, int *rc)
{
    *rc = TSR_OK;
    if (M > 1) return 0;
    int64_t sh[1] = {M < 0 ? 0 : M};
    double *o = (double *)fn_result_array(res, TSR_F64, 1, sh);
    if (!o) { *rc = TSR_ENOMEM; return 1; }
    if (M == 1) o[0] = 1.0;
    return 1;
}

/* w[i] = sum_k a[k] cos(k * fac_i), fac from -pi..pi over Mext points (scipy windows.general_cosine). */
static int win_cosine_sum(int64_t M, const double *a, int na, int sym, tsr_result *res)
{
    int rc; if (win_guard(M, res, &rc)) return rc;
    int64_t Mext = sym ? M : M + 1;
    double den = (double)(Mext - 1);
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(res, TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    for (int64_t i = 0; i < M; i++) {
        double fac = -M_PI + 2.0 * M_PI * (double)i / den;
        double s = 0.0;
        for (int k = 0; k < na; k++) s += a[k] * cos((double)k * fac);
        w[i] = s;
    }
    return TSR_OK;
}

#define WIN_COSINE(fn, sym_idx, ...)                                                            \
    static int fn(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres) { \
        (void)ctx; (void)nres;                                                                  \
        int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;              \
        static const double a[] = {__VA_ARGS__};                                                \
        return win_cosine_sum(M, a, (int)(sizeof a / sizeof a[0]), win_sym(args, nargs, sym_idx), &res[0]); \
    }

WIN_COSINE(r_win_hann, 1, 0.5, 0.5)
WIN_COSINE(r_win_hamming, 1, 0.54, 0.46)
WIN_COSINE(r_win_blackman, 1, 0.42, 0.5, 0.08)
WIN_COSINE(r_win_blackmanharris, 1, 0.35875, 0.48829, 0.14128, 0.01168)
WIN_COSINE(r_win_nuttall, 1, 0.3635819, 0.4891775, 0.1365995, 0.0106411)
WIN_COSINE(r_win_flattop, 1, 0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368)

/* general_cosine(M, a, sym=True): coefficients supplied as an array argument. */
static int r_win_general_cosine(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    if (nargs < 2 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("general_cosine: a must be a 1-D array of coefficients"); return TSR_EARG; }
    int64_t na; double *a = fn_arg_doubles(&args[1], &na);
    if (!a) return TSR_ENOMEM;
    int rc = win_cosine_sum(M, a, (int)na, win_sym(args, nargs, 2), &res[0]);
    fn_free_doubles(a, na);
    return rc;
}

/* general_hamming(M, alpha, sym=True) = general_cosine(M, [alpha, 1-alpha]). */
static int r_win_general_hamming(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    double alpha = (nargs > 1 && args[1].kind == 1) ? args[1].num : 0.54;
    double a[2] = {alpha, 1.0 - alpha};
    return win_cosine_sum(M, a, 2, win_sym(args, nargs, 2), &res[0]);
}

/* boxcar(M, sym=True): all ones. */
static int r_win_boxcar(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    for (int64_t i = 0; i < M; i++) w[i] = 1.0;
    return TSR_OK;
}

/* triang(M, sym=True). */
static int r_win_triang(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    int64_t Mext = win_sym(args, nargs, 1) ? M : M + 1;
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    int64_t half = (Mext + 1) / 2;
    for (int64_t i = 0; i < M; i++) {
        int64_t k = i < half ? i : Mext - 1 - i;           /* mirror index into the rising half */
        w[i] = (Mext % 2 == 0) ? (2.0 * (double)(k + 1) - 1.0) / (double)Mext
                               : 2.0 * (double)(k + 1) / (double)(Mext + 1);
    }
    return TSR_OK;
}

/* bartlett(M, sym=True): triangular, zero at both ends. */
static int r_win_bartlett(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    int64_t Mext = win_sym(args, nargs, 1) ? M : M + 1;
    double den = (double)(Mext - 1);
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    for (int64_t i = 0; i < M; i++) {
        double x = (double)i;
        w[i] = (x <= den / 2.0) ? 2.0 * x / den : 2.0 - 2.0 * x / den;
    }
    return TSR_OK;
}

/* cosine(M, sym=True): sin(pi/Mext * (i + 0.5)). */
static int r_win_cosine(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    int64_t Mext = win_sym(args, nargs, 1) ? M : M + 1;
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    for (int64_t i = 0; i < M; i++) w[i] = sin(M_PI / (double)Mext * ((double)i + 0.5));
    return TSR_OK;
}

/* lanczos(M, sym=True): sinc(2 i/(Mext-1) - 1). */
static int r_win_lanczos(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    int64_t Mext = win_sym(args, nargs, 1) ? M : M + 1;
    double den = (double)(Mext - 1);
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    for (int64_t i = 0; i < M; i++) {
        double x = 2.0 * (double)i / den - 1.0;
        w[i] = x == 0.0 ? 1.0 : sin(M_PI * x) / (M_PI * x);
    }
    return TSR_OK;
}

/* bohman(M, sym=True). */
static int r_win_bohman(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    int sym = win_sym(args, nargs, 1);
    int64_t Mext = sym ? M : M + 1;
    double den = (double)(Mext - 1);
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    for (int64_t i = 0; i < M; i++) {
        double fac = fabs(-1.0 + 2.0 * (double)i / den);
        w[i] = (1.0 - fac) * cos(M_PI * fac) + 1.0 / M_PI * sin(M_PI * fac);
    }
    w[0] = 0.0;
    if (sym) w[M - 1] = 0.0;                               /* the periodic form drops the trailing zero */
    return TSR_OK;
}

/* barthann(M, sym=True). */
static int r_win_barthann(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    int64_t Mext = win_sym(args, nargs, 1) ? M : M + 1;
    double den = (double)(Mext - 1);
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    for (int64_t i = 0; i < M; i++) {
        double fac = fabs((double)i / den - 0.5);
        w[i] = 0.62 - 0.48 * fac + 0.38 * cos(2.0 * M_PI * fac);
    }
    return TSR_OK;
}

/* parzen(M, sym=True). */
static int r_win_parzen(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    int64_t Mext = win_sym(args, nargs, 1) ? M : M + 1;
    double h = (double)Mext / 2.0;
    double quarter = (double)(Mext - 1) / 4.0;
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    for (int64_t i = 0; i < M; i++) {
        double n = -((double)(Mext - 1)) / 2.0 + (double)i;
        double an = fabs(n), r = an / h;
        w[i] = (an <= quarter) ? 1.0 - 6.0 * r * r + 6.0 * r * r * r : 2.0 * (1.0 - r) * (1.0 - r) * (1.0 - r);
    }
    return TSR_OK;
}

/* scipy.special.i0 (xsf::cyl_bessel_i0), the same routine scipy.signal.windows.kaiser uses. */
extern void tsr_special_i0(const void *ctx, const double *in, double *out);

/* A float argument at index idx (default d when omitted or None). */
static double win_dbl(const tsr_arg *args, int nargs, int idx, double d)
{
    if (idx >= nargs) return d;
    const tsr_arg *a = &args[idx];
    if (a->kind == 0) return d;
    if (a->kind == 1 || a->kind == 4) return a->num;
    return d;
}

/* kaiser(M, beta, sym=True). */
static int r_win_kaiser(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    double beta = win_dbl(args, nargs, 1, 0.0);
    int64_t Mext = win_sym(args, nargs, 2) ? M : M + 1;
    double alpha = (double)(Mext - 1) / 2.0;
    double den; tsr_special_i0(NULL, &beta, &den);
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    for (int64_t i = 0; i < M; i++) {
        double t = ((double)i - alpha) / alpha;
        double arg = beta * sqrt(1.0 - t * t), num;
        tsr_special_i0(NULL, &arg, &num);
        w[i] = num / den;
    }
    return TSR_OK;
}

/* kaiser_bessel_derived(M, beta): KBD from the kaiser window's cumulative sum. Symmetric; M must be even. */
static int r_win_kbd(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    if (M % 2 != 0) { fn_set_error("kaiser_bessel_derived window is only defined for even M"); return TSR_EARG; }
    double beta = win_dbl(args, nargs, 1, 0.0);
    int64_t n = M / 2 + 1;                       /* kaiser(M/2+1, beta), symmetric */
    double alpha = (double)(n - 1) / 2.0;
    double den; tsr_special_i0(NULL, &beta, &den);
    double *cs = (double *)tsr_alloc(n * 8 + 64);
    if (!cs) return TSR_ENOMEM;
    double acc = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double t = alpha == 0.0 ? 0.0 : ((double)i - alpha) / alpha;
        double arg = beta * sqrt(1.0 - t * t), num;
        tsr_special_i0(NULL, &arg, &num);
        acc += num / den;
        cs[i] = acc;
    }
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) { tsr_free(cs, n * 8 + 64); return TSR_ENOMEM; }
    const double last = cs[n - 1];
    for (int64_t j = 0; j < M / 2; j++) {
        double h = sqrt(cs[j] / last);
        w[j] = h;
        w[M - 1 - j] = h;
    }
    tsr_free(cs, n * 8 + 64);
    return TSR_OK;
}

/* dpss(M, NW, Kmax=None, sym=True, norm=None): discrete prolate spheroidal (Slepian) sequences via the
   symmetric tridiagonal eigenvalue formulation (Percival & Walden 1993, pg 379/390). Returns a single taper
   of shape (M,) when Kmax is None, otherwise the first Kmax tapers of shape (Kmax, M). `norm` selects the
   taper normalization: 2 (l2, the default when Kmax is given), 'approximate' (max-norm then the
   M^2/(M^2+NW) even-length correction, the default when Kmax is None), or 'subsample' (max-norm then an
   FFT-subsample-shift correction, here evaluated as a direct DFT sum). */
#define DPSS_FULL_MAX 1024   /* above this many points dpss computes only the Kmax eigenpairs it returns */
static int r_win_dpss(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M0 = win_len(args, nargs, &err); if (err) return TSR_EARG;
    double NW = win_dbl(args, nargs, 1, -1.0);
    int singleton = 1; int64_t Kmax = 1;                 /* Kmax=None -> a single taper */
    if (nargs > 2 && args[2].kind == 1) {
        singleton = 0;
        Kmax = sig_i64(&args[2]);
    }
    int sym = win_sym(args, nargs, 3);
    int norm_l2, norm_subsample = 0;                     /* default: 'approximate' (singleton) else l2 (2) */
    {
        const tsr_arg *a = (nargs > 4) ? &args[4] : NULL;
        if (!a || a->kind == 0) norm_l2 = singleton ? 0 : 1;
        else if (a->kind == 1 || a->kind == 4) norm_l2 = (a->num == 2.0);
        else if (a->kind == 2 && a->str) { norm_l2 = 0; norm_subsample = (strcmp(a->str, "subsample") == 0); }
        else norm_l2 = singleton ? 0 : 1;
    }
    { int rc; if (win_guard(M0, &res[0], &rc)) return rc; }   /* _len_guards: M<=1 -> ones(M) */
    if (Kmax <= 0 || Kmax > M0) { fn_set_error("dpss: Kmax must be greater than 0 and less than M"); return TSR_EARG; }
    if (NW >= (double)M0 / 2.0) { fn_set_error("dpss: NW must be less than M/2."); return TSR_EARG; }
    if (NW <= 0.0) { fn_set_error("dpss: NW must be positive"); return TSR_EARG; }
    int64_t Mc = sym ? M0 : M0 + 1;                      /* _extend: periodic form computes length M+1 */
    double mc = (double)Mc;
    double cw = cos(2.0 * M_PI * NW / mc);
    if (!TSR_LA_FIT("dpss", Mc)) return TSR_EARG;
    /* up to DPSS_FULL_MAX points: every eigenpair (dstev), as before; above it only the Kmax wanted ones
       (dstevx by index, bisection + inverse iteration as SciPy's eigh_tridiagonal(select='i')): the full
       O(Mc^3) solve and its Mc x Mc matrix ran past the fuzzer's timeout at Mc = 4096 */
    const int full = Mc <= DPSS_FULL_MAX;
    /* inverse iteration for Kmax vectors (with reorthogonalisation in clusters) costs up to Kmax * Mc^2 */
    if (!full && (double)Kmax * (double)Mc * (double)Mc > (double)((int64_t)1 << 32)) { fn_set_error("dpss: Kmax * M^2 is too large for this implementation"); return TSR_EARG; }
    if (!sig_alloc_ok(tsr_count_mul(Mc, full ? Mc + Kmax : 2 * Kmax), sizeof(double), "dpss")) return TSR_ENOMEM;   /* z, wins */
    double *d = (double *)malloc((size_t)Mc * sizeof(double));
    double *e = (double *)malloc((size_t)(Mc > 1 ? Mc - 1 : 1) * sizeof(double));
    double *z = (double *)malloc((size_t)Mc * (size_t)(full ? Mc : Kmax) * sizeof(double));
    double *wv = full ? NULL : (double *)malloc((size_t)Mc * sizeof(double));
    lapack_int *ifail = full ? NULL : (lapack_int *)malloc((size_t)Mc * sizeof(lapack_int));
    if (!d || !e || !z || (!full && (!wv || !ifail))) { free(d); free(e); free(z); free(wv); free(ifail); return TSR_ENOMEM; }
    for (int64_t t = 0; t < Mc; t++) { double h = ((double)(Mc - 1 - 2 * t)) / 2.0; d[t] = h * h * cw; }
    for (int64_t t = 1; t < Mc; t++) e[t - 1] = (double)t * (double)(Mc - t) / 2.0;
    lapack_int nfound = (lapack_int)Kmax;
    const lapack_int info = full ? LAPACKE_dstev(LAPACK_ROW_MAJOR, 'V', (lapack_int)Mc, d, e, z, (lapack_int)Mc)
                                 : LAPACKE_dstevx(LAPACK_COL_MAJOR, 'V', 'I', (lapack_int)Mc, d, e, 0.0, 0.0, (lapack_int)(Mc - Kmax + 1),
                                                  (lapack_int)Mc, 0.0, &nfound, wv, z, (lapack_int)Mc, ifail);
    free(wv); free(ifail);
    if (info != 0 || nfound != (lapack_int)Kmax) {
        free(d); free(e); free(z);
        fn_set_error("dpss: tridiagonal eigenvalue computation failed");
        return TSR_EARG;
    }
    /* both return ascending eigenvalues. dstev: eigenvector j is column j of the row-major z (z[i*Mc+j]);
       dstevx: the Kmax largest, vector j at z[j*Mc+i] (column-major). Keep the top Kmax, largest first. */
    double *wins = (double *)malloc((size_t)Kmax * (size_t)Mc * sizeof(double));
    if (!wins) { free(d); free(e); free(z); return TSR_ENOMEM; }
    for (int64_t k = 0; k < Kmax; k++) {
        if (full) { const int64_t col = Mc - 1 - k; for (int64_t i = 0; i < Mc; i++) wins[k * Mc + i] = z[i * Mc + col]; }
        else { const int64_t col = Kmax - 1 - k; for (int64_t i = 0; i < Mc; i++) wins[k * Mc + i] = z[col * Mc + i]; }
    }
    free(d); free(e); free(z);
    double thresh = 1.0 / mc; if (thresh < 1e-7) thresh = 1e-7;
    for (int64_t k = 0; k < Kmax; k++) {
        double *row = &wins[k * Mc];
        if (k % 2 == 0) {                                /* symmetric tapers: positive average */
            double s = 0.0; for (int64_t i = 0; i < Mc; i++) s += row[i];
            if (s < 0.0) for (int64_t i = 0; i < Mc; i++) row[i] = -row[i];
        } else {                                         /* antisymmetric tapers: first lobe positive */
            double first = 0.0;
            for (int64_t i = 0; i < Mc; i++) if (row[i] * row[i] > thresh) { first = row[i]; break; }
            if (first < 0.0) for (int64_t i = 0; i < Mc; i++) row[i] = -row[i];
        }
    }
    if (!norm_l2) {                                      /* l-inf norm + even-length correction */
        double mx = wins[0];
        for (int64_t i = 0; i < Kmax * Mc; i++) if (wins[i] > mx) mx = wins[i];
        for (int64_t i = 0; i < Kmax * Mc; i++) wins[i] /= mx;
        if (Mc % 2 == 0) {
            double correction;
            if (norm_subsample) {
                double total = 0.0;                      /* Re(sum of subsample-shifted rfft of taper 0) */
                for (int64_t n = 0; n < Mc; n++) total += wins[n];
                for (int64_t m = 1; m <= Mc / 2; m++) {
                    double A = 0.0, B = 0.0;
                    for (int64_t n = 0; n < Mc; n++) {
                        double ang = 2.0 * M_PI * (double)m * (double)n / mc;
                        A += wins[n] * cos(ang); B += wins[n] * sin(ang);
                    }
                    double phi = M_PI * (1.0 - 1.0 / mc) * (double)m;
                    total += 2.0 * (A * cos(phi) + B * sin(phi));
                }
                correction = mc / total;
            } else {
                correction = mc * mc / (mc * mc + NW);
            }
            for (int64_t i = 0; i < Kmax * Mc; i++) wins[i] *= correction;
        }
    }
    if (singleton) {                                     /* output, truncating the periodic trailing sample */
        int64_t sh[1] = {M0};
        double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
        if (!out) { free(wins); return TSR_ENOMEM; }
        for (int64_t i = 0; i < M0; i++) out[i] = wins[i];
    } else {
        int64_t sh[2] = {Kmax, M0};
        double *out = (double *)fn_result_array(&res[0], TSR_F64, 2, sh);
        if (!out) { free(wins); return TSR_ENOMEM; }
        for (int64_t k = 0; k < Kmax; k++)
            for (int64_t i = 0; i < M0; i++) out[k * M0 + i] = wins[k * Mc + i];
    }
    free(wins);
    return TSR_OK;
}

/* taylor(M, nbar=4, sll=30, norm=True, sym=True): Taylor window via Fm cosine coefficients. */
static int r_win_taylor(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    int64_t nbar = sig_d2i64(win_dbl(args, nargs, 1, 4.0));
    double sll = win_dbl(args, nargs, 2, 30.0);
    int norm = win_sym(args, nargs, 3);
    int64_t Mext = win_sym(args, nargs, 4) ? M : M + 1;
    if (nbar < 1) { fn_set_error("taylor: nbar must be >= 1"); return TSR_EARG; }
    /* the coefficients cost (nbar-1)^2 steps and the window M*(nbar-1): refuse what would run for minutes */
    if ((double)(nbar - 1) * ((double)(nbar - 1) + (double)M) > (double)((int64_t)1 << 28)) { fn_set_error("taylor: nbar is too large for this implementation"); return TSR_EARG; }
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    const int64_t K = nbar - 1;
    if (K <= 0) { for (int64_t n = 0; n < M; n++) w[n] = 1.0; return TSR_OK; }
    const double B = pow(10.0, sll / 20.0);
    const double A = acosh(B) / M_PI;
    const double s2 = (double)(nbar * nbar) / (A * A + ((double)nbar - 0.5) * ((double)nbar - 0.5));
    double *Fm = (double *)tsr_alloc(K * 8 + 64);
    if (!Fm) return TSR_ENOMEM;
    for (int64_t mi = 0; mi < K; mi++) {
        const double m2 = (double)((mi + 1) * (mi + 1));
        double numer = (mi % 2 == 0) ? 1.0 : -1.0;
        for (int64_t j = 0; j < K; j++) { double maj = (double)(j + 1); numer *= (1.0 - m2 / s2 / (A * A + (maj - 0.5) * (maj - 0.5))); }
        double denom = 2.0;
        for (int64_t j = 0; j < K; j++) if (j != mi) { double maj = (double)(j + 1); denom *= (1.0 - m2 / (maj * maj)); }
        Fm[mi] = numer / denom;
    }
    double scale = 1.0;
    if (norm) {
        const double nc = (double)(Mext - 1) / 2.0; double acc = 0.0;
        for (int64_t mi = 0; mi < K; mi++) acc += Fm[mi] * cos(2.0 * M_PI * (double)(mi + 1) * (nc - (double)Mext / 2.0 + 0.5) / (double)Mext);
        scale = 1.0 / (1.0 + 2.0 * acc);
    }
    for (int64_t n = 0; n < M; n++) {
        double acc = 0.0;
        for (int64_t mi = 0; mi < K; mi++) acc += Fm[mi] * cos(2.0 * M_PI * (double)(mi + 1) * ((double)n - (double)Mext / 2.0 + 0.5) / (double)Mext);
        w[n] = (1.0 + 2.0 * acc) * scale;
    }
    tsr_free(Fm, K * 8 + 64);
    return TSR_OK;
}

/* chebwin(M, at, sym=True): Dolph-Chebyshev window. Re(fft(p)) computed as a direct O(M^2) cosine sum. */
#define CHEBWIN_DIRECT_MAX 4096   /* above this length the frequency samples come from the FFT, not the direct sum */
static int r_win_chebwin(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M0 = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M0, &res[0], &rc)) return rc;
    double at = win_dbl(args, nargs, 1, 100.0);
    int64_t M = win_sym(args, nargs, 2) ? M0 : M0 + 1;
    const double order = (double)M - 1.0;
    const double val = pow(10.0, fabs(at) / 20.0);
    const double beta = cosh(acosh(val) / order);
    double *p = (double *)tsr_alloc(M * 8 + 64);
    if (!p) return TSR_ENOMEM;
    for (int64_t k = 0; k < M; k++) {
        double x = beta * cos(M_PI * (double)k / (double)M);
        if (x > 1.0) p[k] = cosh(order * acosh(x));
        else if (x < -1.0) p[k] = (double)(2 * (M % 2) - 1) * cosh(order * acosh(-x));
        else p[k] = cos(order * acos(x));
    }
    const int64_t n = (M % 2) ? (M + 1) / 2 : M / 2 + 1;
    double *fr = (double *)tsr_alloc(n * 8 + 64);
    double *wv = (double *)tsr_alloc(M * 8 + 64);
    if (!fr || !wv) { tsr_free(p, M * 8 + 64); if (fr) tsr_free(fr, n * 8 + 64); if (wv) tsr_free(wv, M * 8 + 64); return TSR_ENOMEM; }
    if (M <= CHEBWIN_DIRECT_MAX) {
        for (int64_t j = 0; j < n; j++) {
            double acc = 0.0;
            if (M % 2) for (int64_t k = 0; k < M; k++) acc += p[k] * cos(2.0 * M_PI * (double)j * (double)k / (double)M);
            else       for (int64_t k = 0; k < M; k++) acc += p[k] * cos(M_PI * (double)k * (double)(2 * j - 1) / (double)M);
            fr[j] = acc;
        }
    } else {
        /* SciPy's form, Re(fft(p)) (even M: p * exp(i*pi*k/M) first), in O(M log M): the direct cosine sum is
           O(M^2) and ran for minutes on a large M */
        double *zi = (double *)tsr_alloc(M * 16 + 64), *zo = zi ? (double *)tsr_alloc(M * 16 + 64) : NULL;
        if (!zi || !zo) { if (zi) tsr_free(zi, M * 16 + 64); tsr_free(p, M * 8 + 64); tsr_free(fr, n * 8 + 64); tsr_free(wv, M * 8 + 64); return TSR_ENOMEM; }
        for (int64_t k = 0; k < M; k++) {
            if (M % 2) { zi[2 * k] = p[k]; zi[2 * k + 1] = 0.0; }
            else { const double ang = M_PI * (double)k / (double)M; zi[2 * k] = p[k] * cos(ang); zi[2 * k + 1] = p[k] * sin(ang); }
        }
        const int frc = tsr_fft(M, 1, 0, zi, zo);
        for (int64_t j = 0; j < n; j++) fr[j] = zo[2 * j];
        tsr_free(zi, M * 16 + 64); tsr_free(zo, M * 16 + 64);
        if (frc != 0) { tsr_free(p, M * 8 + 64); tsr_free(fr, n * 8 + 64); tsr_free(wv, M * 8 + 64); return TSR_ENOMEM; }
    }
    if (M % 2) {
        for (int64_t i = 0; i < n - 1; i++) wv[i] = fr[n - 1 - i];
        for (int64_t j = 0; j < n; j++) wv[n - 1 + j] = fr[j];
    } else {
        for (int64_t i = 0; i < n - 1; i++) wv[i] = fr[n - 1 - i];
        for (int64_t j = 0; j < n - 1; j++) wv[n - 1 + j] = fr[1 + j];
    }
    double mx = wv[0];
    for (int64_t i = 1; i < M; i++) if (wv[i] > mx) mx = wv[i];
    int64_t sh[1] = {M0};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (w) for (int64_t i = 0; i < M0; i++) w[i] = wv[i] / mx;
    tsr_free(p, M * 8 + 64); tsr_free(fr, n * 8 + 64); tsr_free(wv, M * 8 + 64);
    return w ? TSR_OK : TSR_ENOMEM;
}

/* gaussian(M, std, sym=True). */
static int r_win_gaussian(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    double std = win_dbl(args, nargs, 1, 1.0);
    int64_t Mext = win_sym(args, nargs, 2) ? M : M + 1;
    double c = (double)(Mext - 1) / 2.0;
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    for (int64_t i = 0; i < M; i++) {
        double n = (double)i - c;
        w[i] = exp(-(n * n) / (2.0 * std * std));
    }
    return TSR_OK;
}

/* general_gaussian(M, p, sig, sym=True). */
static int r_win_general_gaussian(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    double p = win_dbl(args, nargs, 1, 1.0), sig = win_dbl(args, nargs, 2, 1.0);
    int64_t Mext = win_sym(args, nargs, 3) ? M : M + 1;
    double c = (double)(Mext - 1) / 2.0;
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    for (int64_t i = 0; i < M; i++)
        w[i] = exp(-0.5 * pow(fabs(((double)i - c) / sig), 2.0 * p));
    return TSR_OK;
}

/* exponential(M, center=None, tau=1.0, sym=True). */
static int r_win_exponential(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    int sym = win_sym(args, nargs, 3);
    int64_t Mext = sym ? M : M + 1;
    int center_given = nargs > 1 && args[1].kind != 0;
    double center = center_given ? win_dbl(args, nargs, 1, 0.0) : (double)(Mext - 1) / 2.0;
    double tau = win_dbl(args, nargs, 2, 1.0);
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    for (int64_t i = 0; i < M; i++) w[i] = exp(-fabs((double)i - center) / tau);
    return TSR_OK;
}

/* tukey(M, alpha=0.5, sym=True): tapered cosine. */
static int r_win_tukey(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int err; int64_t M = win_len(args, nargs, &err); if (err) return TSR_EARG;
    int rc; if (win_guard(M, &res[0], &rc)) return rc;
    double alpha = win_dbl(args, nargs, 1, 0.5);
    int sym = win_sym(args, nargs, 2);
    int64_t Mext = sym ? M : M + 1;
    if (alpha != alpha) { fn_set_error("tukey: cannot convert float NaN to integer"); return TSR_EARG; }   /* SciPy: int(floor(nan)) */
    /* alpha >= 1 is the Hann window, which allocates its own result: decide before allocating this one */
    if (alpha >= 1.0) { static const double a[] = {0.5, 0.5}; return win_cosine_sum(M, a, 2, sym, &res[0]); }
    int64_t sh[1] = {M};
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, sh);
    if (!w) return TSR_ENOMEM;
    if (alpha <= 0.0) { for (int64_t i = 0; i < M; i++) w[i] = 1.0; return TSR_OK; }
    double den = (double)(Mext - 1);
    int64_t width = sig_d2i64(alpha * den / 2.0);          /* floor (alpha is in (0, 1) here: in range) */
    for (int64_t i = 0; i < M; i++) {
        if (i <= width)
            w[i] = 0.5 * (1.0 + cos(M_PI * (-1.0 + 2.0 * (double)i / (alpha * den))));
        else if (i >= Mext - width - 1)
            w[i] = 0.5 * (1.0 + cos(M_PI * (-2.0 / alpha + 1.0 + 2.0 * (double)i / (alpha * den))));
        else
            w[i] = 1.0;
    }
    return TSR_OK;
}

/* ---- waveform generators (scipy.signal) ---- */

/* square(t, duty=0.5): +1 where (t mod 2pi) < duty*2pi, else -1; NaN if duty is outside [0, 1]. */
static int r_square(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3) { fn_set_error("square: t must be an array"); return TSR_EARG; }
    int64_t n; double *t = fn_arg_doubles(&args[0], &n); if (!t) return TSR_ENOMEM;
    const double duty = (nargs > 1 && args[1].kind == 1) ? args[1].num : 0.5;
    double *y = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n});
    int rc = TSR_OK;
    if (!y) rc = TSR_ENOMEM;
    else {
        const double tp = 2.0 * M_PI;
        const int bad = (duty > 1.0 || duty < 0.0);
        for (int64_t i = 0; i < n; i++) {
            if (bad) { y[i] = FN_NAN; continue; }
            double tm = fmod(t[i], tp); if (tm < 0.0) tm += tp;
            y[i] = (tm < duty * tp) ? 1.0 : -1.0;
        }
    }
    fn_free_doubles(t, n);
    return rc;
}

/* sawtooth(t, width=1): rising ramp over [0, width*2pi) then falling; NaN if width outside [0, 1]. */
static int r_sawtooth(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3) { fn_set_error("sawtooth: t must be an array"); return TSR_EARG; }
    int64_t n; double *t = fn_arg_doubles(&args[0], &n); if (!t) return TSR_ENOMEM;
    const double w = (nargs > 1 && args[1].kind == 1) ? args[1].num : 1.0;
    double *y = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n});
    int rc = TSR_OK;
    if (!y) rc = TSR_ENOMEM;
    else {
        const double tp = 2.0 * M_PI;
        const int bad = (w > 1.0 || w < 0.0);
        for (int64_t i = 0; i < n; i++) {
            if (bad) { y[i] = FN_NAN; continue; }
            double tm = fmod(t[i], tp); if (tm < 0.0) tm += tp;
            y[i] = (tm < w * tp) ? (tm / (M_PI * w) - 1.0) : ((M_PI * (w + 1.0) - tm) / (M_PI * (1.0 - w)));
        }
    }
    fn_free_doubles(t, n);
    return rc;
}

/* chirp(t, f0, t1, f1, method='linear', phi=0, vertex_zero=True): cos(phase(t) + pi*phi/180). */
static int r_chirp(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3) { fn_set_error("chirp: t must be an array"); return TSR_EARG; }
    int64_t n; double *t = fn_arg_doubles(&args[0], &n); if (!t) return TSR_ENOMEM;
    const double f0 = args[1].num, t1 = args[2].num, f1 = args[3].num;
    const char *method = (nargs > 4 && args[4].kind == 2 && args[4].str) ? args[4].str : "linear";
    const double phi = (nargs > 5 && args[5].kind == 1) ? args[5].num : 0.0;
    const int vertex_zero = !(nargs > 6 && (args[6].kind == 4 || args[6].kind == 1) && args[6].num == 0.0);
    int meth = 0;                                            /* 0 linear, 1 quadratic, 2 log, 3 hyperbolic */
    if (!strcmp(method, "quadratic") || !strcmp(method, "quad") || !strcmp(method, "q")) meth = 1;
    else if (!strcmp(method, "logarithmic") || !strcmp(method, "log") || !strcmp(method, "lo")) meth = 2;
    else if (!strcmp(method, "hyperbolic") || !strcmp(method, "hyp")) meth = 3;
    else if (strcmp(method, "linear") && strcmp(method, "lin") && strcmp(method, "li")) { fn_free_doubles(t, n); fn_set_error("chirp: unknown method"); return TSR_EARG; }
    if ((meth == 2 && f0 * f1 <= 0.0) || (meth == 3 && (f0 == 0.0 || f1 == 0.0))) { fn_free_doubles(t, n); fn_set_error("chirp: f0, f1 invalid for this method"); return TSR_EARG; }
    double *y = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n});
    int rc = TSR_OK;
    if (!y) rc = TSR_ENOMEM;
    else {
        const double phioff = M_PI * phi / 180.0;
        const double beta_l = (f1 - f0) / t1, beta_q = (f1 - f0) / (t1 * t1);
        const double sing = (meth == 3 && f0 != f1) ? -f1 * t1 / (f0 - f1) : 0.0;
        const double beta_log = (meth == 2 && f0 != f1) ? t1 / log(f1 / f0) : 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double x = t[i]; double ph;
            if (meth == 0) ph = 2.0 * M_PI * (f0 * x + 0.5 * beta_l * x * x);
            else if (meth == 1) ph = vertex_zero ? 2.0 * M_PI * (f0 * x + beta_q * x * x * x / 3.0)
                                                  : 2.0 * M_PI * (f1 * x + beta_q * ((t1 - x) * (t1 - x) * (t1 - x) - t1 * t1 * t1) / 3.0);
            else if (meth == 2) ph = (f0 == f1) ? 2.0 * M_PI * f0 * x : 2.0 * M_PI * beta_log * f0 * (pow(f1 / f0, x / t1) - 1.0);
            else ph = (f0 == f1) ? 2.0 * M_PI * f0 * x : 2.0 * M_PI * (-sing * f0) * log(fabs(1.0 - x / sing));
            y[i] = cos(ph + phioff);
        }
    }
    fn_free_doubles(t, n);
    return rc;
}

/* gausspulse(t, fc=1000, bw=0.5, bwr=-6): the real (in-phase) Gaussian-modulated sinusoid (default outputs). */
static int r_gausspulse(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3) { fn_set_error("gausspulse: t must be an array (string 'cutoff' is not supported)"); return TSR_EARG; }
    int64_t n; double *t = fn_arg_doubles(&args[0], &n); if (!t) return TSR_ENOMEM;
    const double fc = (nargs > 1 && args[1].kind == 1) ? args[1].num : 1000.0;
    const double bw = (nargs > 2 && args[2].kind == 1) ? args[2].num : 0.5;
    const double bwr = (nargs > 3 && args[3].kind == 1) ? args[3].num : -6.0;
    int rc = TSR_OK;
    if (fc < 0.0 || bw <= 0.0 || bwr >= 0.0) { fn_free_doubles(t, n); fn_set_error("gausspulse: need fc>=0, bw>0, bwr<0"); return TSR_EARG; }
    const double ref = pow(10.0, bwr / 20.0);
    const double a = -(M_PI * fc * bw) * (M_PI * fc * bw) / (4.0 * log(ref));
    double *y = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n});
    if (!y) rc = TSR_ENOMEM;
    else for (int64_t i = 0; i < n; i++) y[i] = exp(-a * t[i] * t[i]) * cos(2.0 * M_PI * fc * t[i]);
    fn_free_doubles(t, n);
    return rc;
}

/* unit_impulse(shape, idx=None): a length-`shape` array of zeros with a 1 at idx (int, or 'mid'; default 0). */
static int r_unit_impulse(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 1) { fn_set_error("unit_impulse: shape must be an integer length"); return TSR_EARG; }
    const int64_t n = sig_i64(&args[0]);
    if (n < 0) { fn_set_error("unit_impulse: shape must be non-negative"); return TSR_EARG; }
    int64_t idx = 0;
    if (nargs > 1) {
        if (args[1].kind == 2 && args[1].str && !strcmp(args[1].str, "mid")) idx = n / 2;
        else if (args[1].kind == 1) { idx = sig_i64(&args[1]); if (idx < 0) idx += n; }   /* numpy negative indexing */
    }
    double *y = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n});
    if (!y) return TSR_ENOMEM;
    for (int64_t i = 0; i < n; i++) y[i] = 0.0;
    if (idx >= 0 && idx < n) y[idx] = 1.0;
    return TSR_OK;
}

/* ---- transfer-function / zpk / sos conversions (scipy.signal) ---- */

static int cmp_double_sig(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* win[0..m) ascending for the order filters: a stable insertion sort when the window is small and holds no NaN (the
   order qsort with cmp_double_sig gives, without a call per comparison), else qsort as before (a NaN compares equal
   to everything, so its place is the sort's own) */
static void sig_sort_window(double *win, int64_t m)
{
    int nan = 0;
    if (m <= 64) for (int64_t i = 0; i < m; i++) nan |= win[i] != win[i];
    if (m > 64 || nan) { qsort(win, (size_t)m, sizeof(double), cmp_double_sig); return; }
    for (int64_t i = 1; i < m; i++) {
        const double v = win[i];
        int64_t j = i;
        while (j > 0 && win[j - 1] > v) { win[j] = win[j - 1]; j--; }
        win[j] = v;
    }
}

static int sig_cplx_cmp(const void *a, const void *b)
{
    const double *x = (const double *)a, *y = (const double *)b;
    if (x[0] < y[0]) return -1;
    if (x[0] > y[0]) return 1;
    if (x[1] < y[1]) return -1;
    if (x[1] > y[1]) return 1;
    return 0;
}

/* Roots of a real polynomial p (highest-degree first, length m) as a malloc'd interleaved-complex buffer sorted
   by (re, im); *nz gets the count (0 for a constant, -1 on failure). Companion-matrix eigenvalues, as numpy.roots. */
static double *sig_polyroots(const double *p, int64_t m, int64_t *nz)
{
    int64_t s = 0; while (s < m && p[s] == 0.0) s++;         /* strip leading zeros */
    const int64_t n = (m - s) - 1;
    if (n <= 0) { *nz = 0; return NULL; }
    if (!sig_alloc_ok(tsr_count_mul(n, n), sizeof(double), "roots")) { *nz = -1; return NULL; }   /* the n x n companion */
    double *comp = (double *)calloc((size_t)(n * n), sizeof(double));
    double *wr = (double *)malloc(sizeof(double) * (size_t)n), *wi = (double *)malloc(sizeof(double) * (size_t)n);
    double *pairs = (double *)malloc(sizeof(double) * (size_t)(2 * n));
    if (!comp || !wr || !wi || !pairs) { free(comp); free(wr); free(wi); free(pairs); *nz = -1; return NULL; }
    const double p0 = p[s];
    for (int64_t j = 0; j < n; j++) comp[j] = -p[s + 1 + j] / p0;
    for (int64_t i = 1; i < n; i++) comp[i * n + (i - 1)] = 1.0;
    /* ldvl/ldvr = max(1,n): LAPACKE < 3.11 row-major rejects ld < n even when the job is N */
    lapack_int info = !fn_all_finite(comp, (int64_t)(n) * (n)) ? -5 : LAPACKE_dgeev(LAPACK_ROW_MAJOR, 'N', 'N', (lapack_int)n, comp, (lapack_int)n, wr, wi, NULL, (lapack_int)(n > 0 ? n : 1), NULL, (lapack_int)(n > 0 ? n : 1));
    free(comp);
    if (info != 0) { free(wr); free(wi); free(pairs); *nz = -1; return NULL; }
    for (int64_t i = 0; i < n; i++) { pairs[2 * i] = wr[i]; pairs[2 * i + 1] = wi[i]; }
    free(wr); free(wi);
    qsort(pairs, (size_t)n, 2 * sizeof(double), sig_cplx_cmp);
    *nz = n;
    return pairs;
}

/* normalize(b, a) for 1-D b, a: trim a's leading exact zeros (keep >=1), scale both by a[0], then trim b's
   leading entries with |.| <= 1e-14 (keep >=1). Writes b2/a2 into freshly malloc'd buffers; returns 0/-1. */
static int sig_normalize(const double *b, int64_t nb, const double *a, int64_t na,
                         double **b2, int64_t *nb2, double **a2, int64_t *na2)
{
    if (na < 1 || nb < 1) return -1;                      /* empty b or a: nothing to normalize by */
    int64_t as = 0; while (as < na - 1 && a[as] == 0.0) as++;
    const double a0 = a[as];
    if (a0 == 0.0) return -1;
    const int64_t alen = na - as;
    double *bn = (double *)malloc(sizeof(double) * (size_t)(nb > 0 ? nb : 1));
    double *an = (double *)malloc(sizeof(double) * (size_t)alen);
    if (!bn || !an) { free(bn); free(an); return -1; }
    for (int64_t i = 0; i < nb; i++) bn[i] = b[i] / a0;
    for (int64_t i = 0; i < alen; i++) an[i] = a[as + i] / a0;
    int64_t bs = 0; while (bs < nb - 1 && fabs(bn[bs]) <= 1e-14) bs++;
    const int64_t blen = nb - bs;
    double *bt = (double *)malloc(sizeof(double) * (size_t)(blen > 0 ? blen : 1));
    if (!bt) { free(bn); free(an); return -1; }
    for (int64_t i = 0; i < blen; i++) bt[i] = bn[bs + i];
    free(bn);
    *b2 = bt; *nb2 = blen; *a2 = an; *na2 = alen;
    return 0;
}

/* normalize(b, a): return the normalized (b, a) of a transfer function (scipy.signal.normalize; 1-D). */
static int r_signal_normalize(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 3 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("normalize: b and a must be arrays (a 1-D)"); return TSR_EARG; }
    int64_t nb, na; double *b = fn_arg_doubles(&args[0], &nb); if (!b) return TSR_ENOMEM;
    double *a = fn_arg_doubles(&args[1], &na); if (!a) { fn_free_doubles(b, nb); return TSR_ENOMEM; }
    if (nb < 1 || na < 1) { fn_free_doubles(b, nb); fn_free_doubles(a, na); fn_set_error("normalize: b and a must be non-empty"); return TSR_EARG; }
    double *b2 = NULL, *a2 = NULL; int64_t nb2 = 0, na2 = 0;
    int rc = TSR_OK;
    if (sig_normalize(b, nb, a, na, &b2, &nb2, &a2, &na2) != 0) { fn_set_error("normalize: denominator has no nonzero element"); rc = TSR_EARG; }
    else {
        double *ob = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nb2});
        double *oa = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){na2});
        if (!ob || !oa) rc = TSR_ENOMEM; else { memcpy(ob, b2, sizeof(double) * (size_t)nb2); memcpy(oa, a2, sizeof(double) * (size_t)na2); }
    }
    free(b2); free(a2);
    fn_free_doubles(b, nb); fn_free_doubles(a, na);
    return rc;
}

/* zeros, poles and gain of a transfer function (num b, den a), emitting (z, p, k). Shared by tf2zpk and ss2zpk. */
static int sig_tf2zpk_emit(const double *b, int64_t nb, const double *a, int64_t na, tsr_result *res)
{
    double *b2 = NULL, *a2 = NULL; int64_t nb2 = 0, na2 = 0;
    int rc = TSR_OK;
    if (sig_normalize(b, nb, a, na, &b2, &nb2, &a2, &na2) != 0) { fn_set_error("tf2zpk: normalize failed"); return TSR_EARG; }
    const double k = b2[0];
    for (int64_t i = 0; i < nb2; i++) b2[i] /= k;            /* monic numerator for roots */
    int64_t nz = 0, npz = 0;
    double *z = sig_polyroots(b2, nb2, &nz);
    double *p = sig_polyroots(a2, na2, &npz);
    if (nz < 0 || npz < 0) { fn_set_error("tf2zpk: root solve failed"); rc = TSR_EARG; }
    else {
        double *oz = (double *)fn_result_array(&res[0], TSR_C128, 1, (int64_t[]){nz});
        double *op = (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){npz});
        if (!oz || !op) rc = TSR_ENOMEM;
        else { if (nz) memcpy(oz, z, sizeof(double) * (size_t)(2 * nz)); if (npz) memcpy(op, p, sizeof(double) * (size_t)(2 * npz)); fn_result_num(&res[2], k); }
    }
    free(z); free(p); free(b2); free(a2);
    return rc;
}

/* tf2zpk(b, a): zeros, poles and gain of a transfer function (scipy.signal.tf2zpk). Roots sorted by (re, im). */
static int r_tf2zpk(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 3 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("tf2zpk: b and a must be arrays (a 1-D)"); return TSR_EARG; }
    int64_t nb, na; double *b = fn_arg_doubles(&args[0], &nb); if (!b) return TSR_ENOMEM;
    double *a = fn_arg_doubles(&args[1], &na); if (!a) { fn_free_doubles(b, nb); return TSR_ENOMEM; }
    if (nb < 1 || na < 1) { fn_free_doubles(b, nb); fn_free_doubles(a, na); fn_set_error("tf2zpk: b and a must be non-empty"); return TSR_EARG; }
    int rc = sig_tf2zpk_emit(b, nb, a, na, res);
    fn_free_doubles(b, nb); fn_free_doubles(a, na);
    return rc;
}

/* sos2zpk(sos): zeros, poles and gain of a second-order-sections cascade (scipy.signal.sos2zpk). Each section's
   roots are found via tf2zpk; z and p (length 2*n_sections, with zero padding where a section is lower order)
   are returned sorted by (re, im) -- a zpk set is order-free, and the fixtures sort the same way. */
static int r_sos2zpk(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 3 || args[0].arr.ndim != 2 || args[0].arr.shape[1] != 6) { fn_set_error("sos2zpk: sos must be an (n, 6) array"); return TSR_EARG; }
    const int64_t nsec = args[0].arr.shape[0];
    int64_t ns; double *sos = fn_arg_doubles(&args[0], &ns); if (!sos) return TSR_ENOMEM;
    const int64_t nn = 2 * nsec;
    double *z = (double *)calloc((size_t)(2 * (nn ? nn : 1)), sizeof(double));
    double *p = (double *)calloc((size_t)(2 * (nn ? nn : 1)), sizeof(double));
    if (!z || !p) { free(z); free(p); fn_free_doubles(sos, ns); return TSR_ENOMEM; }
    int rc = TSR_OK;
    double k = 1.0;
    for (int64_t s = 0; s < nsec && rc == TSR_OK; s++) {
        const double *sb = sos + s * 6, *sa = sos + s * 6 + 3;
        double *bn = NULL, *an = NULL; int64_t nbn = 0, nan = 0;
        if (sig_normalize(sb, 3, sa, 3, &bn, &nbn, &an, &nan) != 0) { rc = TSR_EARG; fn_set_error("sos2zpk: a section's a is zero"); break; }
        const double ks = bn[0];
        for (int64_t i = 0; i < nbn; i++) bn[i] /= (ks != 0.0 ? ks : 1.0);
        int64_t nz = 0, np_ = 0;
        double *zr = sig_polyroots(bn, nbn, &nz), *pr = sig_polyroots(an, nan, &np_);
        if (nz < 0 || np_ < 0) { rc = TSR_EARG; fn_set_error("sos2zpk: root solve failed"); }
        else {
            for (int64_t i = 0; i < nz && i < 2; i++) { z[2 * (2 * s + i)] = zr[2 * i]; z[2 * (2 * s + i) + 1] = zr[2 * i + 1]; }
            for (int64_t i = 0; i < np_ && i < 2; i++) { p[2 * (2 * s + i)] = pr[2 * i]; p[2 * (2 * s + i) + 1] = pr[2 * i + 1]; }
            k *= ks;
        }
        free(zr); free(pr); free(bn); free(an);
    }
    if (rc == TSR_OK) {
        qsort(z, (size_t)(nn ? nn : 1), 2 * sizeof(double), sig_cplx_cmp);
        qsort(p, (size_t)(nn ? nn : 1), 2 * sizeof(double), sig_cplx_cmp);
        double *oz = (double *)fn_result_array(&res[0], TSR_C128, 1, (int64_t[]){nn});
        double *op = (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){nn});
        if (!oz || !op) rc = TSR_ENOMEM;
        else { memcpy(oz, z, sizeof(double) * (size_t)(2 * nn)); memcpy(op, p, sizeof(double) * (size_t)(2 * nn)); fn_result_num(&res[2], k); }
    }
    free(z); free(p); fn_free_doubles(sos, ns);
    return rc;
}

/* sos2tf(sos): transfer function (b, a) of a second-order-sections cascade (scipy.signal.sos2tf). */
static int r_sos2tf(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 3 || args[0].arr.ndim != 2 || args[0].arr.shape[1] != 6) { fn_set_error("sos2tf: sos must be an (n, 6) array"); return TSR_EARG; }
    const int64_t nsec = args[0].arr.shape[0];
    int64_t ns; double *sos = fn_arg_doubles(&args[0], &ns); if (!sos) return TSR_ENOMEM;
    const int64_t len = 2 * nsec + 1;
    double *b = (double *)calloc((size_t)len, sizeof(double));
    double *a = (double *)calloc((size_t)len, sizeof(double));
    double *tb = (double *)calloc((size_t)len, sizeof(double));
    double *ta = (double *)calloc((size_t)len, sizeof(double));
    int rc = TSR_OK;
    if (!b || !a || !tb || !ta) rc = TSR_ENOMEM;
    else {
        b[0] = 1.0; a[0] = 1.0; int64_t blen = 1, alen = 1;  /* current polynomial lengths */
        for (int64_t sct = 0; sct < nsec; sct++) {
            const double *sb = sos + sct * 6, *sa = sos + sct * 6 + 3;
            for (int64_t i = 0; i < blen + 2; i++) tb[i] = 0.0;
            for (int64_t i = 0; i < alen + 2; i++) ta[i] = 0.0;
            for (int64_t i = 0; i < blen; i++) for (int64_t j = 0; j < 3; j++) tb[i + j] += b[i] * sb[j];
            for (int64_t i = 0; i < alen; i++) for (int64_t j = 0; j < 3; j++) ta[i + j] += a[i] * sa[j];
            blen += 2; alen += 2;
            memcpy(b, tb, sizeof(double) * (size_t)blen);
            memcpy(a, ta, sizeof(double) * (size_t)alen);
        }
        double *ob = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){len});
        double *oa = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){len});
        if (!ob || !oa) rc = TSR_ENOMEM; else { memcpy(ob, b, sizeof(double) * (size_t)len); memcpy(oa, a, sizeof(double) * (size_t)len); }
    }
    free(b); free(a); free(tb); free(ta);
    fn_free_doubles(sos, ns);
    return rc;
}

/* ---- state-space <-> transfer function (scipy.signal) ---- */

/* Characteristic polynomial of an n*n row-major matrix, matching numpy.poly(A): eigenvalues via dgeev, then
   the monic polynomial prod(x - lambda_i) formed by complex convolution, real part kept. out has length n+1.
   Returns 0 on success, -1 on allocation/LAPACK failure. */
static int ss_charpoly(const double *M, int64_t n, double *out)
{
    out[0] = 1.0;
    if (n == 0) return 0;
    double *a = (double *)malloc(sizeof(double) * (size_t)(n * n));
    double *wr = (double *)malloc(sizeof(double) * (size_t)n);
    double *wi = (double *)malloc(sizeof(double) * (size_t)n);
    double *cr = (double *)calloc((size_t)(n + 1), sizeof(double));
    double *ci = (double *)calloc((size_t)(n + 1), sizeof(double));
    if (!a || !wr || !wi || !cr || !ci) { free(a); free(wr); free(wi); free(cr); free(ci); return -1; }
    memcpy(a, M, sizeof(double) * (size_t)(n * n));
    /* ldvl/ldvr = max(1,n): LAPACKE < 3.11 row-major rejects ld < n even when the job is N */
    lapack_int info = !fn_all_finite(a, (int64_t)(n) * (n)) ? -5 : LAPACKE_dgeev(LAPACK_ROW_MAJOR, 'N', 'N', (lapack_int)n, a, (lapack_int)n, wr, wi, NULL, (lapack_int)(n > 0 ? n : 1), NULL, (lapack_int)(n > 0 ? n : 1));
    free(a);
    if (info != 0) { free(wr); free(wi); free(cr); free(ci); return -1; }
    cr[0] = 1.0; ci[0] = 0.0;
    int64_t L = 1;                                            /* current coefficient count */
    for (int64_t i = 0; i < n; i++) {
        const double zr = wr[i], zi = wi[i];
        cr[L] = 0.0; ci[L] = 0.0;
        for (int64_t k = L; k >= 1; k--) {                    /* c[k] = c[k] - z*c[k-1], high->low */
            const double pr = cr[k - 1], pi = ci[k - 1];
            cr[k] -= zr * pr - zi * pi;
            ci[k] -= zr * pi + zi * pr;
        }
        L++;
    }
    for (int64_t k = 0; k <= n; k++) out[k] = cr[k];          /* conjugate-symmetric roots -> real */
    free(wr); free(wi); free(cr); free(ci);
    return 0;
}

/* Controller-canonical (A, B, C, D) from a SISO transfer function (num, den), emitting the four results.
   Shared by tf2ss and zpk2ss. */
static int sig_tf2ss_emit(const double *num, int64_t nb, const double *den, int64_t na, tsr_result *res)
{
    double *b2 = NULL, *a2 = NULL; int64_t M = 0, K = 0;
    int rc = TSR_OK;
    if (sig_normalize(num, nb, den, na, &b2, &M, &a2, &K) != 0) { fn_set_error("tf2ss: normalize failed"); return TSR_EARG; }
    if (M > K) { free(b2); free(a2); fn_set_error("tf2ss: improper transfer function (num longer than den)"); return TSR_EARG; }
    double *np_ = (double *)calloc((size_t)(K > 0 ? K : 1), sizeof(double));
    if (!np_) { free(b2); free(a2); return TSR_ENOMEM; }
    for (int64_t i = 0; i < M; i++) np_[K - M + i] = b2[i];
    const double D0 = np_[0];
    if (K <= 1) {                                             /* null / gain-only system */
        double *A = (double *)fn_result_array(&res[0], TSR_F64, 2, (int64_t[]){1, 1});
        double *B = (double *)fn_result_array(&res[1], TSR_F64, 2, (int64_t[]){1, 1});
        double *C = (double *)fn_result_array(&res[2], TSR_F64, 2, (int64_t[]){1, 1});
        double *D = (double *)fn_result_array(&res[3], TSR_F64, 2, (int64_t[]){1, 1});
        if (!A || !B || !C || !D) rc = TSR_ENOMEM;
        else { A[0] = 0.0; B[0] = 0.0; C[0] = 0.0; D[0] = D0; }
    } else {
        const int64_t m = K - 1;                              /* number of states */
        double *A = (double *)fn_result_array(&res[0], TSR_F64, 2, (int64_t[]){m, m});
        double *B = (double *)fn_result_array(&res[1], TSR_F64, 2, (int64_t[]){m, 1});
        double *C = (double *)fn_result_array(&res[2], TSR_F64, 2, (int64_t[]){1, m});
        double *D = (double *)fn_result_array(&res[3], TSR_F64, 2, (int64_t[]){1, 1});
        if (!A || !B || !C || !D) rc = TSR_ENOMEM;
        else {
            for (int64_t j = 0; j < m; j++) A[j] = -a2[1 + j];          /* row 0 = -den[1:] */
            for (int64_t r = 1; r < m; r++) for (int64_t c = 0; c < m; c++) A[r * m + c] = (c == r - 1) ? 1.0 : 0.0;
            B[0] = 1.0; for (int64_t r = 1; r < m; r++) B[r] = 0.0;
            for (int64_t j = 0; j < m; j++) C[j] = np_[1 + j] - np_[0] * a2[1 + j];
            D[0] = D0;
        }
    }
    free(np_); free(b2); free(a2);
    return rc;
}

/* tf2ss(num, den): controller-canonical state-space (A, B, C, D) of a SISO transfer function
   (scipy.signal.tf2ss; 1-D num/den). */
static int r_tf2ss(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 3 || args[1].kind != 3 || args[0].arr.ndim != 1 || args[1].arr.ndim != 1) {
        fn_set_error("tf2ss: num and den must be 1-D arrays"); return TSR_EARG; }
    int64_t nb, na; double *num = fn_arg_doubles(&args[0], &nb); if (!num) return TSR_ENOMEM;
    double *den = fn_arg_doubles(&args[1], &na); if (!den) { fn_free_doubles(num, nb); return TSR_ENOMEM; }
    int rc = sig_tf2ss_emit(num, nb, den, na, res);
    fn_free_doubles(num, nb); fn_free_doubles(den, na);
    return rc;
}

/* zpk2ss(z, p, k): state-space (A, B, C, D) from zeros, poles and gain (scipy.signal.zpk2ss = tf2ss(zpk2tf)). */
static int r_zpk2ss(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t nz, np_; double complex *z = read_carr(&args[0], &nz); if (!z) return TSR_ENOMEM;
    double complex *p = read_carr(&args[1], &np_); if (!p) { free(z); return TSR_ENOMEM; }
    const double k = (nargs > 2 && args[2].kind == 1) ? args[2].num : 1.0;
    double *b = (double *)malloc(sizeof(double) * (size_t)(nz + 1));
    double *a = (double *)malloc(sizeof(double) * (size_t)(np_ + 1));
    int rc = TSR_OK;
    if (!b || !a) rc = TSR_ENOMEM;
    else if ((rc = zpk2tf_real(z, (int)nz, p, (int)np_, k, b, a)) == TSR_OK) rc = sig_tf2ss_emit(b, nz + 1, a, np_ + 1, res);
    free(b); free(a); free(z); free(p);
    return rc;
}

/* abcd_normalize(A, B, C, D): validate state-space matrix shapes and return them as 2-D arrays
   (scipy.signal.abcd_normalize; all four matrices supplied, 2-D). */
static int r_abcd_normalize(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    for (int i = 0; i < 4; i++) if (args[i].kind != 3 || args[i].arr.ndim != 2) {
        fn_set_error("abcd_normalize: A, B, C, D must be 2-D arrays"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0];
    const int64_t p = args[1].arr.shape[1];
    const int64_t q = args[2].arr.shape[0];
    if (args[0].arr.shape[1] != n) { fn_set_error("abcd_normalize: A must be square"); return TSR_EARG; }
    if (args[1].arr.shape[0] != n) { fn_set_error("abcd_normalize: A and B must agree on the number of states"); return TSR_EARG; }
    if (args[2].arr.shape[1] != n) { fn_set_error("abcd_normalize: A and C must agree on the number of states"); return TSR_EARG; }
    if (args[3].arr.shape[0] != q || args[3].arr.shape[1] != p) { fn_set_error("abcd_normalize: C and D (or B and D) are inconsistent"); return TSR_EARG; }
    const int64_t shp[4][2] = {{n, n}, {n, p}, {q, n}, {q, p}};
    int rc = TSR_OK;
    for (int i = 0; i < 4 && rc == TSR_OK; i++) {
        int64_t cnt; double *src = fn_arg_doubles(&args[i], &cnt);
        if (!src) { rc = TSR_ENOMEM; break; }
        double *out = (double *)fn_result_array(&res[i], TSR_F64, 2, (int64_t[]){shp[i][0], shp[i][1]});
        if (!out) rc = TSR_ENOMEM; else memcpy(out, src, sizeof(double) * (size_t)cnt);
        fn_free_doubles(src, cnt);
    }
    return rc;
}

/* ss2tf(A, B, C, D, input=0): transfer function (num, den) of a state-space system, selecting one input
   (scipy.signal.ss2tf). num has one row per output; den = poly(A). */
static int r_ss2tf(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    for (int i = 0; i < 4; i++) if (args[i].kind != 3 || args[i].arr.ndim != 2) {
        fn_set_error("ss2tf: A, B, C, D must be 2-D arrays"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0];
    const int64_t p = args[3].arr.shape[1];
    const int64_t q = args[3].arr.shape[0];
    if (args[0].arr.shape[1] != n || args[1].arr.shape[0] != n || args[2].arr.shape[1] != n ||
        args[1].arr.shape[1] != p || args[2].arr.shape[0] != q) { fn_set_error("ss2tf: inconsistent state-space shapes"); return TSR_EARG; }
    int64_t inp = 0;
    if (nargs > 4 && args[4].kind == 1) inp = sig_i64(&args[4]);
    if (inp < 0 || inp >= p) { fn_set_error("ss2tf: system does not have the input specified"); return TSR_EARG; }
    int64_t na_, nb_, nc_, nd_;
    double *A = fn_arg_doubles(&args[0], &na_); double *B = fn_arg_doubles(&args[1], &nb_);
    double *C = fn_arg_doubles(&args[2], &nc_); double *D = fn_arg_doubles(&args[3], &nd_);
    int rc = TSR_OK;
    double *den = (double *)malloc(sizeof(double) * (size_t)(n + 1));
    double *tmp = (double *)malloc(sizeof(double) * (size_t)(n * n > 0 ? n * n : 1));
    double *numk = (double *)malloc(sizeof(double) * (size_t)(n + 1));
    if (!A || !B || !C || !D || !den || !tmp || !numk) rc = TSR_ENOMEM;
    else if (ss_charpoly(A, n, den) != 0) { fn_set_error("ss2tf: eigenvalue computation failed"); rc = TSR_EARG; }
    else {
        double *num = (double *)fn_result_array(&res[0], TSR_F64, 2, (int64_t[]){q, n + 1});
        double *od  = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){n + 1});
        if (!num || !od) rc = TSR_ENOMEM;
        else {
            memcpy(od, den, sizeof(double) * (size_t)(n + 1));
            for (int64_t k = 0; k < q && rc == TSR_OK; k++) {
                /* tmp = A - B[:,inp] (outer) C[k,:] */
                for (int64_t i = 0; i < n; i++)
                    for (int64_t j = 0; j < n; j++)
                        tmp[i * n + j] = A[i * n + j] - B[i * p + inp] * C[k * n + j];
                if (ss_charpoly(tmp, n, numk) != 0) { fn_set_error("ss2tf: eigenvalue computation failed"); rc = TSR_EARG; break; }
                const double dk = D[k * p + inp];
                for (int64_t j = 0; j <= n; j++) num[k * (n + 1) + j] = numk[j] + (dk - 1.0) * den[j];
            }
        }
    }
    free(den); free(tmp); free(numk);
    fn_free_doubles(A, na_); fn_free_doubles(B, nb_); fn_free_doubles(C, nc_); fn_free_doubles(D, nd_);
    return rc;
}

/* ss2zpk(A, B, C, D, input=0): zeros, poles and gain of a single-output state-space system
   (scipy.signal.ss2zpk = tf2zpk(ss2tf(...))). */
static int r_ss2zpk(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    for (int i = 0; i < 4; i++) if (args[i].kind != 3 || args[i].arr.ndim != 2) {
        fn_set_error("ss2zpk: A, B, C, D must be 2-D arrays"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], p = args[3].arr.shape[1], q = args[3].arr.shape[0];
    if (args[0].arr.shape[1] != n || args[1].arr.shape[0] != n || args[2].arr.shape[1] != n ||
        args[1].arr.shape[1] != p || args[2].arr.shape[0] != q) { fn_set_error("ss2zpk: inconsistent state-space shapes"); return TSR_EARG; }
    if (q != 1) { fn_set_error("ss2zpk: only single-output systems are supported"); return TSR_EARG; }
    int64_t inp = (nargs > 4 && args[4].kind == 1) ? sig_i64(&args[4]) : 0;
    if (inp < 0 || inp >= p) { fn_set_error("ss2zpk: system does not have the input specified"); return TSR_EARG; }
    int64_t na_, nb_, nc_, nd_;
    double *A = fn_arg_doubles(&args[0], &na_); double *B = fn_arg_doubles(&args[1], &nb_);
    double *C = fn_arg_doubles(&args[2], &nc_); double *D = fn_arg_doubles(&args[3], &nd_);
    double *den = (double *)malloc(sizeof(double) * (size_t)(n + 1));
    double *tmp = (double *)malloc(sizeof(double) * (size_t)(n * n > 0 ? n * n : 1));
    double *numk = (double *)malloc(sizeof(double) * (size_t)(n + 1));
    double *num = (double *)malloc(sizeof(double) * (size_t)(n + 1));
    int rc = TSR_OK;
    if (!A || !B || !C || !D || !den || !tmp || !numk || !num) rc = TSR_ENOMEM;
    else if (ss_charpoly(A, n, den) != 0) { fn_set_error("ss2zpk: eigenvalue computation failed"); rc = TSR_EARG; }
    else {
        for (int64_t i = 0; i < n; i++) for (int64_t j = 0; j < n; j++) tmp[i * n + j] = A[i * n + j] - B[i * p + inp] * C[j];
        if (ss_charpoly(tmp, n, numk) != 0) { fn_set_error("ss2zpk: eigenvalue computation failed"); rc = TSR_EARG; }
        else {
            const double dk = D[inp];
            for (int64_t j = 0; j <= n; j++) num[j] = numk[j] + (dk - 1.0) * den[j];
            rc = sig_tf2zpk_emit(num, n + 1, den, n + 1, res);
        }
    }
    free(den); free(tmp); free(numk); free(num);
    fn_free_doubles(A, na_); fn_free_doubles(B, nb_); fn_free_doubles(C, nc_); fn_free_doubles(D, nd_);
    return rc;
}

extern int sl_expm(const double *A, int64_t n, double *out);                 /* np_linalg.c */
extern int sl_dense_solve(double *M, double *b, int64_t n, int64_t nrhs);    /* np_linalg.c (row-major dgesv) */

/* out(xr x yc) = X(xr x xc) @ Y(xc x yc), row-major */
static void sig_mm(const double *X, int64_t xr, int64_t xc, const double *Y, int64_t yc, double *out)
{
    for (int64_t i = 0; i < xr; i++) for (int64_t j = 0; j < yc; j++) { double s = 0.0; for (int64_t k = 0; k < xc; k++) s += X[i * xc + k] * Y[k * yc + j]; out[i * yc + j] = s; }
}

/* cont2discrete((A,B,C,D), dt, method='zoh', alpha=None): convert a continuous state-space system to discrete
   (scipy.signal.cont2discrete), state-space form. Methods: zoh, gbt (needs alpha), bilinear/tustin (alpha=0.5),
   euler/forward_diff (alpha=0), backward_diff (alpha=1). Returns (Ad, Bd, Cd, Dd, dt). */
static int r_cont2discrete(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    for (int i = 0; i < 4; i++) if (args[i].kind != 3 || args[i].arr.ndim != 2) { fn_set_error("cont2discrete: A, B, C, D must be 2-D arrays"); return TSR_EARG; }
    if (args[4].kind != 1) { fn_set_error("cont2discrete: dt must be a number"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], m = args[1].arr.shape[1], q = args[2].arr.shape[0];
    if (args[0].arr.shape[1] != n || args[1].arr.shape[0] != n || args[2].arr.shape[1] != n ||
        args[3].arr.shape[0] != q || args[3].arr.shape[1] != m) { fn_set_error("cont2discrete: inconsistent state-space shapes"); return TSR_EARG; }
    const double dt = args[4].num;
    const char *method = (nargs > 5 && args[5].kind == 2 && args[5].str) ? args[5].str : "zoh";
    int64_t na, nb, nc, nd;
    double *A = fn_arg_doubles(&args[0], &na), *B = fn_arg_doubles(&args[1], &nb);
    double *C = fn_arg_doubles(&args[2], &nc), *D = fn_arg_doubles(&args[3], &nd);
    int rc = TSR_OK;
    if (!A || !B || !C || !D) rc = TSR_ENOMEM;
    else if (!strcmp(method, "zoh")) {
        const int64_t N = n + m;
        double *M = (double *)calloc((size_t)(N * N), sizeof(double));
        double *EM = (double *)malloc(sizeof(double) * (size_t)(N * N));
        if (!M || !EM) rc = TSR_ENOMEM;
        else {
            for (int64_t i = 0; i < n; i++) { for (int64_t j = 0; j < n; j++) M[i * N + j] = dt * A[i * n + j]; for (int64_t j = 0; j < m; j++) M[i * N + n + j] = dt * B[i * m + j]; }
            if (sl_expm(M, N, EM) != 0) { fn_set_error("cont2discrete: the matrix exponential failed"); rc = TSR_EARG; }
            else {
                double *Ad = (double *)fn_result_array(&res[0], TSR_F64, 2, (int64_t[]){n, n});
                double *Bd = (double *)fn_result_array(&res[1], TSR_F64, 2, (int64_t[]){n, m});
                double *Cd = (double *)fn_result_array(&res[2], TSR_F64, 2, (int64_t[]){q, n});
                double *Dd = (double *)fn_result_array(&res[3], TSR_F64, 2, (int64_t[]){q, m});
                if (!Ad || !Bd || !Cd || !Dd) rc = TSR_ENOMEM;
                else {
                    for (int64_t i = 0; i < n; i++) { for (int64_t j = 0; j < n; j++) Ad[i * n + j] = EM[i * N + j]; for (int64_t j = 0; j < m; j++) Bd[i * m + j] = EM[i * N + n + j]; }
                    memcpy(Cd, C, sizeof(double) * (size_t)(q * n)); memcpy(Dd, D, sizeof(double) * (size_t)(q * m));
                    fn_result_num(&res[4], dt);
                }
            }
        }
        free(M); free(EM);
    } else {
        double alpha;
        if (!strcmp(method, "gbt")) { if (nargs <= 6 || args[6].kind != 1) { fn_set_error("cont2discrete: alpha must be specified for the gbt method"); rc = TSR_EARG; alpha = 0.0; } else alpha = args[6].num; }
        else if (!strcmp(method, "bilinear") || !strcmp(method, "tustin")) alpha = 0.5;
        else if (!strcmp(method, "euler") || !strcmp(method, "forward_diff")) alpha = 0.0;
        else if (!strcmp(method, "backward_diff")) alpha = 1.0;
        else { fn_set_error("cont2discrete: unknown or unsupported method '%s'", method); rc = TSR_EARG; alpha = 0.0; }
        if (rc == TSR_OK) {
            double *ima = (double *)malloc(sizeof(double) * (size_t)(n * n));
            double *imac = (double *)malloc(sizeof(double) * (size_t)(n * n));
            double *imaT = (double *)malloc(sizeof(double) * (size_t)(n * n));
            double *CT = (double *)malloc(sizeof(double) * (size_t)(n * q));
            double *Cbd = (double *)malloc(sizeof(double) * (size_t)(q * m));
            double *Ad = (double *)fn_result_array(&res[0], TSR_F64, 2, (int64_t[]){n, n});
            double *Bd = (double *)fn_result_array(&res[1], TSR_F64, 2, (int64_t[]){n, m});
            double *Cd = (double *)fn_result_array(&res[2], TSR_F64, 2, (int64_t[]){q, n});
            double *Dd = (double *)fn_result_array(&res[3], TSR_F64, 2, (int64_t[]){q, m});
            if (!ima || !imac || !imaT || !CT || !Cbd || !Ad || !Bd || !Cd || !Dd) rc = TSR_ENOMEM;
            else {
                for (int64_t i = 0; i < n; i++) for (int64_t j = 0; j < n; j++) ima[i * n + j] = (i == j ? 1.0 : 0.0) - alpha * dt * A[i * n + j];
                /* Ad = solve(ima, I + (1-alpha)*dt*A) */
                for (int64_t i = 0; i < n; i++) for (int64_t j = 0; j < n; j++) Ad[i * n + j] = (i == j ? 1.0 : 0.0) + (1.0 - alpha) * dt * A[i * n + j];
                memcpy(imac, ima, sizeof(double) * (size_t)(n * n));
                if (sl_dense_solve(imac, Ad, n, n) != 0) { fn_set_error("cont2discrete: (I - alpha*dt*A) is singular"); rc = TSR_EARG; }
                /* Bd = solve(ima, dt*B) */
                if (rc == TSR_OK) { for (int64_t i = 0; i < n * m; i++) Bd[i] = dt * B[i]; memcpy(imac, ima, sizeof(double) * (size_t)(n * n)); if (sl_dense_solve(imac, Bd, n, m) != 0) { fn_set_error("cont2discrete: singular system"); rc = TSR_EARG; } }
                /* Cd = solve(ima^T, C^T)^T */
                if (rc == TSR_OK) {
                    for (int64_t i = 0; i < n; i++) for (int64_t j = 0; j < n; j++) imaT[i * n + j] = ima[j * n + i];
                    for (int64_t i = 0; i < n; i++) for (int64_t j = 0; j < q; j++) CT[i * q + j] = C[j * n + i];
                    if (sl_dense_solve(imaT, CT, n, q) != 0) { fn_set_error("cont2discrete: singular system"); rc = TSR_EARG; }
                    else { for (int64_t i = 0; i < q; i++) for (int64_t j = 0; j < n; j++) Cd[i * n + j] = CT[j * q + i]; }
                }
                /* Dd = D + alpha * C @ Bd */
                if (rc == TSR_OK) { sig_mm(C, q, n, Bd, m, Cbd); for (int64_t i = 0; i < q * m; i++) Dd[i] = D[i] + alpha * Cbd[i]; fn_result_num(&res[4], dt); }
            }
            free(ima); free(imac); free(imaT); free(CT); free(Cbd);
        }
    }
    fn_free_doubles(A, na); fn_free_doubles(B, nb); fn_free_doubles(C, nc); fn_free_doubles(D, nd);
    return rc;
}

/* ---- continuous-time LTI responses: lsim / impulse / step (scipy.signal) ---- */

/* expm((A^T) * scale) into out (n*n, row-major); uses sl_expm (np_linalg.c). */
static int sig_expm_scaledT(const double *A, int64_t n, double scale, double *out)
{
    /* calloc: with n == 0 no element is written, and sl_expm reads none; every element is set below otherwise */
    double *tmp = (double *)calloc((size_t)(n * n), sizeof(double));
    if (!tmp) return TSR_ENOMEM;
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) tmp[i * n + j] = A[j * n + i] * scale;   /* (A^T)_{ij} * scale */
    int rc = sl_expm(tmp, n, out);
    free(tmp);
    return rc;
}

/* Replicates scipy.signal.lsim exactly. A:n*n B:n*m C:p*n D:p*m (row-major). U:ns*m row-major, or NULL for the
   no-input case. X0: length n, or NULL for zeros. interp: 1=first-order hold, 0=zero-order hold. Writes xout
   (ns*n) and yout (ns*p), caller-allocated row-major. T equally spaced; T[0] >= 0. scipy builds the augmented
   matrix M, takes expm(M^T), slices Ad/Bd0/Bd1 and iterates with the row-vector convention x[i]=x[i-1]@Ad+... */
static int sig_lsim_core(const double *A, int64_t n, const double *B, int64_t m,
                         const double *C, int64_t p, const double *D,
                         const double *U, const double *T, int64_t ns,
                         const double *X0, int interp, double *xout, double *yout)
{
    int rc = TSR_OK;
    const int no_input = (U == NULL);
    if (T[0] == 0.0) {
        for (int64_t j = 0; j < n; j++) xout[j] = X0 ? X0[j] : 0.0;
    } else if (T[0] > 0.0) {                                  /* xout[0] = X0 @ expm(A^T * T0) */
        double *E = (double *)malloc((size_t)(n * n) * sizeof(double));
        if (!E) return TSR_ENOMEM;
        rc = sig_expm_scaledT(A, n, T[0], E);
        if (rc == TSR_OK) for (int64_t j = 0; j < n; j++) { double s = 0; for (int64_t k = 0; k < n; k++) s += (X0 ? X0[k] : 0.0) * E[k * n + j]; xout[j] = s; }
        free(E);
        if (rc != TSR_OK) return rc;
    } else { fn_set_error("lsim: initial time must be nonnegative"); return TSR_EARG; }

    if (ns > 1) {
        const double dt = T[1] - T[0];
        for (int64_t i = 2; i < ns; i++) {                   /* require equally spaced (np.allclose) */
            const double d = T[i] - T[i - 1];
            if (fabs(d - dt) > 1e-8 + 1e-5 * fabs(dt)) { fn_set_error("lsim: time steps are not equally spaced"); return TSR_EARG; }
        }
        if (no_input) {                                      /* x[i] = x[i-1] @ expm(A^T * dt) */
            double *E = (double *)malloc((size_t)(n * n) * sizeof(double));
            if (!E) return TSR_ENOMEM;
            rc = sig_expm_scaledT(A, n, dt, E);
            if (rc == TSR_OK) for (int64_t i = 1; i < ns; i++) for (int64_t j = 0; j < n; j++) { double s = 0; for (int64_t k = 0; k < n; k++) s += xout[(i - 1) * n + k] * E[k * n + j]; xout[i * n + j] = s; }
            free(E);
            if (rc != TSR_OK) return rc;
        } else {
            const int64_t S = interp ? (n + 2 * m) : (n + m);
            double *M = (double *)calloc((size_t)(S * S), sizeof(double));
            double *MT = (double *)malloc((size_t)(S * S) * sizeof(double));
            double *EM = (double *)malloc((size_t)(S * S) * sizeof(double));
            if (!M || !MT || !EM) { free(M); free(MT); free(EM); return TSR_ENOMEM; }
            for (int64_t i = 0; i < n; i++) {                /* rows 0..n-1: [A*dt | B*dt | (FOH:0)] */
                for (int64_t j = 0; j < n; j++) M[i * S + j] = A[i * n + j] * dt;
                for (int64_t l = 0; l < m; l++) M[i * S + (n + l)] = B[i * m + l] * dt;
            }
            if (interp) for (int64_t r = 0; r < m; r++) M[(n + r) * S + (n + m + r)] = 1.0;   /* I block */
            for (int64_t i = 0; i < S; i++) for (int64_t j = 0; j < S; j++) MT[i * S + j] = M[j * S + i];
            rc = sl_expm(MT, S, EM);                         /* EM = expm(M^T) */
            if (rc == TSR_OK) {
                for (int64_t i = 1; i < ns; i++)
                    for (int64_t j = 0; j < n; j++) {
                        double s = 0;
                        for (int64_t k = 0; k < n; k++) s += xout[(i - 1) * n + k] * EM[k * S + j];   /* @ Ad */
                        if (interp) for (int64_t l = 0; l < m; l++) { const double bd1 = EM[(n + m + l) * S + j]; s += U[(i - 1) * m + l] * (EM[(n + l) * S + j] - bd1) + U[i * m + l] * bd1; }
                        else        for (int64_t l = 0; l < m; l++) s += U[(i - 1) * m + l] * EM[(n + l) * S + j];
                        xout[i * n + j] = s;
                    }
            }
            free(M); free(MT); free(EM);
            if (rc != TSR_OK) return rc;
        }
    }

    for (int64_t i = 0; i < ns; i++)                          /* yout = xout @ C^T (+ U @ D^T) */
        for (int64_t q = 0; q < p; q++) {
            double s = 0; for (int64_t j = 0; j < n; j++) s += xout[i * n + j] * C[q * n + j];
            if (!no_input) for (int64_t l = 0; l < m; l++) s += U[i * m + l] * D[q * m + l];
            yout[i * p + q] = s;
        }
    return TSR_OK;
}

/* lsim(A, B, C, D, U, T, interp=True): simulate a continuous state-space system (scipy.signal.lsim).
   Returns (tout, yout, xout). SISO/MIMO; yout/xout squeezed when p==1 / n==1 as scipy does. */
static int r_lsim(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    for (int i = 0; i < 4; i++) if (args[i].kind != 3 || args[i].arr.ndim != 2) { fn_set_error("lsim: A, B, C, D must be 2-D arrays"); return TSR_EARG; }
    if (args[4].kind != 3 || args[5].kind != 3 || args[5].arr.ndim != 1) { fn_set_error("lsim: U must be an array and T a 1-D array"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], m = args[1].arr.shape[1], p = args[2].arr.shape[0], ns = args[5].arr.shape[0];
    if (args[0].arr.shape[1] != n || args[1].arr.shape[0] != n || args[2].arr.shape[1] != n ||
        args[3].arr.shape[0] != p || args[3].arr.shape[1] != m) { fn_set_error("lsim: inconsistent state-space shapes"); return TSR_EARG; }
    const int64_t mu = (args[4].arr.ndim == 1) ? 1 : args[4].arr.shape[1];
    if (mu != m || args[4].arr.shape[0] != ns) { fn_set_error("lsim: U must be (len(T), n_inputs)"); return TSR_EARG; }
    const int interp = (nargs > 6 && (args[6].kind == 1 || args[6].kind == 4)) ? (args[6].num != 0) : 1;
    int64_t la, lb, lc, ld, lu, lt;
    double *A = fn_arg_doubles(&args[0], &la), *B = fn_arg_doubles(&args[1], &lb), *C = fn_arg_doubles(&args[2], &lc);
    double *D = fn_arg_doubles(&args[3], &ld), *U = fn_arg_doubles(&args[4], &lu), *T = fn_arg_doubles(&args[5], &lt);
    double *xout = (A && B && C && D && U && T) ? (double *)malloc((size_t)(ns * n) * sizeof(double)) : NULL;
    double *yout = xout ? (double *)malloc((size_t)(ns * p) * sizeof(double)) : NULL;
    int rc = (!A || !B || !C || !D || !U || !T || !xout || !yout) ? TSR_ENOMEM
             : sig_lsim_core(A, n, B, m, C, p, D, U, T, ns, NULL, interp, xout, yout);
    if (rc == TSR_OK) {
        double *rt = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){ns});
        double *ry = (p == 1) ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){ns}) : (double *)fn_result_array(&res[1], TSR_F64, 2, (int64_t[]){ns, p});
        double *rx = (n == 1) ? (double *)fn_result_array(&res[2], TSR_F64, 1, (int64_t[]){ns}) : (double *)fn_result_array(&res[2], TSR_F64, 2, (int64_t[]){ns, n});
        if (!rt || !ry || !rx) rc = TSR_ENOMEM;
        else { memcpy(rt, T, (size_t)ns * sizeof(double)); memcpy(ry, yout, (size_t)(ns * p) * sizeof(double)); memcpy(rx, xout, (size_t)(ns * n) * sizeof(double)); }
    }
    free(xout); free(yout);
    fn_free_doubles(A, la); fn_free_doubles(B, lb); fn_free_doubles(C, lc); fn_free_doubles(D, ld); fn_free_doubles(U, lu); fn_free_doubles(T, lt);
    return rc;
}

/* impulse(A, B, C, D, T): impulse response of a continuous SISO state-space system (scipy.signal.impulse) =
   lsim with no input, X0 = squeeze(B), ZOH. Returns (tout, yout). */
static int r_impulse(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    for (int i = 0; i < 4; i++) if (args[i].kind != 3 || args[i].arr.ndim != 2) { fn_set_error("impulse: A, B, C, D must be 2-D arrays"); return TSR_EARG; }
    if (args[4].kind != 3 || args[4].arr.ndim != 1) { fn_set_error("impulse: T must be a 1-D array"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], m = args[1].arr.shape[1], p = args[2].arr.shape[0], ns = args[4].arr.shape[0];
    if (m != 1) { fn_set_error("impulse: single-input systems only"); return TSR_EARG; }
    if (args[0].arr.shape[1] != n || args[1].arr.shape[0] != n || args[2].arr.shape[1] != n) { fn_set_error("impulse: inconsistent shapes"); return TSR_EARG; }
    int64_t la, lb, lc, ld, lt;
    double *A = fn_arg_doubles(&args[0], &la), *B = fn_arg_doubles(&args[1], &lb), *C = fn_arg_doubles(&args[2], &lc);
    double *D = fn_arg_doubles(&args[3], &ld), *T = fn_arg_doubles(&args[4], &lt);
    double *X0 = (A && B && C && D && T) ? (double *)malloc((size_t)n * sizeof(double)) : NULL;
    double *xout = X0 ? (double *)malloc((size_t)(ns * n) * sizeof(double)) : NULL;
    double *yout = xout ? (double *)malloc((size_t)(ns * p) * sizeof(double)) : NULL;
    int rc = (!A || !B || !C || !D || !T || !X0 || !xout || !yout) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) { for (int64_t k = 0; k < n; k++) X0[k] = B[k]; rc = sig_lsim_core(A, n, B, m, C, p, D, NULL, T, ns, X0, 0, xout, yout); }
    if (rc == TSR_OK) {
        double *rt = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){ns});
        double *ry = (p == 1) ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){ns}) : (double *)fn_result_array(&res[1], TSR_F64, 2, (int64_t[]){ns, p});
        if (!rt || !ry) rc = TSR_ENOMEM;
        else { memcpy(rt, T, (size_t)ns * sizeof(double)); memcpy(ry, yout, (size_t)(ns * p) * sizeof(double)); }
    }
    free(X0); free(xout); free(yout);
    fn_free_doubles(A, la); fn_free_doubles(B, lb); fn_free_doubles(C, lc); fn_free_doubles(D, ld); fn_free_doubles(T, lt);
    return rc;
}

/* step(A, B, C, D, T): step response of a continuous state-space system (scipy.signal.step) = lsim with a unit
   input and ZOH. Returns (tout, yout). */
static int r_step(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    for (int i = 0; i < 4; i++) if (args[i].kind != 3 || args[i].arr.ndim != 2) { fn_set_error("step: A, B, C, D must be 2-D arrays"); return TSR_EARG; }
    if (args[4].kind != 3 || args[4].arr.ndim != 1) { fn_set_error("step: T must be a 1-D array"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], m = args[1].arr.shape[1], p = args[2].arr.shape[0], ns = args[4].arr.shape[0];
    if (args[0].arr.shape[1] != n || args[1].arr.shape[0] != n || args[2].arr.shape[1] != n ||
        args[3].arr.shape[0] != p || args[3].arr.shape[1] != m) { fn_set_error("step: inconsistent shapes"); return TSR_EARG; }
    int64_t la, lb, lc, ld, lt;
    double *A = fn_arg_doubles(&args[0], &la), *B = fn_arg_doubles(&args[1], &lb), *C = fn_arg_doubles(&args[2], &lc);
    double *D = fn_arg_doubles(&args[3], &ld), *T = fn_arg_doubles(&args[4], &lt);
    double *U = (A && B && C && D && T) ? (double *)malloc((size_t)(ns * m) * sizeof(double)) : NULL;
    double *xout = U ? (double *)malloc((size_t)(ns * n) * sizeof(double)) : NULL;
    double *yout = xout ? (double *)malloc((size_t)(ns * p) * sizeof(double)) : NULL;
    int rc = (!A || !B || !C || !D || !T || !U || !xout || !yout) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) { for (int64_t i = 0; i < ns * m; i++) U[i] = 1.0; rc = sig_lsim_core(A, n, B, m, C, p, D, U, T, ns, NULL, 0, xout, yout); }
    if (rc == TSR_OK) {
        double *rt = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){ns});
        double *ry = (p == 1) ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){ns}) : (double *)fn_result_array(&res[1], TSR_F64, 2, (int64_t[]){ns, p});
        if (!rt || !ry) rc = TSR_ENOMEM;
        else { memcpy(rt, T, (size_t)ns * sizeof(double)); memcpy(ry, yout, (size_t)(ns * p) * sizeof(double)); }
    }
    free(U); free(xout); free(yout);
    fn_free_doubles(A, la); fn_free_doubles(B, lb); fn_free_doubles(C, lc); fn_free_doubles(D, ld); fn_free_doubles(T, lt);
    return rc;
}

/* ---- discrete-time LTI responses: dlsim / dimpulse / dstep (scipy.signal) ---- */

/* numpy linspace(0, (ns-1)*dt, ns): tout[i]=i*step, tout[ns-1]=stop exactly (matches scipy dlsim's tout). */
static void sig_linspace_dt(double *tout, int64_t ns, double dt)
{
    if (ns == 1) { tout[0] = 0.0; return; }
    const double stop = (double)(ns - 1) * dt, step = stop / (double)(ns - 1);
    for (int64_t i = 0; i < ns - 1; i++) tout[i] = (double)i * step;
    tout[ns - 1] = stop;
}

/* Discrete state-space simulation, replicating scipy.signal.dlsim's loop exactly (column-vector convention,
   no expm). A:n*n B:n*m C:p*n D:p*m U:ns*m (row-major). X0: length n or NULL. Writes xout (ns*n), yout (ns*p). */
static void sig_dlsim_core(const double *A, int64_t n, const double *B, int64_t m,
                           const double *C, int64_t p, const double *D,
                           const double *U, int64_t ns, const double *X0, double *xout, double *yout)
{
    for (int64_t j = 0; j < n; j++) xout[j] = X0 ? X0[j] : 0.0;
    for (int64_t i = 0; i + 1 < ns; i++) {
        for (int64_t j = 0; j < n; j++) {                      /* x[i+1] = A@x[i] + B@u[i] */
            double s = 0; for (int64_t k = 0; k < n; k++) s += A[j * n + k] * xout[i * n + k];
            for (int64_t l = 0; l < m; l++) s += B[j * m + l] * U[i * m + l];
            xout[(i + 1) * n + j] = s;
        }
        for (int64_t q = 0; q < p; q++) {                      /* y[i] = C@x[i] + D@u[i] */
            double s = 0; for (int64_t j = 0; j < n; j++) s += C[q * n + j] * xout[i * n + j];
            for (int64_t l = 0; l < m; l++) s += D[q * m + l] * U[i * m + l];
            yout[i * p + q] = s;
        }
    }
    for (int64_t q = 0; q < p; q++) {                          /* last point */
        double s = 0; for (int64_t j = 0; j < n; j++) s += C[q * n + j] * xout[(ns - 1) * n + j];
        for (int64_t l = 0; l < m; l++) s += D[q * m + l] * U[(ns - 1) * m + l];
        yout[(ns - 1) * p + q] = s;
    }
}

/* dlsim(A, B, C, D, dt, U): simulate a discrete state-space system (scipy.signal.dlsim, t=None path).
   Returns (tout, yout, xout); yout (ns,p) and xout (ns,n) are NOT squeezed (unlike continuous lsim). */
static int r_dlsim(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    for (int i = 0; i < 4; i++) if (args[i].kind != 3 || args[i].arr.ndim != 2) { fn_set_error("dlsim: A, B, C, D must be 2-D arrays"); return TSR_EARG; }
    if (args[4].kind != 1) { fn_set_error("dlsim: dt must be a number"); return TSR_EARG; }
    if (args[5].kind != 3) { fn_set_error("dlsim: U must be an array"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], m = args[1].arr.shape[1], p = args[2].arr.shape[0], ns = args[5].arr.shape[0];
    const int64_t mu = (args[5].arr.ndim == 1) ? 1 : args[5].arr.shape[1];
    if (args[0].arr.shape[1] != n || args[1].arr.shape[0] != n || args[2].arr.shape[1] != n || args[3].arr.shape[0] != p || args[3].arr.shape[1] != m || mu != m) { fn_set_error("dlsim: inconsistent shapes"); return TSR_EARG; }
    const double dt = args[4].num;
    int64_t la, lb, lc, ld, lu;
    double *A = fn_arg_doubles(&args[0], &la), *B = fn_arg_doubles(&args[1], &lb), *C = fn_arg_doubles(&args[2], &lc), *D = fn_arg_doubles(&args[3], &ld), *U = fn_arg_doubles(&args[5], &lu);
    double *xout = (A && B && C && D && U) ? (double *)malloc((size_t)(ns * n) * sizeof(double)) : NULL;
    double *yout = xout ? (double *)malloc((size_t)(ns * p) * sizeof(double)) : NULL;
    int rc = (!A || !B || !C || !D || !U || !xout || !yout) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) sig_dlsim_core(A, n, B, m, C, p, D, U, ns, NULL, xout, yout);
    if (rc == TSR_OK) {
        double *rt = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){ns});
        double *ry = (double *)fn_result_array(&res[1], TSR_F64, 2, (int64_t[]){ns, p});
        double *rx = (double *)fn_result_array(&res[2], TSR_F64, 2, (int64_t[]){ns, n});
        if (!rt || !ry || !rx) rc = TSR_ENOMEM;
        else { sig_linspace_dt(rt, ns, dt); memcpy(ry, yout, (size_t)(ns * p) * sizeof(double)); memcpy(rx, xout, (size_t)(ns * n) * sizeof(double)); }
    }
    free(xout); free(yout);
    fn_free_doubles(A, la); fn_free_doubles(B, lb); fn_free_doubles(C, lc); fn_free_doubles(D, ld); fn_free_doubles(U, lu);
    return rc;
}

/* dimpulse(A, B, C, D, dt, n=100): discrete impulse response (scipy.signal.dimpulse, single input). Returns
   (tout, yout); scipy returns yout as a 1-tuple of (ns,1) per input -- the fixture extracts the single element. */
static int r_dimpulse(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    for (int i = 0; i < 4; i++) if (args[i].kind != 3 || args[i].arr.ndim != 2) { fn_set_error("dimpulse: A, B, C, D must be 2-D arrays"); return TSR_EARG; }
    if (args[4].kind != 1) { fn_set_error("dimpulse: dt must be a number"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], m = args[1].arr.shape[1], p = args[2].arr.shape[0];
    const int64_t ns = (nargs > 5 && args[5].kind == 1) ? sig_i64(&args[5]) : 100;
    if (m != 1) { fn_set_error("dimpulse: single-input systems only"); return TSR_EARG; }
    if (args[0].arr.shape[1] != n || args[1].arr.shape[0] != n || args[2].arr.shape[1] != n || args[3].arr.shape[0] != p || args[3].arr.shape[1] != m || ns < 1) { fn_set_error("dimpulse: inconsistent shapes"); return TSR_EARG; }
    if (!sig_alloc_ok(tsr_count_mul(ns, n + p + m), sizeof(double), "dimpulse")) return TSR_ENOMEM;   /* U, xout, yout */
    const double dt = args[4].num;
    int64_t la, lb, lc, ld;
    double *A = fn_arg_doubles(&args[0], &la), *B = fn_arg_doubles(&args[1], &lb), *C = fn_arg_doubles(&args[2], &lc), *D = fn_arg_doubles(&args[3], &ld);
    double *U = (A && B && C && D) ? (double *)calloc((size_t)(ns * m), sizeof(double)) : NULL;
    double *xout = U ? (double *)malloc((size_t)(ns * n) * sizeof(double)) : NULL;
    double *yout = xout ? (double *)malloc((size_t)(ns * p) * sizeof(double)) : NULL;
    int rc = (!A || !B || !C || !D || !U || !xout || !yout) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) { U[0] = 1.0; sig_dlsim_core(A, n, B, m, C, p, D, U, ns, NULL, xout, yout); }   /* unit impulse at sample 0 */
    if (rc == TSR_OK) {
        double *rt = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){ns});
        double *ry = (double *)fn_result_array(&res[1], TSR_F64, 2, (int64_t[]){ns, p});
        if (!rt || !ry) rc = TSR_ENOMEM; else { sig_linspace_dt(rt, ns, dt); memcpy(ry, yout, (size_t)(ns * p) * sizeof(double)); }
    }
    free(U); free(xout); free(yout);
    fn_free_doubles(A, la); fn_free_doubles(B, lb); fn_free_doubles(C, lc); fn_free_doubles(D, ld);
    return rc;
}

/* dstep(A, B, C, D, dt, n=100): discrete step response (scipy.signal.dstep, single input). Returns (tout, yout). */
static int r_dstep(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    for (int i = 0; i < 4; i++) if (args[i].kind != 3 || args[i].arr.ndim != 2) { fn_set_error("dstep: A, B, C, D must be 2-D arrays"); return TSR_EARG; }
    if (args[4].kind != 1) { fn_set_error("dstep: dt must be a number"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], m = args[1].arr.shape[1], p = args[2].arr.shape[0];
    const int64_t ns = (nargs > 5 && args[5].kind == 1) ? sig_i64(&args[5]) : 100;
    if (m != 1) { fn_set_error("dstep: single-input systems only"); return TSR_EARG; }
    if (args[0].arr.shape[1] != n || args[1].arr.shape[0] != n || args[2].arr.shape[1] != n || args[3].arr.shape[0] != p || args[3].arr.shape[1] != m || ns < 1) { fn_set_error("dstep: inconsistent shapes"); return TSR_EARG; }
    if (!sig_alloc_ok(tsr_count_mul(ns, n + p + m), sizeof(double), "dstep")) return TSR_ENOMEM;   /* U, xout, yout */
    const double dt = args[4].num;
    int64_t la, lb, lc, ld;
    double *A = fn_arg_doubles(&args[0], &la), *B = fn_arg_doubles(&args[1], &lb), *C = fn_arg_doubles(&args[2], &lc), *D = fn_arg_doubles(&args[3], &ld);
    double *U = (A && B && C && D) ? (double *)malloc((size_t)(ns * m) * sizeof(double)) : NULL;
    double *xout = U ? (double *)malloc((size_t)(ns * n) * sizeof(double)) : NULL;
    double *yout = xout ? (double *)malloc((size_t)(ns * p) * sizeof(double)) : NULL;
    int rc = (!A || !B || !C || !D || !U || !xout || !yout) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) { for (int64_t i = 0; i < ns * m; i++) U[i] = 1.0; sig_dlsim_core(A, n, B, m, C, p, D, U, ns, NULL, xout, yout); }
    if (rc == TSR_OK) {
        double *rt = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){ns});
        double *ry = (double *)fn_result_array(&res[1], TSR_F64, 2, (int64_t[]){ns, p});
        if (!rt || !ry) rc = TSR_ENOMEM; else { sig_linspace_dt(rt, ns, dt); memcpy(ry, yout, (size_t)(ns * p) * sizeof(double)); }
    }
    free(U); free(xout); free(yout);
    fn_free_doubles(A, la); fn_free_doubles(B, lb); fn_free_doubles(C, lc); fn_free_doubles(D, ld);
    return rc;
}

/* ---- partial-fraction expansion (scipy.signal) ---- */

enum { RT_MIN, RT_MAX, RT_AVG };
static int sig_rtype(const tsr_arg *a, int dflt)
{
    if (!a || a->kind != 2 || !a->str) return dflt;
    if (!strcmp(a->str, "max") || !strcmp(a->str, "maximum")) return RT_MAX;
    if (!strcmp(a->str, "min") || !strcmp(a->str, "minimum")) return RT_MIN;
    if (!strcmp(a->str, "avg") || !strcmp(a->str, "mean")) return RT_AVG;
    return dflt;
}

/* reduce a group of complex values per rtype (min/max compare real then imag; avg = mean) */
static double complex sig_creduce(const double complex *v, int64_t n, int rt)
{
    if (rt == RT_AVG) { double complex s = 0; for (int64_t i = 0; i < n; i++) s += v[i]; return s / (double)n; }
    double complex best = v[0];
    for (int64_t i = 1; i < n; i++) {
        const int gt = (creal(v[i]) > creal(best)) || (creal(v[i]) == creal(best) && cimag(v[i]) > cimag(best));
        if ((rt == RT_MAX) == (gt != 0) && v[i] != best) best = v[i];
    }
    return best;
}

/* unique_roots(p, tol=1e-3, rtype='min'): group roots within Euclidean tol, in input order
   (scipy.signal.unique_roots). Returns (unique complex, multiplicity int64). */
static int r_unique_roots(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t n; double complex *p = read_carr(&args[0], &n); if (!p) return TSR_ENOMEM;
    const double tol = (nargs > 1 && args[1].kind == 1) ? args[1].num : 1e-3;
    const int rt = sig_rtype(nargs > 2 ? &args[2] : NULL, RT_MIN);
    unsigned char *used = (unsigned char *)calloc((size_t)(n > 0 ? n : 1), 1);
    double complex *uq = (double complex *)malloc(sizeof(double complex) * (size_t)(n > 0 ? n : 1));
    int64_t *mult = (int64_t *)malloc(sizeof(int64_t) * (size_t)(n > 0 ? n : 1));
    double complex *grp = (double complex *)malloc(sizeof(double complex) * (size_t)(n > 0 ? n : 1));
    int rc = TSR_OK;
    if (!used || !uq || !mult || !grp) rc = TSR_ENOMEM;
    else {
        int64_t nu = 0;
        for (int64_t i = 0; i < n; i++) {
            if (used[i]) continue;
            int64_t g = 0;
            for (int64_t j = 0; j < n; j++) {
                if (used[j]) continue;
                const double dr = creal(p[j]) - creal(p[i]), di = cimag(p[j]) - cimag(p[i]);
                if (sqrt(dr * dr + di * di) <= tol) { grp[g++] = p[j]; used[j] = 1; }
            }
            uq[nu] = sig_creduce(grp, g, rt); mult[nu] = g; nu++;
        }
        double *ou = (double *)fn_result_array(&res[0], TSR_C128, 1, (int64_t[]){nu});
        int64_t *om = (int64_t *)fn_result_array(&res[1], TSR_I64, 1, (int64_t[]){nu});
        if (!ou || !om) rc = TSR_ENOMEM;
        else { for (int64_t i = 0; i < nu; i++) { ou[2 * i] = creal(uq[i]); ou[2 * i + 1] = cimag(uq[i]); om[i] = mult[i]; } }
    }
    free(used); free(uq); free(mult); free(grp); free(p);
    return rc;
}

/* real polynomial multiply (highest-first), r = a*b, length na+nb-1 (malloc'd; *nr set, -1 on OOM) */
static double *rp_mul(const double *a, int64_t na, const double *b, int64_t nb, int64_t *nr)
{
    const int64_t n = na + nb - 1;
    double *r = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    if (!r) { *nr = -1; return NULL; }
    for (int64_t i = 0; i < na; i++) for (int64_t j = 0; j < nb; j++) r[i + j] += a[i] * b[j];
    *nr = n; return r;
}

/* real polynomial add (highest-first, tail-aligned), r = a + b; length max(na,nb) (malloc'd) */
static double *rp_add(const double *a, int64_t na, const double *b, int64_t nb, int64_t *nr)
{
    const int64_t n = (na > nb) ? na : nb;
    double *r = (double *)calloc((size_t)(n > 0 ? n : 1), sizeof(double));
    if (!r) { *nr = -1; return NULL; }
    for (int64_t t = 0; t < n; t++) {
        const double av = (t < na) ? a[na - 1 - t] : 0.0, bv = (t < nb) ? b[nb - 1 - t] : 0.0;
        r[n - 1 - t] = av + bv;
    }
    *nr = n; return r;
}

/* _group_poles: adjacent grouping (scipy.signal._group_poles); representative is each run's first pole. */
static void sig_group_poles(const double *p, int64_t n, double tol, double *uq, int64_t *mult, int64_t *nu)
{
    int64_t k = 0;
    if (n == 0) { *nu = 0; return; }
    double pole = p[0]; int64_t cnt = 1;
    for (int64_t i = 1; i < n; i++) {
        if (fabs(p[i] - pole) <= tol) cnt++;
        else { uq[k] = pole; mult[k] = cnt; k++; pole = p[i]; cnt = 1; }
    }
    uq[k] = pole; mult[k] = cnt; k++;
    *nu = k;
}

/* _compute_factors(include_powers=True) for real poles: factors[t] = product of all (x-p_j)^m_j divided by
   (x-p_i)^(t+1) for each repeated-power term; also returns the full denominator. factors stored as rows in
   a flat buffer of width (total+1); returns total number of factors (= sum of multiplicities). */
static int sig_compute_factors(const double *up, const int64_t *mult, int64_t nu,
                               double **facs, int64_t **faclen, int64_t *nfac,
                               double **den, int64_t *nden)
{
    int64_t total = 0; for (int64_t i = 0; i < nu; i++) total += mult[i];
    const int64_t W = total + 1;                         /* max factor length */
    /* the two flat buffers are nu x W and total x W: a product past int64 is refused, never wrapped to a size */
    const int64_t nsuf = tsr_count_mul(nu, W), nfb = tsr_count_mul(total, W);
    if (nsuf < 0 || nfb < 0) { fn_set_error("residue factors: the requested size is too large"); return TSR_ENOMEM; }
    /* suffixes[i] = product_{j>i} (x-p_j)^m_j, highest-first; store flat rows of width W with lengths */
    double *suf = (double *)calloc((size_t)nsuf, sizeof(double));
    int64_t *sufn = (int64_t *)malloc(sizeof(int64_t) * (size_t)(nu > 0 ? nu : 1));
    double *facbuf = (double *)calloc((size_t)nfb, sizeof(double));
    int64_t *flen = (int64_t *)malloc(sizeof(int64_t) * (size_t)(total > 0 ? total : 1));
    if (!suf || !sufn || !facbuf || !flen) { free(suf); free(sufn); free(facbuf); free(flen); return TSR_ENOMEM; }
    int rc = TSR_OK;
    /* build suffixes from the last pole down to index 1 */
    double *cur = (double *)malloc(sizeof(double) * (size_t)W); int64_t ncur = 1;
    if (!cur) { free(suf); free(sufn); free(facbuf); free(flen); return TSR_ENOMEM; }
    cur[0] = 1.0;
    /* suffixes list in forward index: suffix[nu-1] = [1]; fill descending */
    if (nu > 0) { suf[(nu - 1) * W] = 1.0; sufn[nu - 1] = 1; }
    for (int64_t i = nu - 1; i >= 1 && rc == TSR_OK; i--) {
        const double mono[2] = {1.0, -up[i]};
        for (int64_t t = 0; t < mult[i]; t++) {
            int64_t nn; double *nx = rp_mul(cur, ncur, mono, 2, &nn);
            if (!nx) { rc = TSR_ENOMEM; break; }
            free(cur); cur = nx; ncur = nn;
        }
        if (rc == TSR_OK) { memcpy(suf + (i - 1) * W, cur, sizeof(double) * (size_t)ncur); sufn[i - 1] = ncur; }
    }
    free(cur);
    /* forward pass accumulating `current` = product_{j<i}; emit factor rows */
    double *current = (double *)malloc(sizeof(double) * (size_t)W); int64_t nce = 1;
    if (!current) rc = TSR_ENOMEM;
    else current[0] = 1.0;
    int64_t fi = 0;
    for (int64_t i = 0; i < nu && rc == TSR_OK; i++) {
        const double mono[2] = {1.0, -up[i]};
        for (int64_t t = 0; t < mult[i] && rc == TSR_OK; t++) {
            int64_t nb; double *blk = rp_mul(current, nce, suf + i * W, sufn[i], &nb);
            if (!blk) { rc = TSR_ENOMEM; break; }
            /* store into reversed position within this pole's block (reversed(block)) */
            memcpy(facbuf + (fi + (mult[i] - 1 - t)) * W, blk, sizeof(double) * (size_t)nb);
            flen[fi + (mult[i] - 1 - t)] = nb;
            free(blk);
            int64_t nn; double *nx = rp_mul(current, nce, mono, 2, &nn);
            if (!nx) { rc = TSR_ENOMEM; break; }
            free(current); current = nx; nce = nn;
        }
        fi += mult[i];
    }
    if (rc == TSR_OK) { *den = current; *nden = nce; *facs = facbuf; *faclen = flen; *nfac = total; }
    else { free(current); free(facbuf); free(flen); }
    free(suf); free(sufn);
    return rc;
}

/* shared back-end for invres/invresz; z_domain reverses polynomials (negative powers of z). */
static int sig_invres_common(const tsr_arg *args, int nargs, int z_domain, const char *who, tsr_result *res)
{
    if (args[0].kind != 3 || args[1].kind != 3) { fn_set_error("%s: r and p must be arrays", who); return TSR_EARG; }
    int64_t nr, np_, nk = 0;
    double *r = fn_arg_doubles(&args[0], &nr); if (!r) return TSR_ENOMEM;
    double *p = fn_arg_doubles(&args[1], &np_); if (!p) { fn_free_doubles(r, nr); return TSR_ENOMEM; }
    double *kk = NULL;
    if (nargs > 2 && args[2].kind == 3 && args[2].arr.ndim >= 1 && args[2].arr.shape[0] > 0) kk = fn_arg_doubles(&args[2], &nk);
    const double tol = (nargs > 3 && args[3].kind == 1) ? args[3].num : 1e-3;
    /* trim k: 'f' (front) for invres, 'b' (back) for invresz */
    int64_t ks = 0, ke = nk;
    if (kk) { if (z_domain) { while (ke > 0 && kk[ke - 1] == 0.0) ke--; } else { while (ks < ke && kk[ks] == 0.0) ks++; } }
    const int64_t nkt = ke - ks;
    double *up = (double *)malloc(sizeof(double) * (size_t)(np_ > 0 ? np_ : 1));
    int64_t *mult = (int64_t *)malloc(sizeof(int64_t) * (size_t)(np_ > 0 ? np_ : 1));
    int rc = TSR_OK;
    double *facs = NULL, *den = NULL; int64_t *flen = NULL, nfac = 0, nden = 0, nu = 0;
    if (!up || !mult) rc = TSR_ENOMEM;
    else {
        sig_group_poles(p, np_, tol, up, mult, &nu);
        rc = sig_compute_factors(up, mult, nu, &facs, &flen, &nfac, &den, &nden);
    }
    if (rc == TSR_OK && nfac != nr) { fn_set_error("%s: number of residues must match the number of poles", who); rc = TSR_EARG; }
    if (rc == TSR_OK) {
        const int64_t W = nfac + 1;
        /* numerator accumulator (highest-first in the working domain) */
        double *num = NULL; int64_t nnum = 0;
        if (nkt == 0) { num = (double *)calloc(1, sizeof(double)); nnum = 1; if (!num) rc = TSR_ENOMEM; }
        else {
            double *kt = (double *)malloc(sizeof(double) * (size_t)nkt);
            double *dd = den; int64_t ndd = nden; double *drev = NULL;
            if (z_domain) drev = (double *)malloc(sizeof(double) * (size_t)nden);
            if (!kt || (z_domain && !drev)) rc = TSR_ENOMEM;
            else {
                for (int64_t i = 0; i < nkt; i++) kt[i] = z_domain ? kk[ke - 1 - i] : kk[ks + i];   /* k[::-1] for z */
                if (z_domain) { for (int64_t i = 0; i < nden; i++) drev[i] = den[nden - 1 - i]; dd = drev; }
                num = rp_mul(kt, nkt, dd, ndd, &nnum);
                if (!num) rc = TSR_ENOMEM;
            }
            free(kt); free(drev);
        }
        for (int64_t i = 0; i < nfac && rc == TSR_OK; i++) {
            double *fac = facs + i * W; int64_t nf = flen[i];
            double *scaled = (double *)malloc(sizeof(double) * (size_t)nf);
            if (!scaled) { rc = TSR_ENOMEM; break; }
            for (int64_t t = 0; t < nf; t++) scaled[t] = r[i] * (z_domain ? fac[nf - 1 - t] : fac[t]);   /* factor[::-1] for z */
            int64_t nsum; double *s = rp_add(num, nnum, scaled, nf, &nsum);
            free(scaled); free(num);
            if (!s) { rc = TSR_ENOMEM; num = NULL; break; }
            num = s; nnum = nsum;
        }
        if (rc == TSR_OK) {
            /* invresz returns numerator[::-1]; invres returns it as-is */
            double *ob = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nnum});
            double *oa = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){nden});
            if (!ob || !oa) rc = TSR_ENOMEM;
            else { for (int64_t i = 0; i < nnum; i++) ob[i] = z_domain ? num[nnum - 1 - i] : num[i]; memcpy(oa, den, sizeof(double) * (size_t)nden); }
        }
        free(num);
    }
    free(facs); free(flen); free(den); free(up); free(mult);
    fn_free_doubles(r, nr); fn_free_doubles(p, np_); if (kk) fn_free_doubles(kk, nk);
    return rc;
}
static int r_invres(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nres; return sig_invres_common(args, nargs, 0, "invres", res); }
static int r_invresz(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nres; return sig_invres_common(args, nargs, 1, "invresz", res); }

/* complex polynomial helpers (highest-first) for residue/residuez */
static double complex cp_val(const double complex *p, int64_t n, double complex x)
{ double complex r = 0; for (int64_t i = 0; i < n; i++) r = r * x + p[i]; return r; }

static double complex *cp_mul(const double complex *a, int64_t na, const double complex *b, int64_t nb, int64_t *nr)
{
    const int64_t n = na + nb - 1;
    double complex *r = (double complex *)calloc((size_t)(n > 0 ? n : 1), sizeof(double complex));
    if (!r) { *nr = -1; return NULL; }
    for (int64_t i = 0; i < na; i++) for (int64_t j = 0; j < nb; j++) r[i + j] += a[i] * b[j];
    *nr = n; return r;
}
static double complex *cp_addsub(const double complex *a, int64_t na, const double complex *b, int64_t nb, int sub, int64_t *nr)
{
    const int64_t n = (na > nb) ? na : nb;
    double complex *r = (double complex *)calloc((size_t)(n > 0 ? n : 1), sizeof(double complex));
    if (!r) { *nr = -1; return NULL; }
    for (int64_t t = 0; t < n; t++) {
        const double complex av = (t < na) ? a[na - 1 - t] : 0.0, bv = (t < nb) ? b[nb - 1 - t] : 0.0;
        r[n - 1 - t] = sub ? av - bv : av + bv;
    }
    *nr = n; return r;
}
/* numpy.polydiv (complex): quotient length max(nu-nv+1,1), remainder with leading |.|<=1e-8 trimmed (len>=1). */
static int cp_div(const double complex *u, int64_t nu, const double complex *v, int64_t nv,
                  double complex **q, int64_t *nq, double complex **r, int64_t *nr)
{
    const int64_t m = nu - 1, n = nv - 1;
    const double complex scale = 1.0 / v[0];
    const int64_t lq = m > n ? m - n + 1 : 1;                /* m, n >= 0: no overflow */
    double complex *Q = (double complex *)calloc((size_t)lq, sizeof(double complex));
    double complex *R = (double complex *)malloc(sizeof(double complex) * (size_t)nu);
    if (!Q || !R) { free(Q); free(R); return TSR_ENOMEM; }
    memcpy(R, u, sizeof(double complex) * (size_t)nu);
    for (int64_t k = 0; k <= m - n; k++) { const double complex d = scale * R[k]; Q[k] = d; for (int64_t j = 0; j <= n; j++) R[k + j] -= d * v[j]; }
    int64_t s = 0; while (s < nu - 1 && cabs(R[s]) <= 1e-8) s++;
    const int64_t rn = nu - s;
    double complex *RR = (double complex *)malloc(sizeof(double complex) * (size_t)rn);
    if (!RR) { free(Q); free(R); return TSR_ENOMEM; }
    memcpy(RR, R + s, sizeof(double complex) * (size_t)rn); free(R);
    *q = Q; *nq = lq; *r = RR; *nr = rn;
    return TSR_OK;
}

/* complex _compute_factors(include_powers=False): one factor per unique pole = full denominator / (x-p_i)^m_i.
   factors stored as flat rows of width (total+1); den returned separately. */
static int cp_compute_factors(const double complex *up, const int64_t *mult, int64_t nu,
                              double complex **facs, int64_t **faclen, double complex **den, int64_t *nden)
{
    int64_t total = 0; for (int64_t i = 0; i < nu; i++) total += mult[i];
    const int64_t W = total + 1;
    /* the two flat buffers are nu x W and max(nu,1) x W: a product past int64 is refused, never wrapped to a size */
    const int64_t nsuf = tsr_count_mul(nu, W), nfb = tsr_count_mul(nu ? nu : 1, W);
    if (nsuf < 0 || nfb < 0) { fn_set_error("residue factors: the requested size is too large"); return TSR_ENOMEM; }
    double complex *suf = (double complex *)calloc((size_t)nsuf, sizeof(double complex));
    int64_t *sufn = (int64_t *)malloc(sizeof(int64_t) * (size_t)(nu > 0 ? nu : 1));
    double complex *facbuf = (double complex *)calloc((size_t)nfb, sizeof(double complex));
    int64_t *flen = (int64_t *)malloc(sizeof(int64_t) * (size_t)(nu > 0 ? nu : 1));
    if (!suf || !sufn || !facbuf || !flen) { free(suf); free(sufn); free(facbuf); free(flen); return TSR_ENOMEM; }
    int rc = TSR_OK;
    double complex *cur = (double complex *)malloc(sizeof(double complex) * (size_t)W); int64_t ncur = 1;
    if (!cur) { free(suf); free(sufn); free(facbuf); free(flen); return TSR_ENOMEM; }
    cur[0] = 1.0;
    if (nu > 0) { suf[(nu - 1) * W] = 1.0; sufn[nu - 1] = 1; }
    for (int64_t i = nu - 1; i >= 1 && rc == TSR_OK; i--) {
        const double complex mono[2] = {1.0, -up[i]};
        for (int64_t t = 0; t < mult[i]; t++) { int64_t nn; double complex *nx = cp_mul(cur, ncur, mono, 2, &nn); if (!nx) { rc = TSR_ENOMEM; break; } free(cur); cur = nx; ncur = nn; }
        if (rc == TSR_OK) { memcpy(suf + (i - 1) * W, cur, sizeof(double complex) * (size_t)ncur); sufn[i - 1] = ncur; }
    }
    free(cur);
    double complex *current = (double complex *)malloc(sizeof(double complex) * (size_t)W); int64_t nce = 1;
    if (!current) rc = TSR_ENOMEM;
    else current[0] = 1.0;
    for (int64_t i = 0; i < nu && rc == TSR_OK; i++) {
        int64_t nb; double complex *blk = cp_mul(current, nce, suf + i * W, sufn[i], &nb);
        if (!blk) { rc = TSR_ENOMEM; break; }
        memcpy(facbuf + i * W, blk, sizeof(double complex) * (size_t)nb); flen[i] = nb; free(blk);
        const double complex mono[2] = {1.0, -up[i]};
        for (int64_t t = 0; t < mult[i] && rc == TSR_OK; t++) { int64_t nn; double complex *nx = cp_mul(current, nce, mono, 2, &nn); if (!nx) { rc = TSR_ENOMEM; break; } free(current); current = nx; nce = nn; }
    }
    if (rc == TSR_OK) { *den = current; *nden = nce; *facs = facbuf; *faclen = flen; }
    else { free(current); free(facbuf); free(flen); }
    free(suf); free(sufn);
    return rc;
}

/* complex _compute_residues (scipy.signal._compute_residues). residues length = sum(mult). */
static int cp_compute_residues(const double complex *up, const int64_t *mult, int64_t nu,
                               const double complex *numer, int64_t nnumer, double complex **out, int64_t *nout)
{
    double complex *facs = NULL, *den = NULL; int64_t *flen = NULL, nden = 0;
    int rc = cp_compute_factors(up, mult, nu, &facs, &flen, &den, &nden);
    if (rc != TSR_OK) return rc;
    const int64_t W = nden;                              /* den length = total+1 */
    int64_t total = 0; for (int64_t i = 0; i < nu; i++) total += mult[i];
    double complex *R = (double complex *)malloc(sizeof(double complex) * (size_t)(total > 0 ? total : 1));
    if (!R) { free(facs); free(flen); free(den); return TSR_ENOMEM; }
    int64_t ri = 0;
    for (int64_t i = 0; i < nu && rc == TSR_OK; i++) {
        const double complex pole = up[i]; const int64_t m = mult[i];
        double complex *factor = facs + i * W; int64_t nf = flen[i];
        if (m == 1) { R[ri++] = cp_val(numer, nnumer, pole) / cp_val(factor, nf, pole); }
        else {
            const double complex mono[2] = {1.0, -pole};
            double complex *fq = NULL, *fd = NULL; int64_t nfq = 0, nfd = 0;
            rc = cp_div(factor, nf, mono, 2, &fq, &nfq, &fd, &nfd);
            if (rc != TSR_OK) break;
            double complex *numc = (double complex *)malloc(sizeof(double complex) * (size_t)(nnumer > 0 ? nnumer : 1));
            double complex *block = (double complex *)malloc(sizeof(double complex) * (size_t)m);
            if (!numc || !block) { free(numc); free(block); free(fq); free(fd); rc = TSR_ENOMEM; break; }
            memcpy(numc, numer, sizeof(double complex) * (size_t)nnumer); int64_t nnc = nnumer;
            for (int64_t t = 0; t < m && rc == TSR_OK; t++) {
                double complex *nq = NULL, *nn = NULL; int64_t nnq = 0, nnn = 0;
                rc = cp_div(numc, nnc, mono, 2, &nq, &nnq, &nn, &nnn);
                if (rc != TSR_OK) { free(nq); free(nn); break; }
                const double complex rr = nn[0] / fd[0];
                block[t] = rr;
                /* numc = polysub(nq_was_numer_quotient?, rr*fq) -- scipy: numer=nq; numer=polysub(numer, rr*factor) */
                double complex *scaled = (double complex *)malloc(sizeof(double complex) * (size_t)(nfq > 0 ? nfq : 1));
                if (!scaled) { free(nn); free(nq); rc = TSR_ENOMEM; break; }
                for (int64_t z = 0; z < nfq; z++) scaled[z] = rr * fq[z];
                int64_t ns; double complex *sub = cp_addsub(nq, nnq, scaled, nfq, 1, &ns);
                free(scaled); free(nn); free(nq); free(numc);
                if (!sub) { rc = TSR_ENOMEM; numc = NULL; break; }
                numc = sub; nnc = ns;
            }
            for (int64_t t = 0; t < m; t++) R[ri + t] = block[m - 1 - t];   /* reversed(block) */
            ri += m;
            free(block); free(numc); free(fq); free(fd);
        }
    }
    free(facs); free(flen); free(den);
    if (rc == TSR_OK) { *out = R; *nout = ri; } else free(R);
    return rc;
}

/* sort unique poles by magnitude (ascending, stable); carry multiplicities. */
static void cp_cmplx_sort(double complex *up, int64_t *mult, int64_t nu)
{
    for (int64_t i = 1; i < nu; i++) {
        double complex kp = up[i]; int64_t km = mult[i]; const double ka = cabs(kp);
        int64_t j = i - 1;
        while (j >= 0 && cabs(up[j]) > ka) { up[j + 1] = up[j]; mult[j + 1] = mult[j]; j--; }
        up[j + 1] = kp; mult[j + 1] = km;
    }
}

/* shared residue/residuez back-end (real b, a). z_domain selects negative powers of z. */
static int sig_residue_common(const tsr_arg *args, int nargs, int z_domain, const char *who, tsr_result *res)
{
    if (args[0].kind != 3 || args[1].kind != 3) { fn_set_error("%s: b and a must be arrays", who); return TSR_EARG; }
    int64_t nb0, na0;
    double *bb = fn_arg_doubles(&args[0], &nb0); if (!bb) return TSR_ENOMEM;
    double *aa = fn_arg_doubles(&args[1], &na0); if (!aa) { fn_free_doubles(bb, nb0); return TSR_ENOMEM; }
    const double tol = (nargs > 2 && args[2].kind == 1) ? args[2].num : 1e-3;
    const int rt = sig_rtype(nargs > 3 ? &args[3] : NULL, RT_AVG);
    /* trim_zeros: 'f' (front) for residue, 'b' (back) for residuez */
    int64_t bs = 0, be = nb0, as = 0, ae = na0;
    if (z_domain) { while (be > bs && bb[be - 1] == 0.0) be--; while (ae > as && aa[ae - 1] == 0.0) ae--; }
    else { while (bs < be && bb[bs] == 0.0) bs++; while (as < ae && aa[as] == 0.0) as++; }
    const int64_t nbt = be - bs, nat = ae - as;
    int rc = TSR_OK;
    double *aTrim = NULL; double *rootbuf = NULL;
    double complex *poles = NULL; int64_t npoles = 0;
    double complex *up = NULL; int64_t *mult = NULL; int64_t nu = 0;
    double complex *resid = NULL; int64_t nresid = 0;
    double *kout = NULL; int64_t nk = 0;
    if (nat < 1) { fn_set_error("%s: denominator `a` is zero", who); rc = TSR_EARG; }
    else {
        /* roots of the trimmed real denominator */
        aTrim = (double *)malloc(sizeof(double) * (size_t)nat);
        if (!aTrim) rc = TSR_ENOMEM;
        else {
            for (int64_t i = 0; i < nat; i++) aTrim[i] = aa[as + i];
            int64_t nz = 0; rootbuf = sig_polyroots(aTrim, nat, &nz);
            npoles = (nz > 0) ? nz : 0;
            if (nz < 0) { fn_set_error("%s: root solve failed", who); rc = TSR_EARG; }
        }
    }
    if (rc == TSR_OK) {
        /* numerator polynomial (complex), reversed if z_domain */
        const double a_scale = z_domain ? aa[ae - 1] : aa[as];   /* a_rev[0]=a[-1] ; a[0] for residue */
        double *bwork = (double *)malloc(sizeof(double) * (size_t)(nbt > 0 ? nbt : 1));
        double *awork = (double *)malloc(sizeof(double) * (size_t)(nat > 0 ? nat : 1));
        /* k, b = polydiv(b, a) when numerator degree >= denominator degree */
        double complex *bcx = (double complex *)malloc(sizeof(double complex) * (size_t)(nbt > 0 ? nbt : 1));
        if (!bwork || !awork || !bcx) { free(bwork); free(awork); free(bcx); rc = TSR_ENOMEM; goto emit; }
        for (int64_t i = 0; i < nbt; i++) bwork[i] = z_domain ? bb[be - 1 - i] : bb[bs + i];
        for (int64_t i = 0; i < nat; i++) awork[i] = z_domain ? aa[ae - 1 - i] : aa[as + i];
        for (int64_t i = 0; i < nbt; i++) bcx[i] = bwork[i];
        int64_t nbcx = nbt;
        if (nbt == 0) { /* numerator is zero: residues all zero, k empty */
            nresid = npoles; resid = (double complex *)calloc((size_t)(npoles > 0 ? npoles : 1), sizeof(double complex));
            /* sorted poles for output */
            double complex *ps = (double complex *)malloc(sizeof(double complex) * (size_t)(npoles > 0 ? npoles : 1));
            int64_t *m1 = (int64_t *)malloc(sizeof(int64_t) * (size_t)(npoles > 0 ? npoles : 1));
            poles = (double complex *)malloc(sizeof(double complex) * (size_t)(npoles > 0 ? npoles : 1));
            if (!resid || !ps || !m1 || !poles) rc = TSR_ENOMEM;
            else {
                for (int64_t i = 0; i < npoles; i++) { ps[i] = rootbuf[2 * i] + I * rootbuf[2 * i + 1]; m1[i] = 1; }
                cp_cmplx_sort(ps, m1, npoles);
                for (int64_t i = 0; i < npoles; i++) poles[i] = ps[i];
            }
            free(rootbuf); rootbuf = NULL;
            free(ps); free(m1);
            up = NULL; nk = 0;
            free(bcx); free(bwork); free(awork);
            goto emit;
        }
        if (nbt >= nat) {
            double complex *acx = (double complex *)malloc(sizeof(double complex) * (size_t)nat);
            double complex *q = NULL, *r = NULL; int64_t nq = 0, nr = 0;
            if (!acx) rc = TSR_ENOMEM;
            else {
                for (int64_t i = 0; i < nat; i++) acx[i] = awork[i];
                rc = cp_div(bcx, nbcx, acx, nat, &q, &nq, &r, &nr);
                free(acx);
            }
            if (rc == TSR_OK) kout = (double *)malloc(sizeof(double) * (size_t)(nq > 0 ? nq : 1));
            if (rc == TSR_OK && !kout) rc = TSR_ENOMEM;
            if (rc == TSR_OK) { for (int64_t i = 0; i < nq; i++) kout[i] = creal(q[i]); nk = nq; free(bcx); bcx = r; nbcx = nr; free(q); }
            else { free(q); free(r); }
        }
        if (rc == TSR_OK) {
            /* unique_roots on the (unsorted) complex poles, then cmplx_sort */
            up = (double complex *)malloc(sizeof(double complex) * (size_t)(npoles > 0 ? npoles : 1));
            mult = (int64_t *)malloc(sizeof(int64_t) * (size_t)(npoles > 0 ? npoles : 1));
            double complex *grp = (double complex *)malloc(sizeof(double complex) * (size_t)(npoles > 0 ? npoles : 1));
            unsigned char *used = (unsigned char *)calloc((size_t)(npoles > 0 ? npoles : 1), 1);
            double complex *pc = (double complex *)malloc(sizeof(double complex) * (size_t)(npoles > 0 ? npoles : 1));
            if (!up || !mult || !grp || !used || !pc) {
                free(grp); free(used); free(pc); free(bcx); free(bwork); free(awork);
                rc = TSR_ENOMEM; goto emit;
            }
            for (int64_t i = 0; i < npoles; i++) pc[i] = rootbuf[2 * i] + I * rootbuf[2 * i + 1];
            nu = 0;
            for (int64_t i = 0; i < npoles; i++) {
                if (used[i]) continue;
                int64_t g = 0;
                for (int64_t j = 0; j < npoles; j++) { if (used[j]) continue; const double dr = creal(pc[j]) - creal(pc[i]), di = cimag(pc[j]) - cimag(pc[i]); if (sqrt(dr * dr + di * di) <= tol) { grp[g++] = pc[j]; used[j] = 1; } }
                up[nu] = sig_creduce(grp, g, rt); mult[nu] = g; nu++;
            }
            free(grp); free(used); free(pc);
            cp_cmplx_sort(up, mult, nu);
            /* numerator for compute_residues (residuez uses 1/unique_poles) */
            double complex *cpoles = up;
            double complex *recip = NULL;
            if (z_domain) {
                recip = (double complex *)malloc(sizeof(double complex) * (size_t)(nu > 0 ? nu : 1));
                if (recip) { for (int64_t i = 0; i < nu; i++) recip[i] = 1.0 / up[i]; }
                cpoles = recip;
            }
            rc = cpoles ? cp_compute_residues(cpoles, mult, nu, bcx, nbcx, &resid, &nresid) : TSR_ENOMEM;
            free(recip);
            double complex *pexp = NULL;
            if (rc == TSR_OK) {
                pexp = (double complex *)malloc(sizeof(double complex) * (size_t)(nresid > 0 ? nresid : 1));
                if (!pexp) rc = TSR_ENOMEM;
            }
            if (rc == TSR_OK) {
                /* expand poles and scale residues */
                int64_t idx = 0;
                for (int64_t i = 0; i < nu; i++) for (int64_t t = 0; t < mult[i]; t++) pexp[idx++] = up[i];
                if (z_domain) {
                    int64_t pidx = 0;
                    for (int64_t i = 0; i < nu; i++) for (int64_t t = 0; t < mult[i]; t++) { const double complex pw = cpow(-up[i], (double)(t + 1)); resid[pidx] = resid[pidx] * pw / a_scale; pidx++; }
                } else { for (int64_t i = 0; i < nresid; i++) resid[i] = resid[i] / a_scale; }
                poles = pexp; npoles = nresid;
            }
        }
        free(bcx); free(bwork); free(awork);
    }
emit:
    if (rc == TSR_OK) {
        double *orr = (double *)fn_result_array(&res[0], TSR_C128, 1, (int64_t[]){nresid});
        double *opp = (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){npoles});
        double *okk = (double *)fn_result_array(&res[2], TSR_F64, 1, (int64_t[]){nk});
        if (!orr || !opp || !okk) rc = TSR_ENOMEM;
        else {
            for (int64_t i = 0; i < nresid; i++) { orr[2 * i] = creal(resid[i]); orr[2 * i + 1] = cimag(resid[i]); }
            for (int64_t i = 0; i < npoles; i++) { opp[2 * i] = creal(poles[i]); opp[2 * i + 1] = cimag(poles[i]); }
            for (int64_t i = 0; i < nk; i++) okk[i] = z_domain ? kout[nk - 1 - i] : kout[i];   /* k_rev[::-1] for z */
        }
    }
    free(resid); free(poles); free(rootbuf); free(up); free(mult); free(kout); free(aTrim);
    fn_free_doubles(bb, nb0); fn_free_doubles(aa, na0);
    return rc;
}
static int r_residue(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nres; return sig_residue_common(args, nargs, 0, "residue", res); }
static int r_residuez(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nres; return sig_residue_common(args, nargs, 1, "residuez", res); }

/* ---- analog lowpass-prototype transforms (scipy.signal) ---- */

static double sig_comb(int64_t n, int64_t k)
{
    if (k < 0 || k > n) return 0.0;
    double r = 1.0;
    for (int64_t i = 0; i < k; i++) r = r * (double)(n - i) / (double)(i + 1);
    return r;
}

/* Polynomial multiply (lowest-first coefficients): r = a * b, length na+nb-1; r must not alias a or b. */
static void sig_polymul_lo(const double *a, int64_t na, const double *b, int64_t nb, double *r)
{
    const int64_t nr = na + nb - 1;
    for (int64_t i = 0; i < nr; i++) r[i] = 0.0;
    for (int64_t i = 0; i < na; i++) for (int64_t j = 0; j < nb; j++) r[i + j] += a[i] * b[j];
}

/* Emit normalize(bp, ap) into res; consumes bp/ap (caller frees). */
static int sig_emit_normalized(const double *bp, int64_t nbp, const double *ap, int64_t nap, tsr_result *res)
{
    double *b2 = NULL, *a2 = NULL; int64_t nb2 = 0, na2 = 0;
    if (sig_normalize(bp, nbp, ap, nap, &b2, &nb2, &a2, &na2) != 0) { fn_set_error("transform: normalize failed"); return TSR_EARG; }
    int rc = TSR_OK;
    double *ob = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nb2});
    double *oa = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){na2});
    if (!ob || !oa) rc = TSR_ENOMEM; else { memcpy(ob, b2, sizeof(double) * (size_t)nb2); memcpy(oa, a2, sizeof(double) * (size_t)na2); }
    free(b2); free(a2);
    return rc;
}

/* lp2lp(b, a, wo=1.0): transform a lowpass analog prototype to a different cutoff (scipy.signal.lp2lp). */
static int r_lp2lp(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t nb, na; double *b = fn_arg_doubles(&args[0], &nb); if (!b) return TSR_ENOMEM;
    double *a = fn_arg_doubles(&args[1], &na); if (!a) { fn_free_doubles(b, nb); return TSR_ENOMEM; }
    if (nb < 1 || na < 1) { fn_free_doubles(b, nb); fn_free_doubles(a, na); fn_set_error("lp2lp: b and a must be non-empty"); return TSR_EARG; }
    const double wo = (nargs > 2 && args[2].kind == 1) ? args[2].num : 1.0;
    const int64_t M = na > nb ? na : nb;
    const int64_t start1 = nb > na ? nb - na : 0, start2 = na > nb ? na - nb : 0;
    const double ps1 = pow(wo, (double)(M - 1 - start1));
    double *bb = (double *)malloc(sizeof(double) * (size_t)nb), *aa = (double *)malloc(sizeof(double) * (size_t)na);
    int rc = TSR_OK;
    if (!bb || !aa) rc = TSR_ENOMEM;
    else {
        for (int64_t i = 0; i < nb; i++) bb[i] = b[i] * ps1 / pow(wo, (double)(M - 1 - (start2 + i)));
        for (int64_t i = 0; i < na; i++) aa[i] = a[i] * ps1 / pow(wo, (double)(M - 1 - (start1 + i)));
        rc = sig_emit_normalized(bb, nb, aa, na, res);
    }
    free(bb); free(aa); fn_free_doubles(b, nb); fn_free_doubles(a, na);
    return rc;
}

/* lp2hp(b, a, wo=1.0): lowpass analog prototype to highpass (scipy.signal.lp2hp). */
static int r_lp2hp(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t nb, na; double *b = fn_arg_doubles(&args[0], &nb); if (!b) return TSR_ENOMEM;
    double *a = fn_arg_doubles(&args[1], &na); if (!a) { fn_free_doubles(b, nb); return TSR_ENOMEM; }
    if (nb < 1 || na < 1) { fn_free_doubles(b, nb); fn_free_doubles(a, na); fn_set_error("lp2hp: b and a must be non-empty"); return TSR_EARG; }
    const double wo = (nargs > 2 && args[2].kind == 1) ? args[2].num : 1.0;
    const int64_t M = na > nb ? na : nb;
    double *pwo = (double *)malloc(sizeof(double) * (size_t)M);
    int rc = TSR_OK;
    if (!pwo) { fn_free_doubles(b, nb); fn_free_doubles(a, na); return TSR_ENOMEM; }
    for (int64_t i = 0; i < M; i++) pwo[i] = (wo != 1.0) ? pow(wo, (double)i) : 1.0;
    const int64_t L = na >= nb ? na : nb;
    double *outb = (double *)calloc((size_t)L, sizeof(double)), *outa = (double *)calloc((size_t)L, sizeof(double));
    if (!outb || !outa) rc = TSR_ENOMEM;
    else {
        if (na >= nb) {
            for (int64_t i = 0; i < na; i++) outa[i] = a[na - 1 - i] * pwo[i];
            for (int64_t i = 0; i < nb; i++) outb[i] = b[nb - 1 - i] * pwo[i];
        } else {
            for (int64_t i = 0; i < nb; i++) outb[i] = b[nb - 1 - i] * pwo[i];
            for (int64_t i = 0; i < na; i++) outa[i] = a[na - 1 - i] * pwo[i];
        }
        rc = sig_emit_normalized(outb, L, outa, L, res);
    }
    free(pwo); free(outb); free(outa); fn_free_doubles(b, nb); fn_free_doubles(a, na);
    return rc;
}

/* lp2bp(b, a, wo=1.0, bw=1.0): lowpass analog prototype to bandpass (scipy.signal.lp2bp). */
static int r_lp2bp(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t nb, na; double *b = fn_arg_doubles(&args[0], &nb); if (!b) return TSR_ENOMEM;
    double *a = fn_arg_doubles(&args[1], &na); if (!a) { fn_free_doubles(b, nb); return TSR_ENOMEM; }
    if (nb < 1 || na < 1) { fn_free_doubles(b, nb); fn_free_doubles(a, na); fn_set_error("lp2bp: b and a must be non-empty"); return TSR_EARG; }
    const double wo = (nargs > 2 && args[2].kind == 1) ? args[2].num : 1.0;
    const double bw = (nargs > 3 && args[3].kind == 1) ? args[3].num : 1.0;
    const int64_t N = nb - 1, D = na - 1, ma = N > D ? N : D, Np = N + ma, Dp = D + ma;
    const double wosq = wo * wo;
    double *bp = (double *)calloc((size_t)(Np + 1), sizeof(double)), *ap = (double *)calloc((size_t)(Dp + 1), sizeof(double));
    int rc = TSR_OK;
    if (!bp || !ap) rc = TSR_ENOMEM;
    else {
        for (int64_t j = 0; j <= Np; j++) { double v = 0.0;
            for (int64_t i = 0; i <= N; i++) for (int64_t k = 0; k <= i; k++) if (ma - i + 2 * k == j) v += sig_comb(i, k) * b[N - i] * pow(wosq, (double)(i - k)) / pow(bw, (double)i);
            bp[Np - j] = v; }
        for (int64_t j = 0; j <= Dp; j++) { double v = 0.0;
            for (int64_t i = 0; i <= D; i++) for (int64_t k = 0; k <= i; k++) if (ma - i + 2 * k == j) v += sig_comb(i, k) * a[D - i] * pow(wosq, (double)(i - k)) / pow(bw, (double)i);
            ap[Dp - j] = v; }
        rc = sig_emit_normalized(bp, Np + 1, ap, Dp + 1, res);
    }
    free(bp); free(ap); fn_free_doubles(b, nb); fn_free_doubles(a, na);
    return rc;
}

/* lp2bs(b, a, wo=1.0, bw=1.0): lowpass analog prototype to bandstop (scipy.signal.lp2bs). */
static int r_lp2bs(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t nb, na; double *b = fn_arg_doubles(&args[0], &nb); if (!b) return TSR_ENOMEM;
    double *a = fn_arg_doubles(&args[1], &na); if (!a) { fn_free_doubles(b, nb); return TSR_ENOMEM; }
    if (nb < 1 || na < 1) { fn_free_doubles(b, nb); fn_free_doubles(a, na); fn_set_error("lp2bs: b and a must be non-empty"); return TSR_EARG; }
    const double wo = (nargs > 2 && args[2].kind == 1) ? args[2].num : 1.0;
    const double bw = (nargs > 3 && args[3].kind == 1) ? args[3].num : 1.0;
    const int64_t N = nb - 1, D = na - 1, M = N > D ? N : D, Np = 2 * M, Dp = 2 * M;
    const double wosq = wo * wo;
    double *bp = (double *)calloc((size_t)(Np + 1), sizeof(double)), *ap = (double *)calloc((size_t)(Dp + 1), sizeof(double));
    int rc = TSR_OK;
    if (!bp || !ap) rc = TSR_ENOMEM;
    else {
        for (int64_t j = 0; j <= Np; j++) { double v = 0.0;
            for (int64_t i = 0; i <= N; i++) for (int64_t k = 0; k <= M - i; k++) if (i + 2 * k == j) v += sig_comb(M - i, k) * b[N - i] * pow(wosq, (double)(M - i - k)) * pow(bw, (double)i);
            bp[Np - j] = v; }
        for (int64_t j = 0; j <= Dp; j++) { double v = 0.0;
            for (int64_t i = 0; i <= D; i++) for (int64_t k = 0; k <= M - i; k++) if (i + 2 * k == j) v += sig_comb(M - i, k) * a[D - i] * pow(wosq, (double)(M - i - k)) * pow(bw, (double)i);
            ap[Dp - j] = v; }
        rc = sig_emit_normalized(bp, Np + 1, ap, Dp + 1, res);
    }
    free(bp); free(ap); fn_free_doubles(b, nb); fn_free_doubles(a, na);
    return rc;
}

/* bilinear(b, a, fs=1.0): bilinear transform of an analog filter to a digital one (scipy.signal.bilinear). */
static int r_bilinear(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t nb0, na0; double *b0 = fn_arg_doubles(&args[0], &nb0); if (!b0) return TSR_ENOMEM;
    double *a0 = fn_arg_doubles(&args[1], &na0); if (!a0) { fn_free_doubles(b0, nb0); return TSR_ENOMEM; }
    const double fs = (nargs > 2 && args[2].kind == 1) ? args[2].num : 1.0;
    int64_t bs = 0; while (bs < nb0 - 1 && b0[bs] == 0.0) bs++;   /* trim leading zeros */
    int64_t as = 0; while (as < na0 - 1 && a0[as] == 0.0) as++;
    const double *b = b0 + bs, *a = a0 + as;
    const int64_t nb = nb0 - bs, na = na0 - as;
    const int64_t Ndeg = (nb > na ? nb : na) - 1;             /* output degree */
    const double fac = sqrt(2.0 * fs);
    const double P[2] = {1.0 / fac, 1.0 / fac};               /* (z+1)/fac, lowest-first */
    const double Q[2] = {-fac, fac};                          /* (z-1)*fac, lowest-first */
    double *num = (double *)calloc((size_t)(Ndeg + 1), sizeof(double));
    double *den = (double *)calloc((size_t)(Ndeg + 1), sizeof(double));
    double *tp = (double *)malloc(sizeof(double) * (size_t)(Ndeg + 2));   /* P^m accumulator */
    double *tq = (double *)malloc(sizeof(double) * (size_t)(Ndeg + 2));   /* Q^m accumulator */
    double *tmp = (double *)malloc(sizeof(double) * (size_t)(Ndeg + 2));
    double *term = (double *)malloc(sizeof(double) * (size_t)(Ndeg + 2));
    int rc = TSR_OK;
    if (!num || !den || !tp || !tq || !tmp || !term) rc = TSR_ENOMEM;
    else {
        for (int pass = 0; pass < 2; pass++) {
            const double *c = pass ? a : b; const int64_t nc = pass ? na : nb; double *acc = pass ? den : num;
            for (int64_t q = 0; q < nc; q++) {
                const int64_t ep = Ndeg - q, eq = q;          /* P^ep * Q^eq, degree ep+eq = Ndeg */
                int64_t lp = 1; tp[0] = 1.0;                  /* P^ep (lowest-first) */
                for (int64_t m = 0; m < ep; m++) { sig_polymul_lo(tp, lp, P, 2, tmp); lp += 1; memcpy(tp, tmp, sizeof(double) * (size_t)lp); }
                int64_t lq = 1; tq[0] = 1.0;                  /* Q^eq */
                for (int64_t m = 0; m < eq; m++) { sig_polymul_lo(tq, lq, Q, 2, tmp); lq += 1; memcpy(tq, tmp, sizeof(double) * (size_t)lq); }
                sig_polymul_lo(tp, lp, tq, lq, term);         /* degree Ndeg -> length Ndeg+1 */
                const double cf = c[nc - 1 - q];              /* c[::-1][q] */
                for (int64_t t = 0; t <= Ndeg; t++) acc[t] += cf * term[t];
            }
        }
        /* reverse to highest-first, then normalize */
        double *bh = (double *)malloc(sizeof(double) * (size_t)(Ndeg + 1)), *ah = (double *)malloc(sizeof(double) * (size_t)(Ndeg + 1));
        if (!bh || !ah) rc = TSR_ENOMEM;
        else { for (int64_t i = 0; i <= Ndeg; i++) { bh[i] = num[Ndeg - i]; ah[i] = den[Ndeg - i]; } rc = sig_emit_normalized(bh, Ndeg + 1, ah, Ndeg + 1, res); }
        free(bh); free(ah);
    }
    free(num); free(den); free(tp); free(tq); free(tmp); free(term);
    fn_free_doubles(b0, nb0); fn_free_doubles(a0, na0);
    return rc;
}

/* ---- frequency response (analog freqs, zpk forms) ---- */

/* complex divide via Smith's method, matching numpy's npy_cdivide (as r_freqz does). */
static double complex sig_cdiv(double complex num, double complex den)
{
    const double nr = creal(num), ni = cimag(num), dr = creal(den), di = cimag(den);
    double hr, hi;
    if (fabs(dr) >= fabs(di)) { const double rat = di / dr, scl = 1.0 / (dr + di * rat); hr = (nr + ni * rat) * scl; hi = (ni - nr * rat) * scl; }
    else { const double rat = dr / di, scl = 1.0 / (dr * rat + di); hr = (nr * rat + ni) * scl; hi = (ni * rat - nr) * scl; }
    return hr + I * hi;
}

/* freqs(b, a, worN): analog frequency response H(jw) = polyval(b, jw)/polyval(a, jw) at the given frequencies
   (scipy.signal.freqs; worN must be an explicit 1-D frequency array). Returns (w, h). */
static int r_freqs(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 3 || args[1].kind != 3) { fn_set_error("freqs: b and a must be 1-D arrays"); return TSR_EARG; }
    if (args[2].kind != 3 || args[2].arr.ndim != 1) { fn_set_error("freqs: worN must be a 1-D array of frequencies"); return TSR_EARG; }
    int64_t nb, na, nw; double *b = fn_arg_doubles(&args[0], &nb); if (!b) return TSR_ENOMEM;
    double *a = fn_arg_doubles(&args[1], &na); if (!a) { fn_free_doubles(b, nb); return TSR_ENOMEM; }
    if (nb < 1 || na < 1) { fn_free_doubles(b, nb); fn_free_doubles(a, na); fn_set_error("freqs: b and a must be non-empty"); return TSR_EARG; }
    double *wv = fn_arg_doubles(&args[2], &nw); if (!wv) { fn_free_doubles(b, nb); fn_free_doubles(a, na); return TSR_ENOMEM; }
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nw});
    double *h = w ? (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){nw}) : NULL;
    int rc = TSR_OK;
    if (!w || !h) rc = TSR_ENOMEM;
    else for (int64_t j = 0; j < nw; j++) {
        const double complex s = I * wv[j];
        double complex num = b[0], den = a[0];
        for (int64_t k = 1; k < nb; k++) num = num * s + b[k];
        for (int64_t k = 1; k < na; k++) den = den * s + a[k];
        const double complex hv = sig_cdiv(num, den);
        w[j] = wv[j]; h[2 * j] = creal(hv); h[2 * j + 1] = cimag(hv);
    }
    fn_free_doubles(b, nb); fn_free_doubles(a, na); fn_free_doubles(wv, nw);
    return rc;
}

/* freqs_zpk(z, p, k, worN): analog response H(jw) = k*prod(jw - z)/prod(jw - p) (scipy.signal.freqs_zpk;
   worN an explicit 1-D frequency array). Returns (w, h). */
static int r_freqs_zpk(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[3].kind != 3 || args[3].arr.ndim != 1) { fn_set_error("freqs_zpk: worN must be a 1-D array of frequencies"); return TSR_EARG; }
    int64_t nz, np_, nw; double complex *z = read_carr(&args[0], &nz); if (!z) return TSR_ENOMEM;
    double complex *p = read_carr(&args[1], &np_); if (!p) { free(z); return TSR_ENOMEM; }
    const double k = (args[2].kind == 1) ? args[2].num : 1.0;
    double *wv = fn_arg_doubles(&args[3], &nw); if (!wv) { free(z); free(p); return TSR_ENOMEM; }
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nw});
    double *h = w ? (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){nw}) : NULL;
    int rc = TSR_OK;
    if (!w || !h) rc = TSR_ENOMEM;
    else for (int64_t j = 0; j < nw; j++) {
        const double complex s = I * wv[j];
        double complex num = 1.0, den = 1.0;
        for (int64_t i = 0; i < nz; i++) num *= (s - z[i]);
        for (int64_t i = 0; i < np_; i++) den *= (s - p[i]);
        const double complex hv = k * sig_cdiv(num, den);
        w[j] = wv[j]; h[2 * j] = creal(hv); h[2 * j + 1] = cimag(hv);
    }
    free(z); free(p); fn_free_doubles(wv, nw);
    return rc;
}

/* freqz_zpk(z, p, k, worN=512, whole=False): digital response H(e^jw) = k*prod(e^jw - z)/prod(e^jw - p) on a
   linear grid [0, pi) (or [0, 2pi) if whole) (scipy.signal.freqz_zpk; fs defaults to 2*pi so w is returned raw). */
static int r_freqz_zpk(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    const int64_t N = (nargs > 3 && args[3].kind == 1) ? sig_i64(&args[3]) : 512;
    const int whole = (nargs > 4 && (args[4].kind == 1 || args[4].kind == 4)) ? args[4].num != 0 : 0;
    if (N <= 0) { fn_set_error("freqz_zpk: worN must be positive"); return TSR_EARG; }
    int64_t nz, np_; double complex *z = read_carr(&args[0], &nz); if (!z) return TSR_ENOMEM;
    double complex *p = read_carr(&args[1], &np_); if (!p) { free(z); return TSR_ENOMEM; }
    const double k = (args[2].kind == 1) ? args[2].num : 1.0;
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){N});
    double *h = w ? (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){N}) : NULL;
    int rc = TSR_OK;
    if (!w || !h) rc = TSR_ENOMEM;
    else {
        const double step = (whole ? 2.0 * M_PI : M_PI) / (double)N;
        for (int64_t j = 0; j < N; j++) {
            const double wj = (double)j * step;
            const double complex zm1 = cos(wj) + I * sin(wj);
            double complex num = 1.0, den = 1.0;
            for (int64_t i = 0; i < nz; i++) num *= (zm1 - z[i]);
            for (int64_t i = 0; i < np_; i++) den *= (zm1 - p[i]);
            const double complex hv = k * sig_cdiv(num, den);
            w[j] = wj; h[2 * j] = creal(hv); h[2 * j + 1] = cimag(hv);
        }
    }
    free(z); free(p);
    return rc;
}

/* numpy.unwrap (period 2*pi, discont pi), in place over an array of radians. Matches numpy exactly:
   ddmod = mod(diff+pi, 2pi)-pi; the -pi boundary with a positive jump maps to +pi; corrections only where
   |diff| >= pi; the cumulative correction is added to the tail. */
static void sig_unwrap(double *p, int64_t n)
{
    if (n < 2) return;
    double run = 0.0, prev = p[0];
    for (int64_t i = 0; i + 1 < n; i++) {
        const double dd = p[i + 1] - prev;                 /* prev holds the ORIGINAL p[i] */
        double m = fmod(dd + M_PI, 2.0 * M_PI);
        if (m < 0.0) m += 2.0 * M_PI;
        double ddmod = m - M_PI;
        if (ddmod == -M_PI && dd > 0.0) ddmod = M_PI;
        double corr = (fabs(dd) < M_PI) ? 0.0 : (ddmod - dd);
        run += corr;
        prev = p[i + 1];                                   /* save original before mutating */
        p[i + 1] += run;
    }
}

/* bode((num, den), w): continuous-system Bode response (scipy.signal.bode, transfer-function form, explicit w).
   H(jw) = polyval(num, jw)/polyval(den, jw); returns (w, 20*log10|H|, unwrap(angle H)*180/pi). */
static int r_bode(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 3 || args[1].kind != 3) { fn_set_error("bode: num and den must be 1-D arrays"); return TSR_EARG; }
    if (args[2].kind != 3 || args[2].arr.ndim != 1) { fn_set_error("bode: w must be a 1-D array of frequencies"); return TSR_EARG; }
    int64_t nb, na, nw; double *b = fn_arg_doubles(&args[0], &nb); if (!b) return TSR_ENOMEM;
    double *a = fn_arg_doubles(&args[1], &na); if (!a) { fn_free_doubles(b, nb); return TSR_ENOMEM; }
    if (nb < 1 || na < 1) { fn_free_doubles(b, nb); fn_free_doubles(a, na); fn_set_error("bode: b and a must be non-empty"); return TSR_EARG; }
    double *wv = fn_arg_doubles(&args[2], &nw); if (!wv) { fn_free_doubles(b, nb); fn_free_doubles(a, na); return TSR_ENOMEM; }
    double *w   = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nw});
    double *mag = w ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){nw}) : NULL;
    double *ph  = mag ? (double *)fn_result_array(&res[2], TSR_F64, 1, (int64_t[]){nw}) : NULL;
    int rc = TSR_OK;
    if (!w || !mag || !ph) rc = TSR_ENOMEM;
    else {
        for (int64_t j = 0; j < nw; j++) {
            const double complex s = I * wv[j];
            double complex num = b[0], den = a[0];
            for (int64_t k = 1; k < nb; k++) num = num * s + b[k];
            for (int64_t k = 1; k < na; k++) den = den * s + a[k];
            const double complex hv = sig_cdiv(num, den);
            w[j] = wv[j];
            mag[j] = 20.0 * log10(cabs(hv));
            ph[j] = atan2(cimag(hv), creal(hv));            /* raw radians; unwrapped then scaled below */
        }
        sig_unwrap(ph, nw);
        for (int64_t j = 0; j < nw; j++) ph[j] *= 180.0 / M_PI;
    }
    fn_free_doubles(b, nb); fn_free_doubles(a, na); fn_free_doubles(wv, nw);
    return rc;
}

/* dbode((num, den, dt), worN=512): discrete-system Bode response (scipy.signal.dbode). dbode -> dfreqresp -> freqz,
   so H is evaluated on the digital grid [0, pi) (rad/sample, dt-independent) exactly as freqz. Returns
   (w, 20*log10|H|, unwrap(angle H)*180/pi). */
static int r_dbode(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[1].kind != 3 || args[0].arr.ndim != 1 || args[1].arr.ndim != 1) { fn_set_error("dbode: num and den must be 1-D arrays"); return TSR_EARG; }
    if (args[0].arr.shape[0] == 0 || args[1].arr.shape[0] == 0) { fn_set_error("dbode: num and den must be non-empty"); return TSR_EARG; }
    const int64_t N = (nargs > 2 && args[2].kind == 1) ? sig_i64(&args[2]) : 512;
    const int whole = (nargs > 3 && (args[3].kind == 1 || args[3].kind == 4)) ? args[3].num != 0 : 0;
    if (N <= 0) { fn_set_error("dbode: worN must be positive"); return TSR_EARG; }
    const int64_t nb = args[0].arr.shape[0], na = args[1].arr.shape[0];
    int64_t tb, ta; double *b = fn_arg_doubles(&args[0], &tb); if (!b) return TSR_ENOMEM;
    double *a = fn_arg_doubles(&args[1], &ta); if (!a) { fn_free_doubles(b, tb); return TSR_ENOMEM; }
    double *w   = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){N});
    double *mag = w ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){N}) : NULL;
    double *ph  = mag ? (double *)fn_result_array(&res[2], TSR_F64, 1, (int64_t[]){N}) : NULL;
    int rc = TSR_OK;
    if (!w || !mag || !ph) rc = TSR_ENOMEM;
    else {
        const double step = (whole ? 2.0 * M_PI : M_PI) / (double)N;
        for (int64_t j = 0; j < N; j++) {
            const double wj = (double)j * step;
            const double complex zm1 = cos(wj) - I * sin(wj);  /* e^{-jw}, matching r_freqz */
            double complex num = b[nb - 1], den = a[na - 1];
            for (int64_t k = nb - 2; k >= 0; k--) num = b[k] + num * zm1;
            for (int64_t k = na - 2; k >= 0; k--) den = a[k] + den * zm1;
            const double complex hv = sig_cdiv(num, den);
            w[j] = wj;
            mag[j] = 20.0 * log10(cabs(hv));
            ph[j] = atan2(cimag(hv), creal(hv));
        }
        sig_unwrap(ph, N);
        for (int64_t j = 0; j < N; j++) ph[j] *= 180.0 / M_PI;
    }
    fn_free_doubles(b, tb); fn_free_doubles(a, ta);
    return rc;
}

/* sosfreqz(sos, worN=512, whole=False): frequency response of an SOS cascade = product of the per-section
   responses (scipy.signal.sosfreqz / freqz_sos). Returns (w, h). */
static int r_sosfreqz(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 2 || args[0].arr.shape[1] != 6) { fn_set_error("sosfreqz: sos must be an (n, 6) array"); return TSR_EARG; }
    const int64_t nsec = args[0].arr.shape[0];
    const int64_t N = (nargs > 1 && args[1].kind == 1) ? sig_i64(&args[1]) : 512;
    const int whole = (nargs > 2 && (args[2].kind == 1 || args[2].kind == 4)) ? args[2].num != 0 : 0;
    if (N <= 0) { fn_set_error("sosfreqz: worN must be positive"); return TSR_EARG; }
    int64_t ns; double *sos = fn_arg_doubles(&args[0], &ns); if (!sos) return TSR_ENOMEM;
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){N});
    double *h = w ? (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){N}) : NULL;
    int rc = TSR_OK;
    if (!w || !h) rc = TSR_ENOMEM;
    else {
        const double step = (whole ? 2.0 * M_PI : M_PI) / (double)N;
        for (int64_t j = 0; j < N; j++) {
            const double wj = (double)j * step;
            const double complex zm1 = cos(wj) - I * sin(wj);
            double complex hv = 1.0;
            for (int64_t s = 0; s < nsec; s++) {
                const double *sb = sos + s * 6, *sa = sos + s * 6 + 3;
                const double complex num = sb[0] + zm1 * (sb[1] + zm1 * sb[2]);
                const double complex den = sa[0] + zm1 * (sa[1] + zm1 * sa[2]);
                hv *= sig_cdiv(num, den);
            }
            w[j] = wj; h[2 * j] = creal(hv); h[2 * j + 1] = cimag(hv);
        }
    }
    fn_free_doubles(sos, ns);
    return rc;
}

/* group_delay(b, a, w=512, whole=False): group delay -d(arg H)/dw of a digital filter (scipy.signal.group_delay).
   With c = convolve(b, a[::-1]): gd(w) = Re( sum_k k*c[k] z^k / sum_k c[k] z^k ) - (len(a)-1), z = exp(-i w);
   non-finite values (singularities) are set to 0. Returns (w, gd). */
static int r_group_delay(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[1].kind != 3) { fn_set_error("group_delay: b and a must be 1-D arrays"); return TSR_EARG; }
    const int64_t N = (nargs > 2 && args[2].kind == 1) ? sig_i64(&args[2]) : 512;
    const int whole = (nargs > 3 && (args[3].kind == 1 || args[3].kind == 4)) ? args[3].num != 0 : 0;
    if (N <= 0) { fn_set_error("group_delay: w must be positive"); return TSR_EARG; }
    int64_t nb, na; double *b = fn_arg_doubles(&args[0], &nb); if (!b) return TSR_ENOMEM;
    double *a = fn_arg_doubles(&args[1], &na); if (!a) { fn_free_doubles(b, nb); return TSR_ENOMEM; }
    if (nb < 1 || na < 1) { fn_free_doubles(b, nb); fn_free_doubles(a, na); fn_set_error("group_delay: b and a must be non-empty"); return TSR_EARG; }
    const int64_t nc = nb + na - 1;                          /* c = convolve(b, reverse(a)) */
    double *c = (double *)calloc((size_t)nc, sizeof(double));
    double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){N});
    double *gd = w ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){N}) : NULL;
    int rc = TSR_OK;
    if (!c || !w || !gd) rc = TSR_ENOMEM;
    else {
        for (int64_t i = 0; i < nb; i++) for (int64_t k = 0; k < na; k++) c[i + k] += b[i] * a[na - 1 - k];
        const double step = (whole ? 2.0 * M_PI : M_PI) / (double)N;
        for (int64_t j = 0; j < N; j++) {
            const double wj = (double)j * step;
            const double complex z = cos(wj) - I * sin(wj);
            double complex num = 0.0, den = 0.0;          /* polyval(c[::-1], z) and polyval(cr[::-1], z), Horner as numpy */
            for (int64_t k = nc - 1; k >= 0; k--) { den = den * z + c[k]; num = num * z + (double)k * c[k]; }
            const double complex ratio = sig_cdiv(num, den);
            double g = creal(ratio) - (double)(na - 1);
            if (!isfinite(g)) g = 0.0;
            w[j] = wj; gd[j] = g;
        }
    }
    free(c); fn_free_doubles(b, nb); fn_free_doubles(a, na);
    return rc;
}

/* hilbert(x, N=None): the analytic signal of a real sequence, x + i*H{x}, via the FFT (scipy.signal.hilbert).
   Xf = fft(x, N); double the positive-frequency bins and zero the negative ones; return ifft(Xf) (complex). */
static int r_hilbert(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("hilbert: x must be a 1-D real array"); return TSR_EARG; }
    /* x read in place when it is contiguous float64 (else a converted copy in xown) */
    int64_t n0; double *xown = NULL; const double *x = fn_arg_f64_view(&args[0], &n0);
    if (!x) { x = xown = fn_arg_doubles(&args[0], &n0); if (!x) return TSR_ENOMEM; }
    const int64_t N = (nargs > 1 && args[1].kind == 1) ? sig_i64(&args[1]) : n0;
    int rc = TSR_OK;
    if (N <= 0) { fn_free_doubles(xown, n0); fn_set_error("hilbert: N must be positive"); return TSR_EARG; }
    if (!sig_alloc_ok(N, 4 * sizeof(double), "hilbert")) { fn_free_doubles(xown, n0); return TSR_ENOMEM; }
    /* the forward transform reads the real input as (x, 0.0) (tsr_fft_real): the values the complex copy held,
       without building it; only a length other than N needs a zero-padded or truncated real copy */
    double *in = n0 == N ? NULL : (double *)calloc((size_t)N, sizeof(double));
    double *Xf = (double *)malloc(sizeof(double) * (size_t)(2 * N));
    double *out = (double *)fn_result_array(&res[0], TSR_C128, 1, (int64_t[]){N});
    if ((n0 != N && !in) || !Xf || !out) rc = TSR_ENOMEM;
    else {
        if (in) { const int64_t m = n0 < N ? n0 : N; for (int64_t i = 0; i < m; i++) in[i] = x[i]; }
        tsr_fft_real(N, 1, 0, in ? in : x, Xf);              /* forward FFT */
        const int64_t half = N / 2;
        if (N % 2 == 0) {
            for (int64_t k = 1; k < half; k++) { Xf[2 * k] *= 2.0; Xf[2 * k + 1] *= 2.0; }
            for (int64_t k = half + 1; k < N; k++) { Xf[2 * k] = 0.0; Xf[2 * k + 1] = 0.0; }
        } else {
            for (int64_t k = 1; k <= half; k++) { Xf[2 * k] *= 2.0; Xf[2 * k + 1] *= 2.0; }   /* half=(N-1)/2 */
            for (int64_t k = half + 1; k < N; k++) { Xf[2 * k] = 0.0; Xf[2 * k + 1] = 0.0; }
        }
        tsr_fft(N, 1, 1, Xf, out);                           /* inverse FFT (scales by 1/N) */
    }
    free(in); free(Xf); fn_free_doubles(xown, n0);
    return rc;
}

/* periodogram(x, fs=1.0, window='boxcar', nfft=None, detrend='constant', return_onesided=True,
   scaling='density'): the power spectral density estimate from a single segment (scipy.signal.periodogram,
   real x). window is 'boxcar' (default) or an explicit array. Returns (f, Pxx). */
static int r_periodogram(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("periodogram: x must be a 1-D real array"); return TSR_EARG; }
    int64_t N0; double *x = fn_arg_doubles(&args[0], &N0); if (!x) return TSR_ENOMEM;
    const double fs = (nargs > 1 && args[1].kind == 1) ? args[1].num : 1.0;
    int64_t nperseg = N0, fftlen = N0;
    if (nargs > 3 && args[3].kind == 1) { const int64_t nf = sig_i64(&args[3]); if (nf < 1) { fn_free_doubles(x, N0); fn_set_error("periodogram: nfft must be a positive integer"); return TSR_EARG; } if (nf < N0) { nperseg = nf; fftlen = nf; } else { fftlen = nf; } }
    if (!sig_alloc_ok(fftlen, 6 * sizeof(double), "periodogram")) { fn_free_doubles(x, N0); return TSR_ENOMEM; }
    int det = 1;                                             /* 1 constant, 2 linear, 0 none */
    if (nargs > 4) { if (args[4].kind == 2 && args[4].str) { det = !strcmp(args[4].str, "linear") ? 2 : (!strcmp(args[4].str, "constant") ? 1 : 1); } else if (args[4].kind == 4 && args[4].num == 0.0) det = 0; }
    const int onesided = (nargs > 5 && args[5].kind == 4) ? (args[5].num != 0.0) : 1;
    const int density = !(nargs > 6 && args[6].kind == 2 && args[6].str && !strcmp(args[6].str, "spectrum"));
    int rc = TSR_OK;
    double *win = (double *)malloc(sizeof(double) * (size_t)nperseg);
    double *seg = (double *)malloc(sizeof(double) * (size_t)nperseg);
    int64_t nwin = 0; double *warr = (nargs > 2 && args[2].kind == 3) ? fn_arg_doubles(&args[2], &nwin) : NULL;
    if (!win || !seg || (nargs > 2 && args[2].kind == 3 && !warr)) rc = TSR_ENOMEM;
    else if (warr && nwin != nperseg) { fn_set_error("periodogram: window length must equal the segment length"); rc = TSR_EARG; }
    else {
        for (int64_t i = 0; i < nperseg; i++) win[i] = warr ? warr[i] : 1.0;   /* boxcar default */
        for (int64_t i = 0; i < nperseg; i++) seg[i] = x[i];
        if (det == 1) { double m = 0; for (int64_t i = 0; i < nperseg; i++) m += seg[i]; m /= (double)nperseg; for (int64_t i = 0; i < nperseg; i++) seg[i] -= m; }
        else if (det == 2 && nperseg > 1) {                  /* subtract the least-squares line */
            double st = 0, sx = 0, stt = 0, stx = 0; const double n = (double)nperseg;
            for (int64_t i = 0; i < nperseg; i++) { st += i; sx += seg[i]; stt += (double)i * i; stx += (double)i * seg[i]; }
            const double b = (n * stx - st * sx) / (n * stt - st * st), a = (sx - b * st) / n;
            for (int64_t i = 0; i < nperseg; i++) seg[i] -= a + b * (double)i;
        }
        double sw2 = 0, sw = 0;
        for (int64_t i = 0; i < nperseg; i++) { sw2 += win[i] * win[i]; sw += win[i]; seg[i] *= win[i]; }
        const double scale = density ? 1.0 / (fs * sw2) : 1.0 / (sw * sw);
        if (onesided) {
            const int64_t nb = fftlen / 2 + 1;
            double *in = (double *)calloc((size_t)fftlen, sizeof(double));
            double *Xf = (double *)malloc(sizeof(double) * (size_t)(2 * nb));
            double *f = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nb});
            double *P = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){nb});
            if (!in || !Xf || !f || !P) rc = TSR_ENOMEM;
            else {
                for (int64_t i = 0; i < nperseg; i++) in[i] = seg[i];
                tsr_rfft(fftlen, 1, in, Xf);
                for (int64_t k = 0; k < nb; k++) { P[k] = (Xf[2 * k] * Xf[2 * k] + Xf[2 * k + 1] * Xf[2 * k + 1]) * scale; f[k] = (double)k * fs / (double)fftlen; }
                const int64_t last = (fftlen % 2) ? nb : nb - 1;   /* odd: double 1.. ; even: double 1..nb-2 */
                for (int64_t k = 1; k < last; k++) P[k] *= 2.0;
            }
            free(in); free(Xf);
        } else {
            double *in = (double *)calloc((size_t)(2 * fftlen), sizeof(double));
            double *Xf = (double *)malloc(sizeof(double) * (size_t)(2 * fftlen));
            double *f = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){fftlen});
            double *P = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){fftlen});
            if (!in || !Xf || !f || !P) rc = TSR_ENOMEM;
            else {
                for (int64_t i = 0; i < nperseg; i++) in[2 * i] = seg[i];
                tsr_fft(fftlen, 1, 0, in, Xf);
                for (int64_t k = 0; k < fftlen; k++) {
                    P[k] = (Xf[2 * k] * Xf[2 * k] + Xf[2 * k + 1] * Xf[2 * k + 1]) * scale;
                    const int64_t kk = (k <= (fftlen - 1) / 2) ? k : k - fftlen;    /* fftfreq */
                    f[k] = (double)kk * fs / (double)fftlen;
                }
            }
            free(in); free(Xf);
        }
    }
    free(win); free(seg); if (warr) fn_free_doubles(warr, nwin);
    fn_free_doubles(x, N0);
    return rc;
}

/* welch(x, fs=1.0, window='hann_periodic', nperseg=None, noverlap=None, nfft=None, detrend='constant',
   return_onesided=True, scaling='density', average='mean'): Welch PSD estimate -- the per-segment periodogram
   averaged over overlapping segments (scipy.signal.welch, real x). Default window is a periodic Hann; nperseg
   defaults to min(256, len(x)); noverlap to nperseg//2. Returns (f, Pxx). */
static int r_welch(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("welch: x must be a 1-D real array"); return TSR_EARG; }
    int64_t nx; double *x = fn_arg_doubles(&args[0], &nx); if (!x) return TSR_ENOMEM;
    const double fs = (nargs > 1 && args[1].kind == 1) ? args[1].num : 1.0;
    /* window: array, or a name (boxcar / hann[_periodic], the default) */
    int64_t nwin = 0; double *warr = (nargs > 2 && args[2].kind == 3) ? fn_arg_doubles(&args[2], &nwin) : NULL;
    int win_boxcar = (nargs > 2 && args[2].kind == 2 && args[2].str && !strcmp(args[2].str, "boxcar"));
    int64_t nperseg = (nargs > 3 && args[3].kind == 1) ? sig_i64(&args[3]) : (warr ? nwin : (nx < 256 ? nx : 256));
    if (nperseg > nx) nperseg = nx;
    const int64_t noverlap = (nargs > 4 && args[4].kind == 1) ? sig_i64(&args[4]) : nperseg / 2;
    const int64_t nfft = (nargs > 5 && args[5].kind == 1) ? sig_i64(&args[5]) : nperseg;
    int det = 1;
    if (nargs > 6) { if (args[6].kind == 2 && args[6].str) det = !strcmp(args[6].str, "linear") ? 2 : 1; else if (args[6].kind == 4 && args[6].num == 0.0) det = 0; }
    const int onesided = (nargs > 7 && args[7].kind == 4) ? (args[7].num != 0.0) : 1;
    const int density = !(nargs > 8 && args[8].kind == 2 && args[8].str && !strcmp(args[8].str, "spectrum"));
    /* args[9] is axis (1-D only, ignored); average is args[10] to match scipy's parameter order */
    const int median = (nargs > 10 && args[10].kind == 2 && args[10].str && !strcmp(args[10].str, "median"));
    { int rc0 = sig_seg_params("welch", nperseg, noverlap, nfft);
      if (rc0 == TSR_OK && median && !sig_alloc_ok(tsr_count_mul(1 + nx / (nperseg - noverlap), nfft + 1), sizeof(double), "welch")) rc0 = TSR_ENOMEM;
      if (rc0 != TSR_OK) { if (warr) fn_free_doubles(warr, nwin); fn_free_doubles(x, nx); return rc0; } }
    const int64_t nstep = nperseg - noverlap;
    int rc = TSR_OK;
    if (nstep <= 0) { if (warr) fn_free_doubles(warr, nwin); fn_free_doubles(x, nx); fn_set_error("welch: noverlap must be less than nperseg"); return TSR_EARG; }
    const int64_t nseg = nperseg <= nx ? 1 + (nx - nperseg) / nstep : 0;
    const int64_t nb = onesided ? nfft / 2 + 1 : nfft;
    double *win = (double *)malloc(sizeof(double) * (size_t)nperseg);
    double *acc = (double *)calloc((size_t)(nb > 0 ? nb : 1), sizeof(double));         /* mean accumulator */
    double *allP = median ? (double *)malloc(sizeof(double) * (size_t)(nb * (nseg > 0 ? nseg : 1))) : NULL;   /* per-seg for median */
    double *seg = (double *)malloc(sizeof(double) * (size_t)nperseg);
    double *in = (double *)calloc((size_t)(onesided ? nfft : 2 * nfft), sizeof(double));
    double *Xf = (double *)malloc(sizeof(double) * (size_t)(2 * nb));
    if (!win || !acc || !seg || !in || !Xf || (median && !allP) || (nargs > 2 && args[2].kind == 3 && !warr)) rc = TSR_ENOMEM;
    else if (warr && nwin != nperseg) { fn_set_error("welch: window length must equal nperseg"); rc = TSR_EARG; }
    else if (nseg < 1) { fn_set_error("welch: nperseg exceeds the signal length"); rc = TSR_EARG; }
    else {
        for (int64_t i = 0; i < nperseg; i++) {                 /* periodic Hann default, or boxcar, or array */
            if (warr) win[i] = warr[i];
            else if (win_boxcar) win[i] = 1.0;
            else win[i] = 0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)nperseg);
        }
        double sw2 = 0, sw = 0; for (int64_t i = 0; i < nperseg; i++) { sw2 += win[i] * win[i]; sw += win[i]; }
        const double scale = density ? 1.0 / (fs * sw2) : 1.0 / (sw * sw);
        for (int64_t s = 0; s < nseg; s++) {
            const double *src = x + s * nstep;
            for (int64_t i = 0; i < nperseg; i++) seg[i] = src[i];
            if (det == 1) { double m = 0; for (int64_t i = 0; i < nperseg; i++) m += seg[i]; m /= (double)nperseg; for (int64_t i = 0; i < nperseg; i++) seg[i] -= m; }
            else if (det == 2 && nperseg > 1) { double st = 0, sx = 0, stt = 0, stx = 0; const double n = (double)nperseg; for (int64_t i = 0; i < nperseg; i++) { st += i; sx += seg[i]; stt += (double)i * i; stx += (double)i * seg[i]; } const double b = (n * stx - st * sx) / (n * stt - st * st), a = (sx - b * st) / n; for (int64_t i = 0; i < nperseg; i++) seg[i] -= a + b * (double)i; }
            for (int64_t i = 0; i < nperseg; i++) seg[i] *= win[i];
            if (onesided) { for (int64_t i = 0; i < nfft; i++) in[i] = i < nperseg ? seg[i] : 0.0; tsr_rfft(nfft, 1, in, Xf); }
            else { for (int64_t i = 0; i < nfft; i++) { in[2 * i] = i < nperseg ? seg[i] : 0.0; in[2 * i + 1] = 0.0; } tsr_fft(nfft, 1, 0, in, Xf); }
            for (int64_t k = 0; k < nb; k++) {
                const double p = (Xf[2 * k] * Xf[2 * k] + Xf[2 * k + 1] * Xf[2 * k + 1]) * scale;
                if (median) allP[s * nb + k] = p; else acc[k] += p;
            }
        }
        double *f = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nb});
        double *P = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){nb});
        if (!f || !P) rc = TSR_ENOMEM;
        else {
            double bias = 1.0;
            if (median) { for (int64_t k = 1; k <= (nseg - 1) / 2; k++) bias += 1.0 / (double)(2 * k + 1) - 1.0 / (double)(2 * k); }
            double *col = median ? (double *)malloc(sizeof(double) * (size_t)nseg) : NULL;
            for (int64_t k = 0; k < nb; k++) {
                if (median) { for (int64_t s = 0; s < nseg; s++) col[s] = allP[s * nb + k]; qsort(col, (size_t)nseg, sizeof(double), cmp_double_sig); P[k] = (nseg % 2 ? col[nseg / 2] : 0.5 * (col[nseg / 2 - 1] + col[nseg / 2])) / bias; }
                else P[k] = acc[k] / (double)nseg;
                if (onesided) { const int64_t kk = (nfft % 2) ? (k >= 1 ? k : -1) : (k >= 1 && k < nb - 1 ? k : -1); if (kk >= 0) P[k] *= 2.0; }
                if (onesided) f[k] = (double)k * fs / (double)nfft;
                else { const int64_t kk = (k <= (nfft - 1) / 2) ? k : k - nfft; f[k] = (double)kk * fs / (double)nfft; }
            }
            free(col);
        }
    }
    free(win); free(acc); free(allP); free(seg); free(in); free(Xf); if (warr) fn_free_doubles(warr, nwin);
    fn_free_doubles(x, nx);
    return rc;
}

/* csd(x, y, fs=1.0, window='hann', nperseg=None, noverlap=None, nfft=None, detrend='constant',
   return_onesided=True, scaling='density', axis=-1, average='mean'): the cross power spectral density, the
   Welch estimate with per-segment cross spectrum Xf_x * conj(Xf_y) (scipy.signal.csd, real inputs, mean
   average). Returns (f, Pxy) with Pxy complex. */
static int r_csd(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("csd: x and y must be 1-D real arrays"); return TSR_EARG; }
    int64_t nx, ny; double *x = fn_arg_doubles(&args[0], &nx); if (!x) return TSR_ENOMEM;
    double *y = fn_arg_doubles(&args[1], &ny); if (!y) { fn_free_doubles(x, nx); return TSR_ENOMEM; }
    const int64_t nmin = nx < ny ? nx : ny;                  /* scipy zero-extends the shorter; here keep common length */
    const double fs = (nargs > 2 && args[2].kind == 1) ? args[2].num : 1.0;
    int64_t nwin = 0; double *warr = (nargs > 3 && args[3].kind == 3) ? fn_arg_doubles(&args[3], &nwin) : NULL;
    const int win_boxcar = (nargs > 3 && args[3].kind == 2 && args[3].str && !strcmp(args[3].str, "boxcar"));
    int64_t nperseg = (nargs > 4 && args[4].kind == 1) ? sig_i64(&args[4]) : (warr ? nwin : (nmin < 256 ? nmin : 256));
    if (nperseg > nmin) nperseg = nmin;
    const int64_t noverlap = (nargs > 5 && args[5].kind == 1) ? sig_i64(&args[5]) : nperseg / 2;
    const int64_t nfft = (nargs > 6 && args[6].kind == 1) ? sig_i64(&args[6]) : nperseg;
    { const int rc0 = sig_seg_params("csd", nperseg, noverlap, nfft);
      if (rc0 != TSR_OK) { if (warr) fn_free_doubles(warr, nwin); fn_free_doubles(x, nx); fn_free_doubles(y, ny); return rc0; } }
    int det = 1;
    if (nargs > 7) { if (args[7].kind == 2 && args[7].str) det = !strcmp(args[7].str, "linear") ? 2 : 1; else if (args[7].kind == 4 && args[7].num == 0.0) det = 0; }
    const int onesided = (nargs > 8 && args[8].kind == 4) ? (args[8].num != 0.0) : 1;
    const int density = !(nargs > 9 && args[9].kind == 2 && args[9].str && !strcmp(args[9].str, "spectrum"));
    const int64_t nstep = nperseg - noverlap;
    int rc = TSR_OK;
    if (nstep <= 0) { if (warr) fn_free_doubles(warr, nwin); fn_free_doubles(x, nx); fn_free_doubles(y, ny); fn_set_error("csd: noverlap must be less than nperseg"); return TSR_EARG; }
    const int64_t nseg = nperseg <= nmin ? 1 + (nmin - nperseg) / nstep : 0;
    const int64_t nb = onesided ? nfft / 2 + 1 : nfft;
    double *win = (double *)malloc(sizeof(double) * (size_t)nperseg);
    double *accr = (double *)calloc((size_t)(nb > 0 ? nb : 1), sizeof(double));
    double *acci = (double *)calloc((size_t)(nb > 0 ? nb : 1), sizeof(double));
    double *sx = (double *)malloc(sizeof(double) * (size_t)nperseg);
    double *sy = (double *)malloc(sizeof(double) * (size_t)nperseg);
    double *inx = (double *)calloc((size_t)(onesided ? nfft : 2 * nfft), sizeof(double));
    double *iny = (double *)calloc((size_t)(onesided ? nfft : 2 * nfft), sizeof(double));
    double *Fx = (double *)malloc(sizeof(double) * (size_t)(2 * nb));
    double *Fy = (double *)malloc(sizeof(double) * (size_t)(2 * nb));
    if (!win || !accr || !acci || !sx || !sy || !inx || !iny || !Fx || !Fy || (nargs > 3 && args[3].kind == 3 && !warr)) rc = TSR_ENOMEM;
    else if (warr && nwin != nperseg) { fn_set_error("csd: window length must equal nperseg"); rc = TSR_EARG; }
    else if (nseg < 1) { fn_set_error("csd: nperseg exceeds the signal length"); rc = TSR_EARG; }
    else {
        for (int64_t i = 0; i < nperseg; i++) win[i] = warr ? warr[i] : (win_boxcar ? 1.0 : 0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)nperseg));
        double sw2 = 0, sw = 0; for (int64_t i = 0; i < nperseg; i++) { sw2 += win[i] * win[i]; sw += win[i]; }
        const double scale = density ? 1.0 / (fs * sw2) : 1.0 / (sw * sw);
        for (int64_t s = 0; s < nseg; s++) {
            const double *px = x + s * nstep, *py = y + s * nstep;
            for (int64_t i = 0; i < nperseg; i++) { sx[i] = px[i]; sy[i] = py[i]; }
            for (int pass = 0; pass < 2; pass++) {
                double *seg = pass ? sy : sx;
                if (det == 1) { double m = 0; for (int64_t i = 0; i < nperseg; i++) m += seg[i]; m /= (double)nperseg; for (int64_t i = 0; i < nperseg; i++) seg[i] -= m; }
                else if (det == 2 && nperseg > 1) { double st = 0, ss = 0, stt = 0, stx = 0; const double n = (double)nperseg; for (int64_t i = 0; i < nperseg; i++) { st += i; ss += seg[i]; stt += (double)i * i; stx += (double)i * seg[i]; } const double b = (n * stx - st * ss) / (n * stt - st * st), a = (ss - b * st) / n; for (int64_t i = 0; i < nperseg; i++) seg[i] -= a + b * (double)i; }
                for (int64_t i = 0; i < nperseg; i++) seg[i] *= win[i];
            }
            if (onesided) {
                for (int64_t i = 0; i < nfft; i++) { inx[i] = i < nperseg ? sx[i] : 0.0; iny[i] = i < nperseg ? sy[i] : 0.0; }
                tsr_rfft(nfft, 1, inx, Fx); tsr_rfft(nfft, 1, iny, Fy);
            } else {
                for (int64_t i = 0; i < nfft; i++) { inx[2 * i] = i < nperseg ? sx[i] : 0.0; inx[2 * i + 1] = 0.0; iny[2 * i] = i < nperseg ? sy[i] : 0.0; iny[2 * i + 1] = 0.0; }
                tsr_fft(nfft, 1, 0, inx, Fx); tsr_fft(nfft, 1, 0, iny, Fy);
            }
            for (int64_t k = 0; k < nb; k++) {               /* conj(Xf_x) * Xf_y (scipy's csd convention) */
                const double xr = Fx[2 * k], xi = Fx[2 * k + 1], yr = Fy[2 * k], yi = Fy[2 * k + 1];
                accr[k] += (xr * yr + xi * yi) * scale; acci[k] += (xr * yi - xi * yr) * scale;
            }
        }
        double *f = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nb});
        double *P = (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){nb});
        if (!f || !P) rc = TSR_ENOMEM;
        else for (int64_t k = 0; k < nb; k++) {
            double pr = accr[k] / (double)nseg, pi = acci[k] / (double)nseg;
            if (onesided) { const int fold = (nfft % 2) ? (k >= 1) : (k >= 1 && k < nb - 1); if (fold) { pr *= 2.0; pi *= 2.0; } f[k] = (double)k * fs / (double)nfft; }
            else { const int64_t kk = (k <= (nfft - 1) / 2) ? k : k - nfft; f[k] = (double)kk * fs / (double)nfft; }
            P[2 * k] = pr; P[2 * k + 1] = pi;
        }
    }
    free(win); free(accr); free(acci); free(sx); free(sy); free(inx); free(iny); free(Fx); free(Fy);
    if (warr) fn_free_doubles(warr, nwin);
    fn_free_doubles(x, nx); fn_free_doubles(y, ny);
    return rc;
}

/* coherence(x, y, fs=1.0, window='hann', nperseg=None, noverlap=None, nfft=None, detrend='constant', axis=-1):
   the magnitude-squared coherence Cxy = |Pxy|^2 / (Pxx*Pyy) by Welch's method (scipy.signal.coherence). The
   per-segment scale and one-sided doubling cancel in the ratio, so only the segment means are needed. (f, Cxy). */
static int r_coherence(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("coherence: x and y must be 1-D real arrays"); return TSR_EARG; }
    int64_t nx, ny; double *x = fn_arg_doubles(&args[0], &nx); if (!x) return TSR_ENOMEM;
    double *y = fn_arg_doubles(&args[1], &ny); if (!y) { fn_free_doubles(x, nx); return TSR_ENOMEM; }
    const int64_t nmin = nx < ny ? nx : ny;
    const double fs = (nargs > 2 && args[2].kind == 1) ? args[2].num : 1.0;
    int64_t nwin = 0; double *warr = (nargs > 3 && args[3].kind == 3) ? fn_arg_doubles(&args[3], &nwin) : NULL;
    const int win_boxcar = (nargs > 3 && args[3].kind == 2 && args[3].str && !strcmp(args[3].str, "boxcar"));
    int64_t nperseg = (nargs > 4 && args[4].kind == 1) ? sig_i64(&args[4]) : (warr ? nwin : (nmin < 256 ? nmin : 256));
    if (nperseg > nmin) nperseg = nmin;
    const int64_t noverlap = (nargs > 5 && args[5].kind == 1) ? sig_i64(&args[5]) : nperseg / 2;
    const int64_t nfft = (nargs > 6 && args[6].kind == 1) ? sig_i64(&args[6]) : nperseg;
    { const int rc0 = sig_seg_params("coherence", nperseg, noverlap, nfft);
      if (rc0 != TSR_OK) { if (warr) fn_free_doubles(warr, nwin); fn_free_doubles(x, nx); fn_free_doubles(y, ny); return rc0; } }
    int det = 1;
    if (nargs > 7) { if (args[7].kind == 2 && args[7].str) det = !strcmp(args[7].str, "linear") ? 2 : 1; else if (args[7].kind == 4 && args[7].num == 0.0) det = 0; }
    const int64_t nstep = nperseg - noverlap;
    int rc = TSR_OK;
    if (nstep <= 0) { if (warr) fn_free_doubles(warr, nwin); fn_free_doubles(x, nx); fn_free_doubles(y, ny); fn_set_error("coherence: noverlap must be less than nperseg"); return TSR_EARG; }
    const int64_t nseg = nperseg <= nmin ? 1 + (nmin - nperseg) / nstep : 0;
    const int64_t nb = nfft / 2 + 1;                         /* coherence is one-sided */
    double *win = (double *)malloc(sizeof(double) * (size_t)nperseg);
    double *sxx = (double *)calloc((size_t)(nb > 0 ? nb : 1), sizeof(double));
    double *syy = (double *)calloc((size_t)(nb > 0 ? nb : 1), sizeof(double));
    double *pr = (double *)calloc((size_t)(nb > 0 ? nb : 1), sizeof(double));
    double *pi = (double *)calloc((size_t)(nb > 0 ? nb : 1), sizeof(double));
    double *s1 = (double *)malloc(sizeof(double) * (size_t)nperseg), *s2 = (double *)malloc(sizeof(double) * (size_t)nperseg);
    double *in1 = (double *)calloc((size_t)nfft, sizeof(double)), *in2 = (double *)calloc((size_t)nfft, sizeof(double));
    double *F1 = (double *)malloc(sizeof(double) * (size_t)(2 * nb)), *F2 = (double *)malloc(sizeof(double) * (size_t)(2 * nb));
    if (!win || !sxx || !syy || !pr || !pi || !s1 || !s2 || !in1 || !in2 || !F1 || !F2 || (nargs > 3 && args[3].kind == 3 && !warr)) rc = TSR_ENOMEM;
    else if (warr && nwin != nperseg) { fn_set_error("coherence: window length must equal nperseg"); rc = TSR_EARG; }
    else if (nseg < 1) { fn_set_error("coherence: nperseg exceeds the signal length"); rc = TSR_EARG; }
    else {
        for (int64_t i = 0; i < nperseg; i++) win[i] = warr ? warr[i] : (win_boxcar ? 1.0 : 0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)nperseg));
        for (int64_t s = 0; s < nseg; s++) {
            const double *px = x + s * nstep, *py = y + s * nstep;
            for (int64_t i = 0; i < nperseg; i++) { s1[i] = px[i]; s2[i] = py[i]; }
            for (int pass = 0; pass < 2; pass++) {
                double *seg = pass ? s2 : s1;
                if (det == 1) { double m = 0; for (int64_t i = 0; i < nperseg; i++) m += seg[i]; m /= (double)nperseg; for (int64_t i = 0; i < nperseg; i++) seg[i] -= m; }
                else if (det == 2 && nperseg > 1) { double st = 0, ss = 0, stt = 0, stx = 0; const double n = (double)nperseg; for (int64_t i = 0; i < nperseg; i++) { st += i; ss += seg[i]; stt += (double)i * i; stx += (double)i * seg[i]; } const double b = (n * stx - st * ss) / (n * stt - st * st), a = (ss - b * st) / n; for (int64_t i = 0; i < nperseg; i++) seg[i] -= a + b * (double)i; }
                for (int64_t i = 0; i < nperseg; i++) seg[i] *= win[i];
            }
            for (int64_t i = 0; i < nfft; i++) { in1[i] = i < nperseg ? s1[i] : 0.0; in2[i] = i < nperseg ? s2[i] : 0.0; }
            tsr_rfft(nfft, 1, in1, F1); tsr_rfft(nfft, 1, in2, F2);
            for (int64_t k = 0; k < nb; k++) {
                const double ar = F1[2 * k], ai = F1[2 * k + 1], br = F2[2 * k], bi = F2[2 * k + 1];
                sxx[k] += ar * ar + ai * ai; syy[k] += br * br + bi * bi;
                pr[k] += ar * br + ai * bi; pi[k] += ar * bi - ai * br;   /* conj(X)*Y */
            }
        }
        double *f = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nb});
        double *C = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){nb});
        if (!f || !C) rc = TSR_ENOMEM;
        else for (int64_t k = 0; k < nb; k++) { const double den = sxx[k] * syy[k]; C[k] = den > 0.0 ? (pr[k] * pr[k] + pi[k] * pi[k]) / den : 0.0; f[k] = (double)k * fs / (double)nfft; }
    }
    free(win); free(sxx); free(syy); free(pr); free(pi); free(s1); free(s2); free(in1); free(in2); free(F1); free(F2);
    if (warr) fn_free_doubles(warr, nwin);
    fn_free_doubles(x, nx); fn_free_doubles(y, ny);
    return rc;
}

/* resample(x, num): resample a real signal to num samples via the FFT -- rfft, resize the spectrum to num
   bins (with the standard unpaired-Nyquist-bin adjustment and 1/s_fac scaling), then irfft (scipy.signal.
   resample, real x, window=None, domain='time'). Returns the length-num resampled signal. */
static int r_resample(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("resample: x must be a 1-D real array"); return TSR_EARG; }
    if (nargs < 2 || args[1].kind != 1) { fn_set_error("resample: num must be an integer"); return TSR_EARG; }
    const int64_t num = sig_i64(&args[1]);
    if (num <= 0) { fn_set_error("resample: num must be positive"); return TSR_EARG; }
    if (!sig_alloc_ok(num, 4 * sizeof(double), "resample")) return TSR_ENOMEM;
    if (nargs > 4 && args[4].kind != 0 && !(args[4].kind == 4 && args[4].num == 0.0)) { fn_set_error("resample: only window=None is supported"); return TSR_EARG; }
    int64_t Nx; double *x = fn_arg_doubles(&args[0], &Nx); if (!x) return TSR_ENOMEM;
    const int64_t nxb = Nx / 2 + 1, nyb = num / 2 + 1;
    const int64_t m = num < Nx ? num : Nx, m2 = m / 2 + 1;
    double *Xf = (double *)malloc(sizeof(double) * (size_t)(2 * nxb));
    double *Y = (double *)calloc((size_t)(2 * nyb), sizeof(double));
    double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){num});
    int rc = TSR_OK;
    if (!Xf || !Y || !out) rc = TSR_ENOMEM;
    else {
        tsr_rfft(Nx, 1, x, Xf);
        const double s_fac = (double)Nx / (double)num;
        const int64_t ncopy = m2 < nyb ? m2 : nyb;
        for (int64_t k = 0; k < ncopy; k++) { Y[2 * k] = Xf[2 * k]; Y[2 * k + 1] = Xf[2 * k + 1]; }
        if (m % 2 == 0 && num != Nx) {                       /* unpaired Nyquist bin at m/2 */
            const int64_t idx = m / 2; const double fac = num < Nx ? 2.0 : 0.5;
            if (idx < nyb) { Y[2 * idx] *= fac; Y[2 * idx + 1] *= fac; }
        }
        for (int64_t k = 0; k < nyb; k++) { Y[2 * k] /= s_fac; Y[2 * k + 1] /= s_fac; }
        tsr_irfft(num, 1, Y, out);
    }
    free(Xf); free(Y); fn_free_doubles(x, Nx);
    return rc;
}

static double sig_sinc(double x) { if (x == 0.0) return 1.0; const double px = M_PI * x; return sin(px) / px; }

static double sig_kaiser_beta(double a)
{
    if (a > 50.0) return 0.1102 * (a - 8.7);
    if (a > 21.0) return 0.5842 * pow(a - 21.0, 0.4) + 0.07886 * (a - 21.0);
    return 0.0;
}

/* kaiser_atten(numtaps, width): Kaiser-window attenuation (dB) for a filter length and transition width. */
static int r_kaiser_atten(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 1 || args[1].kind != 1) { fn_set_error("kaiser_atten: numtaps and width must be numbers"); return TSR_EARG; }
    const double numtaps = args[0].num, width = args[1].num;
    fn_result_num(&res[0], 2.285 * (numtaps - 1.0) * M_PI * width + 7.95);
    return TSR_OK;
}

/* kaiser_beta(a): the Kaiser-window shape beta for a given attenuation a (dB). */
static int r_kaiser_beta(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 1) { fn_set_error("kaiser_beta: a must be a number"); return TSR_EARG; }
    fn_result_num(&res[0], sig_kaiser_beta(args[0].num));
    return TSR_OK;
}

/* kaiserord(ripple, width): the Kaiser filter length and beta for a ripple attenuation and transition width
   (scipy.signal.kaiserord). Returns (numtaps, beta). */
static int r_kaiserord(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 1 || args[1].kind != 1) { fn_set_error("kaiserord: ripple and width must be numbers"); return TSR_EARG; }
    const double A = fabs(args[0].num), width = args[1].num;
    if (A < 8.0) { fn_set_error("kaiserord: ripple attenuation is too small for the Kaiser formula"); return TSR_EARG; }
    const double beta = sig_kaiser_beta(A);
    const double nt = (A - 7.95) / 2.285 / (M_PI * width) + 1.0;
    if (!(nt > -9.2e18 && nt < 9.2e18)) { fn_set_error(nt != nt ? "kaiserord: cannot convert float NaN to integer" : "kaiserord: cannot convert float infinity to integer"); return TSR_EARG; }   /* SciPy: int(ceil(numtaps)) */
    fn_result_int(&res[0], (int64_t)ceil(nt));
    fn_result_num(&res[1], beta);
    return TSR_OK;
}

extern void tsr_special_ellipk(const void *ctx, const double *in, double *out);
extern void tsr_special_ellipkm1(const void *ctx, const double *in, double *out);

/* shared front-end for the IIR order-selection routines (scipy.signal.*ord), lowpass/highpass only:
   validate scalar wp/ws, pre-warp (digital) and compute the lowpass-prototype natural frequency `nat`.
   filter_type 1=low, 2=high. Returns the passband edge in *passb, analog flag and fs for post-processing. */
static int sig_ord_prep(const tsr_arg *args, int nargs, int *ftype, double *passb, double *nat, int *analog, double *fsv)
{
    if (args[0].kind != 1 || args[1].kind != 1) { fn_set_error("filter order: only a scalar wp/ws (lowpass/highpass) is supported"); return TSR_EARG; }
    double wp = args[0].num, ws = args[1].num;
    const int an = (nargs > 4 && (args[4].kind == 1 || args[4].kind == 4) && args[4].num != 0.0);
    double fs = -1.0;
    if (nargs > 5 && args[5].kind == 1) {
        if (an) { fn_set_error("filter order: fs cannot be specified for an analog filter"); return TSR_EARG; }
        fs = args[5].num; wp = 2.0 * wp / fs; ws = 2.0 * ws / fs;
    }
    const int ft = (wp >= ws) ? 2 : 1;
    const double pb = an ? wp : tan(M_PI * wp / 2.0);
    const double sb = an ? ws : tan(M_PI * ws / 2.0);
    *ftype = ft; *passb = pb; *nat = fabs(ft == 1 ? sb / pb : pb / sb); *analog = an; *fsv = fs;
    return TSR_OK;
}
static double sig_postprocess_wn(double WN, int analog, double fsv)
{
    double wn = analog ? WN : atan(WN) * 2.0 / M_PI;
    if (fsv > 0.0) wn *= fsv / 2.0;
    return wn;
}

/* buttord(wp, ws, gpass, gstop, analog=False, fs=None): Butterworth order and natural frequency
   (scipy.signal.buttord), lowpass/highpass. */
static int r_buttord(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int ft, analog; double pb, nat, fsv;
    int rc = sig_ord_prep(args, nargs, &ft, &pb, &nat, &analog, &fsv); if (rc != TSR_OK) return rc;
    const double gpass = args[2].num, gstop = args[3].num;
    const double GSTOP = pow(10.0, 0.1 * fabs(gstop)), GPASS = pow(10.0, 0.1 * fabs(gpass));
    int ord; if ((rc = sig_order_of(log10((GSTOP - 1.0) / (GPASS - 1.0)) / (2.0 * log10(nat)), "buttord", &ord)) != TSR_OK) return rc;
    const double W0 = pow(GPASS - 1.0, -1.0 / (2.0 * (double)ord));
    const double WN = (ft == 1) ? W0 * pb : pb / W0;
    fn_result_int(&res[0], ord);
    fn_result_num(&res[1], sig_postprocess_wn(WN, analog, fsv));
    return TSR_OK;
}

/* cheb1ord(wp, ws, gpass, gstop, analog=False, fs=None): Chebyshev-I order and natural frequency
   (scipy.signal.cheb1ord), lowpass/highpass. */
static int r_cheb1ord(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int ft, analog; double pb, nat, fsv;
    int rc = sig_ord_prep(args, nargs, &ft, &pb, &nat, &analog, &fsv); if (rc != TSR_OK) return rc;
    const double gpass = args[2].num, gstop = args[3].num;
    const double GSTOP = pow(10.0, 0.1 * fabs(gstop)), GPASS = pow(10.0, 0.1 * fabs(gpass));
    const double v = acosh(sqrt((GSTOP - 1.0) / (GPASS - 1.0)));
    int ord; if ((rc = sig_order_of(v / acosh(nat), "cheb1ord", &ord)) != TSR_OK) return rc;
    fn_result_int(&res[0], ord);
    fn_result_num(&res[1], sig_postprocess_wn(pb, analog, fsv));   /* natural freq = passband edge */
    return TSR_OK;
}

/* cheb2ord(wp, ws, gpass, gstop, analog=False, fs=None): Chebyshev-II order and natural frequency
   (scipy.signal.cheb2ord), lowpass/highpass. */
static int r_cheb2ord(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int ft, analog; double pb, nat, fsv;
    int rc = sig_ord_prep(args, nargs, &ft, &pb, &nat, &analog, &fsv); if (rc != TSR_OK) return rc;
    const double gpass = args[2].num, gstop = args[3].num;
    const double GSTOP = pow(10.0, 0.1 * fabs(gstop)), GPASS = pow(10.0, 0.1 * fabs(gpass));
    const double v = acosh(sqrt((GSTOP - 1.0) / (GPASS - 1.0)));
    int ord; if ((rc = sig_order_of(v / acosh(nat), "cheb2ord", &ord)) != TSR_OK) return rc;
    const double new_freq = 1.0 / cosh((1.0 / (double)ord) * v);
    const double WN = (ft == 1) ? pb / new_freq : pb * new_freq;
    fn_result_int(&res[0], ord);
    fn_result_num(&res[1], sig_postprocess_wn(WN, analog, fsv));
    return TSR_OK;
}

/* ellipord(wp, ws, gpass, gstop, analog=False, fs=None): elliptic order and natural frequency
   (scipy.signal.ellipord), lowpass/highpass. */
static int r_ellipord(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int ft, analog; double pb, nat, fsv; (void)ft;
    int rc = sig_ord_prep(args, nargs, &ft, &pb, &nat, &analog, &fsv); if (rc != TSR_OK) return rc;
    const double gpass = args[2].num, gstop = args[3].num;
    const double arg1_sq = expm1(0.1 * gpass * M_LN10) / expm1(0.1 * gstop * M_LN10);   /* _pow10m1 ratio */
    const double m0 = 1.0 / (nat * nat);
    double k0, km1_0, k1, km1_1;
    tsr_special_ellipk(NULL, &m0, &k0); tsr_special_ellipkm1(NULL, &m0, &km1_0);
    tsr_special_ellipk(NULL, &arg1_sq, &k1); tsr_special_ellipkm1(NULL, &arg1_sq, &km1_1);
    int ord; if ((rc = sig_order_of(k0 * km1_1 / (km1_0 * k1), "ellipord", &ord)) != TSR_OK) return rc;
    fn_result_int(&res[0], ord);
    fn_result_num(&res[1], sig_postprocess_wn(pb, analog, fsv));
    return TSR_OK;
}

/* firwin(numtaps, cutoff, window='hamming', pass_zero=True, scale=True, fs=None): FIR filter design by the
   window method (scipy.signal.firwin). cutoff is a 1-D array of band edges (normalised by fs/2); the passbands
   are built from pass_zero, summed as windowed sinc differences, and (if scale) normalised to unit gain at the
   first passband's reference frequency. Default window is a symmetric Hamming. */
static int r_firwin(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 1) { fn_set_error("firwin: numtaps must be an integer"); return TSR_EARG; }
    const int64_t M = sig_i64(&args[0]);
    if (M < 1) { fn_set_error("firwin: numtaps must be >= 1"); return TSR_EARG; }
    if (!sig_alloc_ok(M, 3 * sizeof(double), "firwin")) return TSR_ENOMEM;
    if (args[1].kind != 3) { fn_set_error("firwin: cutoff must be an array"); return TSR_EARG; }
    int64_t nc; double *cut0 = fn_arg_doubles(&args[1], &nc); if (!cut0) return TSR_ENOMEM;
    const int pass_zero = (nargs > 3 && args[3].kind == 4) ? (args[3].num != 0.0) : 1;
    const int do_scale = (nargs > 4 && args[4].kind == 4) ? (args[4].num != 0.0) : 1;
    const double fs = (nargs > 5 && args[5].kind == 1) ? args[5].num : 2.0;
    const double nyq = 0.5 * fs;
    int64_t nwin = 0; double *warr = (nargs > 2 && args[2].kind == 3) ? fn_arg_doubles(&args[2], &nwin) : NULL;
    const int win_boxcar = (nargs > 2 && args[2].kind == 2 && args[2].str && !strcmp(args[2].str, "boxcar"));
    const int win_hann = (nargs > 2 && args[2].kind == 2 && args[2].str && !strcmp(args[2].str, "hann"));
    int rc = TSR_OK;
    const int pass_nyq = ((nc % 2 == 0) == pass_zero);
    double *cut = (double *)malloc(sizeof(double) * (size_t)(nc + 2));
    double *h = (double *)calloc((size_t)M, sizeof(double));
    double *win = (double *)malloc(sizeof(double) * (size_t)M);
    if (!cut || !h || !win || (nargs > 2 && args[2].kind == 3 && !warr)) rc = TSR_ENOMEM;
    else if (pass_nyq && M % 2 == 0) { fn_set_error("firwin: an even-length filter must have zero response at Nyquist"); rc = TSR_EARG; }
    else if (warr && nwin != M) { fn_set_error("firwin: window length must equal numtaps"); rc = TSR_EARG; }
    else {
        int64_t ne = 0;                                      /* assemble band edges: [0?] cutoff [1?] */
        if (pass_zero) cut[ne++] = 0.0;
        for (int64_t i = 0; i < nc; i++) cut[ne++] = cut0[i] / nyq;
        if (pass_nyq) cut[ne++] = 1.0;
        const double alpha = 0.5 * (double)(M - 1);
        for (int64_t b = 0; b + 1 < ne; b += 2) {
            const double left = cut[b], right = cut[b + 1];
            for (int64_t n = 0; n < M; n++) { const double m = (double)n - alpha; h[n] += right * sig_sinc(right * m) - left * sig_sinc(left * m); }
        }
        for (int64_t n = 0; n < M; n++) {                    /* symmetric window (fftbins=False) */
            if (warr) win[n] = warr[n];
            else if (win_boxcar) win[n] = 1.0;
            else if (win_hann) win[n] = (M == 1) ? 1.0 : 0.5 - 0.5 * cos(2.0 * M_PI * (double)n / (double)(M - 1));
            else win[n] = (M == 1) ? 1.0 : 0.54 - 0.46 * cos(2.0 * M_PI * (double)n / (double)(M - 1));   /* hamming */
            h[n] *= win[n];
        }
        if (do_scale) {
            const double left = cut[0], right = cut[1];
            const double sf = (left == 0.0) ? 0.0 : (right == 1.0 ? 1.0 : 0.5 * (left + right));
            double s = 0.0; for (int64_t n = 0; n < M; n++) s += h[n] * cos(M_PI * ((double)n - alpha) * sf);
            if (s != 0.0) for (int64_t n = 0; n < M; n++) h[n] /= s;
        }
        double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){M});
        if (!out) rc = TSR_ENOMEM; else memcpy(out, h, sizeof(double) * (size_t)M);
    }
    free(cut); free(h); free(win); if (warr) fn_free_doubles(warr, nwin);
    fn_free_doubles(cut0, nc);
    return rc;
}

/* firwin2(numtaps, freq, gain, nfreqs=None, window='hamming', antisymmetric=False, fs=None): FIR design by
   frequency sampling (scipy.signal.firwin2, antisymmetric=False). Linearly interpolates the desired (freq,
   gain) response onto a uniform mesh, applies the linear-phase shift, inverse-FFTs, and windows. */
static int r_firwin2(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 1 || args[1].kind != 3 || args[2].kind != 3) { fn_set_error("firwin2: numtaps int, freq and gain arrays"); return TSR_EARG; }
    const int64_t M = sig_i64(&args[0]);
    if (M >= 1 && !sig_alloc_ok(M, 6 * sizeof(double), "firwin2")) return TSR_ENOMEM;   /* also keeps 1 << ceil(log2(M)) defined */
    const double fs = (nargs > 6 && args[6].kind == 1) ? args[6].num : 2.0;
    const double nyq = 0.5 * fs;
    if (nargs > 5 && args[5].kind == 4 && args[5].num != 0.0) { fn_set_error("firwin2: antisymmetric=True is not yet supported"); return TSR_EARG; }
    int64_t nf, ng; double *freq = fn_arg_doubles(&args[1], &nf); if (!freq) return TSR_ENOMEM;
    double *gain = fn_arg_doubles(&args[2], &ng); if (!gain) { fn_free_doubles(freq, nf); return TSR_ENOMEM; }
    int rc = TSR_OK;
    int64_t nwin = 0; double *warr = (nargs > 4 && args[4].kind == 3) ? fn_arg_doubles(&args[4], &nwin) : NULL;
    const int win_boxcar = (nargs > 4 && args[4].kind == 2 && args[4].str && !strcmp(args[4].str, "boxcar"));
    const int win_hann = (nargs > 4 && args[4].kind == 2 && args[4].str && !strcmp(args[4].str, "hann"));
    if (M < 1 || nf != ng || nf < 2) { rc = TSR_EARG; fn_set_error("firwin2: bad numtaps or freq/gain lengths"); }
    else if (freq[0] != 0.0 || fabs(freq[nf - 1] - nyq) > 1e-12 * nyq) { rc = TSR_EARG; fn_set_error("firwin2: freq must start at 0 and end at fs/2"); }
    else if (warr && nwin != M) { rc = TSR_EARG; fn_set_error("firwin2: window length must equal numtaps"); }
    else {
        int64_t nfreqs = (nargs > 3 && args[3].kind == 1) ? sig_i64(&args[3]) : 1 + (1LL << (int)ceil(log2((double)M)));
        /* SciPy: numtaps < nfreqs (the inverse FFT of the 2*(nfreqs-1)-point mesh must hold numtaps samples) */
        const int ok = nfreqs > M ? sig_alloc_ok(nfreqs, 4 * sizeof(double), "firwin2") : (fn_set_error("firwin2: ntaps must be less than nfreqs"), 0);
        const int64_t nfull = ok ? 2 * (nfreqs - 1) : 0;
        double *fx2 = ok ? (double *)malloc(sizeof(double) * (size_t)(2 * nfreqs)) : NULL;
        double *outf = ok ? (double *)malloc(sizeof(double) * (size_t)nfull) : NULL;
        double *out = ok ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){M}) : NULL;
        if (!ok) rc = nfreqs > M ? TSR_ENOMEM : TSR_EARG;
        else if (!fx2 || !outf || !out) rc = TSR_ENOMEM;
        else {
            int64_t seg = 0;
            for (int64_t i = 0; i < nfreqs; i++) {
                const double xi = (double)i * nyq / (double)(nfreqs - 1);
                while (seg < nf - 2 && freq[seg + 1] < xi) seg++;
                double fxi;                                  /* linear interpolation of gain at xi */
                if (xi <= freq[0]) fxi = gain[0];
                else if (xi >= freq[nf - 1]) fxi = gain[nf - 1];
                else { const double d = freq[seg + 1] - freq[seg]; fxi = d > 0 ? gain[seg] + (gain[seg + 1] - gain[seg]) * (xi - freq[seg]) / d : gain[seg]; }
                const double ph = -0.5 * (double)(M - 1) * M_PI * xi / nyq;   /* shift = exp(-i*(M-1)/2*pi*x/nyq) */
                fx2[2 * i] = fxi * cos(ph); fx2[2 * i + 1] = fxi * sin(ph);
            }
            tsr_irfft(nfull, 1, fx2, outf);
            for (int64_t n = 0; n < M; n++) {
                double w;
                if (warr) w = warr[n];
                else if (win_boxcar) w = 1.0;
                else if (win_hann) w = (M == 1) ? 1.0 : 0.5 - 0.5 * cos(2.0 * M_PI * (double)n / (double)(M - 1));
                else w = (M == 1) ? 1.0 : 0.54 - 0.46 * cos(2.0 * M_PI * (double)n / (double)(M - 1));   /* hamming */
                out[n] = outf[n] * w;
            }
        }
        free(fx2); free(outf);
    }
    if (warr) fn_free_doubles(warr, nwin);
    fn_free_doubles(freq, nf); fn_free_doubles(gain, ng);
    return rc;
}

/* emit a sorted complex array (interleaved) + real gain as (z, p, k) results. zo/po are double complex buffers
   (layout-compatible with interleaved doubles); consumed by the caller. */
static int sig_emit_zpk(double complex *zo, int64_t nz, double complex *po, int64_t np_, double k, tsr_result *res)
{
    qsort(zo, (size_t)(nz ? nz : 1), sizeof(double complex), sig_cplx_cmp);
    qsort(po, (size_t)(np_ ? np_ : 1), sizeof(double complex), sig_cplx_cmp);
    double *oz = (double *)fn_result_array(&res[0], TSR_C128, 1, (int64_t[]){nz});
    double *op = (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){np_});
    if ((nz && !oz) || (np_ && !op) || !oz || !op) return TSR_ENOMEM;
    if (nz) memcpy(oz, zo, sizeof(double complex) * (size_t)nz);
    if (np_) memcpy(op, po, sizeof(double complex) * (size_t)np_);
    fn_result_num(&res[2], k);
    return TSR_OK;
}

/* lp2lp_zpk(z, p, k, wo=1.0): scale an analog lowpass zpk prototype to cutoff wo (scipy.signal.lp2lp_zpk). */
static int r_lp2lp_zpk(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t nz, np_; double complex *z = read_carr(&args[0], &nz); if (!z) return TSR_ENOMEM;
    double complex *p = read_carr(&args[1], &np_); if (!p) { free(z); return TSR_ENOMEM; }
    const double k = (args[2].kind == 1) ? args[2].num : 1.0;
    const double wo = (nargs > 3 && args[3].kind == 1) ? args[3].num : 1.0;
    const int64_t degree = np_ - nz;
    if (degree < 0) { free(z); free(p); fn_set_error("lp2lp_zpk: Improper transfer function. Must have at least as many poles as zeros."); return TSR_EARG; }
    for (int64_t i = 0; i < nz; i++) z[i] *= wo;
    for (int64_t i = 0; i < np_; i++) p[i] *= wo;
    int rc = sig_emit_zpk(z, nz, p, np_, k * pow(wo, (double)degree), res);
    free(z); free(p);
    return rc;
}

/* lp2hp_zpk(z, p, k, wo=1.0): analog lowpass zpk -> highpass (scipy.signal.lp2hp_zpk). */
static int r_lp2hp_zpk(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t nz, np_; double complex *z = read_carr(&args[0], &nz); if (!z) return TSR_ENOMEM;
    double complex *p = read_carr(&args[1], &np_); if (!p) { free(z); return TSR_ENOMEM; }
    const double k = (args[2].kind == 1) ? args[2].num : 1.0;
    const double wo = (nargs > 3 && args[3].kind == 1) ? args[3].num : 1.0;
    const int64_t degree = np_ - nz;
    if (degree < 0) { free(z); free(p); fn_set_error("lp2hp_zpk: Improper transfer function. Must have at least as many poles as zeros."); return TSR_EARG; }
    double complex pz = 1.0, pp = 1.0;
    for (int64_t i = 0; i < nz; i++) pz *= -z[i];
    for (int64_t i = 0; i < np_; i++) pp *= -p[i];
    double complex *zo = (double complex *)malloc(sizeof(double complex) * (size_t)((nz + degree) ? (nz + degree) : 1));
    double complex *po = (double complex *)malloc(sizeof(double complex) * (size_t)(np_ ? np_ : 1));
    int rc;
    if (!zo || !po) rc = TSR_ENOMEM;
    else {
        for (int64_t i = 0; i < nz; i++) zo[i] = wo / z[i];
        for (int64_t i = 0; i < degree; i++) zo[nz + i] = 0.0;
        for (int64_t i = 0; i < np_; i++) po[i] = wo / p[i];
        rc = sig_emit_zpk(zo, nz + degree, po, np_, k * creal(pz / pp), res);
    }
    free(zo); free(po); free(z); free(p);
    return rc;
}

/* bilinear_zpk(z, p, k, fs): bilinear transform of an analog zpk to digital (scipy.signal.bilinear_zpk). */
static int r_bilinear_zpk(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    int64_t nz, np_; double complex *z = read_carr(&args[0], &nz); if (!z) return TSR_ENOMEM;
    double complex *p = read_carr(&args[1], &np_); if (!p) { free(z); return TSR_ENOMEM; }
    const double k = (args[2].kind == 1) ? args[2].num : 1.0;
    const double fs = (args[3].kind == 1) ? args[3].num : 1.0;
    const double fs2 = 2.0 * fs;
    const int64_t degree = np_ - nz;
    if (degree < 0) { free(z); free(p); fn_set_error("bilinear_zpk: Improper transfer function. Must have at least as many poles as zeros."); return TSR_EARG; }
    double complex pz = 1.0, pp = 1.0;
    for (int64_t i = 0; i < nz; i++) pz *= (fs2 - z[i]);
    for (int64_t i = 0; i < np_; i++) pp *= (fs2 - p[i]);
    double complex *zo = (double complex *)malloc(sizeof(double complex) * (size_t)((nz + degree) ? (nz + degree) : 1));
    double complex *po = (double complex *)malloc(sizeof(double complex) * (size_t)(np_ ? np_ : 1));
    int rc;
    if (!zo || !po) rc = TSR_ENOMEM;
    else {
        for (int64_t i = 0; i < nz; i++) zo[i] = (fs2 + z[i]) / (fs2 - z[i]);
        for (int64_t i = 0; i < degree; i++) zo[nz + i] = -1.0;
        for (int64_t i = 0; i < np_; i++) po[i] = (fs2 + p[i]) / (fs2 - p[i]);
        rc = sig_emit_zpk(zo, nz + degree, po, np_, k * creal(pz / pp), res);
    }
    free(zo); free(po); free(z); free(p);
    return rc;
}

/* convolve2d(in1, in2, mode='full', boundary='fill', fillvalue=0) / correlate2d(...): 2-D convolution and
   cross-correlation, the zero-fill-boundary case handled by the shared N-D direct-sum core (scipy.signal). */
static int conv2d_common(const tsr_arg *args, int nargs, int reverse_v, const char *who, tsr_result *res)
{
    if (args[0].kind != 3 || args[0].arr.ndim != 2 || args[1].kind != 3 || args[1].arr.ndim != 2) { fn_set_error("%s: in1 and in2 must be 2-D arrays", who); return TSR_EARG; }
    if (nargs > 3 && args[3].kind == 2 && args[3].str && strcmp(args[3].str, "fill") != 0) { fn_set_error("%s: only boundary='fill' is supported", who); return TSR_EARG; }
    if (nargs > 4 && args[4].kind == 1 && args[4].num != 0.0) { fn_set_error("%s: only fillvalue=0 is supported", who); return TSR_EARG; }
    int mode = CONV_FULL;
    if (nargs > 2 && parse_mode(&args[2], &mode) != TSR_OK) return TSR_EARG;
    return nd_convolve(&args[0], &args[1], mode, reverse_v, reverse_v, 0, who, res);
}
static int r_convolve2d(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nres; return conv2d_common(args, nargs, 0, "convolve2d", res); }
static int r_correlate2d(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nres; return conv2d_common(args, nargs, 1, "correlate2d", res); }

/* N-D order-statistic filter over an arbitrary footprint, zero-padded at the borders (scipy.ndimage.rank_filter
   with mode='constant', cval=0). The footprint is centred over each pixel (fshape[d] must be odd). For each
   output pixel the selected neighbours (footprint nonzero; out-of-bounds taken as 0) are sorted ascending and
   the rank-th (0-based) element is returned. Backs scipy.signal.order_filter/medfilt/medfilt2d. */
/* the rank-th order statistic over a full (all-ones) zero-padded box of ftot cells: only the in-bounds part is
   read and sorted, the ftot - m padding cells are zeros merged in at their sorted place -- the same multiset, so the
   same value, as sorting the whole window, but a kernel larger than the array costs no more than the array */
static int sig_box_filter_nd(const double *a, const int64_t *shape, int32_t nd, const int64_t *fshape, int64_t ftot,
                             int64_t rank, const char *who, tsr_result *res)
{
    if (rank < 0) rank += ftot;
    if (rank < 0 || rank >= ftot) { fn_set_error("%s: rank is out of range", who); return TSR_EARG; }
    int64_t total = 1, wmax = 1;
    for (int32_t d = 0; d < nd; d++) { total *= shape[d]; wmax *= fshape[d] < shape[d] ? fshape[d] : shape[d]; }
    double *out = (double *)fn_result_array(res, TSR_F64, nd, (int64_t *)shape);
    if (!out) return TSR_ENOMEM;
    double *win = (double *)malloc(sizeof(double) * (size_t)(wmax > 0 ? wmax : 1));
    if (!win) return TSR_ENOMEM;
    if (nd == 1) {                                        /* 1-D: the in-bounds window is one slice */
        const int64_t n = shape[0], c0 = fshape[0] / 2;
        for (int64_t i = 0; i < n; i++) {
            const int64_t l = i - c0 < 0 ? 0 : i - c0, h = i - c0 + fshape[0] - 1 < n - 1 ? i - c0 + fshape[0] - 1 : n - 1;
            const int64_t m = h - l + 1;
            memcpy(win, a + l, (size_t)m * sizeof(double));
            sig_sort_window(win, m);
            const int64_t nz = ftot - m;
            int64_t neg = 0; while (neg < m && win[neg] < 0.0) neg++;
            out[i] = rank < neg ? win[rank] : (rank < neg + nz ? 0.0 : win[rank - nz]);
        }
        free(win);
        return TSR_OK;
    }
    int64_t ist[TSR_MAXDIM], c[TSR_MAXDIM], O[TSR_MAXDIM], lo[TSR_MAXDIM], hi[TSR_MAXDIM], K[TSR_MAXDIM];
    { int64_t acc = 1; for (int32_t d = nd - 1; d >= 0; d--) { ist[d] = acc; acc *= shape[d]; } }
    for (int32_t d = 0; d < nd; d++) { c[d] = fshape[d] / 2; O[d] = 0; }
    for (int64_t idx = 0; idx < total; idx++) {
        int64_t m = 1;
        for (int32_t d = 0; d < nd; d++) {
            lo[d] = O[d] - c[d] < 0 ? 0 : O[d] - c[d];
            hi[d] = O[d] - c[d] + fshape[d] - 1; if (hi[d] > shape[d] - 1) hi[d] = shape[d] - 1;
            m *= hi[d] - lo[d] + 1; K[d] = lo[d];
        }
        for (int64_t w = 0; w < m; w++) {
            int64_t off = 0; for (int32_t d = 0; d < nd; d++) off += K[d] * ist[d];
            win[w] = a[off];
            for (int32_t d = nd - 1; d >= 0; d--) { if (++K[d] <= hi[d]) break; K[d] = lo[d]; }
        }
        sig_sort_window(win, m);
        const int64_t nz = ftot - m;
        int64_t neg = 0; while (neg < m && win[neg] < 0.0) neg++;
        out[idx] = rank < neg ? win[rank] : (rank < neg + nz ? 0.0 : win[rank - nz]);
        for (int32_t d = nd - 1; d >= 0; d--) { if (++O[d] < shape[d]) break; O[d] = 0; }
    }
    free(win);
    return TSR_OK;
}

static int sig_order_filter_nd(const double *a, const int64_t *shape, int32_t nd,
                               const int64_t *fshape, const unsigned char *fp, int64_t rank,
                               const char *who, tsr_result *res)
{
    int64_t total = 1, ftot = 1, fcount = 0;
    for (int32_t d = 0; d < nd; d++) { total *= shape[d]; ftot = tsr_count_mul(ftot, fshape[d]); }
    if (ftot < 0) { fn_set_error("%s: kernel_size is too large", who); return TSR_EARG; }
    if (!fp) return sig_box_filter_nd(a, shape, nd, fshape, ftot, rank, who, res);
    for (int64_t i = 0; i < ftot; i++) if (fp[i]) fcount++;
    if (fcount == 0) { fn_set_error("%s: footprint has no nonzero element", who); return TSR_EARG; }
    if (rank < 0) rank += fcount;
    if (rank < 0 || rank >= fcount) { fn_set_error("%s: rank is out of range", who); return TSR_EARG; }
    double *out = (double *)fn_result_array(res, TSR_F64, nd, (int64_t *)shape);
    if (!out) return TSR_ENOMEM;
    double *win = (double *)malloc(sizeof(double) * (size_t)fcount);
    if (!win) return TSR_ENOMEM;
    int64_t ist[TSR_MAXDIM], c[TSR_MAXDIM];
    { int64_t acc = 1; for (int32_t d = nd - 1; d >= 0; d--) { ist[d] = acc; acc *= shape[d]; } }
    for (int32_t d = 0; d < nd; d++) c[d] = fshape[d] / 2;
    int64_t O[TSR_MAXDIM]; for (int32_t d = 0; d < nd; d++) O[d] = 0;
    for (int64_t idx = 0; idx < total; idx++) {
        int64_t w = 0, K[TSR_MAXDIM]; for (int32_t d = 0; d < nd; d++) K[d] = 0;
        for (int64_t fi = 0; fi < ftot; fi++) {
            if (fp[fi]) {
                int64_t off = 0; int inb = 1;
                for (int32_t d = 0; d < nd; d++) {
                    const int64_t ii = O[d] + K[d] - c[d];
                    if (ii < 0 || ii >= shape[d]) inb = 0;
                    off += ii * ist[d];
                }
                win[w++] = inb ? a[off] : 0.0;
            }
            for (int32_t d = nd - 1; d >= 0; d--) { if (++K[d] < fshape[d]) break; K[d] = 0; }
        }
        sig_sort_window(win, fcount);
        out[idx] = win[rank];
        for (int32_t d = nd - 1; d >= 0; d--) { if (++O[d] < shape[d]) break; O[d] = 0; }
    }
    free(win);
    return TSR_OK;
}

/* a scalar or an nd-length sequence/array -> one odd kernel size per axis (default dflt). */
static int sig_perax_odd(const tsr_arg *a, int32_t nd, int64_t dflt, int64_t *out, const char *who)
{
    if (!a || a->kind == 0) { for (int32_t d = 0; d < nd; d++) out[d] = dflt; }
    else if (a->kind == 1) { const int64_t v = sig_i64(a); for (int32_t d = 0; d < nd; d++) out[d] = v; }
    else if (a->kind == 3 && a->arr.ndim == 1 && a->arr.shape[0] == nd) {
        int64_t t; double *p = fn_arg_doubles(a, &t); if (!p) return TSR_ENOMEM;
        for (int32_t d = 0; d < nd; d++) out[d] = sig_d2i64(p[d]);
        fn_free_doubles(p, t);
    } else { fn_set_error("%s: kernel_size must be a scalar or a length-%d sequence", who, (int)nd); return TSR_EARG; }
    for (int32_t d = 0; d < nd; d++) if ((out[d] % 2) != 1) { fn_set_error("%s: each element of kernel_size should be odd", who); return TSR_EARG; }
    return TSR_OK;
}

/* medfilt(volume, kernel_size=None): zero-padded N-D median filter (scipy.signal.medfilt). */
static int r_medfilt(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3) { fn_set_error("medfilt: volume must be an array"); return TSR_EARG; }
    const int32_t nd = args[0].arr.ndim;
    if (nd < 1 || nd > TSR_MAXDIM) { fn_set_error("medfilt: unsupported dimensionality"); return TSR_EARG; }
    int64_t ks[TSR_MAXDIM];
    int rc = sig_perax_odd(nargs > 1 ? &args[1] : NULL, nd, 3, ks, "medfilt");
    if (rc != TSR_OK) return rc;
    int64_t V = 1; for (int32_t d = 0; d < nd && V >= 0; d++) V = tsr_count_mul(V, ks[d]);
    if (V < 0) { fn_set_error("medfilt: kernel_size is too large"); return TSR_EARG; }
    int64_t na; double *a = fn_arg_doubles(&args[0], &na);
    if (!a) return TSR_ENOMEM;
    rc = sig_order_filter_nd(a, args[0].arr.shape, nd, ks, NULL, V / 2, "medfilt", &res[0]);   /* the full box */
    fn_free_doubles(a, na);
    return rc;
}

/* medfilt2d(input, kernel_size=3): zero-padded 2-D median filter (scipy.signal.medfilt2d). */
static int r_medfilt2d(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 2) { fn_set_error("medfilt2d: input must be a 2-D array"); return TSR_EARG; }
    int64_t ks[2];
    int rc = sig_perax_odd(nargs > 1 ? &args[1] : NULL, 2, 3, ks, "medfilt2d");
    if (rc != TSR_OK) return rc;
    const int64_t V = tsr_count_mul(ks[0], ks[1]);
    if (V < 0) { fn_set_error("medfilt2d: kernel_size is too large"); return TSR_EARG; }
    int64_t na; double *a = fn_arg_doubles(&args[0], &na);
    if (!a) return TSR_ENOMEM;
    rc = sig_order_filter_nd(a, args[0].arr.shape, 2, ks, NULL, V / 2, "medfilt2d", &res[0]);   /* the full box */
    fn_free_doubles(a, na);
    return rc;
}

/* order_filter(a, domain, rank): rank-th order statistic over the footprint `domain` (scipy.signal.order_filter). */
static int r_order_filter_sig(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 3 || args[1].kind != 3) { fn_set_error("order_filter: a and domain must be arrays"); return TSR_EARG; }
    const int32_t nd = args[0].arr.ndim;
    if (args[1].arr.ndim != nd) { fn_set_error("order_filter: a and domain must have the same number of dimensions"); return TSR_EARG; }
    if (nd < 1 || nd > TSR_MAXDIM) { fn_set_error("order_filter: unsupported dimensionality"); return TSR_EARG; }
    int64_t fshape[TSR_MAXDIM], ftot = 1;
    for (int32_t d = 0; d < nd; d++) {
        fshape[d] = args[1].arr.shape[d]; ftot *= fshape[d];
        if ((fshape[d] % 2) != 1) { fn_set_error("order_filter: each dimension of domain should have an odd number of elements"); return TSR_EARG; }
    }
    const int64_t rank = (args[2].kind == 1) ? sig_i64(&args[2]) : 0;
    int64_t nd2; double *dom = fn_arg_doubles(&args[1], &nd2);
    if (!dom) return TSR_ENOMEM;
    unsigned char *fp = (unsigned char *)malloc((size_t)(ftot > 0 ? ftot : 1));
    if (!fp) { fn_free_doubles(dom, nd2); return TSR_ENOMEM; }
    for (int64_t i = 0; i < ftot; i++) fp[i] = (dom[i] != 0.0) ? 1 : 0;
    fn_free_doubles(dom, nd2);
    int64_t na; double *a = fn_arg_doubles(&args[0], &na);
    if (!a) { free(fp); return TSR_ENOMEM; }
    int rc = sig_order_filter_nd(a, args[0].arr.shape, nd, fshape, fp, rank, "order_filter", &res[0]);
    free(fp); fn_free_doubles(a, na);
    return rc;
}

static const int SIG_ARGREL_MAX = 1, SIG_ARGREL_MIN = -1;
/* argrelmax/argrelmin (1-D, mode='clip'): indices of relative extrema -- points strictly greater (ctx=+1) or
   less (ctx=-1) than their `order` neighbours on each side, clamped at the edges (scipy.signal.argrel*). */
static int r_argrel(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)nres;
    const int want_max = ctx && *(const int *)ctx > 0;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("argrel: data must be a 1-D array"); return TSR_EARG; }
    const int64_t order = (nargs > 2 && args[2].kind == 1) ? sig_i64(&args[2]) : 1;
    if (order < 1) { fn_set_error("argrel: order must be an int >= 1"); return TSR_EARG; }
    int64_t n; double *a = fn_arg_doubles(&args[0], &n); if (!a) return TSR_ENOMEM;
    int64_t *idx = (int64_t *)malloc(sizeof(int64_t) * (size_t)(n > 0 ? n : 1));
    int rc = TSR_OK;
    if (!idx) rc = TSR_ENOMEM;
    else {
        int64_t cnt = 0;
        for (int64_t i = 0; i < n; i++) {
            int ext = 1;
            for (int64_t s = 1; s <= order && s <= n && ext; s++) {   /* s > n repeats the s = n comparisons */
                int64_t ip = i + s, im = i - s;                 /* clip boundary */
                if (ip > n - 1) ip = n - 1;
                if (im < 0) im = 0;
                const double hi = a[i];
                if (want_max) { if (!(hi > a[ip]) || !(hi > a[im])) ext = 0; }
                else { if (!(hi < a[ip]) || !(hi < a[im])) ext = 0; }
            }
            if (ext) idx[cnt++] = i;
        }
        int64_t *out = (int64_t *)fn_result_array(&res[0], TSR_I64, 1, (int64_t[]){cnt});
        if (!out) rc = TSR_ENOMEM; else memcpy(out, idx, sizeof(int64_t) * (size_t)cnt);
    }
    free(idx); fn_free_doubles(a, n);
    return rc;
}

/* argrelextrema(data, comparator, axis=0, order=1, mode='clip') (1-D): indices where data[i] relates by
   `comparator` to its `order` neighbours on each side; comparator is 'greater'/'less'/'greater_equal'/
   'less_equal'; mode 'clip' clamps at the edges, 'wrap' wraps (scipy.signal.argrelextrema, returns the first
   element of the index tuple). */
static int r_argrelextrema(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("argrelextrema: data must be a 1-D array"); return TSR_EARG; }
    if (args[1].kind != 2 || !args[1].str) { fn_set_error("argrelextrema: comparator must be a string"); return TSR_EARG; }
    int cmp;
    if (strcmp(args[1].str, "greater") == 0) cmp = 0;
    else if (strcmp(args[1].str, "less") == 0) cmp = 1;
    else if (strcmp(args[1].str, "greater_equal") == 0) cmp = 2;
    else if (strcmp(args[1].str, "less_equal") == 0) cmp = 3;
    else { fn_set_error("argrelextrema: comparator must be greater/less/greater_equal/less_equal"); return TSR_EARG; }
    const int64_t order = (nargs > 3 && args[3].kind == 1) ? sig_i64(&args[3]) : 1;
    if (order < 1) { fn_set_error("argrelextrema: order must be an int >= 1"); return TSR_EARG; }
    const int wrap = (nargs > 4 && args[4].kind == 2 && args[4].str && strcmp(args[4].str, "wrap") == 0);
    int64_t n; double *a = fn_arg_doubles(&args[0], &n); if (!a) return TSR_ENOMEM;
    int64_t *idx = (int64_t *)malloc(sizeof(int64_t) * (size_t)(n > 0 ? n : 1));
    int rc = TSR_OK;
    if (!idx) rc = TSR_ENOMEM;
    else {
        int64_t cnt = 0;
        for (int64_t i = 0; i < n; i++) {
            int ext = 1;
            for (int64_t s = 1; s <= order && s <= n && ext; s++) {   /* s > n repeats the s = n comparisons */
                int64_t ip = i + s, im = i - s;
                if (wrap) { ip = ((ip % n) + n) % n; im = ((im % n) + n) % n; }
                else { if (ip > n - 1) ip = n - 1; if (im < 0) im = 0; }
                const double hi = a[i];
                int ok;
                switch (cmp) {
                    case 0: ok = (hi > a[ip]) && (hi > a[im]); break;
                    case 1: ok = (hi < a[ip]) && (hi < a[im]); break;
                    case 2: ok = (hi >= a[ip]) && (hi >= a[im]); break;
                    default: ok = (hi <= a[ip]) && (hi <= a[im]); break;
                }
                if (!ok) ext = 0;
            }
            if (ext) idx[cnt++] = i;
        }
        int64_t *out = (int64_t *)fn_result_array(&res[0], TSR_I64, 1, (int64_t[]){cnt});
        if (!out) rc = TSR_ENOMEM; else memcpy(out, idx, sizeof(int64_t) * (size_t)cnt);
    }
    free(idx); fn_free_doubles(a, n);
    return rc;
}

/* number of direct/fft ops for a convolution of these shapes+mode (scipy.signal._signaltools._conv_ops);
   fft_ops and direct_ops returned through the pointers. */
static void ccm_conv_ops(const int64_t *xs, const int64_t *hs, int32_t nd, const char *mode,
                         double *fft_ops, double *direct_ops)
{
    int64_t out_shape[32], full_out[32];
    double ps1 = 1.0, ps2 = 1.0, pout = 1.0, pfull = 1.0;
    for (int32_t i = 0; i < nd; i++) {
        int64_t n = xs[i], k = hs[i];
        full_out[i] = n + k - 1;
        if (strcmp(mode, "full") == 0) out_shape[i] = n + k - 1;
        else if (strcmp(mode, "valid") == 0) out_shape[i] = llabs(n - k) + 1;
        else out_shape[i] = n;                              /* same */
        ps1 *= (double)n; ps2 *= (double)k; pout *= (double)out_shape[i]; pfull *= (double)full_out[i];
    }
    if (nd == 1) {
        int64_t s1 = xs[0], s2 = hs[0];
        if (strcmp(mode, "full") == 0) *direct_ops = (double)s1 * (double)s2;
        else if (strcmp(mode, "valid") == 0) *direct_ops = (s2 >= s1) ? (double)(s2 - s1 + 1) * (double)s1 : (double)(s1 - s2 + 1) * (double)s2;
        else *direct_ops = (s1 < s2) ? (double)s1 * (double)s2 : (double)s1 * (double)s2 - (double)(s2 / 2) * (double)((s2 + 1) / 2);
    } else {
        if (strcmp(mode, "same") == 0) *direct_ops = ps1 * ps2;
        else *direct_ops = (ps1 < ps2 ? ps1 : ps2) * pout;
    }
    *fft_ops = 3.0 * pfull * log(pfull);
}

/* choose_conv_method(in1, in2, mode='full', measure=False): the faster of 'direct'/'fft' by SciPy's
   operation-count heuristic (scipy.signal.choose_conv_method; measure=True timing is not supported). */
static int r_choose_conv_method(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[1].kind != 3) { fn_set_error("choose_conv_method: in1 and in2 must be arrays"); return TSR_EARG; }
    if (args[0].arr.ndim != args[1].arr.ndim) { fn_set_error("choose_conv_method: in1 and in2 must have the same dimensionality"); return TSR_EARG; }
    const char *mode = (nargs > 2 && args[2].kind == 2 && args[2].str) ? args[2].str : "full";
    if (strcmp(mode, "full") && strcmp(mode, "valid") && strcmp(mode, "same")) { fn_set_error("choose_conv_method: mode must be 'full', 'valid', or 'same'"); return TSR_EARG; }
    const int32_t nd = args[0].arr.ndim;
    const int dv = args[0].arr.dtype, dk = args[1].arr.dtype;   /* 0 f64 1 f32 2 i64 3 i32 4 u8 5 bool 6 c128 */
    const int v_int = (dv == 2 || dv == 3 || dv == 4), k_int = (dk == 2 || dk == 3 || dk == 4);
    const int v_bool = (dv == 5), k_bool = (dk == 5);
    int64_t vn, kn; double *v = fn_arg_doubles(&args[0], &vn); if (!v) return TSR_ENOMEM;
    double *k = fn_arg_doubles(&args[1], &kn); if (!k) { fn_free_doubles(v, vn); return TSR_ENOMEM; }
    const char *method = "direct";
    /* integer inputs: representing an integer product as a float can lose precision above 2^52 */
    if (v_int || k_int) {
        double mv = 0.0, mk = 0.0;
        for (int64_t i = 0; i < vn; i++) { double x = fabs(v[i]); if (x > mv) mv = x; }
        for (int64_t i = 0; i < kn; i++) { double x = fabs(k[i]); if (x > mk) mk = x; }
        double maxval = floor(mv) * floor(mk) * (double)(vn < kn ? vn : kn);
        if (maxval > 4503599627370495.0) { fn_free_doubles(v, vn); fn_free_doubles(k, kn); return fn_result_str(&res[0], "direct"); }
    }
    if (v_bool && k_bool) { fn_free_doubles(v, vn); fn_free_doubles(k, kn); return fn_result_str(&res[0], "direct"); }
    /* numeric: compare the fft vs direct operation-count estimate */
    double fft_ops, direct_ops;
    ccm_conv_ops(args[0].arr.shape, args[1].arr.shape, nd, mode, &fft_ops, &direct_ops);
    double offset = (nd == 1) ? -1e-3 : -1e-4;
    double O_fft, O_direct, O_offset;
    if (nd == 1) {
        if (strcmp(mode, "valid") == 0) { O_fft = 1.89095737e-9; O_direct = 2.1364985e-10; O_offset = offset; }
        else if (strcmp(mode, "full") == 0) { O_fft = 1.7649070e-9; O_direct = 2.1414831e-10; O_offset = offset; }
        else { if (kn <= vn) { O_fft = 3.2646654e-9; O_direct = 2.8478277e-10; O_offset = offset; }
               else { O_fft = 3.21635404e-9; O_direct = 1.1773253e-8; O_offset = -1e-5; } }
    } else {
        if (strcmp(mode, "valid") == 0) { O_fft = 1.85927e-9; O_direct = 2.11242e-8; O_offset = offset; }
        else if (strcmp(mode, "full") == 0) { O_fft = 1.99817e-9; O_direct = 1.66174e-8; O_offset = offset; }
        else { O_fft = 2.04735e-9; O_direct = 1.55367e-8; O_offset = offset; }
    }
    if (O_fft * fft_ops < O_direct * direct_ops + O_offset) method = "fft";
    fn_free_doubles(v, vn); fn_free_doubles(k, kn);
    return fn_result_str(&res[0], method);
}

static double firls_sinc(double x) { if (x == 0.0) return 1.0; double px = M_PI * x; return sin(px) / px; }

/* firls(numtaps, bands, desired, weight=None, fs=None): least-squares linear-phase FIR design
   (scipy.signal.firls). numtaps must be odd. Assembles the normal equations Q a = b, where
   Q = Toeplitz(q[:M+1]) + Hankel(q[:M+1], q[M:]) and q(k)/b(k) are the weighted per-band sinc integrals,
   solves with LAPACKE_dgesv, then mirrors a into symmetric (linear-phase) taps. */
/* ===== scipy.signal.remez : Parks-McClellan optimal FIR (Remez exchange) =====
   Direct C port of the classic McClellan-Parks-Rabiner routine as used by
   scipy (scipy/signal/sigtoolsmodule.c: pre_remez + remez/gee/search).
   Supports type='bandpass' (jtype=1) and 'differentiator' (jtype=2) and
   'hilbert' (jtype=3). Symmetric (neg=0) for bandpass, antisymmetric (neg=1)
   for differentiator/hilbert, matching scipy. Grid density + maxiter as args. */

/* Full Remez exchange. Returns 0 on success, nonzero on failure.
   h[numtaps] receives the impulse response. */
static int remez_core(int numtaps, int numband, const double *bands /*2*numband, in [0,0.5]*/,
                      const double *des /*numband*/, const double *weight /*numband*/,
                      int jtype, int grid_density, int maxiter, double *h)
{
    int neg = (jtype == 1) ? 0 : 1;      /* symmetric for bandpass, antisym otherwise */
    int nodd = numtaps % 2;
    int nfcns = numtaps / 2;
    if (nodd == 1 && neg == 0) nfcns = nfcns + 1;
    if (nfcns < 1) return 1;             /* r_remez passes odd numtaps >= 1 (nfcns >= 1); h[nfcns - 1] needs it */

    /* --- build the dense grid --- */
    double delf = 0.5 / (grid_density * nfcns);
    /* If value at zero-frequency is unused (antisym even, or sym odd? follow scipy) */
    int j = 0; /* grid index counter */
    /* first pass: count grid size */
    /* scipy constructs grid dynamically; we allocate generously then fill. */
    double grid_edge0 = bands[0];
    /* boundary trims (scipy): */
    if (neg <= 0) { /* symmetric */
        if (grid_edge0 < delf) grid_edge0 = delf; /* unused below, handled per band */
    }
    /* Estimate max grid length */
    long gridsize = 0;
    for (int b = 0; b < numband; b++) {
        double lo = bands[2*b], hi = bands[2*b+1];
        long n = (long)((hi - lo)/delf + 0.5);
        if (n < 1) n = 1;
        gridsize += n + 2;
    }
    gridsize += 8;

    double *grid = (double*)malloc((size_t)gridsize * sizeof(double));
    double *des_g = (double*)malloc((size_t)gridsize * sizeof(double));
    double *wt_g = (double*)malloc((size_t)gridsize * sizeof(double));
    if (!grid || !des_g || !wt_g) { free(grid); free(des_g); free(wt_g); return 1; }

    j = 0;
    for (int b = 0; b < numband; b++) {
        double lo = bands[2*b], hi = bands[2*b+1];
        double lolim = lo;
        if (b == 0 && neg != 0 && lolim < delf) lolim = delf; /* antisym: skip f=0 */
        if (b == 0 && neg == 0 && lolim < 0.0) lolim = 0.0;
        double f = lolim;
        /* adjust first band lower edge for the symmetric/antisym f=0 / f=0.5 exclusions */
        if (b == 0 && neg != 0 && lo < delf) f = delf;
        long n = (long)((hi - f)/delf + 0.5);
        if (n < 1) n = 1;
        for (long k = 0; k < n; k++) {
            double fv = f + (double)k * delf;
            grid[j] = fv;
            des_g[j] = des[b];
            wt_g[j] = weight[b];
            j++;
        }
        /* force exact upper edge */
        grid[j-1] = hi;
        des_g[j-1] = des[b];
        wt_g[j-1] = weight[b];
    }
    long ngrid = j;
    /* antisymmetric / Nyquist exclusions (scipy): drop last grid point if neg && at 0.5 */
    if (neg != 0 && grid[ngrid-1] > 0.5 - delf && (numtaps % 2 == 1)) {
        /* type III (odd antisym): A(0.5)=0 forced; scipy trims grid */
        ngrid = ngrid - 1;
    }

    /* precompute des weighting via eff/wate using band membership.
       We already stored per-band des/weight; apply differentiator shaping. */
    if (jtype == 2) {
        /* differentiator: des scaled by freq, weight by 1/freq */
        for (long k = 0; k < ngrid; k++) {
            double fr = grid[k];
            /* find band for this point already encoded in des_g/wt_g base values */
            double base_d = des_g[k], base_w = wt_g[k];
            des_g[k] = (fr < 0.001) ? base_d * 0.001 : base_d * fr;
            wt_g[k] = (base_d < 0.0001) ? base_w : base_w / fr;
        }
    }

    /* --- Remez iteration --- */
    int nz = nfcns + 1;
    int *iext = (int*)malloc((size_t)(nz + 2) * sizeof(int));
    double *ad = (double*)malloc((size_t)nz * sizeof(double));
    double *x  = (double*)malloc((size_t)nz * sizeof(double));   /* cos(2pi f) at ext */
    double *y  = (double*)malloc((size_t)nz * sizeof(double));
    double *a_cos = (double*)malloc((size_t)(nfcns + 2) * sizeof(double));
    if (!iext || !ad || !x || !y || !a_cos) {
        free(grid); free(des_g); free(wt_g);
        free(iext); free(ad); free(x); free(y); free(a_cos); return 1;
    }
    /* initial guess: evenly spaced */
    for (int i = 0; i < nz; i++)
        iext[i] = (int)((double)i * (double)(ngrid - 1) / (double)(nz - 1) + 0.5);
    iext[nz] = ngrid - 1;

    double dev = 0.0;
    int niter = 0, converged = 0;
    while (niter < maxiter) {
        niter++;
        /* x = cos(2pi grid[iext]) */
        for (int i = 0; i < nz; i++) x[i] = cos(2.0 * M_PI * grid[iext[i]]);
        /* Lagrange denominators ad */
        for (int i = 0; i < nz; i++) {
            double d = 1.0;
            for (int l = 0; l < nz; l++) if (l != i) d *= 2.0 * (x[i] - x[l]);
            ad[i] = 1.0 / d;
        }
        /* deviation */
        double num = 0.0, den = 0.0, sgn = 1.0;
        for (int i = 0; i < nz; i++) {
            num += ad[i] * des_g[iext[i]];
            den += sgn * ad[i] / wt_g[iext[i]];
            sgn = -sgn;
        }
        dev = num / den;
        sgn = 1.0;
        for (int i = 0; i < nz; i++) {
            y[i] = des_g[iext[i]] - sgn * dev / wt_g[iext[i]];
            sgn = -sgn;
        }

        /* evaluate A and weighted error on the whole grid; find candidate extrema */
        /* err[k] = (A(k) - des_g[k]) * wt_g[k] */
        /* Search for alternation set of size nz with max |err|. */
        /* Candidate collection: grid endpoints + interior sign-change-of-slope. */
        int *chosen = (int*)malloc((size_t)(ngrid + 2) * sizeof(int));   /* both endpoints even when ngrid == 1 */
        double *cerr = (double*)malloc((size_t)(ngrid) * sizeof(double));
        if (!chosen || !cerr) { free(chosen); free(cerr); break; }
        /* compute err on grid */
        double *err = (double*)malloc((size_t)ngrid * sizeof(double));
        if (!err) { free(chosen); free(cerr); break; }
        for (long k = 0; k < ngrid; k++) {
            /* A via barycentric */
            double p = 0.0, d = 0.0, xf = cos(2.0*M_PI*grid[k]);
            int onnode = -1;
            for (int i = 0; i < nz; i++) {
                double c = xf - x[i];
                if (fabs(c) < 1.0e-12) { onnode = i; break; }
                c = ad[i] / c; d += c; p += c * y[i];
            }
            double A = (onnode >= 0) ? y[onnode] : p / d;
            err[k] = (A - des_g[k]) * wt_g[k];
        }
        /* candidate local extrema */
        long ncand = 0;
        chosen[ncand++] = 0;
        for (long k = 1; k < ngrid - 1; k++) {
            double a0 = err[k] - err[k-1], a1 = err[k+1] - err[k];
            if (a0 * a1 <= 0.0) chosen[ncand++] = (int)k;
        }
        chosen[ncand++] = (int)(ngrid - 1);

        /* enforce sign alternation, keep max |err| within same-sign runs */
        int *alt = (int*)malloc((size_t)ncand * sizeof(int));
        if (!alt) { free(err); free(chosen); free(cerr); break; }   /* as the other scratch failures above */
        long nalt = 0;
        long i2 = 0;
        while (i2 < ncand) {
            long jj = i2;
            double es = err[chosen[i2]];
            double ssgn = (es >= 0.0) ? 1.0 : -1.0;
            long best = i2;
            while (jj < ncand) {
                double ej = err[chosen[jj]];
                double jsgn = (ej >= 0.0) ? 1.0 : -1.0;
                if (jsgn != ssgn && ej != 0.0) break;
                if (fabs(ej) > fabs(err[chosen[best]])) best = jj;
                jj++;
            }
            alt[nalt++] = chosen[best];
            i2 = jj;
        }
        /* reduce to exactly nz by dropping smallest-|err| end */
        while (nalt > nz) {
            if (fabs(err[alt[0]]) < fabs(err[alt[nalt-1]])) {
                for (long t = 0; t < nalt-1; t++) alt[t] = alt[t+1];
                nalt--;
            } else nalt--;
        }
        int same = (nalt == nz);
        if (same) for (int i = 0; i < nz; i++) if (alt[i] != iext[i]) { same = 0; break; }
        if (nalt == nz) for (int i = 0; i < nz; i++) iext[i] = alt[i];
        free(alt); free(err); free(chosen); free(cerr);
        if (same) { converged = 1; break; }
    }

    /* --- recover impulse response from final interpolant via cosine series --- */
    for (int i = 0; i < nz; i++) x[i] = cos(2.0 * M_PI * grid[iext[i]]);
    for (int i = 0; i < nz; i++) {
        double d = 1.0;
        for (int l = 0; l < nz; l++) if (l != i) d *= 2.0 * (x[i] - x[l]);
        ad[i] = 1.0 / d;
    }
    {
        double num = 0.0, den = 0.0, sgn = 1.0;
        for (int i = 0; i < nz; i++) {
            num += ad[i] * des_g[iext[i]];
            den += sgn * ad[i] / wt_g[iext[i]];
            sgn = -sgn;
        }
        dev = num / den;
        sgn = 1.0;
        for (int i = 0; i < nz; i++) { y[i] = des_g[iext[i]] - sgn*dev/wt_g[iext[i]]; sgn = -sgn; }
    }
    /* cosine-series coefficients a_cos[0..nfcns-1] */
    long npts = 2 * nfcns - 1;
    for (int jj = 0; jj < nfcns; jj++) {
        double acc = 0.0;
        for (long kk = 0; kk < nfcns; kk++) {
            double fk = (double)kk / (double)npts;
            double xf = cos(2.0 * M_PI * fk);
            /* A(fk) via barycentric */
            double p = 0.0, d = 0.0; int onnode = -1;
            for (int i = 0; i < nz; i++) {
                double c = xf - x[i];
                if (fabs(c) < 1.0e-12) { onnode = i; break; }
                c = ad[i] / c; d += c; p += c * y[i];
            }
            double A = (onnode >= 0) ? y[onnode] : p / d;
            double term = A * cos(2.0 * M_PI * fk * (double)jj);
            if (kk == 0) acc += A * cos(0.0);
            else acc += 2.0 * term;
        }
        a_cos[jj] = acc / (double)npts;
        if (jj != 0) a_cos[jj] *= 2.0;
    }
    /* symmetric type-I FIR: h center = a0, h[center±k] = a_k/2 */
    for (int i = 0; i < numtaps; i++) h[i] = 0.0;
    h[nfcns - 1] = a_cos[0];
    for (int k = 1; k < nfcns; k++) {
        h[nfcns - 1 - k] = a_cos[k] / 2.0;
        h[nfcns - 1 + k] = a_cos[k] / 2.0;
    }

    free(grid); free(des_g); free(wt_g);
    free(iext); free(ad); free(x); free(y); free(a_cos);
    (void)converged; (void)neg; (void)jtype;
    (void)grid_edge0;
    return 0;
}

static int r_remez(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 1) { fn_set_error("remez: numtaps must be an integer"); return TSR_EARG; }
    const int64_t numtaps = sig_i64(&args[0]);
    if (numtaps < 1) { fn_set_error("remez: numtaps must be >= 1"); return TSR_EARG; }
    if (!sig_alloc_ok(numtaps, 64 * sizeof(double), "remez")) return TSR_ENOMEM;   /* the dense grid (16 points per tap) */
    if (args[1].kind != 3 || args[2].kind != 3) { fn_set_error("remez: bands and desired must be arrays"); return TSR_EARG; }

    /* type (arg 4): 'bandpass'(default)/'differentiator'/'hilbert' */
    int jtype = 1;
    if (nargs > 4 && args[4].kind == 2 && args[4].str) {
        const char *t = args[4].str;
        if (strcmp(t, "bandpass") == 0) jtype = 1;
        else if (strcmp(t, "differentiator") == 0) jtype = 2;
        else if (strcmp(t, "hilbert") == 0) jtype = 3;
        else { fn_set_error("remez: type must be 'bandpass', 'differentiator' or 'hilbert'"); return TSR_EARG; }
    }
    if (jtype != 1) { fn_set_error("remez: only type='bandpass' is supported"); return TSR_EARG; }
    if (numtaps % 2 == 0) { fn_set_error("remez: numtaps must be odd for type='bandpass'"); return TSR_EARG; }

    /* fs (arg 5): default None -> 1.0 */
    double fs = 1.0;
    if (nargs > 5 && args[5].kind == 1) { fs = args[5].num; if (fs <= 0.0) { fn_set_error("remez: fs must be positive"); return TSR_EARG; } }

    int64_t nb, nd; double *bands = fn_arg_doubles(&args[1], &nb); if (!bands) return TSR_ENOMEM;
    double *desired = fn_arg_doubles(&args[2], &nd); if (!desired) { fn_free_doubles(bands, nb); return TSR_ENOMEM; }
    if (nb % 2 != 0 || nd != nb / 2) { fn_set_error("remez: bands must be an even-length edge sequence and desired half that length"); fn_free_doubles(bands, nb); fn_free_doubles(desired, nd); return TSR_EARG; }
    const int numband = (int)(nb / 2);
    /* the edges, normalised by fs, must be finite, increasing and inside [0, 1/2]: they size the dense grid */
    int edges_ok = numband >= 1;
    for (int64_t i = 0; edges_ok && i < nb; i++) { const double e = bands[i] / fs; edges_ok = e >= 0.0 && e <= 0.5 && (i == 0 || bands[i] >= bands[i - 1]); }
    if (!edges_ok) { fn_set_error("remez: band edges must be increasing and lie in [0, fs/2]"); fn_free_doubles(bands, nb); fn_free_doubles(desired, nd); return TSR_EARG; }

    /* weight (arg 3): default None -> all ones */
    double *weight = NULL; int64_t nw = 0; int own_w = 0;
    if (nargs > 3 && args[3].kind == 3) { weight = fn_arg_doubles(&args[3], &nw); own_w = 1; if (!weight) { fn_free_doubles(bands, nb); fn_free_doubles(desired, nd); return TSR_ENOMEM; } }
    if (weight && nw != numband) { fn_set_error("remez: weight must have one entry per band"); fn_free_doubles(bands, nb); fn_free_doubles(desired, nd); if (own_w) fn_free_doubles(weight, nw); return TSR_EARG; }

    int grid_density = 16, maxiter = 25;

    /* normalize band edges to [0, 0.5] by dividing by fs */
    double *nbands = (double*)malloc((size_t)nb * sizeof(double));
    double *w = (double*)malloc((size_t)numband * sizeof(double));
    double *out = NULL;
    int rc = TSR_OK;
    if (!nbands || !w) rc = TSR_ENOMEM;
    else {
        for (int64_t i = 0; i < nb; i++) nbands[i] = bands[i] / fs;
        for (int i = 0; i < numband; i++) w[i] = weight ? weight[i] : 1.0;
        out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){numtaps});
        if (!out) rc = TSR_ENOMEM;
        else if (remez_core((int)numtaps, numband, nbands, desired, w, jtype, grid_density, maxiter, out) != 0) {
            fn_set_error("remez: filter design failed to converge"); rc = TSR_EARG;
        }
    }
    free(nbands); free(w);
    fn_free_doubles(bands, nb); fn_free_doubles(desired, nd); if (own_w) fn_free_doubles(weight, nw);
    return rc;
}

static int r_firls(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 1) { fn_set_error("firls: numtaps must be an integer"); return TSR_EARG; }
    const int64_t numtaps = sig_i64(&args[0]);
    if (numtaps < 1 || numtaps % 2 == 0) { fn_set_error("firls: numtaps must be odd and >= 1"); return TSR_EARG; }
    if (!sig_alloc_ok(tsr_count_mul(numtaps / 2 + 2, numtaps / 2 + 2), sizeof(double), "firls")) return TSR_ENOMEM;   /* the normal equations */
    if (args[1].kind != 3 || args[2].kind != 3) { fn_set_error("firls: bands and desired must be arrays"); return TSR_EARG; }
    double nyq = 1.0;
    if (nargs > 4 && args[4].kind == 1) { double fs = args[4].num; if (fs <= 0.0) { fn_set_error("firls: fs must be positive"); return TSR_EARG; } nyq = 0.5 * fs; }
    int64_t nb, nd; double *bands = fn_arg_doubles(&args[1], &nb); if (!bands) return TSR_ENOMEM;
    double *desired = fn_arg_doubles(&args[2], &nd); if (!desired) { fn_free_doubles(bands, nb); return TSR_ENOMEM; }
    if (nb % 2 != 0 || nd != nb) { fn_set_error("firls: bands must be frequency pairs and desired the same size"); fn_free_doubles(bands, nb); fn_free_doubles(desired, nd); return TSR_EARG; }
    const int64_t npairs = nb / 2;
    double *weight = NULL; int64_t nw = 0; int own_w = 0;
    if (nargs > 3 && args[3].kind == 3) { weight = fn_arg_doubles(&args[3], &nw); own_w = 1; if (!weight) { fn_free_doubles(bands, nb); fn_free_doubles(desired, nd); return TSR_ENOMEM; } }
    if (weight && nw != npairs) { fn_set_error("firls: weight must have one entry per band pair"); fn_free_doubles(bands, nb); fn_free_doubles(desired, nd); if (own_w) fn_free_doubles(weight, nw); return TSR_EARG; }
    for (int64_t i = 0; i < nb; i++) bands[i] /= nyq;
    const int64_t M = (numtaps - 1) / 2, n = M + 1;
    double *q = (double *)calloc((size_t)numtaps, sizeof(double));
    double *Q = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    double *b = (double *)calloc((size_t)n, sizeof(double));
    lapack_int *ipiv = (lapack_int *)malloc((size_t)n * sizeof(lapack_int));
    int rc = TSR_OK;
    if (!q || !Q || !b || !ipiv) rc = TSR_ENOMEM;
    else {
        for (int64_t k = 0; k < numtaps; k++) {
            double s = 0.0;
            for (int64_t p = 0; p < npairs; p++) {
                double f1 = bands[2 * p], f2 = bands[2 * p + 1], w = weight ? weight[p] : 1.0;
                s += w * (firls_sinc((double)k * f2) * f2 - firls_sinc((double)k * f1) * f1);
            }
            q[k] = s;
        }
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) Q[i * n + j] = q[llabs(i - j)] + q[i + j];
        for (int64_t k = 0; k < n; k++) {
            double s = 0.0;
            for (int64_t p = 0; p < npairs; p++) {
                double f1 = bands[2 * p], f2 = bands[2 * p + 1], w = weight ? weight[p] : 1.0;
                double d1 = desired[2 * p], d2 = desired[2 * p + 1];
                double m = (f2 != f1) ? (d2 - d1) / (f2 - f1) : 0.0;
                double c = d1 - f1 * m, v1, v2;
                if (k == 0) {
                    v2 = f2 * (m * f2 + c) - m * f2 * f2 / 2.0;
                    v1 = f1 * (m * f1 + c) - m * f1 * f1 / 2.0;
                } else {
                    double kk = (double)k, pk2 = (M_PI * kk) * (M_PI * kk);
                    v2 = f2 * (m * f2 + c) * firls_sinc(kk * f2) + m * cos(kk * M_PI * f2) / pk2;
                    v1 = f1 * (m * f1 + c) * firls_sinc(kk * f1) + m * cos(kk * M_PI * f1) / pk2;
                }
                s += w * (v2 - v1);
            }
            b[k] = s;
        }
        lapack_int info = LAPACKE_dgesv(LAPACK_ROW_MAJOR, (lapack_int)n, 1, Q, (lapack_int)n, ipiv, b, 1);
        if (info != 0) { fn_set_error("firls: singular normal-equations matrix"); rc = TSR_EARG; }
        else {
            double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){numtaps});
            if (!out) rc = TSR_ENOMEM;
            else {
                for (int64_t i = 0; i < M; i++) out[i] = b[M - i];
                out[M] = 2.0 * b[0];
                for (int64_t i = M + 1; i <= 2 * M; i++) out[i] = b[i - M];
            }
        }
    }
    free(q); free(Q); free(b); free(ipiv);
    fn_free_doubles(bands, nb); fn_free_doubles(desired, nd); if (own_w) fn_free_doubles(weight, nw);
    return rc;
}

/* centered cubic / quadratic B-spline basis functions (scipy.signal._spline_filters._cubic/_quadratic). */
static double bspl_cubic(double x) { x = fabs(x); if (x < 1.0) return 2.0 / 3.0 - x * x + x * x * x / 2.0; if (x < 2.0) { double t = 2.0 - x; return t * t * t / 6.0; } return 0.0; }
static double bspl_quad(double x) { x = fabs(x); if (x < 0.5) return 0.75 - x * x; if (x < 1.5) { double t = 1.5 - x; return 0.5 * t * t; } return 0.0; }

/* cspline1d / qspline1d (lamb=0): spline coefficients via the symmetric exponential IIR recursion
   (scipy.signal._spline_filters._cubic_coeff/_quadratic_coeff). zi is the pole, scale 6 (cubic) / 8 (quad). */
/* 1-D symmetric exponential spline coefficient filter into out[K] (yp scratch len>=K). */
static void spline1d_filter_buf(const double *s, int64_t K, double zi, double scale, double *out, double *yp)
{
    if (K == 0) return;                                       /* an empty signal has no coefficients */
    if (K == 1) { out[0] = zi / (zi - 1.0) * (s[0] + zi * s[0]); return; }
    double Y0 = 0.0, p = 1.0;
    for (int64_t k = 0; k < K; k++) { Y0 += p * s[k]; p *= zi; }
    yp[0] = s[0] + zi * Y0;
    for (int64_t k = 1; k < K; k++) yp[k] = s[k] + zi * yp[k - 1];
    out[K - 1] = zi / (zi - 1.0) * yp[K - 1];
    for (int64_t k = K - 2; k >= 0; k--) out[k] = zi * (out[k + 1] - yp[k]);
    for (int64_t k = 0; k < K; k++) out[k] *= scale;
}

static int spline1d_coeff(const tsr_arg *args, int nargs, tsr_result *res, double zi, double scale, const char *name)
{
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("%s: signal must be a 1-D array", name); return TSR_EARG; }
    if (nargs > 1 && args[1].kind == 1 && args[1].num != 0.0) { fn_set_error("%s: smoothing (lamb != 0) is not supported", name); return TSR_EARG; }
    int64_t K; double *s = fn_arg_doubles(&args[0], &K); if (!s) return TSR_ENOMEM;
    double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){K});
    double *yp = (double *)malloc((size_t)(K > 0 ? K : 1) * sizeof(double));
    int rc = TSR_OK;
    if (!out || !yp) rc = TSR_ENOMEM; else spline1d_filter_buf(s, K, zi, scale, out, yp);
    free(yp); fn_free_doubles(s, K);
    return rc;
}

static int r_cspline1d(const void *ctx, const tsr_arg *a, int n, tsr_result *r, int nr) { (void)ctx; (void)nr; return spline1d_coeff(a, n, r, -2.0 + sqrt(3.0), 6.0, "cspline1d"); }
static int r_qspline1d(const void *ctx, const tsr_arg *a, int n, tsr_result *r, int nr) { (void)ctx; (void)nr; return spline1d_coeff(a, n, r, -3.0 + 2.0 * sqrt(2.0), 8.0, "qspline1d"); }

/* cspline2d / qspline2d (lamb=0): 2-D spline coefficients = the 1-D symmetric symiirorder1 filter
   (c0=-6z1 cubic / -8z1 quad; truncated IC like scipy) applied separably along rows then columns. */
static int symiir1_filter_buf(const double *x, int64_t N, double c0, double z1, double prec2, double *out, double *y);  /* defined in the symiir section */
static int spline2d_coeff(const tsr_arg *args, int nargs, tsr_result *res, double z1, double c0, const char *name)
{
    if (args[0].kind != 3 || args[0].arr.ndim != 2) { fn_set_error("%s: input must be a 2-D array", name); return TSR_EARG; }
    if (nargs > 1 && args[1].kind == 1 && args[1].num != 0.0) { fn_set_error("%s: smoothing (lamb != 0) is not supported", name); return TSR_EARG; }
    const int64_t R = args[0].arr.shape[0], C = args[0].arr.shape[1];
    const double prec2 = 1e-6 * 1e-6;                        /* scipy cspline2d/qspline2d default precision */
    int64_t nin; double *x = fn_arg_doubles(&args[0], &nin); if (!x) return TSR_ENOMEM;
    double *out = (double *)fn_result_array(&res[0], TSR_F64, 2, (int64_t[]){R, C});
    int64_t mx = R > C ? R : C;
    double *buf = (double *)malloc((size_t)mx * sizeof(double));
    double *obuf = (double *)malloc((size_t)mx * sizeof(double));
    double *yp = (double *)malloc((size_t)mx * sizeof(double));
    int rc = TSR_OK;
    if (!out || !buf || !obuf || !yp) rc = TSR_ENOMEM;
    else {
        for (int64_t r = 0; r < R && rc == TSR_OK; r++) {    /* rows (length C) */
            if (symiir1_filter_buf(&x[r * C], C, c0, z1, prec2, obuf, yp) != 0) { fn_set_error("%s: Sum to find symmetric boundary conditions did not converge.", name); rc = TSR_EARG; break; }
            for (int64_t c = 0; c < C; c++) out[r * C + c] = obuf[c];
        }
        for (int64_t c = 0; c < C && rc == TSR_OK; c++) {    /* columns (length R) */
            for (int64_t r = 0; r < R; r++) buf[r] = out[r * C + c];
            if (symiir1_filter_buf(buf, R, c0, z1, prec2, obuf, yp) != 0) { fn_set_error("%s: Sum to find symmetric boundary conditions did not converge.", name); rc = TSR_EARG; break; }
            for (int64_t r = 0; r < R; r++) out[r * C + c] = obuf[r];
        }
    }
    free(buf); free(obuf); free(yp); fn_free_doubles(x, nin);
    return rc;
}

static int r_cspline2d(const void *ctx, const tsr_arg *a, int n, tsr_result *r, int nr) { (void)ctx; (void)nr; double z1 = -2.0 + sqrt(3.0); return spline2d_coeff(a, n, r, z1, -6.0 * z1, "cspline2d"); }
static int r_qspline2d(const void *ctx, const tsr_arg *a, int n, tsr_result *r, int nr) { (void)ctx; (void)nr; double z1 = -3.0 + 2.0 * sqrt(2.0); return spline2d_coeff(a, n, r, z1, -8.0 * z1, "qspline2d"); }

/* cspline1d_eval / qspline1d_eval: evaluate the spline at points newx, with mirror-symmetric edges
   (scipy.signal._spline_filters). ntaps = 4 (cubic) / 3 (quad); half = 2.0 (cubic) / 1.5 (quad). */
static int spline1d_eval(const tsr_arg *args, int nargs, tsr_result *res, int cubic, const char *name)
{
    if (args[0].kind != 3 || args[1].kind != 3) { fn_set_error("%s: cj and newx must be arrays", name); return TSR_EARG; }
    int64_t N, M; double *cj = fn_arg_doubles(&args[0], &N); if (!cj) return TSR_ENOMEM;
    double *nx = fn_arg_doubles(&args[1], &M); if (!nx) { fn_free_doubles(cj, N); return TSR_ENOMEM; }
    if (N == 0) { fn_free_doubles(cj, N); fn_free_doubles(nx, M); fn_set_error("%s: spline coefficients must not be empty", name); return TSR_EARG; }
    double dx = (nargs > 2 && args[2].kind == 1) ? args[2].num : 1.0;
    double x0 = (nargs > 3 && args[3].kind == 1) ? args[3].num : 0.0;
    double *out = (double *)fn_result_array(&res[0], TSR_F64, args[1].arr.ndim, args[1].arr.shape);
    int rc = TSR_OK;
    if (!out) rc = TSR_ENOMEM;
    else {
        const int ntaps = cubic ? 4 : 3;
        const double half = cubic ? 2.0 : 1.5;
        for (int64_t i = 0; i < M; i++) {
            double x = (nx[i] - x0) / dx;
            if (!isfinite(x)) { out[i] = FN_NAN; continue; }      /* no mirror position (SciPy recurses forever) */
            /* mirror into [0, N-1]: a few direct reflections (the usual case, SciPy's arithmetic), then fold by
               the period 2(N-1) so a far-away x cannot loop forever (and N == 1 maps everything to 0) */
            int refl = 0;
            for (;;) {
                if (x < 0.0) x = -x; else if (x > (double)(N - 1)) x = 2.0 * (double)(N - 1) - x; else break;
                if (++refl > 8) {
                    if (N == 1) { x = 0.0; break; }
                    const double per = 2.0 * (double)(N - 1);
                    x = fmod(fabs(x), per); if (x > (double)(N - 1)) x = per - x;
                    break;
                }
            }
            int64_t jlower = (int64_t)floor(x - half) + 1;
            double s = 0.0;
            for (int t = 0; t < ntaps; t++) {
                int64_t thisj = jlower + t, indj = thisj < 0 ? 0 : (thisj > N - 1 ? N - 1 : thisj);
                double u = x - (double)thisj;
                s += cj[indj] * (cubic ? bspl_cubic(u) : bspl_quad(u));
            }
            out[i] = s;
        }
    }
    fn_free_doubles(cj, N); fn_free_doubles(nx, M);
    return rc;
}

static int r_cspline1d_eval(const void *ctx, const tsr_arg *a, int n, tsr_result *r, int nr) { (void)ctx; (void)nr; return spline1d_eval(a, n, r, 1, "cspline1d_eval"); }
static int r_qspline1d_eval(const void *ctx, const tsr_arg *a, int n, tsr_result *r, int nr) { (void)ctx; (void)nr; return spline1d_eval(a, n, r, 0, "qspline1d_eval"); }

/* symiirorder1/2: symmetric (mirror-boundary) first/second-order IIR filtering (scipy.signal). The
   initial conditions are the boundary OUTPUT values, not recursion states (per scipy _splinemodule). */
static double symiir_prec(double p) { return (p <= 0.0 || p > 1.0) ? 1e-11 : p; }

/* symiirorder1 filter into out[N] (y scratch len>=N); returns 0, or -1 if the IC sum did not converge
   (|z1^k| stays above sqrt(prec2) for all k < N). */
static int symiir1_filter_buf(const double *x, int64_t N, double c0, double z1, double prec2, double *out, double *y)
{
    if (N < 1) return -1;                                     /* SciPy: an empty signal "did not converge" */
    double y0 = x[0], powz1 = 1.0, err; int64_t k = 0;
    do { powz1 *= z1; y0 += powz1 * x[k]; err = powz1 * powz1; k++; } while (err > prec2 && k < N);
    if (err > prec2) return -1;
    y[0] = y0;
    for (int64_t n = 1; n < N; n++) y[n] = x[n] + z1 * y[n - 1];
    out[N - 1] = (-c0 / (z1 - 1.0)) * y[N - 1];
    for (int64_t n = N - 2; n >= 0; n--) out[n] = z1 * out[n + 1] + c0 * y[n];
    return 0;
}

static int r_symiirorder1(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("symiirorder1: signal must be a 1-D array"); return TSR_EARG; }
    double c0 = (args[1].kind == 1) ? args[1].num : 0.0;
    double z1 = (args[2].kind == 1) ? args[2].num : 0.0;
    if (fabs(z1) >= 1.0) { fn_set_error("symiirorder1: |z1| must be < 1"); return TSR_EARG; }
    double prec = symiir_prec((nargs > 3 && args[3].kind == 1) ? args[3].num : -1.0), prec2 = prec * prec;
    int64_t N; double *x = fn_arg_doubles(&args[0], &N); if (!x) return TSR_ENOMEM;
    double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){N});
    int rc = TSR_OK;
    double *y = (double *)malloc((size_t)(N > 0 ? N : 1) * sizeof(double));
    if (!out || !y) rc = TSR_ENOMEM;
    else if (symiir1_filter_buf(x, N, c0, z1, prec2, out, y) != 0) { fn_set_error("symiirorder1: Sum to find symmetric boundary conditions did not converge."); rc = TSR_EARG; }
    free(y); fn_free_doubles(x, N);
    return rc;
}

/* hs(k): symiirorder2 backward steady-state weight (scipy _hs); k uses |k|. */
static double sym2_hs(int64_t k, double r, double rsq, double omega, double cssq)
{
    if (k < 0) k = -k;
    double rsupk = pow(r, (double)k);
    if (omega == 0.0) {
        double c0 = (1.0 + rsq) / pow(1.0 - rsq, 3.0) * cssq, gamma = (1.0 - rsq) / (1.0 + rsq);
        return c0 * rsupk * (1.0 + gamma * (double)k);
    }
    if (omega == M_PI) {
        double c0 = (1.0 + rsq) / pow(1.0 - rsq, 3.0) * cssq, gamma = (1.0 - rsq) / (1.0 + rsq) * (1.0 - 2.0 * (double)(k % 2));
        return c0 * rsupk * (1.0 + gamma * (double)k);
    }
    double c0 = cssq * (1.0 + rsq) / (1.0 - rsq) / (1.0 - 2.0 * rsq * cos(2.0 * omega) + rsq * rsq);
    double gamma = (1.0 - rsq) / (1.0 + rsq) / tan(omega);
    return c0 * rsupk * (cos(omega * (double)k) + gamma * sin(omega * (double)k));
}

static int r_symiirorder2(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("symiirorder2: input must be a 1-D array"); return TSR_EARG; }
    double r = (args[1].kind == 1) ? args[1].num : 0.0;
    double omega = (args[2].kind == 1) ? args[2].num : 0.0;
    if (r >= 1.0) { fn_set_error("symiirorder2: r must be < 1"); return TSR_EARG; }
    double prec = symiir_prec((nargs > 3 && args[3].kind == 1) ? args[3].num : -1.0), prec2 = prec * prec;
    int64_t N; double *x = fn_arg_doubles(&args[0], &N); if (!x) return TSR_ENOMEM;
    /* the two causal initial values read x[0] and x[1]: SciPy reports fewer than two samples as non-convergent */
    if (N < 2) { fn_free_doubles(x, N); fn_set_error("symiirorder2: Sum to find symmetric boundary conditions did not converge."); return TSR_EARG; }
    const double rsq = r * r, a2 = 2.0 * r * cos(omega), a3 = -rsq, cs = 1.0 - 2.0 * r * cos(omega) + rsq;
    const double cssq = cs * cs;
    /* hc(k): causal step weights; hs(k): backward steady-state weights */
#define HC(kk) ( (kk) < 0 ? 0.0 : \
    (omega == 0.0 ? cs * pow(r, (double)(kk)) * ((double)(kk) + 1.0) : \
    (omega == M_PI ? cs * pow(r, (double)(kk)) * ((double)(kk) + 1.0) * (1.0 - 2.0 * (double)((kk) % 2)) : \
    cs * pow(r, (double)(kk)) * sin(omega * ((double)(kk) + 1.0)) / sin(omega))) )
    int rc = TSR_OK;
    double *y = (double *)malloc((size_t)(N > 0 ? N : 1) * sizeof(double));
    double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){N});
    if (!y || !out) { free(y); fn_free_doubles(x, N); return TSR_ENOMEM; }
    int conv = 1;
    double yf0 = HC(0) * x[0], d; int64_t k = 0;
    do { d = HC(k + 1); yf0 += d * x[k]; k++; } while (d * d > prec2 && k < N);
    if (d * d > prec2) conv = 0;
    double yf1 = HC(0) * x[1] + HC(1) * x[0]; k = 0;
    if (conv) { do { d = HC(k + 2); yf1 += d * x[k]; k++; } while (d * d > prec2 && k < N); if (d * d > prec2) conv = 0; }
    /* hs(k) inline via a helper lambda-ish macro using k magnitude */
    double yb0 = 0.0, yb1 = 0.0;
    if (conv) {
        k = 0;
        do { double hk = sym2_hs(k, r, rsq, omega, cssq), hk1 = sym2_hs(k + 1, r, rsq, omega, cssq); d = hk + hk1; yb0 += d * x[N - 1 - k]; k++; } while (d * d > prec && k < N);
        if (d * d > prec) conv = 0;
    }
    if (conv) {
        k = 0;
        do { double hkm = sym2_hs(k - 1, r, rsq, omega, cssq), hkp = sym2_hs(k + 2, r, rsq, omega, cssq); d = hkm + hkp; yb1 += d * x[N - 1 - k]; k++; } while (d * d > prec && k < N);
        if (d * d > prec) conv = 0;
    }
    if (!conv) { fn_set_error("symiirorder2: Sum to find symmetric boundary conditions did not converge."); rc = TSR_EARG; }
    else {
        y[0] = yf0; if (N > 1) y[1] = yf1;
        for (int64_t n = 2; n < N; n++) y[n] = cs * x[n] + a2 * y[n - 1] + a3 * y[n - 2];
        out[N - 1] = yb0; if (N > 1) out[N - 2] = yb1;
        for (int64_t n = N - 3; n >= 0; n--) out[n] = cs * y[n] + a2 * out[n + 1] + a3 * out[n + 2];
    }
#undef HC
    free(y); fn_free_doubles(x, N);
    return rc;
}

/* whole-sample symmetric reflection (abcd|dcba, period 2n): map any integer index into [0, n-1]. */
static int64_t sep_reflect(int64_t i, int64_t n)
{
    if (n == 1) return 0;
    int64_t p = 2 * n;
    i %= p; if (i < 0) i += p;
    if (i >= n) i = p - 1 - i;
    return i;
}

/* sepfir2d(input, hrow, hcol): separable 2-D convolution (scipy.signal.sepfir2d) -- filter each row with
   hrow then each column with hcol, with whole-sample symmetric edges. Filters must be odd length. */
static int r_sepfir2d(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 3 || args[0].arr.ndim != 2) { fn_set_error("sepfir2d: input must be a 2-D array"); return TSR_EARG; }
    if (args[1].kind != 3 || args[1].arr.ndim != 1 || args[2].kind != 3 || args[2].arr.ndim != 1) { fn_set_error("sepfir2d: hrow and hcol must be 1-D arrays"); return TSR_EARG; }
    const int64_t R = args[0].arr.shape[0], C = args[0].arr.shape[1];
    int64_t kr, kc, nin;
    double *hrow = fn_arg_doubles(&args[1], &kr); if (!hrow) return TSR_ENOMEM;
    double *hcol = fn_arg_doubles(&args[2], &kc); if (!hcol) { fn_free_doubles(hrow, kr); return TSR_ENOMEM; }
    if (kr % 2 == 0 || kc % 2 == 0) { fn_set_error("sepfir2d: hrow and hcol must be odd length"); fn_free_doubles(hrow, kr); fn_free_doubles(hcol, kc); return TSR_EARG; }
    double *x = fn_arg_doubles(&args[0], &nin); if (!x) { fn_free_doubles(hrow, kr); fn_free_doubles(hcol, kc); return TSR_ENOMEM; }
    double *tmp = (double *)malloc((size_t)(R * C) * sizeof(double));
    double *out = (double *)fn_result_array(&res[0], TSR_F64, 2, (int64_t[]){R, C});
    int rc = TSR_OK;
    if (!tmp || !out) rc = TSR_ENOMEM;
    else {
        const int64_t cr = kr / 2, cc = kc / 2;
        for (int64_t r = 0; r < R; r++)                      /* rows with hrow (axis 1, length C) */
            for (int64_t i = 0; i < C; i++) {
                double acc = 0.0;
                for (int64_t j = 0; j < kr; j++) acc += hrow[j] * x[r * C + sep_reflect(i - j + cr, C)];
                tmp[r * C + i] = acc;
            }
        for (int64_t col = 0; col < C; col++)                /* columns with hcol (axis 0, length R) */
            for (int64_t i = 0; i < R; i++) {
                double acc = 0.0;
                for (int64_t j = 0; j < kc; j++) acc += hcol[j] * tmp[sep_reflect(i - j + cc, R) * C + col];
                out[i * C + col] = acc;
            }
    }
    free(tmp); fn_free_doubles(hrow, kr); fn_free_doubles(hcol, kc); fn_free_doubles(x, nin);
    return rc;
}

/* ---- chirp z-transform (Bluestein): czt / zoom_fft ---- */
/* smallest 2,3,5-smooth integer >= n (any nfft >= n+m-1 gives the same linear-convolution result, so this
   need not match scipy's next_fast_len exactly). */
static int64_t sig_next_fast_len(int64_t n)
{
    if (n <= 6) return n < 1 ? 1 : n;
    int64_t best = 2 * n;
    for (int64_t p5 = 1; p5 < 2 * n; p5 *= 5)
        for (int64_t p35 = p5; p35 < 2 * n; p35 *= 3) {
            int64_t f = p35; while (f < n) f *= 2;
            if (f < best) best = f;
        }
    return best;
}

/* Bluestein core: y[j] = ( ifft( fft(1/chirp) * fft(x*Awk2) ) )[n-1+j] * wk2[j], j=0..m-1.
   wk2 has length max(m,n); Awk2 has length n. Returns 0 on success, -1 on allocation failure. */
static int czt_bluestein(const double complex *x, int64_t n, int64_t m, const double complex *Awk2,
                         const double complex *wk2, double complex *out)
{
    int64_t nfft = sig_next_fast_len(n + m - 1);
    double *cv = (double *)calloc((size_t)(2 * nfft), sizeof(double));
    double *ax = (double *)calloc((size_t)(2 * nfft), sizeof(double));
    double *Fc = (double *)malloc((size_t)(2 * nfft) * sizeof(double));
    double *Fx = (double *)malloc((size_t)(2 * nfft) * sizeof(double));
    double *y = (double *)malloc((size_t)(2 * nfft) * sizeof(double));
    if (!cv || !ax || !Fc || !Fx || !y) { free(cv); free(ax); free(Fc); free(Fx); free(y); return -1; }
    int64_t idx = 0;
    for (int64_t i = n - 1; i >= 1; i--) { double complex v = 1.0 / wk2[i]; cv[2 * idx] = creal(v); cv[2 * idx + 1] = cimag(v); idx++; }
    for (int64_t i = 0; i < m; i++) { double complex v = 1.0 / wk2[i]; cv[2 * idx] = creal(v); cv[2 * idx + 1] = cimag(v); idx++; }
    tsr_fft(nfft, 1, 0, cv, Fc);
    for (int64_t i = 0; i < n; i++) { double complex v = x[i] * Awk2[i]; ax[2 * i] = creal(v); ax[2 * i + 1] = cimag(v); }
    tsr_fft(nfft, 1, 0, ax, Fx);
    for (int64_t i = 0; i < nfft; i++) {
        double complex A = Fc[2 * i] + I * Fc[2 * i + 1], B = Fx[2 * i] + I * Fx[2 * i + 1], p = A * B;
        y[2 * i] = creal(p); y[2 * i + 1] = cimag(p);
    }
    tsr_fft(nfft, 1, 1, y, Fx);                              /* inverse (scales by 1/nfft); reuse Fx as output */
    for (int64_t j = 0; j < m; j++) { int64_t t = n - 1 + j; out[j] = (Fx[2 * t] + I * Fx[2 * t + 1]) * wk2[j]; }
    free(cv); free(ax); free(Fc); free(Fx); free(y);
    return 0;
}

/* an optional complex scalar argument: None -> dflt, a real number, or a 1-element complex array. */
static double complex read_cscalar(const tsr_arg *a, double complex dflt)
{
    if (!a || a->kind == 0) return dflt;
    if (a->kind == 1 || a->kind == 4) return a->num;
    if (a->kind == 3) { int64_t nn; double complex *v = read_carr(a, &nn); if (v && nn >= 1) { double complex r = v[0]; free(v); return r; } free(v); }
    return dflt;
}

/* czt(x, m=None, w=None, a=1+0j): chirp z-transform (scipy.signal.czt). */
static int r_czt(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t n; double complex *x = read_carr(&args[0], &n); if (!x) return TSR_ENOMEM;
    int64_t m = (nargs > 1 && args[1].kind == 1) ? sig_i64(&args[1]) : n;
    if (m < 1 || n < 1) { free(x); fn_set_error("czt: m and len(x) must be >= 1"); return TSR_EARG; }
    if (!sig_alloc_ok(m > n ? m : n, 16 * sizeof(double complex), "czt")) { free(x); return TSR_ENOMEM; }   /* the chirp buffers and the FFT of length >= m + n - 1 */
    const int w_none = (nargs <= 2 || args[2].kind == 0);
    double complex w = read_cscalar(nargs > 2 ? &args[2] : NULL, 0.0);
    double complex a = read_cscalar(nargs > 3 ? &args[3] : NULL, 1.0);
    int64_t maxmn = m > n ? m : n;
    double complex *wk2 = (double complex *)malloc((size_t)maxmn * sizeof(double complex));
    double complex *Awk2 = (double complex *)malloc((size_t)n * sizeof(double complex));
    double complex *out = (double complex *)malloc((size_t)m * sizeof(double complex));
    int rc = TSR_OK;
    if (!wk2 || !Awk2 || !out) rc = TSR_ENOMEM;
    else {
        for (int64_t k = 0; k < maxmn; k++) {
            if (w_none) wk2[k] = cexp(-(I * M_PI * (double)((k * k) % (2 * m))) / (double)m);
            else wk2[k] = cpow(w, (double)(k * k) / 2.0);
        }
        for (int64_t k = 0; k < n; k++) Awk2[k] = cpow(a, -(double)k) * wk2[k];
        if (czt_bluestein(x, n, m, Awk2, wk2, out) != 0) rc = TSR_ENOMEM;
        else {
            double *o = (double *)fn_result_array(&res[0], TSR_C128, 1, (int64_t[]){m});
            if (!o) rc = TSR_ENOMEM; else for (int64_t j = 0; j < m; j++) { o[2 * j] = creal(out[j]); o[2 * j + 1] = cimag(out[j]); }
        }
    }
    free(x); free(wk2); free(Awk2); free(out);
    return rc;
}

/* zoom_fft(x, fn, m=None, fs=2, endpoint=False): DFT over a frequency band (scipy.signal.zoom_fft). */
static int r_zoom_fft(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t n; double complex *x = read_carr(&args[0], &n); if (!x) return TSR_ENOMEM;
    double f1 = 0.0, f2 = 0.0;
    if (nargs > 1 && args[1].kind == 3) { int64_t nf; double complex *fv = read_carr(&args[1], &nf); if (fv && nf >= 2) { f1 = creal(fv[0]); f2 = creal(fv[1]); } else if (fv && nf == 1) { f1 = 0.0; f2 = creal(fv[0]); } free(fv); }
    else if (nargs > 1 && args[1].kind == 1) { f1 = 0.0; f2 = args[1].num; }
    int64_t m = (nargs > 2 && args[2].kind == 1) ? sig_i64(&args[2]) : n;
    double fs = (nargs > 3 && args[3].kind == 1) ? args[3].num : 2.0;
    int endpoint = (nargs > 4 && (args[4].kind == 4 || args[4].kind == 1)) ? (args[4].num != 0.0) : 0;
    if (m < 1 || n < 1) { free(x); fn_set_error("zoom_fft: m and len(x) must be >= 1"); return TSR_EARG; }
    if (!sig_alloc_ok(m > n ? m : n, 16 * sizeof(double complex), "zoom_fft")) { free(x); return TSR_ENOMEM; }
    double scale = endpoint ? ((f2 - f1) * (double)m) / (fs * (double)(m - 1)) : (f2 - f1) / fs;
    int64_t maxmn = m > n ? m : n;
    double complex *wk2 = (double complex *)malloc((size_t)maxmn * sizeof(double complex));
    double complex *Awk2 = (double complex *)malloc((size_t)n * sizeof(double complex));
    double complex *out = (double complex *)malloc((size_t)m * sizeof(double complex));
    int rc = TSR_OK;
    if (!wk2 || !Awk2 || !out) rc = TSR_ENOMEM;
    else {
        for (int64_t k = 0; k < maxmn; k++) wk2[k] = cexp(-(I * M_PI * scale * (double)(k * k)) / (double)m);
        for (int64_t k = 0; k < n; k++) Awk2[k] = cexp(-2.0 * I * M_PI * f1 / fs * (double)k) * wk2[k];
        if (czt_bluestein(x, n, m, Awk2, wk2, out) != 0) rc = TSR_ENOMEM;
        else {
            double *o = (double *)fn_result_array(&res[0], TSR_C128, 1, (int64_t[]){m});
            if (!o) rc = TSR_ENOMEM; else for (int64_t j = 0; j < m; j++) { o[2 * j] = creal(out[j]); o[2 * j + 1] = cimag(out[j]); }
        }
    }
    free(x); free(wk2); free(Awk2); free(out);
    return rc;
}

/* gauss_spline(x, n): Gaussian approximation to the B-spline basis of order n (scipy.signal.gauss_spline).
   1/sqrt(2*pi*s) * exp(-x^2/(2s)) with s = (n+1)/12. */
static int r_gauss_spline(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 3 || args[1].kind != 1) { fn_set_error("gauss_spline: x must be an array and n an integer"); return TSR_EARG; }
    int64_t n; double *x = fn_arg_doubles(&args[0], &n); if (!x) return TSR_ENOMEM;
    const double s = ((double)args[1].num + 1.0) / 12.0;
    const double c = 1.0 / sqrt(2.0 * M_PI * s);
    double *out = (double *)fn_result_array(&res[0], TSR_F64, args[0].arr.ndim, args[0].arr.shape);
    int rc = TSR_OK;
    if (!out) rc = TSR_ENOMEM; else for (int64_t i = 0; i < n; i++) out[i] = c * exp(-x[i] * x[i] / 2.0 / s);
    fn_free_doubles(x, n);
    return rc;
}

/* vectorstrength(events, period): the vector strength (phase synchrony) and mean phase of events over a single
   period (scipy.signal.vectorstrength, scalar period). Returns (strength, phase). */
static int r_vectorstrength(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 3 || args[1].kind != 1) { fn_set_error("vectorstrength: events must be an array and period a scalar"); return TSR_EARG; }
    const double period = args[1].num;
    if (period <= 0.0) { fn_set_error("vectorstrength: period must be positive"); return TSR_EARG; }
    int64_t ne; double *ev = fn_arg_doubles(&args[0], &ne); if (!ev) return TSR_ENOMEM;
    double sr = 0.0, si = 0.0;
    for (int64_t i = 0; i < ne; i++) { const double ph = 2.0 * M_PI * ev[i] / period; sr += cos(ph); si += sin(ph); }
    if (ne > 0) { sr /= (double)ne; si /= (double)ne; }
    fn_free_doubles(ev, ne);
    fn_result_num(&res[0], hypot(sr, si));
    fn_result_num(&res[1], atan2(si, sr));
    return TSR_OK;
}

/* cheb1ap(N, rp): the analog Chebyshev type I lowpass prototype (scipy.signal.cheb1ap): no zeros, poles on an
   ellipse in the left half-plane, gain set for the ripple rp (dB). (z, p, k), poles sorted by (re, im). */
static int r_cheb1ap(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 1 || args[1].kind != 1) { fn_set_error("cheb1ap: N and rp must be numbers"); return TSR_EARG; }
    const int64_t N = sig_i64(&args[0]); const double rp = args[1].num;
    if (N < 0) { fn_set_error("cheb1ap: filter order must be nonnegative"); return TSR_EARG; }
    if (!sig_alloc_ok(N, 4 * sizeof(double complex), "cheb1ap")) return TSR_ENOMEM;
    if (N == 0) { double *z = (double *)fn_result_array(&res[0], TSR_C128, 1, (int64_t[]){0}); double *p = (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){0}); if (!z || !p) return TSR_ENOMEM; fn_result_num(&res[2], pow(10.0, -rp / 20.0)); return TSR_OK; }
    const double eps = sqrt(pow(10.0, 0.1 * rp) - 1.0);
    const double mu = asinh(1.0 / eps) / (double)N;
    double complex *po = (double complex *)malloc(sizeof(double complex) * (size_t)N);
    double complex *zo = (double complex *)malloc(sizeof(double complex));   /* empty */
    int rc;
    if (!po || !zo) rc = TSR_ENOMEM;
    else {
        double complex prod = 1.0;
        for (int64_t i = 0; i < N; i++) { const double theta = M_PI * (double)(-N + 1 + 2 * i) / (2.0 * (double)N); po[i] = -csinh(mu + I * theta); prod *= -po[i]; }
        double k = creal(prod);
        if (N % 2 == 0) k /= sqrt(1.0 + eps * eps);
        rc = sig_emit_zpk(zo, 0, po, N, k, res);
    }
    free(po); free(zo);
    return rc;
}

/* cheb2ap(N, rs): the analog Chebyshev type II (inverse Chebyshev) lowpass prototype (scipy.signal.cheb2ap):
   zeros on the imaginary axis, poles, gain set for the stopband attenuation rs (dB). (z, p, k), sorted. */
static int r_cheb2ap(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 1 || args[1].kind != 1) { fn_set_error("cheb2ap: N and rs must be numbers"); return TSR_EARG; }
    const int64_t N = sig_i64(&args[0]); const double rs = args[1].num;
    if (N < 0) { fn_set_error("cheb2ap: filter order must be nonnegative"); return TSR_EARG; }
    if (!sig_alloc_ok(N, 4 * sizeof(double complex), "cheb2ap")) return TSR_ENOMEM;
    if (N == 0) { double *z = (double *)fn_result_array(&res[0], TSR_C128, 1, (int64_t[]){0}); double *p = (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){0}); if (!z || !p) return TSR_ENOMEM; fn_result_num(&res[2], 1.0); return TSR_OK; }
    const double de = 1.0 / sqrt(pow(10.0, 0.1 * rs) - 1.0);
    const double mu = asinh(1.0 / de) / (double)N;
    const int64_t nz = (N % 2) ? N - 1 : N;
    double complex *zo = (double complex *)malloc(sizeof(double complex) * (size_t)(nz ? nz : 1));
    double complex *po = (double complex *)malloc(sizeof(double complex) * (size_t)N);
    int rc;
    if (!zo || !po) rc = TSR_ENOMEM;
    else {
        int64_t zi = 0;                                      /* zeros: m = (-N+1..-2, 2..N-1) for odd N, else -N+1..N-1 */
        for (int64_t m = -N + 1; m <= N - 1; m += 2) { if ((N % 2) && m == 0) continue; zo[zi++] = I / sin((double)m * M_PI / (2.0 * (double)N)); }
        double complex pz = 1.0, pp = 1.0;
        for (int64_t i = 0; i < N; i++) { const double theta = M_PI * (double)(-N + 1 + 2 * i) / (2.0 * (double)N); po[i] = -1.0 / csinh(mu + I * theta); pp *= -po[i]; }
        for (int64_t i = 0; i < nz; i++) pz *= -zo[i];
        rc = sig_emit_zpk(zo, nz, po, N, creal(pp / pz), res);
    }
    free(zo); free(po);
    return rc;
}

/* lp2bp_zpk(z, p, k, wo=1.0, bw=1.0): analog lowpass zpk -> bandpass (scipy.signal.lp2bp_zpk). */
static int r_lp2bp_zpk(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t nz, np_; double complex *z = read_carr(&args[0], &nz); if (!z) return TSR_ENOMEM;
    double complex *p = read_carr(&args[1], &np_); if (!p) { free(z); return TSR_ENOMEM; }
    const double k = (args[2].kind == 1) ? args[2].num : 1.0;
    const double wo = (nargs > 3 && args[3].kind == 1) ? args[3].num : 1.0;
    const double bw = (nargs > 4 && args[4].kind == 1) ? args[4].num : 1.0;
    const int64_t degree = np_ - nz;
    if (degree < 0) { free(z); free(p); fn_set_error("lp2bp_zpk: Improper transfer function. Must have at least as many poles as zeros."); return TSR_EARG; }
    double complex *zo = (double complex *)malloc(sizeof(double complex) * (size_t)((2 * nz + degree) ? (2 * nz + degree) : 1));
    double complex *po = (double complex *)malloc(sizeof(double complex) * (size_t)(np_ > 0 ? 2 * np_ : 1));
    int rc;
    if (!zo || !po) rc = TSR_ENOMEM;
    else {
        for (int64_t i = 0; i < nz; i++) { const double complex zl = z[i] * bw / 2.0, s = csqrt(zl * zl - wo * wo); zo[i] = zl + s; zo[nz + i] = zl - s; }
        for (int64_t i = 0; i < degree; i++) zo[2 * nz + i] = 0.0;
        for (int64_t i = 0; i < np_; i++) { const double complex pl = p[i] * bw / 2.0, s = csqrt(pl * pl - wo * wo); po[i] = pl + s; po[np_ + i] = pl - s; }
        rc = sig_emit_zpk(zo, 2 * nz + degree, po, 2 * np_, k * pow(bw, (double)degree), res);
    }
    free(zo); free(po); free(z); free(p);
    return rc;
}

/* lp2bs_zpk(z, p, k, wo=1.0, bw=1.0): analog lowpass zpk -> bandstop (scipy.signal.lp2bs_zpk). */
static int r_lp2bs_zpk(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t nz, np_; double complex *z = read_carr(&args[0], &nz); if (!z) return TSR_ENOMEM;
    double complex *p = read_carr(&args[1], &np_); if (!p) { free(z); return TSR_ENOMEM; }
    const double k = (args[2].kind == 1) ? args[2].num : 1.0;
    const double wo = (nargs > 3 && args[3].kind == 1) ? args[3].num : 1.0;
    const double bw = (nargs > 4 && args[4].kind == 1) ? args[4].num : 1.0;
    const int64_t degree = np_ - nz;
    if (degree < 0) { free(z); free(p); fn_set_error("lp2bs_zpk: Improper transfer function. Must have at least as many poles as zeros."); return TSR_EARG; }
    double complex pz = 1.0, pp = 1.0;
    for (int64_t i = 0; i < nz; i++) pz *= -z[i];
    for (int64_t i = 0; i < np_; i++) pp *= -p[i];
    double complex *zo = (double complex *)malloc(sizeof(double complex) * (size_t)((2 * nz + 2 * degree) ? (2 * nz + 2 * degree) : 1));
    double complex *po = (double complex *)malloc(sizeof(double complex) * (size_t)(np_ > 0 ? 2 * np_ : 1));
    int rc;
    if (!zo || !po) rc = TSR_ENOMEM;
    else {
        for (int64_t i = 0; i < nz; i++) { const double complex zh = (bw / 2.0) / z[i], s = csqrt(zh * zh - wo * wo); zo[i] = zh + s; zo[nz + i] = zh - s; }
        for (int64_t i = 0; i < degree; i++) { zo[2 * nz + i] = I * wo; zo[2 * nz + degree + i] = -I * wo; }
        for (int64_t i = 0; i < np_; i++) { const double complex ph = (bw / 2.0) / p[i], s = csqrt(ph * ph - wo * wo); po[i] = ph + s; po[np_ + i] = ph - s; }
        rc = sig_emit_zpk(zo, 2 * nz + 2 * degree, po, 2 * np_, k * creal(pz / pp), res);
    }
    free(zo); free(po); free(z); free(p);
    return rc;
}

/* buttap(N): the analog Butterworth lowpass prototype of order N (scipy.signal.buttap): no zeros, poles
   p = -exp(1j*pi*m/(2N)) for m = -N+1, -N+3, ..., N-1, gain 1. Poles returned sorted by (re, im). (z, p, k). */
static int r_buttap(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 1) { fn_set_error("buttap: N must be an integer"); return TSR_EARG; }
    const int64_t N = sig_i64(&args[0]);
    if (N < 0) { fn_set_error("buttap: filter order must be nonnegative"); return TSR_EARG; }
    if (!sig_alloc_ok(N, 4 * sizeof(double complex), "buttap")) return TSR_ENOMEM;
    double *z = (double *)fn_result_array(&res[0], TSR_C128, 1, (int64_t[]){0});
    double *p = (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){N});
    if ((N > 0 && !p) || !z) return TSR_ENOMEM;
    double *tmp = (double *)malloc(sizeof(double) * (size_t)(2 * (N ? N : 1)));
    if (!tmp) return TSR_ENOMEM;
    for (int64_t i = 0; i < N; i++) { const double m = (double)(-N + 1 + 2 * i); const double ang = M_PI * m / (2.0 * (double)N); tmp[2 * i] = -cos(ang); tmp[2 * i + 1] = -sin(ang); }
    qsort(tmp, (size_t)N, 2 * sizeof(double), sig_cplx_cmp);
    for (int64_t i = 0; i < N; i++) { p[2 * i] = tmp[2 * i]; p[2 * i + 1] = tmp[2 * i + 1]; }
    free(tmp);
    fn_result_num(&res[2], 1.0);
    return TSR_OK;
}

/* deconvolve(signal, divisor): polynomial division signal = convolve(divisor, quotient) + remainder
   (scipy.signal.deconvolve). Returns (quotient, remainder); remainder has the length of signal. */
static int r_deconvolve(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres; (void)nargs;
    if (args[0].kind != 3 || args[1].kind != 3) { fn_set_error("deconvolve: signal and divisor must be arrays"); return TSR_EARG; }
    int64_t N, D; double *sig = fn_arg_doubles(&args[0], &N); if (!sig) return TSR_ENOMEM;
    double *den = fn_arg_doubles(&args[1], &D); if (!den) { fn_free_doubles(sig, N); return TSR_ENOMEM; }
    int rc = TSR_OK;
    if (D < 1 || den[0] == 0.0) { fn_set_error("deconvolve: divisor must be nonzero (den[0] != 0)"); rc = TSR_EARG; }
    else if (D > N) {                                        /* quotient empty, remainder = signal */
        double *q = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){0});
        double *r = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){N});
        if (!r) rc = TSR_ENOMEM; else { (void)q; memcpy(r, sig, sizeof(double) * (size_t)N); }
    } else {
        const int64_t L = N - D + 1;                         /* quotient length */
        double *work = (double *)malloc(sizeof(double) * (size_t)N);   /* long-division remainder */
        double *q = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){L});
        double *r = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){N});
        if (!work || !q || !r) rc = TSR_ENOMEM;
        else {
            for (int64_t i = 0; i < N; i++) work[i] = sig[i];
            for (int64_t i = 0; i < L; i++) { const double c = work[i] / den[0]; q[i] = c; for (int64_t j = 0; j < D; j++) work[i + j] -= c * den[j]; }
            for (int64_t i = 0; i < N; i++) r[i] = 0.0;       /* remainder = signal - convolve(quotient, divisor) */
            for (int64_t i = 0; i < L; i++) for (int64_t j = 0; j < D; j++) r[i + j] += q[i] * den[j];
            for (int64_t i = 0; i < N; i++) r[i] = sig[i] - r[i];
        }
        free(work);
    }
    fn_free_doubles(sig, N); fn_free_doubles(den, D);
    return rc;
}

/* correlation_lags(in1_len, in2_len, mode='full'): the lag indices for signal.correlate's output
   (scipy.signal.correlation_lags). Integer array. */
static int r_correlation_lags(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 1 || args[1].kind != 1) { fn_set_error("correlation_lags: in1_len and in2_len must be integers"); return TSR_EARG; }
    const int64_t n1 = sig_i64(&args[0]), n2 = sig_i64(&args[1]);
    if (n1 < -(INT64_MAX / 4) || n1 > INT64_MAX / 4 || n2 < -(INT64_MAX / 4) || n2 > INT64_MAX / 4) {   /* keeps n1 + n2 defined */
        fn_set_error("correlation_lags: in1_len and in2_len are out of range"); return TSR_EARG; }
    int mode = 0;                                            /* 0 full, 1 same, 2 valid */
    if (nargs > 2 && args[2].kind == 2 && args[2].str) {
        if (!strcmp(args[2].str, "same")) mode = 1; else if (!strcmp(args[2].str, "valid")) mode = 2;
        else if (strcmp(args[2].str, "full")) { fn_set_error("correlation_lags: mode must be 'full', 'same' or 'valid'"); return TSR_EARG; }
    }
    int64_t lo, hi;                                          /* lags are the half-open integer range [lo, hi) */
    if (mode == 0) { lo = -n2 + 1; hi = n1; }
    else if (mode == 1) { const int64_t L = n1 + n2 - 1, mid = L / 2, lb = n1 / 2; const int64_t base = -n2 + 1; lo = base + (mid - lb); hi = base + (mid + lb) + (n1 % 2 ? 1 : 0); }
    else { const int64_t lb = n1 - n2; if (lb >= 0) { lo = 0; hi = lb + 1; } else { lo = lb; hi = 1; } }
    const int64_t len = hi > lo ? hi - lo : 0;
    int64_t *out = (int64_t *)fn_result_array(&res[0], TSR_I64, 1, (int64_t[]){len});
    if (!out) return TSR_ENOMEM;
    for (int64_t i = 0; i < len; i++) out[i] = lo + i;
    return TSR_OK;
}

/* periodic Tukey window of length M with taper fraction alpha, into w (matches scipy windows.tukey sym=False). */
static void sig_tukey_periodic(double *w, int64_t M, double alpha)
{
    if (alpha <= 0.0) { for (int64_t i = 0; i < M; i++) w[i] = 1.0; return; }
    if (alpha >= 1.0) { for (int64_t i = 0; i < M; i++) w[i] = 0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)M); return; }   /* hann periodic */
    const int64_t Me = M + 1;                                /* periodic: compute on M+1, drop the last */
    const int64_t width = (int64_t)(alpha * (double)(Me - 1) / 2.0);
    for (int64_t n = 0; n < M; n++) {
        if (n <= width) w[n] = 0.5 * (1.0 + cos(M_PI * (-1.0 + 2.0 * (double)n / alpha / (double)(Me - 1))));
        else if (n >= Me - width - 1) w[n] = 0.5 * (1.0 + cos(M_PI * (-2.0 / alpha + 1.0 + 2.0 * (double)n / alpha / (double)(Me - 1))));
        else w[n] = 1.0;
    }
}

/* spectrogram(x, fs=1.0, window=('tukey',0.25), nperseg=None, noverlap=None, nfft=None, detrend='constant',
   return_onesided=True, scaling='density', axis=-1, mode='psd'): per-segment PSD over time (scipy.signal.
   spectrogram, mode='psd'). Default window is a periodic Tukey(0.25); noverlap defaults to nperseg//8.
   Returns (f, t, Sxx) with Sxx shaped (nfreq, nseg). */
static int r_spectrogram(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("spectrogram: x must be a 1-D real array"); return TSR_EARG; }
    if (nargs > 10 && args[10].kind == 2 && args[10].str && strcmp(args[10].str, "psd") != 0) { fn_set_error("spectrogram: only mode='psd' is supported"); return TSR_EARG; }
    int64_t nx; double *x = fn_arg_doubles(&args[0], &nx); if (!x) return TSR_ENOMEM;
    const double fs = (nargs > 1 && args[1].kind == 1) ? args[1].num : 1.0;
    int64_t nwin = 0; double *warr = (nargs > 2 && args[2].kind == 3) ? fn_arg_doubles(&args[2], &nwin) : NULL;
    const int win_boxcar = (nargs > 2 && args[2].kind == 2 && args[2].str && !strcmp(args[2].str, "boxcar"));
    const int win_hann = (nargs > 2 && args[2].kind == 2 && args[2].str && !strcmp(args[2].str, "hann"));
    int64_t nperseg = (nargs > 3 && args[3].kind == 1) ? sig_i64(&args[3]) : (warr ? nwin : (nx < 256 ? nx : 256));
    if (nperseg > nx) nperseg = nx;
    const int64_t noverlap = (nargs > 4 && args[4].kind == 1) ? sig_i64(&args[4]) : nperseg / 8;
    const int64_t nfft = (nargs > 5 && args[5].kind == 1) ? sig_i64(&args[5]) : nperseg;
    { const int rc0 = sig_seg_params("spectrogram", nperseg, noverlap, nfft);
      if (rc0 != TSR_OK) { if (warr) fn_free_doubles(warr, nwin); fn_free_doubles(x, nx); return rc0; } }
    int det = 1;
    if (nargs > 6) { if (args[6].kind == 2 && args[6].str) det = !strcmp(args[6].str, "linear") ? 2 : 1; else if (args[6].kind == 4 && args[6].num == 0.0) det = 0; }
    const int onesided = (nargs > 7 && args[7].kind == 4) ? (args[7].num != 0.0) : 1;
    const int density = !(nargs > 8 && args[8].kind == 2 && args[8].str && !strcmp(args[8].str, "spectrum"));
    const int64_t nstep = nperseg - noverlap;
    int rc = TSR_OK;
    if (nstep <= 0) { if (warr) fn_free_doubles(warr, nwin); fn_free_doubles(x, nx); fn_set_error("spectrogram: noverlap must be less than nperseg"); return TSR_EARG; }
    const int64_t nseg = nperseg <= nx ? 1 + (nx - nperseg) / nstep : 0;
    const int64_t nb = onesided ? nfft / 2 + 1 : nfft;
    double *win = (double *)malloc(sizeof(double) * (size_t)nperseg);
    double *seg = (double *)malloc(sizeof(double) * (size_t)nperseg);
    double *in = (double *)calloc((size_t)(onesided ? nfft : 2 * nfft), sizeof(double));
    double *Xf = (double *)malloc(sizeof(double) * (size_t)(2 * nb));
    if (!win || !seg || !in || !Xf || (nargs > 2 && args[2].kind == 3 && !warr)) rc = TSR_ENOMEM;
    else if (warr && nwin != nperseg) { fn_set_error("spectrogram: window length must equal nperseg"); rc = TSR_EARG; }
    else if (nseg < 1) { fn_set_error("spectrogram: nperseg exceeds the signal length"); rc = TSR_EARG; }
    else {
        if (warr) for (int64_t i = 0; i < nperseg; i++) win[i] = warr[i];
        else if (win_boxcar) for (int64_t i = 0; i < nperseg; i++) win[i] = 1.0;
        else if (win_hann) for (int64_t i = 0; i < nperseg; i++) win[i] = 0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)nperseg);
        else sig_tukey_periodic(win, nperseg, 0.25);          /* default */
        double sw2 = 0, sw = 0; for (int64_t i = 0; i < nperseg; i++) { sw2 += win[i] * win[i]; sw += win[i]; }
        const double scale = density ? 1.0 / (fs * sw2) : 1.0 / (sw * sw);
        double *f = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nb});
        double *t = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){nseg});
        double *S = (double *)fn_result_array(&res[2], TSR_F64, 2, (int64_t[]){nb, nseg});
        if (!f || !t || !S) rc = TSR_ENOMEM;
        else {
            for (int64_t k = 0; k < nb; k++) f[k] = onesided ? (double)k * fs / (double)nfft : ((k <= (nfft - 1) / 2 ? k : k - nfft) * fs / (double)nfft);
            for (int64_t s = 0; s < nseg; s++) {
                t[s] = ((double)nperseg / 2.0 + (double)(s * nstep)) / fs;
                const double *src = x + s * nstep;
                for (int64_t i = 0; i < nperseg; i++) seg[i] = src[i];
                if (det == 1) { double m = 0; for (int64_t i = 0; i < nperseg; i++) m += seg[i]; m /= (double)nperseg; for (int64_t i = 0; i < nperseg; i++) seg[i] -= m; }
                else if (det == 2 && nperseg > 1) { double st = 0, ss = 0, stt = 0, stx = 0; const double n = (double)nperseg; for (int64_t i = 0; i < nperseg; i++) { st += i; ss += seg[i]; stt += (double)i * i; stx += (double)i * seg[i]; } const double b = (n * stx - st * ss) / (n * stt - st * st), a = (ss - b * st) / n; for (int64_t i = 0; i < nperseg; i++) seg[i] -= a + b * (double)i; }
                for (int64_t i = 0; i < nperseg; i++) seg[i] *= win[i];
                if (onesided) { for (int64_t i = 0; i < nfft; i++) in[i] = i < nperseg ? seg[i] : 0.0; tsr_rfft(nfft, 1, in, Xf); }
                else { for (int64_t i = 0; i < nfft; i++) { in[2 * i] = i < nperseg ? seg[i] : 0.0; in[2 * i + 1] = 0.0; } tsr_fft(nfft, 1, 0, in, Xf); }
                for (int64_t k = 0; k < nb; k++) {
                    double p = (Xf[2 * k] * Xf[2 * k] + Xf[2 * k + 1] * Xf[2 * k + 1]) * scale;
                    if (onesided) { const int fold = (nfft % 2) ? (k >= 1) : (k >= 1 && k < nb - 1); if (fold) p *= 2.0; }
                    S[k * nseg + s] = p;
                }
            }
        }
    }
    free(win); free(seg); free(in); free(Xf); if (warr) fn_free_doubles(warr, nwin);
    fn_free_doubles(x, nx);
    return rc;
}

/* transpose an r x c interleaved-complex matrix into dst (c x r). */
static void sig_ctranspose(const double *src, int64_t r, int64_t c, double *dst)
{
    for (int64_t i = 0; i < r; i++)
        for (int64_t j = 0; j < c; j++) { dst[2 * (j * r + i)] = src[2 * (i * c + j)]; dst[2 * (j * r + i) + 1] = src[2 * (i * c + j) + 1]; }
}

/* hilbert2(x, N=None): the 2-D analytic signal of a real matrix via the 2-D FFT (scipy.signal.hilbert2).
   fft2 -> double the positive-frequency half-planes along each axis (outer product of the 1-D hilbert
   multipliers), zero the negative halves -> ifft2. N is the full x shape by default, or a single int for both. */
static int r_hilbert2(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 2) { fn_set_error("hilbert2: x must be a 2-D real array"); return TSR_EARG; }
    const int64_t r0 = args[0].arr.shape[0], c0 = args[0].arr.shape[1];
    int64_t N0 = r0, N1 = c0;
    if (nargs > 1 && args[1].kind == 1) { N0 = N1 = sig_i64(&args[1]); if (N0 <= 0) { fn_set_error("hilbert2: N must be positive"); return TSR_EARG; } }
    if (!sig_alloc_ok(tsr_count_mul(N0, N1), 6 * sizeof(double), "hilbert2")) return TSR_ENOMEM;
    int64_t nx; double *x = fn_arg_doubles(&args[0], &nx); if (!x) return TSR_ENOMEM;
    const size_t sz = (size_t)(2 * N0 * N1);
    double *a = (double *)calloc(sz, sizeof(double));
    double *b = (double *)malloc(sz * sizeof(double));
    double *t = (double *)malloc(sz * sizeof(double));
    double *b2 = (double *)malloc(sz * sizeof(double));
    double *Xf = (double *)malloc(sz * sizeof(double));
    double *out = (double *)fn_result_array(&res[0], TSR_C128, 2, (int64_t[]){N0, N1});
    int rc = TSR_OK;
    if (!a || !b || !t || !b2 || !Xf || !out) rc = TSR_ENOMEM;
    else {
        const int64_t mr = r0 < N0 ? r0 : N0, mc = c0 < N1 ? c0 : N1;
        for (int64_t i = 0; i < mr; i++) for (int64_t j = 0; j < mc; j++) a[2 * (i * N1 + j)] = x[i * c0 + j];
        tsr_fft(N1, N0, 0, a, b);                            /* FFT each row (axis 1) */
        sig_ctranspose(b, N0, N1, t);
        tsr_fft(N0, N1, 0, t, b2);                           /* FFT each column (axis 0), in transposed layout */
        sig_ctranspose(b2, N1, N0, Xf);                      /* Xf[i][j] = fft2(x) */
        const int64_t k0 = (N0 + 1) / 2, k1 = (N1 + 1) / 2;
        for (int64_t i = 0; i < N0; i++) {
            const double ri = (i == 0) ? 1.0 : (i < k0 ? 2.0 : 0.0);
            for (int64_t j = 0; j < N1; j++) {
                const double f = ri * ((j == 0) ? 1.0 : (j < k1 ? 2.0 : 0.0));
                Xf[2 * (i * N1 + j)] *= f; Xf[2 * (i * N1 + j) + 1] *= f;
            }
        }
        tsr_fft(N1, N0, 1, Xf, b);                           /* ifft rows (1/N1) */
        sig_ctranspose(b, N0, N1, t);
        tsr_fft(N0, N1, 1, t, b2);                           /* ifft cols (1/N0) */
        sig_ctranspose(b2, N1, N0, out);
    }
    free(a); free(b); free(t); free(b2); free(Xf); fn_free_doubles(x, nx);
    return rc;
}

/* lombscargle(x, y, freqs): Lomb-Scargle periodogram at the given angular frequencies (scipy.signal.lombscargle,
   default options: power normalization, no precentering, uniform weights, no floating mean). For each frequency w
   the phase offset tau decorrelates the cos/sin sums; the power is (N/2)(YC^2/CC + YS^2/SS). Returns one value per
   frequency. */
static int r_lombscargle(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1 ||
        args[2].kind != 3 || args[2].arr.ndim != 1) { fn_set_error("lombscargle: x, y and freqs must be 1-D arrays"); return TSR_EARG; }
    const int64_t N = args[0].arr.shape[0], nf = args[2].arr.shape[0];
    if (args[1].arr.shape[0] != N) { fn_set_error("lombscargle: x and y must have the same length"); return TSR_EARG; }
    if (N < 1 || nf < 1) { fn_set_error("lombscargle: x, y and freqs must be non-empty"); return TSR_EARG; }
    int64_t lx, ly, lf;
    double *x = fn_arg_doubles(&args[0], &lx), *y = x ? fn_arg_doubles(&args[1], &ly) : NULL, *f = y ? fn_arg_doubles(&args[2], &lf) : NULL;
    double *out = f ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nf}) : NULL;
    int rc = (!x || !y || !f || !out) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        const double w = 1.0 / (double)N, epsneg = 0x1p-53;   /* numpy float64 epsneg = 2^-53 */
        for (int64_t j = 0; j < nf; j++) {
            const double fr = f[j];
            double sum_cc = 0.0, sum_cs = 0.0;
            for (int64_t i = 0; i < N; i++) { const double c = cos(fr * x[i]), s = sin(fr * x[i]); sum_cc += c * c; sum_cs += c * s; }
            const double CC0 = w * sum_cc, SS0 = 1.0 - CC0, CS0 = w * sum_cs;
            const double tau = 0.5 * atan2(2.0 * CS0, CC0 - SS0);
            double YC = 0.0, YS = 0.0, CCt = 0.0;
            for (int64_t i = 0; i < N; i++) {
                const double a = fr * x[i] - tau, ct = cos(a), st = sin(a);
                YC += y[i] * ct; YS += y[i] * st; CCt += ct * ct;
            }
            YC *= w; YS *= w;
            double CC = w * CCt, SS = 1.0 - CC;
            if (CC < epsneg) CC = epsneg;
            if (SS < epsneg) SS = epsneg;
            out[j] = (2.0 * (YC * YC / CC + YS * YS / SS)) * (double)N / 4.0;
        }
    }
    fn_free_doubles(x, lx); fn_free_doubles(y, ly); fn_free_doubles(f, lf);
    return rc;
}

/* get_window(window, Nx, fftbins=True): build a length-Nx window from a name or (name, *params) spec, dispatching
   to the windows.* routines (scipy.signal.get_window). fftbins=True (default) selects the periodic form, i.e.
   sym=False in the wrapped window; fftbins=False selects the symmetric form. Equivalent to calling the named
   window with sym=not fftbins. A bare float is a Kaiser beta; parametric windows take their parameters from the
   tuple (tukey defaults to alpha=0.5). */
static int r_get_window(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (nargs < 2 || args[1].kind != 1) { fn_set_error("get_window: Nx must be an integer"); return TSR_EARG; }
    const int64_t Nx = sig_i64(&args[1]);
    int sym = 1;                                    /* fftbins default True -> sym = False */
    if (nargs > 2 && (args[2].kind == 4 || args[2].kind == 1)) sym = (args[2].num != 0.0) ? 0 : 1;
    else if (nargs <= 2 || args[2].kind == 0) sym = 0;
    const char *name = NULL; double params[2]; int nparam = 0;
    const tsr_arg *w = &args[0];
    if (w->kind == 1) { name = "kaiser"; params[0] = (w->flags & 1) ? (double)w->ival : w->num; nparam = 1; }
    else if (w->kind == 2 && w->str) { name = w->str; }
    else if (w->kind == 5 && w->count >= 1 && w->items[0].kind == 2 && w->items[0].str) {
        name = w->items[0].str;
        for (int64_t i = 1; i < w->count && nparam < 2; i++) {
            const tsr_arg *p = &w->items[i];
            params[nparam++] = (p->kind == 1) ? ((p->flags & 1) ? (double)p->ival : p->num) : 0.0;
        }
    } else { fn_set_error("get_window: window must be a string, a (name, *params) tuple, or a float"); return TSR_EARG; }
    fn_routine fn = NULL; int need = 0;
#define NM(s) (strcmp(name, (s)) == 0)
    if (NM("hann") || NM("hanning") || NM("han")) fn = r_win_hann;
    else if (NM("hamming") || NM("hamm") || NM("ham")) fn = r_win_hamming;
    else if (NM("blackman") || NM("black") || NM("blk")) fn = r_win_blackman;
    else if (NM("blackmanharris") || NM("blackharr") || NM("bkh")) fn = r_win_blackmanharris;
    else if (NM("nuttall") || NM("nutl") || NM("nut")) fn = r_win_nuttall;
    else if (NM("flattop") || NM("flat") || NM("flt")) fn = r_win_flattop;
    else if (NM("boxcar") || NM("box") || NM("ones") || NM("rect") || NM("rectangular")) fn = r_win_boxcar;
    else if (NM("triang") || NM("triangle")) fn = r_win_triang;
    else if (NM("bartlett") || NM("bart") || NM("brt")) fn = r_win_bartlett;
    else if (NM("cosine") || NM("halfcosine")) fn = r_win_cosine;
    else if (NM("lanczos") || NM("sinc")) fn = r_win_lanczos;
    else if (NM("bohman") || NM("bman") || NM("bmn")) fn = r_win_bohman;
    else if (NM("barthann") || NM("brthan") || NM("bth")) fn = r_win_barthann;
    else if (NM("parzen") || NM("parz") || NM("par")) fn = r_win_parzen;
    else if (NM("kaiser") || NM("ksr")) { fn = r_win_kaiser; need = 1; }
    else if (NM("kaiser_bessel_derived") || NM("kbd")) { fn = r_win_kbd; need = 1; }
    else if (NM("chebwin") || NM("chebyshev") || NM("cheb")) { fn = r_win_chebwin; need = 1; }
    else if (NM("gaussian") || NM("gauss") || NM("gss")) { fn = r_win_gaussian; need = 1; }
    else if (NM("general_hamming")) { fn = r_win_general_hamming; need = 1; }
    else if (NM("general_gaussian") || NM("general gaussian") || NM("ggs")) { fn = r_win_general_gaussian; need = 2; }
    else if (NM("tukey") || NM("tuk")) { fn = r_win_tukey; need = 1; if (nparam == 0) { params[0] = 0.5; nparam = 1; } }
#undef NM
    if (!fn) { fn_set_error("get_window: unknown or unsupported window type '%s'", name); return TSR_EARG; }
    if (nparam < need) { fn_set_error("get_window: the '%s' window needs %d parameter(s)", name, need); return TSR_EARG; }
    tsr_arg syn[4]; memset(syn, 0, sizeof syn);
    syn[0].kind = 1; syn[0].flags = 1; syn[0].ival = Nx; syn[0].num = (double)Nx;
    for (int i = 0; i < need; i++) { syn[1 + i].kind = 1; syn[1 + i].num = params[i]; }
    syn[1 + need].kind = 1; syn[1 + need].num = sym ? 1.0 : 0.0;
    return fn(NULL, syn, need + 2, res, 1);
}

extern void tsr_special_ellipj(const void *ctx, const double *in, double *out);   /* in={u,m}, out={sn,cn,dn,ph} */

/* ---- scipy.signal.ellipap helpers (Orfanidis elliptic filter notes) ---- */
#define EA_LN10 2.302585092994046
static double ea_pow10m1(double x) { return expm1(EA_LN10 * x); }
static double complex ea_comp_c(double complex z) { return csqrt((1.0 - z) * (1.0 + z)); }

/* solve the degree equation n K(m)/K'(m) = K1/K1' for m, via nomes (scipy _ellipdeg, _ELLIPDEG_MMAX=7). */
static double ea_ellipdeg(int n, double m1)
{
    double K1, K1p;
    tsr_special_ellipk(NULL, &m1, &K1); tsr_special_ellipkm1(NULL, &m1, &K1p);
    const double q1 = exp(-M_PI * K1p / K1), q = pow(q1, 1.0 / (double)n);
    double num = 0.0, den = 1.0;
    for (int mm = 0; mm <= 7; mm++) num += pow(q, (double)(mm * (mm + 1)));
    for (int mm = 1; mm <= 8; mm++) den += 2.0 * pow(q, (double)(mm * mm));
    const double r = num / den;
    return 16.0 * q * r * r * r * r;
}

/* real inverse Jacobi sc with complementary modulus: solve w = sc(z, 1-m), return z (scipy _arc_jac_sc1 via
   _arc_jac_sn with the descending Landen sequence). w is real here. */
static double ea_arc_jac_sc1(double w, double m)
{
    const double k = sqrt(m);
    double ks[16]; int nk = 0; ks[nk++] = k;
    while (ks[nk - 1] != 0.0 && nk < 16) {
        const double kp = sqrt((1.0 - ks[nk - 1]) * (1.0 + ks[nk - 1]));
        ks[nk] = (1.0 - kp) / (1.0 + kp); nk++;
    }
    double K = 1.0;
    for (int i = 1; i < nk; i++) K *= (1.0 + ks[i]);
    K *= M_PI / 2.0;
    double complex wn = I * w;                                /* _arc_jac_sn(1j*w, m) */
    for (int i = 0; i + 1 < nk; i++) {
        const double kn = ks[i], knext = ks[i + 1];
        wn = 2.0 * wn / ((1.0 + knext) * (1.0 + ea_comp_c(kn * wn)));
    }
    const double complex u = (2.0 / M_PI) * casin(wn), z = K * u;
    return cimag(z);
}

/* canonical complex order (ascending real, ties ascending imaginary) matching the fixtures' numpy.lexsort of the
   poles, so the comparison is order-independent. */
static int besselap_pole_cmp(const void *A, const void *B)
{
    const double *a = (const double *)A, *b = (const double *)B;
    if (a[0] != b[0]) return a[0] < b[0] ? -1 : 1;
    if (a[1] != b[1]) return a[1] < b[1] ? -1 : 1;
    return 0;
}

/* besselap(N, norm='phase'): (z, p, k) analog Bessel filter prototype (scipy.signal.besselap). The poles are the
   roots of the monic reverse Bessel polynomial theta_N (coeff of x^k is (2N-k)!/(2^(N-k)(N-k)!k!), via lgamma),
   found with the shared companion-matrix root finder and ordered by descending imaginary part. norm='phase' (the
   default) scales the poles by a_last^(-1/N) with gain k=1; norm='delay' leaves them with k=a_last. z is empty. */
static int r_besselap(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 1) { fn_set_error("besselap: N must be an integer order"); return TSR_EARG; }
    const int N = sig_i32(&args[0]);
    if (N < 1 || N > 25) { fn_set_error("besselap: order N must be between 1 and 25"); return TSR_EARG; }
    const char *norm = (nargs > 1 && args[1].kind == 2 && args[1].str) ? args[1].str : "phase";
    int is_phase;
    if (strcmp(norm, "phase") == 0) is_phase = 1;
    else if (strcmp(norm, "delay") == 0) is_phase = 0;
    else { fn_set_error("besselap: only norm='phase' and norm='delay' are supported here"); return TSR_EARG; }
    double *hi = (double *)malloc((size_t)(N + 1) * sizeof(double));   /* theta_N coeffs, highest degree first */
    int rc = hi ? TSR_OK : TSR_ENOMEM;
    int64_t nz = 0; double *roots = NULL; double a_last = 1.0;
    if (rc == TSR_OK) {
        const double ln2 = log(2.0);
        for (int i = 0; i <= N; i++) {                                /* hi[i] = coeff of x^(N-i) = a_{N-i} */
            const int k = N - i;
            hi[i] = exp(lgamma((double)(2 * N - k) + 1.0) - (double)(N - k) * ln2 - lgamma((double)(N - k) + 1.0) - lgamma((double)k + 1.0));
        }
        a_last = hi[N];                                               /* a_0 = (2N)!/(2^N N!) */
        roots = sig_polyroots(hi, N + 1, &nz);                        /* interleaved (re, im); nz == N */
        if (nz < 0) { fn_set_error("besselap: pole computation failed"); rc = TSR_ECONVERGE; }
        else if (nz != N) { fn_set_error("besselap: unexpected pole count"); rc = TSR_ECONVERGE; }
    }
    if (rc == TSR_OK) {
        const double scale = is_phase ? pow(a_last, -1.0 / (double)N) : 1.0;
        for (int64_t i = 0; i < N; i++) { roots[2 * i] *= scale; roots[2 * i + 1] *= scale; }
        qsort(roots, (size_t)N, 2 * sizeof(double), besselap_pole_cmp);
        double *z = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){0});
        double *p = (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){N});
        (void)z;
        if (!p) rc = TSR_ENOMEM;
        else { for (int64_t i = 0; i < 2 * N; i++) p[i] = roots[i]; fn_result_num(&res[2], is_phase ? 1.0 : a_last); }
    }
    free(hi); free(roots);
    return rc;
}

/* ellipap(N, rp, rs): (z, p, k) analog elliptic (Cauer) filter prototype (scipy.signal.ellipap). Reproduces
   scipy's construction: pole/zero locations from Jacobi elliptic functions on the modulus solved by the degree
   equation. z and p are emitted in the fixtures' canonical lexsort order; z is empty for N=1. */
static int r_ellipap(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 1 || args[1].kind != 1 || args[2].kind != 1) { fn_set_error("ellipap: N, rp, rs must be numbers"); return TSR_EARG; }
    const int N = sig_i32(&args[0]);
    const double rp = args[1].num, rs = args[2].num;
    if (N < 1 || N > 25) { fn_set_error("ellipap: order N must be between 1 and 25"); return TSR_EARG; }
    const double EPS = 2e-16;
    if (N == 1) {                                             /* single real pole, no zeros */
        const double p1 = -sqrt(1.0 / ea_pow10m1(0.1 * rp));
        double *z = (double *)fn_result_array(&res[0], TSR_C128, 1, (int64_t[]){0}); (void)z;
        double *p = (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){1});
        if (!p) return TSR_ENOMEM;
        p[0] = p1; p[1] = 0.0; fn_result_num(&res[2], -p1);
        return TSR_OK;
    }
    const double eps_sq = ea_pow10m1(0.1 * rp), eps = sqrt(eps_sq);
    const double ck1_sq = eps_sq / ea_pow10m1(0.1 * rs);
    if (ck1_sq == 0.0) { fn_set_error("ellipap: cannot design a filter with the given rp and rs"); return TSR_EARG; }
    double val0; tsr_special_ellipk(NULL, &ck1_sq, &val0);
    const double m = ea_ellipdeg(N, ck1_sq);
    double capk; tsr_special_ellipk(NULL, &m, &capk);
    const int jj = (N % 2) ? (N + 1) / 2 : N / 2;
    const int j0 = 1 - (N % 2);                               /* j = j0, j0+2, ... */
    double *sj = (double *)malloc((size_t)jj * sizeof(double)), *cj = (double *)malloc((size_t)jj * sizeof(double)), *dj = (double *)malloc((size_t)jj * sizeof(double));
    double complex *zh = (double complex *)malloc((size_t)jj * sizeof(double complex));
    double complex *ph = (double complex *)malloc((size_t)jj * sizeof(double complex));
    double complex *zf = (double complex *)malloc((size_t)(2 * jj) * sizeof(double complex));
    double complex *pf = (double complex *)malloc((size_t)(2 * jj) * sizeof(double complex));
    int rc = (!sj || !cj || !dj || !zh || !ph || !zf || !pf) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        int nzh = 0;
        for (int i = 0; i < jj; i++) {
            const double in[2] = {(double)(j0 + 2 * i) * capk / (double)N, m}; double out[4];
            tsr_special_ellipj(NULL, in, out);
            sj[i] = out[0]; cj[i] = out[1]; dj[i] = out[2];
            if (fabs(sj[i]) > EPS) zh[nzh++] = I * (1.0 / (sqrt(m) * sj[i]));   /* 1j / (sqrt(m) sn) */
        }
        const double r = ea_arc_jac_sc1(1.0 / eps, ck1_sq), v0 = capk * r / ((double)N * val0);
        const double inv[2] = {v0, 1.0 - m}; double ov[4];
        tsr_special_ellipj(NULL, inv, ov);
        const double sv = ov[0], cv = ov[1], dv = ov[2];
        double psum = 0.0;
        for (int i = 0; i < jj; i++) {
            const double denom = 1.0 - (dj[i] * sv) * (dj[i] * sv);
            ph[i] = -(cj[i] * dj[i] * sv * cv + I * sj[i] * dv) / denom;
            psum += creal(ph[i] * conj(ph[i]));
        }
        int nz = 0, np_ = 0;
        for (int i = 0; i < nzh; i++) { zf[nz++] = zh[i]; zf[nz++] = conj(zh[i]); }      /* z + conj(z) */
        if (N % 2) {
            const double thr = EPS * sqrt(psum);
            for (int i = 0; i < jj; i++) pf[np_++] = ph[i];
            for (int i = 0; i < jj; i++) if (fabs(cimag(ph[i])) > thr) pf[np_++] = conj(ph[i]);
        } else {
            for (int i = 0; i < jj; i++) pf[np_++] = ph[i];
            for (int i = 0; i < jj; i++) pf[np_++] = conj(ph[i]);
        }
        double complex prodp = 1.0, prodz = 1.0;
        for (int i = 0; i < np_; i++) prodp *= -pf[i];
        for (int i = 0; i < nz; i++) prodz *= -zf[i];
        double k = creal(prodp / prodz);
        if (N % 2 == 0) k /= sqrt(1.0 + eps_sq);
        qsort(zf, (size_t)nz, sizeof(double complex), besselap_pole_cmp);
        qsort(pf, (size_t)np_, sizeof(double complex), besselap_pole_cmp);
        double *zout = (double *)fn_result_array(&res[0], TSR_C128, 1, (int64_t[]){nz});
        double *pout = (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){np_});
        if (!zout || !pout) rc = TSR_ENOMEM;
        else {
            for (int i = 0; i < nz; i++) { zout[2 * i] = creal(zf[i]); zout[2 * i + 1] = cimag(zf[i]); }
            for (int i = 0; i < np_; i++) { pout[2 * i] = creal(pf[i]); pout[2 * i + 1] = cimag(pf[i]); }
            fn_result_num(&res[2], k);
        }
    }
    free(sj); free(cj); free(dj); free(zh); free(ph); free(zf); free(pf);
    return rc;
}

/* elliptic analog lowpass prototype, unsorted: fills z[0..*nz-1] (capacity >= N), p[0..N-1], *k (same math as
   r_ellipap). Used by r_ellip to feed the shared digital pipeline. N in [1, 25]. */
static int ea_ellipap_core(int N, double rp, double rs, double complex *z, int *nz, double complex *p, double *k)
{
    const double EPS = 2e-16;
    if (N == 1) { *nz = 0; p[0] = -sqrt(1.0 / ea_pow10m1(0.1 * rp)); *k = -creal(p[0]); return TSR_OK; }
    const double eps_sq = ea_pow10m1(0.1 * rp), eps = sqrt(eps_sq), ck1_sq = eps_sq / ea_pow10m1(0.1 * rs);
    if (ck1_sq == 0.0) { fn_set_error("ellip: cannot design a filter with the given rp and rs"); return TSR_EARG; }
    double val0; tsr_special_ellipk(NULL, &ck1_sq, &val0);
    const double m = ea_ellipdeg(N, ck1_sq);
    double capk; tsr_special_ellipk(NULL, &m, &capk);
    const int jj = (N % 2) ? (N + 1) / 2 : N / 2, j0 = 1 - (N % 2);
    double sjs[32], cjs[32], djs[32]; double complex ph[32];
    int zn = 0, pn = 0; double psum = 0.0;
    for (int i = 0; i < jj; i++) {
        const double in[2] = {(double)(j0 + 2 * i) * capk / (double)N, m}; double out[4];
        tsr_special_ellipj(NULL, in, out); sjs[i] = out[0]; cjs[i] = out[1]; djs[i] = out[2];
        if (fabs(sjs[i]) > EPS) { const double complex zh = I * (1.0 / (sqrt(m) * sjs[i])); z[zn++] = zh; z[zn++] = conj(zh); }
    }
    const double r = ea_arc_jac_sc1(1.0 / eps, ck1_sq), v0 = capk * r / ((double)N * val0);
    const double inv[2] = {v0, 1.0 - m}; double ov[4]; tsr_special_ellipj(NULL, inv, ov);
    const double sv = ov[0], cv = ov[1], dv = ov[2];
    for (int i = 0; i < jj; i++) {
        const double denom = 1.0 - (djs[i] * sv) * (djs[i] * sv);
        ph[i] = -(cjs[i] * djs[i] * sv * cv + I * sjs[i] * dv) / denom;
        psum += creal(ph[i] * conj(ph[i]));
    }
    if (N % 2) {
        const double thr = EPS * sqrt(psum);
        for (int i = 0; i < jj; i++) p[pn++] = ph[i];
        for (int i = 0; i < jj; i++) if (fabs(cimag(ph[i])) > thr) p[pn++] = conj(ph[i]);
    } else {
        for (int i = 0; i < jj; i++) p[pn++] = ph[i];
        for (int i = 0; i < jj; i++) p[pn++] = conj(ph[i]);
    }
    double complex prodp = 1.0, prodz = 1.0;
    for (int i = 0; i < pn; i++) prodp *= -p[i];
    for (int i = 0; i < zn; i++) prodz *= -z[i];
    double kk = creal(prodp / prodz);
    if (N % 2 == 0) kk /= sqrt(1.0 + eps_sq);
    *nz = zn; *k = kk;
    return TSR_OK;
}

/* ellip(N, rp, rs, Wn, btype='low', analog=False, output='ba'): elliptic (Cauer) IIR filter design, digital
   lowpass/highpass, output 'ba' (scipy.signal.ellip). Elliptic analog prototype then the shared digital pipeline
   (frequency transform with pre-warping, bilinear, zpk2tf). */
static int r_ellip(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (iir_output_ba(args, nargs, 6, "ellip") != TSR_OK) return TSR_EARG;
    const int N = (args[0].kind == 1) ? sig_i32(&args[0]) : 0;
    if (N < 1 || N > 25) { fn_set_error("ellip: order N must be between 1 and 25"); return TSR_EARG; }
    if (!(args[1].kind == 1) || !(args[2].kind == 1) || !(args[3].kind == 1)) { fn_set_error("ellip: rp, rs and a scalar Wn (lowpass/highpass) are required"); return TSR_EARG; }
    const double rp = args[1].num, rs = args[2].num, Wn = args[3].num;
    int hp = 0;
    if (nargs > 4 && args[4].kind == 2 && args[4].str) {
        if (strcmp(args[4].str, "high") == 0 || strcmp(args[4].str, "highpass") == 0) hp = 1;
        else if (!(strcmp(args[4].str, "low") == 0 || strcmp(args[4].str, "lowpass") == 0)) { fn_set_error("ellip: only lowpass/highpass are supported"); return TSR_EARG; }
    }
    double complex *z = (double complex *)malloc((size_t)(N + 1) * sizeof(double complex));
    double complex *p = (double complex *)malloc((size_t)N * sizeof(double complex));
    int nz = 0; double k = 1.0;
    int rc = (!z || !p) ? TSR_ENOMEM : ea_ellipap_core(N, rp, rs, z, &nz, p, &k);
    if (rc == TSR_OK) rc = iir_lp_proto_to_ba_z(z, nz, p, N, k, hp, Wn, &res[0]);   /* consumes/frees p */
    else free(p);
    free(z);
    return rc;
}

/* phase-normalized analog Bessel prototype poles into p[0..N-1], gain *k=1 (same math as r_besselap, norm
   'phase'); poles are left unsorted (the digital pipeline's zpk2tf is order-independent). */
static int ea_besselap_poles(int N, double complex *p, double *k)
{
    double *hi = (double *)malloc((size_t)(N + 1) * sizeof(double));
    if (!hi) return TSR_ENOMEM;
    const double ln2 = log(2.0);
    for (int i = 0; i <= N; i++) { const int kk = N - i; hi[i] = exp(lgamma((double)(2 * N - kk) + 1.0) - (double)(N - kk) * ln2 - lgamma((double)(N - kk) + 1.0) - lgamma((double)kk + 1.0)); }
    const double a_last = hi[N];
    int64_t nz = 0; double *roots = sig_polyroots(hi, N + 1, &nz);
    free(hi);
    if (nz != N || !roots) { free(roots); return TSR_ECONVERGE; }
    const double scale = pow(a_last, -1.0 / (double)N);
    for (int i = 0; i < N; i++) p[i] = (roots[2 * i] * scale) + (roots[2 * i + 1] * scale) * I;
    free(roots);
    *k = 1.0;
    return TSR_OK;
}

/* bessel(N, Wn, btype='low', analog=False, output='ba', norm='phase'): Bessel/Thomson IIR filter design, digital
   lowpass/highpass, output 'ba' (scipy.signal.bessel, phase normalization). Phase-normalized analog prototype
   then the shared digital pipeline. */
static int r_bessel(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (iir_output_ba(args, nargs, 4, "bessel") != TSR_OK) return TSR_EARG;
    const int N = (args[0].kind == 1) ? sig_i32(&args[0]) : 0;
    if (N < 1 || N > 25) { fn_set_error("bessel: order N must be between 1 and 25"); return TSR_EARG; }
    if (!(args[1].kind == 1)) { fn_set_error("bessel: a scalar Wn (lowpass/highpass) is required"); return TSR_EARG; }
    const double Wn = args[1].num;
    int hp = 0;
    if (nargs > 2 && args[2].kind == 2 && args[2].str) {
        if (strcmp(args[2].str, "high") == 0 || strcmp(args[2].str, "highpass") == 0) hp = 1;
        else if (!(strcmp(args[2].str, "low") == 0 || strcmp(args[2].str, "lowpass") == 0)) { fn_set_error("bessel: only lowpass/highpass are supported"); return TSR_EARG; }
    }
    double complex *p = (double complex *)malloc((size_t)N * sizeof(double complex));
    if (!p) return TSR_ENOMEM;
    double k = 1.0;
    int rc = ea_besselap_poles(N, p, &k);
    if (rc == TSR_OK) rc = iir_lp_proto_to_ba_z(NULL, 0, p, N, k, hp, Wn, &res[0]);   /* consumes/frees p */
    else free(p);
    return rc;
}

/* lfiltic(b, a, y, x=None): initial filter-state vector zi for lfilter from output ICs y (and input ICs x)
   (scipy.signal.lfiltic). K = max(len(b), len(a)) - 1; zi[m] = sum(b[m+1:]*x) - sum(a[m+1:]*y), then /a[0]. */
static int r_lfiltic(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[1].kind != 3 || args[2].kind != 3) { fn_set_error("lfiltic: b, a and y must be 1-D arrays"); return TSR_EARG; }
    int64_t lb, la, ly, lx = 0;
    double *b = fn_arg_doubles(&args[0], &lb), *a = b ? fn_arg_doubles(&args[1], &la) : NULL, *y = a ? fn_arg_doubles(&args[2], &ly) : NULL;
    const int64_t M = args[0].arr.shape[0] - 1, N = args[1].arr.shape[0] - 1, ny = args[2].arr.shape[0];
    const int haveX = (nargs > 3 && args[3].kind == 3 && args[3].arr.ndim == 1);
    double *x = (haveX && y) ? fn_arg_doubles(&args[3], &lx) : NULL;
    const int64_t nx = haveX ? args[3].arr.shape[0] : 0;
    int rc = (!b || !a || !y || (haveX && !x)) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK && (fn_arg_short(&args[0].arr, M + 1, 1, "lfiltic", "b") || fn_arg_short(&args[1].arr, N + 1, 1, "lfiltic", "a")
                         || fn_arg_short(&args[2].arr, ny, 1, "lfiltic", "y") || (haveX && fn_arg_short(&args[3].arr, nx, 1, "lfiltic", "x"))))
        rc = TSR_EARG;                                    /* lengths from shape[0] read from flattened copies */
    if (rc == TSR_OK && N < 0) { fn_set_error("lfiltic: there must be at least one `a` coefficient"); rc = TSR_EARG; }
    if (rc == TSR_OK) {
        const int64_t K = (M > N ? M : N);
        double *zi = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){K > 0 ? K : 0});
        if (!zi) rc = TSR_ENOMEM;
        else {
            for (int64_t m = 0; m < K; m++) zi[m] = 0.0;
            for (int64_t m = 0; m < M; m++) { double s = 0.0; for (int64_t j = 0; j < M - m; j++) s += b[m + 1 + j] * (j < nx ? x[j] : 0.0); zi[m] += s; }
            for (int64_t m = 0; m < N; m++) { double s = 0.0; for (int64_t j = 0; j < N - m; j++) s += a[m + 1 + j] * (j < ny ? y[j] : 0.0); zi[m] -= s; }
            if (a[0] != 1.0) for (int64_t m = 0; m < K; m++) zi[m] /= a[0];
        }
    }
    fn_free_doubles(b, lb); fn_free_doubles(a, la); fn_free_doubles(y, ly); if (x) fn_free_doubles(x, lx);
    return rc;
}

/* findfreqs(num, den, N, kind='ba'): logarithmically spaced frequencies spanning the interesting part of an
   analog response (scipy.signal.findfreqs). kind 'ba' takes polynomial coeffs (roots found via the companion
   solver); kind 'zp' takes the zeros/poles directly. */
static int r_findfreqs(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[1].kind != 3 || args[2].kind != 1) { fn_set_error("findfreqs: num, den must be arrays and N an integer"); return TSR_EARG; }
    const int64_t Nout = sig_i64(&args[2]);
    const char *kind = (nargs > 3 && args[3].kind == 2 && args[3].str) ? args[3].str : "ba";
    int64_t nep = 0, ntz = 0; double complex *ep = NULL, *tz = NULL; int rc = TSR_OK;
    if (strcmp(kind, "zp") == 0) {
        ep = read_carr(&args[1], &nep); tz = read_carr(&args[0], &ntz);
        if (!ep || !tz) rc = TSR_ENOMEM;
    } else {
        int64_t ld, ln; double *den = fn_arg_doubles(&args[1], &ld), *num = fn_arg_doubles(&args[0], &ln);
        if (!den || !num) rc = TSR_ENOMEM;
        else {
            double *rep = sig_polyroots(den, ld, &nep);           /* the flattened lengths (shape[0] is not one for a 0-d array) */
            double *rtz = sig_polyroots(num, ln, &ntz);
            if (nep < 0 || ntz < 0) { fn_set_error("findfreqs: root finding failed"); rc = TSR_ECONVERGE; }
            else {
                ep = (double complex *)malloc((size_t)((nep > 0 ? nep : 1)) * sizeof(double complex));
                tz = (double complex *)malloc((size_t)((ntz > 0 ? ntz : 1)) * sizeof(double complex));
                if (!ep || !tz) rc = TSR_ENOMEM;
                else { for (int64_t i = 0; i < nep; i++) ep[i] = rep[2 * i] + I * rep[2 * i + 1];
                       for (int64_t i = 0; i < ntz; i++) tz[i] = rtz[2 * i] + I * rtz[2 * i + 1]; }
            }
            free(rep); free(rtz);
        }
        fn_free_doubles(den, ld); fn_free_doubles(num, ln);
    }
    if (rc == TSR_OK) {
        double complex lone = -1000.0;
        if (nep == 0) { free(ep); ep = &lone; nep = 1; }          /* empty poles -> [-1000] (the 1-slot buffer is released) */
        double hmax = -INFINITY, lmin = INFINITY;
        for (int64_t i = 0; i < nep; i++) if (cimag(ep[i]) >= 0.0) {
            const double ig = (cabs(ep[i]) < 1e-10) ? 1.0 : 0.0;
            const double hh = 3.0 * fabs(creal(ep[i]) + ig) + 1.5 * cimag(ep[i]);
            const double ll = fabs(creal(ep[i]) + ig) + 2.0 * cimag(ep[i]);
            if (hh > hmax) hmax = hh;
            if (ll < lmin) lmin = ll;
        }
        for (int64_t i = 0; i < ntz; i++) if (cabs(tz[i]) < 1e5 && cimag(tz[i]) >= 0.0) {
            const double ig = (cabs(tz[i]) < 1e-10) ? 1.0 : 0.0;
            const double hh = 3.0 * fabs(creal(tz[i]) + ig) + 1.5 * cimag(tz[i]);
            const double ll = fabs(creal(tz[i]) + ig) + 2.0 * cimag(tz[i]);
            if (hh > hmax) hmax = hh;
            if (ll < lmin) lmin = ll;
        }
        const double hfreq = round(log10(hmax) + 0.5), lfreq = round(log10(0.1 * lmin) - 0.5);
        double *w = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){Nout});
        if (!w) rc = TSR_ENOMEM;
        else for (int64_t i = 0; i < Nout; i++) {
            const double e = (Nout == 1) ? lfreq : lfreq + (hfreq - lfreq) * (double)i / (double)(Nout - 1);
            w[i] = pow(10.0, e);
        }
        if (nep == 1 && ep == &lone) { nep = 0; ep = NULL; }      /* don't free the stack sentinel */
    }
    free(ep); free(tz);
    return rc;
}

/* wiener(im, mysize=3, noise=None): 1-D Wiener filter (scipy.signal.wiener). Local mean and variance over a
   centered box of width mysize (zero-padded, matching correlate '-same'); result = lMean + (1 - noise/lVar)*
   (im - lMean), clamped to lMean where lVar < noise. noise defaults to the mean local variance. */
static int r_wiener(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("wiener: im must be a 1-D array"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0];
    int64_t m = (nargs > 1 && args[1].kind == 1) ? sig_i64(&args[1]) : 3;
    if (m < 1) m = 1;
    const int have_noise = (nargs > 2 && args[2].kind == 1);
    double noise = have_noise ? args[2].num : 0.0;
    int64_t li; double *im = fn_arg_doubles(&args[0], &li);
    double *lm = im ? (double *)malloc((size_t)(n ? n : 1) * sizeof(double)) : NULL;
    double *lv = lm ? (double *)malloc((size_t)(n ? n : 1) * sizeof(double)) : NULL;
    double *out = lv ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n}) : NULL;
    int rc = (!im || !lm || !lv || !out) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        const int64_t lhalf = m / 2, rhalf = (m - 1) / 2;
        double vsum = 0.0;
        for (int64_t j = 0; j < n; j++) {
            double s = 0.0, s2 = 0.0;
            for (int64_t i = (j - lhalf > 0 ? j - lhalf : 0); i <= j + rhalf && i < n; i++) { s += im[i]; s2 += im[i] * im[i]; }
            lm[j] = s / (double)m;
            lv[j] = s2 / (double)m - lm[j] * lm[j];
            vsum += lv[j];
        }
        if (!have_noise) noise = (n > 0) ? vsum / (double)n : 0.0;
        for (int64_t j = 0; j < n; j++) {
            if (lv[j] < noise) out[j] = lm[j];
            else out[j] = lm[j] + (1.0 - noise / lv[j]) * (im[j] - lm[j]);
        }
    }
    free(lm); free(lv); fn_free_doubles(im, li);
    return rc;
}

/* sweep_poly(t, poly, phi=0): frequency-swept cosine whose instantaneous frequency is poly(t)
   (scipy.signal.sweep_poly). phase(t) = 2*pi * integral(poly)(t); output cos(phase + phi*pi/180). poly is given
   highest-degree first. */
static int r_sweep_poly(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("sweep_poly: t and poly must be 1-D arrays"); return TSR_EARG; }
    const int64_t nt = args[0].arr.shape[0], npoly = args[1].arr.shape[0];
    const double phi = (nargs > 2 && args[2].kind == 1) ? args[2].num : 0.0;
    int64_t lt, lp; double *t = fn_arg_doubles(&args[0], &lt), *poly = t ? fn_arg_doubles(&args[1], &lp) : NULL;
    double *ip = poly ? (double *)malloc((size_t)(npoly + 1) * sizeof(double)) : NULL;   /* integral, highest-first */
    double *out = ip ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nt}) : NULL;
    int rc = (!t || !poly || !ip || !out) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        const int64_t d = npoly - 1;                         /* polyint: ip[i] = poly[i]/(d+1-i), constant 0 */
        for (int64_t i = 0; i < npoly; i++) ip[i] = poly[i] / (double)(d + 1 - i);
        ip[npoly] = 0.0;
        const double phi_rad = phi * M_PI / 180.0;
        for (int64_t q = 0; q < nt; q++) {
            double v = 0.0;                                  /* Horner on ip (highest-first), length npoly+1 */
            for (int64_t i = 0; i <= npoly; i++) v = v * t[q] + ip[i];
            out[q] = cos(2.0 * M_PI * v + phi_rad);
        }
    }
    free(ip); fn_free_doubles(t, lt); fn_free_doubles(poly, lp);
    return rc;
}

/* freqz_sos(sos, worN): digital frequency response of a second-order-section cascade at the given frequencies
   (scipy.signal.freqz_sos / sosfreqz). H = product over sections of (b0+b1 z^-1+b2 z^-2)/(a0+a1 z^-1+a2 z^-2) at
   z=e^jw. worN must be an explicit 1-D array. Returns (w, h). */
static int r_freqz_sos(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 2 || args[0].arr.shape[1] != 6) { fn_set_error("freqz_sos: sos must be an (n_sections, 6) array"); return TSR_EARG; }
    if (nargs < 2 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("freqz_sos: worN must be a 1-D array of frequencies"); return TSR_EARG; }
    const int64_t ns = args[0].arr.shape[0], nw = args[1].arr.shape[0];
    int64_t ls, lw;
    double *sos = fn_arg_doubles(&args[0], &ls), *w = sos ? fn_arg_doubles(&args[1], &lw) : NULL;
    double *wout = w ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nw}) : NULL;
    double *h = wout ? (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){nw}) : NULL;
    int rc = (!sos || !w || !wout || !h) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        for (int64_t i = 0; i < nw; i++) {
            const double complex z1 = cexp(-I * w[i]), z2 = cexp(-2.0 * I * w[i]);
            double complex H = 1.0;
            for (int64_t j = 0; j < ns; j++) {
                const double *r = sos + j * 6;
                H *= (r[0] + r[1] * z1 + r[2] * z2) / (r[3] + r[4] * z1 + r[5] * z2);
            }
            wout[i] = w[i]; h[2 * i] = creal(H); h[2 * i + 1] = cimag(H);
        }
    }
    fn_free_doubles(sos, ls); fn_free_doubles(w, lw);
    return rc;
}

/* default feedback-tap positions for a maximum-length sequence of register length nbits (scipy _mls_taps):
   index = nbits (2..32); [0] = tap count, [1..] = taps. */
static const int mls_taps[33][4] = {
    {0},{0},{1,1},{1,2},{1,3},{1,3},{1,5},{1,6},{3,7,6,1},{1,5},{1,7},{1,9},{3,11,10,4},{3,12,11,8},
    {3,13,12,2},{1,14},{3,15,13,4},{1,14},{1,11},{3,18,17,14},{1,17},{1,19},{1,21},{1,18},{3,23,22,17},
    {1,22},{3,25,24,20},{3,26,25,22},{1,25},{1,27},{3,29,28,7},{1,28},{3,31,30,10}};

/* max_len_seq(nbits, state=None, length=None, taps=None): a maximum-length (LFSR / m-) sequence of 0/1
   (scipy.signal.max_len_seq). Fibonacci LFSR with a rotating index; returns the sequence and the final register
   state (rolled). Default state is all ones, default length is 2^nbits-1, default taps from the table. */
static int r_max_len_seq(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 1) { fn_set_error("max_len_seq: nbits must be an integer"); return TSR_EARG; }
    const int n = sig_i32(&args[0]);
    if (n < 2 || n > 32) { fn_set_error("max_len_seq: nbits must be between 2 and 32"); return TSR_EARG; }
    int taps[32], ntaps;
    int64_t ltp = 0; double *tp = NULL;
    if (nargs > 3 && args[3].kind == 3 && args[3].arr.ndim == 1) {
        tp = fn_arg_doubles(&args[3], &ltp);
        if (!tp) return TSR_ENOMEM;
        /* SciPy: taps must be non-empty with values in [0, nbits]; at most nbits + 1 distinct ones are useful,
           and this implementation keeps up to 32 */
        int ok = ltp >= 1 && ltp <= 32;
        for (int64_t i = 0; ok && i < ltp; i++) ok = tp[i] >= 0.0 && tp[i] <= (double)n;
        if (!ok) { fn_free_doubles(tp, ltp); fn_set_error("max_len_seq: taps must be non-empty with values between zero and nbits (inclusive)"); return TSR_EARG; }
        ntaps = (int)ltp;
        for (int i = 0; i < ntaps; i++) taps[i] = (int)tp[i];
    } else { ntaps = mls_taps[n][0]; for (int i = 0; i < ntaps; i++) taps[i] = mls_taps[n][1 + i]; }
    const int64_t length = (nargs > 2 && args[2].kind == 1) ? sig_i64(&args[2]) : (((int64_t)1 << n) - 1);
    if (length < 0) { if (tp) fn_free_doubles(tp, ltp); fn_set_error("max_len_seq: length must be greater than or equal to 0"); return TSR_EARG; }
    int *state = (int *)malloc((size_t)n * sizeof(int));
    int64_t lst = 0; double *sarg = NULL;
    int rc = state ? TSR_OK : TSR_ENOMEM;
    if (rc == TSR_OK && nargs > 1 && args[1].kind == 3 && args[1].arr.ndim == 1) {
        sarg = fn_arg_doubles(&args[1], &lst);
        if (!sarg) rc = TSR_ENOMEM;
        else for (int i = 0; i < n; i++) state[i] = (i < args[1].arr.shape[0]) ? (int)(sarg[i] != 0.0) : 0;
    } else if (rc == TSR_OK) for (int i = 0; i < n; i++) state[i] = 1;
    if (rc == TSR_OK) {
        int64_t *seq = (int64_t *)fn_result_array(&res[0], TSR_I64, 1, (int64_t[]){length > 0 ? length : 0});
        int64_t *ost = seq ? (int64_t *)fn_result_array(&res[1], TSR_I64, 1, (int64_t[]){n}) : NULL;
        if (!seq || !ost) rc = TSR_ENOMEM;
        else {
            int idx = 0;
            for (int64_t i = 0; i < length; i++) {
                int fb = state[idx]; seq[i] = fb;
                for (int tt = 0; tt < ntaps; tt++) fb ^= state[(taps[tt] + idx) % n];
                state[idx] = fb; idx = (idx + 1) % n;
            }
            for (int j = 0; j < n; j++) ost[j] = state[(j + idx) % n];
        }
    }
    free(state); if (tp) fn_free_doubles(tp, ltp); if (sarg) fn_free_doubles(sarg, lst);
    return rc;
}

/* upfirdn(h, x, up=1, down=1): upsample x by `up` (zero-stuffing), FIR-filter by h (full convolution), then
   downsample by `down` (scipy.signal.upfirdn). 1-D. */
static int r_upfirdn(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("upfirdn: h and x must be 1-D arrays"); return TSR_EARG; }
    const int64_t nh = args[0].arr.shape[0], nx = args[1].arr.shape[0];
    const int64_t up = (nargs > 2 && args[2].kind == 1) ? sig_i64(&args[2]) : 1;
    const int64_t down = (nargs > 3 && args[3].kind == 1) ? sig_i64(&args[3]) : 1;
    if (up < 1 || down < 1) { fn_set_error("upfirdn: up and down must be positive"); return TSR_EARG; }
    if (nx > 0 && up > (INT64_MAX / 4 - nh) / nx) { fn_set_error("upfirdn: up is too large"); return TSR_EARG; }   /* keeps (nx-1)*up + nh defined */
    int64_t lh, lx;
    double *h = fn_arg_doubles(&args[0], &lh), *x = h ? fn_arg_doubles(&args[1], &lx) : NULL;
    int rc = (!h || !x) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        const int64_t L = (nx - 1) * up + 1;                 /* upsampled length */
        const int64_t flen = L + nh - 1, outlen = (flen - 1) / down + 1;   /* full-conv then [::down] */
        double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){outlen > 0 ? outlen : 0});
        if (!out) rc = TSR_ENOMEM;
        else for (int64_t i = 0; i < outlen; i++) {
            /* p = m - j must be a stuffed sample (p % up == 0) within [0, L): j = j0 + t up, where the sample index
               q = p / up falls by one per step; the taps in range are one run of t (the same terms, in the same order,
               without a division per tap) */
            const int64_t m = i * down, j0 = m % up;
            int64_t q = (m - j0) / up, j = j0;
            if (q >= nx) { const int64_t skip = q - (nx - 1); j += skip * up; q = nx - 1; }
            double s = 0.0;
            for (; j < nh && q >= 0; j += up, q--) s += h[j] * x[q];
            out[i] = s;
        }
    }
    fn_free_doubles(h, lh); fn_free_doubles(x, lx);
    return rc;
}

/* gammatone(freq, ftype, order=None, numtaps=None, fs=None): gammatone filter design (scipy.signal.gammatone).
   Only ftype='fir' is supported here: b[i] = t^(order-1)*exp(-2*pi*bw*t)*cos(2*pi*freq*t)*scale (t=i/fs,
   bw=1.019*(freq/9.26449+24.7)), a=[1]. order defaults to 4, numtaps to max(int(fs*0.015), 15). */
static int r_gammatone(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 1) { fn_set_error("gammatone: freq must be a number"); return TSR_EARG; }
    if (!(nargs > 1 && args[1].kind == 2 && args[1].str && strcmp(args[1].str, "fir") == 0)) { fn_set_error("gammatone: only ftype='fir' is supported here"); return TSR_EARG; }
    if (!(nargs > 4 && args[4].kind == 1)) { fn_set_error("gammatone: fs is required"); return TSR_EARG; }
    const double freq = args[0].num, fs = args[4].num;
    const int order = (nargs > 2 && args[2].kind == 1) ? sig_i32(&args[2]) : 4;
    if (order < 1 || order > 24) { fn_set_error("gammatone: order must be between 1 and 24"); return TSR_EARG; }
    int64_t numtaps = (nargs > 3 && args[3].kind == 1) ? sig_i64(&args[3]) : sig_d2i64(fs * 0.015);
    if (!(nargs > 3 && args[3].kind == 1) && numtaps < 15) numtaps = 15;
    double *b = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){numtaps});
    double *a = b ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){1}) : NULL;
    if (!b || !a) return TSR_ENOMEM;
    const double bw = 1.019 * (freq / 9.26449 + 24.7);
    const double sf = 2.0 * pow(2.0 * M_PI * bw, (double)order) / tgamma((double)order) / fs;
    for (int64_t i = 0; i < numtaps; i++) {
        const double t = (double)i / fs;
        b[i] = pow(t, (double)(order - 1)) * exp(-2.0 * M_PI * bw * t) * cos(2.0 * M_PI * freq * t) * sf;
    }
    a[0] = 1.0;
    return TSR_OK;
}

static int sig_dcmp(const void *A, const void *B)
{ const double x = *(const double *)A, y = *(const double *)B; return x < y ? -1 : (x > y ? 1 : 0); }

/* check_COLA / check_NOLA shared core: given a length-nperseg window array and overlap, sum the window (or its
   square for NOLA) over the step-phase bins; COLA (nola=0) is True when every bin sum is within tol of their
   median, NOLA (nola=1) is True when the minimum bin sum of squares exceeds tol (scipy.signal.check_COLA /
   check_NOLA). The window must be supplied as a 1-D array of length nperseg. */
static int check_cola_nola(const tsr_arg *args, int nargs, tsr_result *res, int nola)
{
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("check_COLA/NOLA: window must be a 1-D array"); return TSR_EARG; }
    if (args[1].kind != 1 || args[2].kind != 1) { fn_set_error("check_COLA/NOLA: nperseg and noverlap must be integers"); return TSR_EARG; }
    const int64_t nperseg = sig_i64(&args[1]), noverlap = sig_i64(&args[2]);
    const double tol = (nargs > 3 && args[3].kind == 1) ? args[3].num : 1e-10;
    if (nperseg < 1) { fn_set_error("check_COLA/NOLA: nperseg must be positive"); return TSR_EARG; }
    if (noverlap >= nperseg || noverlap < 0) { fn_set_error("check_COLA/NOLA: noverlap must be in [0, nperseg)"); return TSR_EARG; }
    if (args[0].arr.shape[0] != nperseg) { fn_set_error("check_COLA/NOLA: window must have length nperseg"); return TSR_EARG; }
    int64_t lw; double *win = fn_arg_doubles(&args[0], &lw);
    if (!win) return TSR_ENOMEM;
    const int64_t step = nperseg - noverlap;
    double *bs = (double *)calloc((size_t)step, sizeof(double));
    int rc = bs ? TSR_OK : TSR_ENOMEM;
    if (rc == TSR_OK) {
        for (int64_t ii = 0; ii < nperseg / step; ii++)
            for (int64_t k = 0; k < step; k++) { const double v = win[ii * step + k]; bs[k] += nola ? v * v : v; }
        const int64_t rem = nperseg % step;
        for (int64_t k = 0; k < rem; k++) { const double v = win[nperseg - rem + k]; bs[k] += nola ? v * v : v; }
        int verdict;
        if (nola) { double mn = bs[0]; for (int64_t k = 1; k < step; k++) if (bs[k] < mn) mn = bs[k]; verdict = (mn > tol); }
        else {
            double *tmp = (double *)malloc((size_t)step * sizeof(double));
            if (!tmp) rc = TSR_ENOMEM;
            else {
                for (int64_t k = 0; k < step; k++) tmp[k] = bs[k];
                qsort(tmp, (size_t)step, sizeof(double), sig_dcmp);
                const double med = (step % 2) ? tmp[step / 2] : 0.5 * (tmp[step / 2 - 1] + tmp[step / 2]);
                double mx = 0.0;
                for (int64_t k = 0; k < step; k++) { const double d = fabs(bs[k] - med); if (d > mx) mx = d; }
                verdict = (mx < tol);
                free(tmp);
            }
        }
        if (rc == TSR_OK) { memset(&res[0], 0, sizeof res[0]); res[0].kind = 4; res[0].num = verdict ? 1.0 : 0.0; }
    }
    free(bs); fn_free_doubles(win, lw);
    return rc;
}

static int r_check_cola(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nres; return check_cola_nola(args, nargs, res, 0); }

static int r_check_nola(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{ (void)ctx; (void)nres; return check_cola_nola(args, nargs, res, 1); }

/* band_stop_obj(wp, ind, passb, stopb, gpass, gstop, type): the (possibly non-integer) analog band-stop filter
   order objective (scipy.signal.band_stop_obj). passb/stopb are 2-element edge arrays; type butter/cheby/ellip. */
static int r_band_stop_obj(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[2].kind != 3 || args[3].kind != 3 || args[6].kind != 2 || !args[6].str) { fn_set_error("band_stop_obj: passb/stopb must be arrays and type a string"); return TSR_EARG; }
    const double wp = args[0].num; const int64_t ind = sig_i64(&args[1]);
    const double gpass = args[4].num, gstop = args[5].num; const char *typ = args[6].str;
    int64_t lp, ls; double *passb = fn_arg_doubles(&args[2], &lp), *stopb = passb ? fn_arg_doubles(&args[3], &ls) : NULL;
    int rc = (!passb || !stopb) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        double pc0 = passb[0], pc1 = passb[1];
        if (ind == 0) pc0 = wp; else pc1 = wp;
        double nat = INFINITY;
        for (int i = 0; i < 2; i++) { const double v = fabs(stopb[i] * (pc0 - pc1) / (stopb[i] * stopb[i] - pc0 * pc1)); if (v < nat) nat = v; }
        double n;
        if (strcmp(typ, "butter") == 0) {
            const double GS = pow(10.0, 0.1 * fabs(gstop)), GP = pow(10.0, 0.1 * fabs(gpass));
            n = log10((GS - 1.0) / (GP - 1.0)) / (2.0 * log10(nat));
        } else if (strcmp(typ, "cheby") == 0) {
            const double GS = pow(10.0, 0.1 * fabs(gstop)), GP = pow(10.0, 0.1 * fabs(gpass));
            n = acosh(sqrt((GS - 1.0) / (GP - 1.0))) / acosh(nat);
        } else if (strcmp(typ, "ellip") == 0) {
            const double GS = pow(10.0, 0.1 * gstop), GP = pow(10.0, 0.1 * gpass);
            const double a1 = sqrt((GP - 1.0) / (GS - 1.0)), a0 = 1.0 / nat;
            double m, d00, d01, d10, d11;
            m = a0 * a0; tsr_special_ellipk(NULL, &m, &d00); m = 1.0 - a0 * a0; tsr_special_ellipk(NULL, &m, &d01);
            m = a1 * a1; tsr_special_ellipk(NULL, &m, &d10); m = 1.0 - a1 * a1; tsr_special_ellipk(NULL, &m, &d11);
            n = d00 * d11 / (d01 * d10);
        } else { fn_set_error("band_stop_obj: type must be 'butter', 'cheby' or 'ellip'"); rc = TSR_EARG; }
        if (rc == TSR_OK) fn_result_num(&res[0], n);
    }
    fn_free_doubles(passb, lp); fn_free_doubles(stopb, ls);
    return rc;
}

/* freqresp(system, w): analog LTI frequency response at the given frequencies (scipy.signal.freqresp). system is
   a (b, a) transfer-function tuple (a kind-5 sequence); H(jw) = polyval(b, jw)/polyval(a, jw). Returns (w, H). */
static int r_freqresp(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 5 || args[0].count < 2) { fn_set_error("freqresp: system must be a (b, a) tuple"); return TSR_EARG; }
    if (nargs < 2 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("freqresp: w must be a 1-D array of frequencies"); return TSR_EARG; }
    int64_t lb, la, lw;
    double *b = fn_arg_doubles(&args[0].items[0], &lb), *a = b ? fn_arg_doubles(&args[0].items[1], &la) : NULL;
    double *w = a ? fn_arg_doubles(&args[1], &lw) : NULL;
    const int64_t nb = args[0].items[0].arr.shape[0], na = args[0].items[1].arr.shape[0], nw = args[1].arr.shape[0];
    double *wout = w ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nw}) : NULL;
    double *h = wout ? (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){nw}) : NULL;
    int rc = (!b || !a || !w || !wout || !h) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        for (int64_t i = 0; i < nw; i++) {
            const double complex s = I * w[i];
            double complex num = 0.0, den = 0.0;
            for (int64_t j = 0; j < nb; j++) num = num * s + b[j];
            for (int64_t j = 0; j < na; j++) den = den * s + a[j];
            const double complex H = num / den;
            wout[i] = w[i]; h[2 * i] = creal(H); h[2 * i + 1] = cimag(H);
        }
    }
    fn_free_doubles(b, lb); fn_free_doubles(a, la); fn_free_doubles(w, lw);
    return rc;
}

/* dfreqresp(system, w): discrete-time LTI frequency response of a (num, den, dt) system (passed as a sequence) at
   the given frequencies (scipy.signal.dfreqresp). H = polyval(num, z)/polyval(den, z) at z = e^jw. Returns (w, H).
   The dt element, if present, does not affect the response values. */
static int r_dfreqresp(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 5 || args[0].count < 2) { fn_set_error("dfreqresp: system must be a (num, den[, dt]) tuple"); return TSR_EARG; }
    if (nargs < 2 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("dfreqresp: w must be a 1-D array of frequencies"); return TSR_EARG; }
    int64_t lb, la, lw;
    double *b = fn_arg_doubles(&args[0].items[0], &lb), *a = b ? fn_arg_doubles(&args[0].items[1], &la) : NULL;
    double *w = a ? fn_arg_doubles(&args[1], &lw) : NULL;
    const int64_t nb = args[0].items[0].arr.shape[0], na = args[0].items[1].arr.shape[0], nw = args[1].arr.shape[0];
    double *wout = w ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nw}) : NULL;
    double *h = wout ? (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){nw}) : NULL;
    int rc = (!b || !a || !w || !wout || !h) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) {
        for (int64_t i = 0; i < nw; i++) {
            const double complex z = cexp(I * w[i]);
            double complex num = 0.0, den = 0.0;
            for (int64_t j = 0; j < nb; j++) num = num * z + b[j];
            for (int64_t j = 0; j < na; j++) den = den * z + a[j];
            const double complex H = num / den;
            wout[i] = w[i]; h[2 * i] = creal(H); h[2 * i + 1] = cimag(H);
        }
    }
    fn_free_doubles(b, lb); fn_free_doubles(a, la); fn_free_doubles(w, lw);
    return rc;
}

/* czt_points(m, w=None, a=1): the points at which the chirp z-transform is sampled (scipy.signal.czt_points).
   Only the default w (equally spaced around the unit circle) is supported here: a * exp(2j*pi*k/m), with a an
   optional real starting point (default 1). */
static int r_czt_points(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 1) { fn_set_error("czt_points: m must be an integer"); return TSR_EARG; }
    if (nargs > 1 && args[1].kind != 0) { fn_set_error("czt_points: only the default w (None) is supported here"); return TSR_EARG; }
    const int64_t m = sig_i64(&args[0]);
    const double a = (nargs > 2 && args[2].kind == 1) ? args[2].num : 1.0;
    if (m < 1) { fn_set_error("czt_points: m must be positive"); return TSR_EARG; }
    double *out = (double *)fn_result_array(&res[0], TSR_C128, 1, (int64_t[]){m});
    if (!out) return TSR_ENOMEM;
    for (int64_t k = 0; k < m; k++) {
        const double ang = 2.0 * M_PI * (double)k / (double)m;
        out[2 * k] = a * cos(ang); out[2 * k + 1] = a * sin(ang);
    }
    return TSR_OK;
}

/* compute prominences, left and right bases for each peak into caller buffers (scipy _peak_prominences, wlen=-1):
   scan outward from each peak until a sample >= x[peak]; the base is the lowest sample in that interval; the
   prominence is x[peak] minus the higher of the two base minima. */
/* SciPy (_arg_peaks_as_expected, _peak_prominences): every peak is an integer index into x, 0 <= peak < len(x).
   TSR_OK, or TSR_EARG with SciPy's message. Checked before peak_prom_core indexes x with them. */
static int peak_indices_ok(const double *pk, int64_t P, int64_t n, const char *who)
{
    for (int64_t pn = 0; pn < P; pn++) {
        const double v = pk[pn];
        if (!(v >= 0.0 && v < (double)n) || v != floor(v)) { fn_set_error("%s: peak %g is not a valid index for `x`", who, v); return TSR_EARG; }
    }
    return TSR_OK;
}

static void peak_prom_core(const double *x, int64_t n, const double *pk, int64_t P, double *prom, int64_t *lb, int64_t *rb)
{
    for (int64_t pn = 0; pn < P; pn++) {
        const int64_t peak = (int64_t)pk[pn];
        int64_t i = peak; double lmin = x[peak]; lb[pn] = peak;
        while (i >= 0 && x[i] <= x[peak]) { if (x[i] < lmin) { lmin = x[i]; lb[pn] = i; } i--; }
        i = peak; double rmin = x[peak]; rb[pn] = peak;
        while (i < n && x[i] <= x[peak]) { if (x[i] < rmin) { rmin = x[i]; rb[pn] = i; } i++; }
        prom[pn] = x[peak] - (lmin > rmin ? lmin : rmin);
    }
}

/* peak_prominences(x, peaks, wlen=-1): prominences and left/right base indices (scipy.signal.peak_prominences;
   wlen is not applied -- full window). */
static int r_peak_prominences(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("peak_prominences: x and peaks must be 1-D arrays"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], P = args[1].arr.shape[0];
    int64_t lx, lp; double *x = fn_arg_doubles(&args[0], &lx), *pk = x ? fn_arg_doubles(&args[1], &lp) : NULL;
    double *prom = pk ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){P}) : NULL;
    int64_t *lb = prom ? (int64_t *)fn_result_array(&res[1], TSR_I64, 1, (int64_t[]){P}) : NULL;
    int64_t *rb = lb ? (int64_t *)fn_result_array(&res[2], TSR_I64, 1, (int64_t[]){P}) : NULL;
    int rc = (!x || !pk || !prom || !lb || !rb) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) rc = peak_indices_ok(pk, P, n, "peak_prominences");
    if (rc == TSR_OK) peak_prom_core(x, n, pk, P, prom, lb, rb);
    fn_free_doubles(x, lx); fn_free_doubles(pk, lp);
    return rc;
}

/* peak_widths(x, peaks, rel_height=0.5): width of each peak at rel_height of its prominence, with the width
   heights and the (interpolated) left/right intersection positions (scipy.signal.peak_widths). */
static int r_peak_widths(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1 || args[1].kind != 3 || args[1].arr.ndim != 1) { fn_set_error("peak_widths: x and peaks must be 1-D arrays"); return TSR_EARG; }
    const int64_t n = args[0].arr.shape[0], P = args[1].arr.shape[0];
    const double rel = (nargs > 2 && args[2].kind == 1) ? args[2].num : 0.5;
    if (rel < 0.0) { fn_set_error("peak_widths: `rel_height` must be greater or equal to 0.0"); return TSR_EARG; }
    int64_t lx, lp; double *x = fn_arg_doubles(&args[0], &lx), *pk = x ? fn_arg_doubles(&args[1], &lp) : NULL;
    double *prom = pk ? (double *)malloc((size_t)(P ? P : 1) * sizeof(double)) : NULL;
    int64_t *lb = prom ? (int64_t *)malloc((size_t)(P ? P : 1) * sizeof(int64_t)) : NULL;
    int64_t *rb = lb ? (int64_t *)malloc((size_t)(P ? P : 1) * sizeof(int64_t)) : NULL;
    double *w = rb ? (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){P}) : NULL;
    double *wh = w ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){P}) : NULL;
    double *lip = wh ? (double *)fn_result_array(&res[2], TSR_F64, 1, (int64_t[]){P}) : NULL;
    double *rip = lip ? (double *)fn_result_array(&res[3], TSR_F64, 1, (int64_t[]){P}) : NULL;
    int rc = (!x || !pk || !prom || !lb || !rb || !w || !wh || !lip || !rip) ? TSR_ENOMEM : TSR_OK;
    if (rc == TSR_OK) rc = peak_indices_ok(pk, P, n, "peak_widths");
    if (rc == TSR_OK) {
        peak_prom_core(x, n, pk, P, prom, lb, rb);
        for (int64_t pn = 0; pn < P; pn++) {
            const int64_t peak = (int64_t)pk[pn], imin = lb[pn], imax = rb[pn];
            const double height = x[peak] - prom[pn] * rel;
            wh[pn] = height;
            int64_t i = peak;
            while (imin < i && height < x[i]) i--;
            double li = (double)i;
            if (x[i] < height) li += (height - x[i]) / (x[i + 1] - x[i]);
            i = peak;
            while (i < imax && height < x[i]) i++;
            double ri = (double)i;
            if (x[i] < height) ri -= (height - x[i]) / (x[i - 1] - x[i]);
            lip[pn] = li; rip[pn] = ri; w[pn] = ri - li;
        }
    }
    free(prom); free(lb); free(rb); fn_free_doubles(x, lx); fn_free_doubles(pk, lp);
    return rc;
}

static int64_t rp_olen(int64_t lh, int64_t n_in, int64_t up, int64_t down) { return ((n_in - 1) * up + lh - 1) / down + 1; }

/* resample_poly(x, up, down): polyphase resampling of a 1-D signal (scipy.signal.resample_poly) with the default
   ('kaiser', 5.0) anti-alias FIR and constant (zero) padding. Designs h = firwin(2*half_len+1, 1/max(up,down),
   kaiser) * up (half_len = 10*max(up,down)), zero-pads it to center the output, applies upfirdn and trims. */
static int r_resample_poly(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nargs; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("resample_poly: x must be a 1-D array"); return TSR_EARG; }
    if (args[1].kind != 1 || args[2].kind != 1) { fn_set_error("resample_poly: up and down must be integers"); return TSR_EARG; }
    int64_t up = sig_i64(&args[1]), down = sig_i64(&args[2]);
    if (up < 1 || down < 1) { fn_set_error("resample_poly: up and down must be >= 1"); return TSR_EARG; }
    int64_t ga = up, gb = down; while (gb) { const int64_t t = ga % gb; ga = gb; gb = t; }
    up /= ga; down /= ga;
    const int64_t n_in = args[0].arr.shape[0];
    {   /* the filter has 20*max(up, down)+1 taps and the output n_in*up/down samples: both must be allocatable */
        const int64_t mr0 = up > down ? up : down;
        if (mr0 > INT64_MAX / 64 || (n_in > 0 && up > (INT64_MAX / 4) / n_in) ||
            !sig_alloc_ok(20 * mr0 + 1, sizeof(double), "resample_poly") || !sig_alloc_ok(tsr_count_mul(n_in, up) / down + 1, sizeof(double), "resample_poly")) {
            if (mr0 > INT64_MAX / 64 || (n_in > 0 && up > (INT64_MAX / 4) / n_in)) fn_set_error("resample_poly: up or down is too large");
            return TSR_ENOMEM;
        }
    }
    int64_t lx; double *x = fn_arg_doubles(&args[0], &lx);
    if (!x) return TSR_ENOMEM;
    int rc = TSR_OK;
    if (up == 1 && down == 1) {
        double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n_in});
        if (!out) rc = TSR_ENOMEM; else for (int64_t i = 0; i < n_in; i++) out[i] = x[i];
        fn_free_doubles(x, lx); return rc;
    }
    const int64_t n_out = (n_in * up) / down + ((n_in * up) % down ? 1 : 0);
    const int64_t mr = up > down ? up : down, half_len = 10 * mr, N = 2 * half_len + 1;
    const double alpha = (double)(N - 1) / 2.0, beta = 5.0, f_c = 1.0 / (double)mr;
    double i0b; tsr_special_i0(NULL, &beta, &i0b);
    double *h = (double *)malloc((size_t)N * sizeof(double));
    rc = h ? TSR_OK : TSR_ENOMEM;
    if (rc == TSR_OK) {
        double hsum = 0.0;
        for (int64_t n = 0; n < N; n++) {
            const double m = (double)n - alpha;
            const double s = (m == 0.0) ? 1.0 : sin(M_PI * f_c * m) / (M_PI * f_c * m);
            const double r = m / alpha, arg = beta * sqrt(1.0 - r * r);
            double i0a; tsr_special_i0(NULL, &arg, &i0a);
            h[n] = f_c * s * (i0a / i0b);
            hsum += h[n];
        }
        for (int64_t n = 0; n < N; n++) h[n] = h[n] / hsum * (double)up;
        const int64_t npre = down - half_len % down;
        int64_t npost = 0;
        const int64_t nrem = (half_len + npre) / down;
        while (rp_olen(N + npre + npost, n_in, up, down) < n_out + nrem) npost++;
        double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n_out});
        if (!out) rc = TSR_ENOMEM;
        else for (int64_t oi = 0; oi < n_out;) {
            /* outputs up apart share their taps (the same phase jj) and read x down further on: away from the edges,
               four of them run as independent sums over the same taps (each in its own order, as one at a time) */
            if (oi + 4 * up <= n_out) {
                int inner = 1;
                for (int64_t r = 0; r < up && inner; r++) {
                    const int64_t b = (oi + r + nrem) * down - npre;
                    int64_t j0 = b % up; if (j0 < 0) j0 += up;
                    const int64_t q0 = (b - j0) / up, T = (N - j0 + up - 1) / up;
                    inner = j0 < N && q0 - (T - 1) >= 0 && q0 + 3 * down <= n_in - 1;
                }
                if (inner) {
                    for (int64_t r = 0; r < up; r++) {
                        const int64_t b = (oi + r + nrem) * down - npre;
                        int64_t j0 = b % up; if (j0 < 0) j0 += up;
                        const double *xp = x + (b - j0) / up;
                        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
                        for (int64_t j = j0, t = 0; j < N; j += up, t++) {
                            const double hv = h[j];
                            a0 += hv * xp[-t];
                            a1 += hv * xp[down - t];
                            a2 += hv * xp[2 * down - t];
                            a3 += hv * xp[3 * down - t];
                        }
                        out[oi + r] = a0; out[oi + r + up] = a1; out[oi + r + 2 * up] = a2; out[oi + r + 3 * up] = a3;
                    }
                    oi += 4 * up;
                    continue;
                }
            }
            const int64_t mm = (oi + nrem) * down;           /* full-convolution index */
            double acc = 0.0;
            /* h is nonzero only over the N taps at offset npre; only taps with p = mm - npre - jj a stuffed sample
               (p % up == 0) contribute, so start at the first such jj and step by up (same terms, same order) */
            const int64_t base = mm - npre;
            int64_t jj = base % up; if (jj < 0) jj += up;
            /* p = base - jj = q up falls by up per tap, so q by one; the taps with 0 <= p <= (n_in - 1) up (a stuffed
               sample) are one run of jj */
            int64_t q = (base - jj) / up;
            if (q >= n_in) { const int64_t skip = q - (n_in - 1); jj += skip * up; q = n_in - 1; }
            for (; jj < N && q >= 0; jj += up, q--) acc += h[jj] * x[q];
            out[oi++] = acc;
        }
    }
    free(h); fn_free_doubles(x, lx);
    return rc;
}

/* ===== port_findpeaks ===== */
/* ---- find_peaks (scipy.signal.find_peaks): local maxima + plateau/height/threshold/distance/
   prominence/width selection. Returns the peak-index array (int64). Condition args (height, threshold,
   prominence, width, plateau_size) accept None, a scalar (min only), or a 2-tuple (min, max) with either
   element None; array-valued bounds are not supported. ---- */
typedef struct { int has_min; double mn; int has_max; double mx; } fp_cond;
typedef struct { double pr; int64_t idx; } fp_pi;

static double fp_arr_at(const tsr_array *x, int64_t i)   /* element i of a 1-D numeric array as double */
{
    const char *p = (const char *)x->data + x->offset + i * (x->ndim ? x->strides[0] : 0);
    if (x->dtype == TSR_F64) return *(const double *)p;
    if (x->dtype == TSR_F32) return *(const float *)p;
    if (x->dtype == TSR_I64) return (double)*(const int64_t *)p;
    if (x->dtype == TSR_I32) return (double)*(const int32_t *)p;
    if (x->dtype == TSR_U8 || x->dtype == TSR_BOOL) return (double)*(const uint8_t *)p;   /* one byte: not a double */
    return *(const double *)p;                               /* float64, or the real part of a complex128 */
}

static fp_cond fp_read_cond(const tsr_arg *a)
{
    fp_cond c = {0, 0.0, 0, 0.0};
    if (!a || a->kind == 0) return c;
    if (a->kind == 1 || a->kind == 4) { c.has_min = 1; c.mn = a->num; return c; }
    if (a->kind == 5) {                                  /* (min, max) tuple/list */
        if (a->count >= 1 && a->items[0].kind != 0) { c.has_min = 1; c.mn = a->items[0].num; }
        if (a->count >= 2 && a->items[1].kind != 0) { c.has_max = 1; c.mx = a->items[1].num; }
    } else if (a->kind == 3 && a->arr.ndim == 1 && a->arr.shape[0] >= 1) {   /* (min[, max]) as an array */
        c.has_min = 1; c.mn = fp_arr_at(&a->arr, 0);
        if (a->arr.shape[0] >= 2) { c.has_max = 1; c.mx = fp_arr_at(&a->arr, 1); }
    }
    return c;
}

static int fp_given(const tsr_arg *a) { return a && a->kind != 0; }

static int fp_cmp_pi(const void *a, const void *b)
{
    const fp_pi *p = (const fp_pi *)a, *q = (const fp_pi *)b;
    if (p->pr < q->pr) return -1;
    if (p->pr > q->pr) return 1;
    return (p->idx < q->idx) ? -1 : (p->idx > q->idx ? 1 : 0);
}

/* compact pk[0..*np) in place, keeping entries where keep[k]; updates *np. */
static void fp_compact(int64_t *pk, int64_t *np, const char *keep)
{
    int64_t w = 0;
    for (int64_t k = 0; k < *np; k++) if (keep[k]) pk[w++] = pk[k];
    *np = w;
}

static int r_find_peaks(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("find_peaks: x must be a 1-D array"); return TSR_EARG; }
    const tsr_arg *a_height = nargs > 1 ? &args[1] : NULL;
    const tsr_arg *a_thresh = nargs > 2 ? &args[2] : NULL;
    const tsr_arg *a_dist   = nargs > 3 ? &args[3] : NULL;
    const tsr_arg *a_prom   = nargs > 4 ? &args[4] : NULL;
    const tsr_arg *a_width  = nargs > 5 ? &args[5] : NULL;
    const tsr_arg *a_wlen   = nargs > 6 ? &args[6] : NULL;
    const tsr_arg *a_relh   = nargs > 7 ? &args[7] : NULL;
    const tsr_arg *a_plat   = nargs > 8 ? &args[8] : NULL;
    double distance = (a_dist && a_dist->kind == 1) ? a_dist->num : 0.0;
    if (fp_given(a_dist) && !(distance >= 1.0)) { fn_set_error("find_peaks: distance must be >= 1"); return TSR_EARG; }
    if (fp_given(a_dist) && !(distance < 9.2e18)) { fn_set_error("find_peaks: cannot convert float infinity to integer"); return TSR_EARG; }   /* SciPy: math.ceil(distance) */
    double rel_height = (a_relh && a_relh->kind == 1) ? a_relh->num : 0.5;
    int64_t wlen = -1;
    if (a_wlen && a_wlen->kind == 1 && a_wlen->num > 1.0) {
        if (!(a_wlen->num < 9.2e18)) { fn_set_error("find_peaks: cannot convert float infinity to integer"); return TSR_EARG; }   /* SciPy: math.ceil(wlen) */
        wlen = (int64_t)ceil(a_wlen->num);
    }
    int64_t N = 0;
    double *xown = NULL;                                 /* x is only read: a contiguous float64 input in place */
    const double *x = fn_arg_f64_view(&args[0], &N);
    if (!x) { x = xown = fn_arg_doubles(&args[0], &N); if (!x) return TSR_ENOMEM; }
    int rc = TSR_OK;
    int64_t cap = N > 0 ? N : 1;
    const int want_plateau = fp_given(a_plat);           /* the plateau edges are read by its filter only */
    int64_t *pk = (int64_t *)malloc((size_t)cap * sizeof(int64_t));
    int64_t *le = (int64_t *)malloc((size_t)cap * sizeof(int64_t));
    int64_t *re = (int64_t *)malloc((size_t)cap * sizeof(int64_t));
    char *keep = (char *)malloc((size_t)cap);
    double *prom = (double *)malloc((size_t)cap * sizeof(double));
    int64_t *lb = (int64_t *)malloc((size_t)cap * sizeof(int64_t));
    int64_t *rb = (int64_t *)malloc((size_t)cap * sizeof(int64_t));
    if (!pk || !le || !re || !keep || !prom || !lb || !rb) { rc = TSR_ENOMEM; goto done; }
    int64_t np = 0;
    {   /* _local_maxima_1d: plateau midpoints */
        int64_t i = 1, imax = N - 1;
        while (i < imax) {
            if (x[i - 1] < x[i]) {
                int64_t ia = i + 1;
                while (ia < imax && x[ia] == x[i]) ia++;
                if (x[ia] < x[i]) {
                    const int64_t l = i, r = ia - 1;
                    pk[np] = (l + r) / 2;
                    if (want_plateau) { le[np] = l; re[np] = r; }
                    np++;
                    i = ia;
                }
            }
            i++;
        }
    }
    if (want_plateau) {
        fp_cond c = fp_read_cond(a_plat);
        for (int64_t k = 0; k < np; k++) { double ps = (double)(re[k] - le[k] + 1); keep[k] = (!c.has_min || c.mn <= ps) && (!c.has_max || ps <= c.mx); }
        fp_compact(pk, &np, keep);
    }
    if (fp_given(a_height)) {
        fp_cond c = fp_read_cond(a_height);
        for (int64_t k = 0; k < np; k++) { double h = x[pk[k]]; keep[k] = (!c.has_min || c.mn <= h) && (!c.has_max || h <= c.mx); }
        fp_compact(pk, &np, keep);
    }
    if (fp_given(a_thresh)) {
        fp_cond c = fp_read_cond(a_thresh);
        for (int64_t k = 0; k < np; k++) {
            int64_t p = pk[k]; double dl = x[p] - x[p - 1], dr = x[p] - x[p + 1];
            double lo = dl < dr ? dl : dr, hi = dl > dr ? dl : dr;
            keep[k] = (!c.has_min || c.mn <= lo) && (!c.has_max || hi <= c.mx);
        }
        fp_compact(pk, &np, keep);
    }
    if (fp_given(a_dist)) {
        int64_t dist = (int64_t)ceil(distance);
        for (int64_t k = 0; k < np; k++) keep[k] = 1;
        fp_pi *arr = (fp_pi *)malloc((size_t)(np > 0 ? np : 1) * sizeof(fp_pi));
        if (!arr) { rc = TSR_ENOMEM; goto done; }
        for (int64_t k = 0; k < np; k++) { arr[k].pr = x[pk[k]]; arr[k].idx = k; }
        qsort(arr, (size_t)np, sizeof(fp_pi), fp_cmp_pi);
        for (int64_t t = np - 1; t >= 0; t--) {
            int64_t j = arr[t].idx;
            if (!keep[j]) continue;
            int64_t m = j - 1; while (m >= 0 && pk[j] - pk[m] < dist) { keep[m] = 0; m--; }
            m = j + 1; while (m < np && pk[m] - pk[j] < dist) { keep[m] = 0; m++; }
        }
        free(arr);
        fp_compact(pk, &np, keep);
    }
    if (fp_given(a_prom) || fp_given(a_width)) {           /* _peak_prominences */
        for (int64_t pn = 0; pn < np; pn++) {
            int64_t peak = pk[pn], i_min = 0, i_max = N - 1;
            if (wlen >= 2) { int64_t a = peak - wlen / 2, b = peak + wlen / 2; if (a > i_min) i_min = a; if (b < i_max) i_max = b; }
            int64_t i = peak; lb[pn] = peak; double lmin = x[peak];
            while (i_min <= i && x[i] <= x[peak]) { if (x[i] < lmin) { lmin = x[i]; lb[pn] = i; } i--; }
            i = peak; rb[pn] = peak; double rmin = x[peak];
            while (i <= i_max && x[i] <= x[peak]) { if (x[i] < rmin) { rmin = x[i]; rb[pn] = i; } i++; }
            prom[pn] = x[peak] - (lmin > rmin ? lmin : rmin);
        }
    }
    if (fp_given(a_prom)) {
        fp_cond c = fp_read_cond(a_prom);
        int64_t w = 0;
        for (int64_t k = 0; k < np; k++) {
            int ok = (!c.has_min || c.mn <= prom[k]) && (!c.has_max || prom[k] <= c.mx);
            if (ok) { pk[w] = pk[k]; prom[w] = prom[k]; lb[w] = lb[k]; rb[w] = rb[k]; w++; }
        }
        np = w;
    }
    if (fp_given(a_width)) {                               /* _peak_widths then select */
        fp_cond c = fp_read_cond(a_width);
        for (int64_t k = 0; k < np; k++) {
            int64_t i_min = lb[k], i_max = rb[k], peak = pk[k];
            double height = x[peak] - prom[k] * rel_height;
            int64_t i = peak; while (i_min < i && height < x[i]) i--;
            double lip = (double)i; if (x[i] < height) lip += (height - x[i]) / (x[i + 1] - x[i]);
            i = peak; while (i < i_max && height < x[i]) i++;
            double rip = (double)i; if (x[i] < height) rip -= (height - x[i]) / (x[i - 1] - x[i]);
            double wd = rip - lip;
            keep[k] = (!c.has_min || c.mn <= wd) && (!c.has_max || wd <= c.mx);
        }
        fp_compact(pk, &np, keep);
    }
    {
        int64_t *out = (int64_t *)fn_result_array(&res[0], TSR_I64, 1, (int64_t[]){np});
        if (!out) rc = TSR_ENOMEM; else for (int64_t k = 0; k < np; k++) out[k] = pk[k];
    }
done:
    free(pk); free(le); free(re); free(keep); free(prom); free(lb); free(rb); if (xown) fn_free_doubles(xown, N);
    return rc;
}

/* ===== port_minphase ===== */
/* ===== PASTE INTO csrc/src/scipy_signal.c (needs: extern int tsr_fft(...), already declared) ===== */

/* minimum_phase(h, method='homomorphic', n_fft=None, half=True): convert a linear-phase FIR to minimum
   phase (scipy.signal.minimum_phase). 'homomorphic' (default) is verified to ~1e-13 against scipy via the
   kernel complex FFT; 'hilbert' is numerically ill-conditioned (its log/exp/DHTM amplifies FFT-backend
   rounding) so it is provided but not parity-gated. */
static int64_t mp_default_nfft(int64_t n)
{
    double target = 200.0 * (double)(n - 1);                 /* 2^ceil(log2(2*(n-1)/0.01)) */
    int64_t nf = 1; while ((double)nf < target) nf <<= 1;
    return nf;
}

/* in-place elementwise complex exp over an interleaved [re,im,...] buffer of length n. */
static void mp_cexp_inplace(double *z, int64_t n)
{
    for (int64_t i = 0; i < n; i++) {
        double re = z[2 * i], im = z[2 * i + 1], ex = exp(re);
        z[2 * i] = ex * cos(im); z[2 * i + 1] = ex * sin(im);
    }
}

static int r_minimum_phase(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("minimum_phase: h must be a 1-D array"); return TSR_EARG; }
    int64_t n; double *h = fn_arg_doubles(&args[0], &n); if (!h) return TSR_ENOMEM;
    if (n <= 2) { fn_free_doubles(h, n); fn_set_error("minimum_phase: h must be at least 3 samples long"); return TSR_EARG; }
    const char *method = (nargs > 1 && args[1].kind == 2 && args[1].str) ? args[1].str : "homomorphic";
    int hilbert = (strcmp(method, "hilbert") == 0);
    if (!hilbert && strcmp(method, "homomorphic") != 0) { fn_free_doubles(h, n); fn_set_error("minimum_phase: method must be 'homomorphic' or 'hilbert'"); return TSR_EARG; }
    int half = (nargs > 3 && (args[3].kind == 4 || args[3].kind == 1)) ? (args[3].num != 0.0) : 1;
    if (hilbert && !half) { fn_free_doubles(h, n); fn_set_error("minimum_phase: half=False is only supported for method='homomorphic'"); return TSR_EARG; }
    int64_t n_half = n / 2;
    int64_t n_fft = (nargs > 2 && args[2].kind == 1) ? sig_i64(&args[2]) : mp_default_nfft(n);
    if (n_fft < n) { fn_free_doubles(h, n); fn_set_error("minimum_phase: n_fft must be at least len(h)"); return TSR_EARG; }
    if (!sig_alloc_ok(n_fft, 5 * sizeof(double), "minimum_phase")) { fn_free_doubles(h, n); return TSR_ENOMEM; }

    int rc = TSR_OK;
    double *a = (double *)calloc((size_t)(2 * n_fft), sizeof(double));   /* work buffer A (interleaved) */
    double *b = (double *)malloc((size_t)(2 * n_fft) * sizeof(double));  /* work buffer B */
    double *win = (double *)malloc((size_t)n_fft * sizeof(double));
    if (!a || !b || !win) { free(a); free(b); free(win); fn_free_doubles(h, n); return TSR_ENOMEM; }

    for (int64_t i = 0; i < n; i++) a[2 * i] = h[i];         /* a = h zero-padded (imag 0) */
    tsr_fft(n_fft, 1, 0, a, b);                              /* b = fft(h, n_fft) */

    int64_t n_out = half ? (n_half + n % 2) : n;
    double *out = NULL;

    if (!hilbert) {
        /* homomorphic */
        double minpos = 0.0; int have = 0;
        for (int64_t i = 0; i < n_fft; i++) { double m = hypot(b[2 * i], b[2 * i + 1]); a[2 * i] = m; a[2 * i + 1] = 0.0; if (m > 0 && (!have || m < minpos)) { minpos = m; have = 1; } }
        for (int64_t i = 0; i < n_fft; i++) { double m = a[2 * i] + 1e-7 * minpos; m = log(m); if (half) m *= 0.5; a[2 * i] = m; a[2 * i + 1] = 0.0; }
        tsr_fft(n_fft, 1, 1, a, b);                          /* b = ifft(log-mag) = cepstrum (complex) */
        win[0] = 1.0; int64_t stop = n_fft / 2;
        for (int64_t i = 1; i < stop; i++) win[i] = 2.0;
        for (int64_t i = stop; i < n_fft; i++) win[i] = 0.0;
        if (n_fft % 2) win[stop] = 1.0;
        for (int64_t i = 0; i < n_fft; i++) { a[2 * i] = b[2 * i] * win[i]; a[2 * i + 1] = 0.0; }   /* real(cep)*win */
        tsr_fft(n_fft, 1, 0, a, b);                          /* b = fft(windowed cep) */
        mp_cexp_inplace(b, n_fft);                           /* b = exp(.) */
        tsr_fft(n_fft, 1, 1, b, a);                          /* a = ifft(exp(.)) */
        out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n_out});
        if (!out) rc = TSR_ENOMEM; else for (int64_t i = 0; i < n_out; i++) out[i] = a[2 * i];
    } else {
        /* hilbert (ill-conditioned; not parity-gated) */
        for (int64_t i = 0; i < n_fft; i++) {
            double w = (2.0 * M_PI / (double)n_fft * (double)n_half) * (double)i;
            double cw = cos(w), sw = sin(w);
            a[2 * i] = b[2 * i] * cw - b[2 * i + 1] * sw;    /* real(fft(h)*exp(i w)) */
            a[2 * i + 1] = 0.0;
        }
        double hmax = a[0], hmin_ = a[0];
        for (int64_t i = 1; i < n_fft; i++) { if (a[2 * i] > hmax) hmax = a[2 * i]; if (a[2 * i] < hmin_) hmin_ = a[2 * i]; }
        double dp = hmax - 1.0, ds = 0.0 - hmin_;
        double S = 4.0 / ((sqrt(1 + dp + ds) + sqrt(1 - dp + ds)) * (sqrt(1 + dp + ds) + sqrt(1 - dp + ds)));
        for (int64_t i = 0; i < n_fft; i++) { double v = (a[2 * i] + ds) * S; v = sqrt(v) + 1e-10; a[2 * i] = v; a[2 * i + 1] = 0.0; }
        /* DHTM: recon = real(ifft(mag * exp(fft(sig * ifft(log(mag)))))) */
        double *mag = (double *)malloc((size_t)n_fft * sizeof(double));
        if (!mag) rc = TSR_ENOMEM;
        else {
            for (int64_t i = 0; i < n_fft; i++) mag[i] = a[2 * i];
            for (int64_t i = 0; i < n_fft; i++) { a[2 * i] = log(mag[i]); a[2 * i + 1] = 0.0; }
            tsr_fft(n_fft, 1, 1, a, b);                      /* b = ifft(log(mag)) */
            int64_t midpt = n_fft / 2;
            for (int64_t i = 0; i < n_fft; i++) { double s = (i >= 1 && i < midpt) ? 1.0 : (i > midpt ? -1.0 : 0.0); a[2 * i] = s * b[2 * i]; a[2 * i + 1] = s * b[2 * i + 1]; }
            tsr_fft(n_fft, 1, 0, a, b);                      /* b = fft(sig*ifft(log(mag))) */
            mp_cexp_inplace(b, n_fft);
            for (int64_t i = 0; i < n_fft; i++) { double re = mag[i] * b[2 * i], im = mag[i] * b[2 * i + 1]; a[2 * i] = re; a[2 * i + 1] = im; }
            tsr_fft(n_fft, 1, 1, a, b);                      /* b = ifft(mag*exp(.)) */
            out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n_out});
            if (!out) rc = TSR_ENOMEM; else for (int64_t i = 0; i < n_out; i++) out[i] = b[2 * i];
            free(mag);
        }
    }
    free(a); free(b); free(win); fn_free_doubles(h, n);
    return rc;
}

/* ===== ROUTINE line (add to the signal ROUTINE table) ===== */

/* ===== port_decimate ===== */
/* ===== decimate (scipy.signal.decimate) — paste into csrc/src/scipy_signal.c =====
   Needs these existing routines (prototype them if they appear later in the file):
     r_cheby1 (ba), r_filtfilt, r_lfilter, r_firwin, r_upfirdn
   and fn_results_free(). Chains internal routines via the synthetic-tsr_arg pattern,
   building a kind-3 tsr_arg from a prior routine's tsr_result.arr.

   Feasible paths (deliverable): ftype='iir' (zero_phase True->filtfilt / False->lfilter),
   and ftype='fir' with zero_phase=False (upfirdn). ftype='fir' zero_phase=True is NOT
   supported here because Tessero's resample_poly hardcodes a kaiser window (scipy uses the
   firwin-hamming window), so it cannot reproduce scipy's polyphase result. */

extern int r_cheby1(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres);
extern int r_filtfilt(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres);
extern int r_lfilter(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres);
extern int r_firwin(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres);
extern int r_upfirdn(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres);

/* build a kind-3 (array) tsr_arg that views a tsr_result's array (no copy). */
static tsr_arg dec_arg_from_result(const tsr_result *r)
{
    tsr_arg a; memset(&a, 0, sizeof a);
    a.kind = 3; a.arr = r->arr;
    return a;
}

/* copy a scalar-int synthetic arg */
static tsr_arg dec_iarg(int64_t v) { tsr_arg a; memset(&a, 0, sizeof a); a.kind = 1; a.flags = 1; a.ival = v; a.num = (double)v; return a; }
static tsr_arg dec_farg(double v)  { tsr_arg a; memset(&a, 0, sizeof a); a.kind = 1; a.num = v; return a; }
static tsr_arg dec_sarg(const char *s) { tsr_arg a; memset(&a, 0, sizeof a); a.kind = 2; a.str = s; return a; }

/* decimate(x, q, n=None, ftype='iir', axis=-1, zero_phase=True) — 1-D. */
static int r_decimate(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("decimate: x must be a 1-D array"); return TSR_EARG; }
    if (args[1].kind != 1) { fn_set_error("decimate: q must be an integer"); return TSR_EARG; }
    const int64_t q = sig_i64(&args[1]);
    if (q < 1) { fn_set_error("decimate: q must be >= 1"); return TSR_EARG; }
    const int have_n = (nargs > 2 && args[2].kind == 1);
    const int64_t n_user = have_n ? sig_i64(&args[2]) : 0;
    if (q > INT64_MAX / 64 || (have_n && (n_user < 0 || n_user > INT64_MAX / 2))) { fn_set_error("decimate: q or n is out of range"); return TSR_EARG; }
    const char *ftype = (nargs > 3 && args[3].kind == 2 && args[3].str) ? args[3].str : "iir";
    const int zero_phase = (nargs > 5 && (args[5].kind == 4 || args[5].kind == 1)) ? (args[5].num != 0.0) : 1;
    const int64_t n_in = args[0].arr.shape[0];
    const int64_t n_out = n_in / q + (n_in % q ? 1 : 0);
    int rc = TSR_OK;

    if (strcmp(ftype, "iir") == 0) {
        const int64_t N = have_n ? n_user : 8;
        /* b, a = cheby1(N, 0.05, 0.8/q, 'low') */
        tsr_arg cs[4] = { dec_iarg(N), dec_farg(0.05), dec_farg(0.8 / (double)q), dec_sarg("low") };
        tsr_result ba[2]; memset(ba, 0, sizeof ba);
        rc = r_cheby1(NULL, cs, 4, ba, 2);
        if (rc == TSR_OK) {
            tsr_arg ff[3] = { dec_arg_from_result(&ba[0]), dec_arg_from_result(&ba[1]), args[0] };
            tsr_result y; memset(&y, 0, sizeof y);
            rc = (zero_phase ? r_filtfilt : r_lfilter)(NULL, ff, 3, &y, 1);
            if (rc == TSR_OK) {
                const double *yd = (const double *)y.arr.data;
                double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n_out});
                if (!out) rc = TSR_ENOMEM; else for (int64_t i = 0; i < n_out; i++) out[i] = yd[i * q];
                fn_results_free(&y, 1);
            }
        }
        fn_results_free(ba, 2);
        return rc;
    }

    if (strcmp(ftype, "fir") == 0) {
        if (zero_phase) { fn_set_error("decimate: ftype='fir' with zero_phase=True is not supported"); return TSR_EARG; }
        const int64_t ntaps = (have_n ? n_user : 20 * q) + 1;
        /* b = firwin(ntaps, 1/q, 'hamming') */
        tsr_arg fw[3] = { dec_iarg(ntaps), dec_farg(1.0 / (double)q), dec_sarg("hamming") };
        tsr_result bw; memset(&bw, 0, sizeof bw);
        rc = r_firwin(NULL, fw, 3, &bw, 1);
        if (rc == TSR_OK) {
            /* y = upfirdn(b, x, 1, q); take y[:n_out] */
            tsr_arg uf[4] = { dec_arg_from_result(&bw), args[0], dec_iarg(1), dec_iarg(q) };
            tsr_result y; memset(&y, 0, sizeof y);
            rc = r_upfirdn(NULL, uf, 4, &y, 1);
            if (rc == TSR_OK) {
                const double *yd = (const double *)y.arr.data;
                const int64_t yn = y.arr.shape[0];
                double *out = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n_out});
                if (!out) rc = TSR_ENOMEM; else for (int64_t i = 0; i < n_out; i++) out[i] = (i < yn) ? yd[i] : 0.0;
                fn_results_free(&y, 1);
            }
        }
        fn_results_free(&bw, 1);
        return rc;
    }

    fn_set_error("decimate: ftype must be 'iir' or 'fir'");
    return TSR_EARG;
}

/* ROUTINE line (place among the signal.* entries): */

/* ===== port_stft ===== */
/* ================================================================= scipy.signal.stft (legacy, 1-D) =====
 * Insert into csrc/src/scipy_signal.c (uses existing extern tsr_fft; tsr_rfft already used by r_welch).
 * ROUTINE (3 outputs f, t, Zxx):
 */
extern int tsr_rfft(int64_t n, int64_t rows, const double *in, double *out);   /* real FFT, interleaved out (same as r_welch) */

/* boundary extension: write x[n] extended by p on each side into out (capacity n+2p); returns extended length.
   mode: -1 none, 0 zeros, 1 even, 2 odd, 3 constant. even/odd assume n > p (as scipy requires). */
static int64_t stft_boundary(const double *x, int64_t n, int64_t p, int mode, double *out)
{
    if (mode < 0 || p < 1) { for (int64_t i = 0; i < n; i++) out[i] = x[i]; return n; }
    int64_t o = 0;
    for (int64_t i = 0; i < p; i++) {
        double v = 0.0;
        if (mode == 0) v = 0.0;
        else if (mode == 3) v = x[0];
        else if (mode == 1) v = x[p - i];              /* even: x[p..1] */
        else v = 2.0 * x[0] - x[p - i];                /* odd */
        out[o++] = v;
    }
    for (int64_t i = 0; i < n; i++) out[o++] = x[i];
    for (int64_t i = 0; i < p; i++) {
        double v = 0.0;
        if (mode == 0) v = 0.0;
        else if (mode == 3) v = x[n - 1];
        else if (mode == 1) v = x[n - 2 - i];          /* even: x[-2..-p-1] */
        else v = 2.0 * x[n - 1] - x[n - 2 - i];        /* odd */
        out[o++] = v;
    }
    return o;
}

static int r_stft(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("stft: x must be a 1-D array"); return TSR_EARG; }
    const double fs = (nargs > 1 && args[1].kind == 1) ? args[1].num : 1.0;
    /* window: array (kind 3) or a name (hann/hann_periodic default, boxcar, hamming, blackman) */
    int64_t nwin = 0; double *warr = (nargs > 2 && args[2].kind == 3) ? fn_arg_doubles(&args[2], &nwin) : NULL;
    const char *wname = (nargs > 2 && args[2].kind == 2 && args[2].str) ? args[2].str : "hann";
    int64_t nx = 0; double *x = fn_arg_doubles(&args[0], &nx);   /* a tsr_alloc block: fn_free_doubles, never free() */
    if (!x || (nargs > 2 && args[2].kind == 3 && !warr)) { fn_free_doubles(x, nx); if (warr) fn_free_doubles(warr, nwin); return TSR_ENOMEM; }
    int64_t nperseg = (nargs > 3 && args[3].kind == 1) ? sig_i64(&args[3]) : (warr ? nwin : 256);
    if (!warr && nperseg > nx) nperseg = nx;
    const int64_t noverlap = (nargs > 4 && args[4].kind == 1) ? sig_i64(&args[4]) : nperseg / 2;
    const int64_t nfft = (nargs > 5 && args[5].kind == 1) ? sig_i64(&args[5]) : nperseg;
    { const int rc0 = sig_seg_params("stft", nperseg, noverlap, nfft);
      if (rc0 != TSR_OK) { fn_free_doubles(x, nx); if (warr) fn_free_doubles(warr, nwin); return rc0; } }
    int det = 0;                                       /* stft default detrend=False */
    if (nargs > 6) { if (args[6].kind == 2 && args[6].str) det = !strcmp(args[6].str, "linear") ? 2 : 1; else if ((args[6].kind == 4 || args[6].kind == 1) && args[6].num != 0.0) det = 1; }
    const int onesided = (nargs > 7 && (args[7].kind == 4 || args[7].kind == 1)) ? (args[7].num != 0.0) : 1;
    /* boundary default 'zeros'; None when explicitly null */
    int bmode = 0;
    if (nargs > 8) {
        if (args[8].kind == 0) bmode = -1;
        else if (args[8].kind == 2 && args[8].str) {
            if (!strcmp(args[8].str, "zeros")) bmode = 0; else if (!strcmp(args[8].str, "even")) bmode = 1;
            else if (!strcmp(args[8].str, "odd")) bmode = 2; else if (!strcmp(args[8].str, "constant")) bmode = 3;
            else bmode = 0;
        }
    }
    const int padded = (nargs > 9 && (args[9].kind == 4 || args[9].kind == 1)) ? (args[9].num != 0.0) : 1;
    const int density = (nargs > 11 && args[11].kind == 2 && args[11].str && !strcmp(args[11].str, "psd"));
    int rc = TSR_OK;
    const int64_t nstep = nperseg - noverlap;
    if (nstep <= 0 || nperseg < 1) { fn_set_error("stft: noverlap must be less than nperseg"); fn_free_doubles(x, nx); if (warr) fn_free_doubles(warr, nwin); return TSR_EARG; }
    if (warr && nwin != nperseg) { fn_set_error("stft: window length must equal nperseg"); fn_free_doubles(x, nx); fn_free_doubles(warr, nwin); return TSR_EARG; }
    const int64_t p = nperseg / 2;
    /* extend (boundary) then pad to an integer number of segments; cap covers both + a full segment of padding */
    int64_t cap = nx + (bmode >= 0 ? 2 * p : 0) + nperseg + 1;
    double *xe = (double *)malloc((size_t)(cap > 0 ? cap : 1) * sizeof(double));
    double *win = (double *)malloc((size_t)nperseg * sizeof(double));
    double *seg = (double *)malloc((size_t)nperseg * sizeof(double));
    const int64_t nb = onesided ? nfft / 2 + 1 : nfft;
    double *in = (double *)calloc((size_t)(onesided ? nfft : 2 * nfft), sizeof(double));
    double *Xf = (double *)malloc((size_t)(2 * nb) * sizeof(double));
    if (!xe || !win || !seg || !in || !Xf) { rc = TSR_ENOMEM; goto done; }
    {
        int64_t ne = stft_boundary(x, nx, p, bmode, xe);
        if (padded) {
            int64_t nadd = (((-(ne - nperseg)) % nstep) + nstep) % nstep;
            nadd = (nadd % nperseg + nperseg) % nperseg;   /* match scipy: (-(N-nperseg) % nstep) % nperseg */
            for (int64_t i = 0; i < nadd; i++) xe[ne + i] = 0.0;   /* xe has room: cap sized for 2p; ensure */
            ne += nadd;
        }
        for (int64_t i = 0; i < nperseg; i++) {
            if (warr) win[i] = warr[i];
            else if (!strcmp(wname, "boxcar")) win[i] = 1.0;
            else if (!strcmp(wname, "hamming")) win[i] = 0.54 - 0.46 * cos(2.0 * M_PI * (double)i / (double)nperseg);
            else if (!strcmp(wname, "blackman")) win[i] = 0.42 - 0.5 * cos(2.0 * M_PI * (double)i / (double)nperseg) + 0.08 * cos(4.0 * M_PI * (double)i / (double)nperseg);
            else win[i] = 0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)nperseg);   /* hann periodic (default) */
        }
        double sw2 = 0, sw = 0; for (int64_t i = 0; i < nperseg; i++) { sw2 += win[i] * win[i]; sw += win[i]; }
        const double scale = density ? 1.0 / sqrt(fs * sw2) : 1.0 / sw;   /* stft = sqrt of the psd/spectrum scale */
        const int64_t nseg = nperseg <= ne ? 1 + (ne - nperseg) / nstep : 0;
        double *f = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nb});
        double *t = (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){nseg});
        double *Z = (double *)fn_result_array(&res[2], TSR_C128, 2, (int64_t[]){nb, nseg});   /* (nfreq, ntime) interleaved */
        if (!f || !t || !Z) { rc = TSR_ENOMEM; goto done; }
        for (int64_t k = 0; k < nb; k++) f[k] = onesided ? (double)k * fs / (double)nfft
                                                         : (double)((k < (nfft + 1) / 2) ? k : k - nfft) * fs / (double)nfft;
        for (int64_t s = 0; s < nseg; s++) {
            double tt = ((double)nperseg / 2.0 + (double)s * (double)nstep) / fs;
            if (bmode >= 0) tt -= ((double)nperseg / 2.0) / fs;
            t[s] = tt;
            const double *src = xe + s * nstep;
            for (int64_t i = 0; i < nperseg; i++) seg[i] = src[i];
            if (det == 1) { double m = 0; for (int64_t i = 0; i < nperseg; i++) m += seg[i]; m /= (double)nperseg; for (int64_t i = 0; i < nperseg; i++) seg[i] -= m; }
            else if (det == 2 && nperseg > 1) { double st = 0, sx = 0, stt = 0, stx = 0; const double n = (double)nperseg; for (int64_t i = 0; i < nperseg; i++) { st += i; sx += seg[i]; stt += (double)i * i; stx += (double)i * seg[i]; } const double b = (n * stx - st * sx) / (n * stt - st * st), a = (sx - b * st) / n; for (int64_t i = 0; i < nperseg; i++) seg[i] -= a + b * (double)i; }
            for (int64_t i = 0; i < nperseg; i++) seg[i] *= win[i];
            if (onesided) { for (int64_t i = 0; i < nfft; i++) in[i] = i < nperseg ? seg[i] : 0.0; tsr_rfft(nfft, 1, in, Xf); }
            else { for (int64_t i = 0; i < nfft; i++) { in[2 * i] = i < nperseg ? seg[i] : 0.0; in[2 * i + 1] = 0.0; } tsr_fft(nfft, 1, 0, in, Xf); }
            for (int64_t k = 0; k < nb; k++) { Z[2 * (k * nseg + s)] = Xf[2 * k] * scale; Z[2 * (k * nseg + s) + 1] = Xf[2 * k + 1] * scale; }
        }
    }
done:
    free(xe); free(win); free(seg); free(in); free(Xf); fn_free_doubles(x, nx); if (warr) fn_free_doubles(warr, nwin);
    return rc;
}

/* ===== port_iirfilter ===== */
/* ---- iirfilter (scipy.signal.iirfilter), output='ba' ----
   Dispatches to the existing analog-prototype routines (buttap/cheb1ap/cheb2ap/ellipap/besselap) for z,p,k,
   then runs the scipy zpk pipeline: pre-warp (digital), lp2{lp,hp,bp,bs}_zpk, bilinear_zpk (digital),
   zpk2tf_real -> (b, a). De-risked: output='ba' matches scipy to 0.0 across butter/cheby1/cheby2/ellip/
   bessel, N=2..6, low/high/band/stop, analog True/False (600 cases). output 'zpk'/'sos' are a follow-up
   (the routine harness has no output=-dependent result-count precedent, and analog 'sos' needs zpk2sos
   pairing='minimal' which the kernel lacks).
   References existing statics: r_buttap, r_cheb1ap, r_cheb2ap, r_ellipap, r_besselap, zpk2tf_real,
   fn_results_free. Insert after the IIR-design section (needs read_carr/zpk2tf_real in scope). */

/* read a complex128 (or real) result array into a freshly malloc'd double complex buffer */
static double complex *iir_res_carr(const tsr_result *r, int64_t *n)
{
    const tsr_array *a = &r->arr;
    int64_t sz = 1; for (int d = 0; d < a->ndim; d++) sz *= a->shape[d];
    if (a->ndim == 0) sz = (r->kind == 3) ? 0 : 1;
    *n = sz;
    double complex *out = (double complex *)malloc((size_t)(sz > 0 ? sz : 1) * sizeof(double complex));
    if (!out) return NULL;
    const char *base = (const char *)a->data;
    for (int64_t i = 0; i < sz; i++) {
        if (a->dtype == 6) out[i] = ((const double *)base)[2 * i] + I * ((const double *)base)[2 * i + 1];
        else if (a->dtype == 0) out[i] = ((const double *)base)[i];
        else out[i] = 0;
    }
    return out;
}

/* analog lowpass prototype z,p,k for ftype via the existing *ap routines (synthetic-arg internal call). */
static int iir_get_ap(const char *ftype, int64_t N, double rp, double rs,
                      double complex **z, int64_t *nz, double complex **p, int64_t *np_, double *k)
{
    tsr_arg a[3]; memset(a, 0, sizeof a);
    a[0].kind = 1; a[0].flags = 1; a[0].ival = N; a[0].num = (double)N;
    fn_routine fn = NULL; int na = 1;
    if (strcmp(ftype, "butter") == 0) { fn = r_buttap; na = 1; }
    else if (strcmp(ftype, "cheby1") == 0) { a[1].kind = 1; a[1].num = rp; fn = r_cheb1ap; na = 2; }
    else if (strcmp(ftype, "cheby2") == 0) { a[1].kind = 1; a[1].num = rs; fn = r_cheb2ap; na = 2; }
    else if (strcmp(ftype, "ellip") == 0) { a[1].kind = 1; a[1].num = rp; a[2].kind = 1; a[2].num = rs; fn = r_ellipap; na = 3; }
    else if (strcmp(ftype, "bessel") == 0) { a[1].kind = 2; a[1].str = "phase"; fn = r_besselap; na = 2; }
    else { fn_set_error("iirfilter: unknown ftype '%s'", ftype); return TSR_EARG; }
    tsr_result r[3]; memset(r, 0, sizeof r);
    int rc = fn(NULL, a, na, r, 3);
    if (rc != TSR_OK) { fn_results_free(r, 3); return rc; }
    *z = iir_res_carr(&r[0], nz);
    *p = iir_res_carr(&r[1], np_);
    *k = r[2].num;
    fn_results_free(r, 3);
    if (!*z || !*p) { free(*z); free(*p); return TSR_ENOMEM; }
    return TSR_OK;
}

static double complex iir_prodneg(const double complex *v, int64_t n) { double complex pr = 1.0; for (int64_t i = 0; i < n; i++) pr *= -v[i]; return pr; }

/* iirfilter(N, Wn, rp=None, rs=None, btype='band', analog=False, ftype='butter', output='ba', fs=None) */
static int r_iirfilter(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (iir_output_ba(args, nargs, 7, "iirfilter") != TSR_OK) return TSR_EARG;
    const int64_t N = (args[0].kind == 1) ? sig_i64(&args[0]) : 0;
    if (N < 1 || N > 64) { fn_set_error("iirfilter: order N must be between 1 and 64"); return TSR_EARG; }
    double rp = (nargs > 2 && args[2].kind == 1) ? args[2].num : 0.0;
    double rs = (nargs > 3 && args[3].kind == 1) ? args[3].num : 0.0;
    const char *btype = (nargs > 4 && args[4].kind == 2 && args[4].str) ? args[4].str : "band";
    const int analog = (nargs > 5 && (args[5].kind == 4 || args[5].kind == 1)) ? (args[5].num != 0.0) : 0;
    const char *ftype = (nargs > 6 && args[6].kind == 2 && args[6].str) ? args[6].str : "butter";
    const char *output = (nargs > 7 && args[7].kind == 2 && args[7].str) ? args[7].str : "ba";
    const int has_fs = (nargs > 8 && args[8].kind == 1);
    const double fs_in = has_fs ? args[8].num : 0.0;
    if (strcmp(output, "ba") != 0) { fn_set_error("iirfilter: only output='ba' is supported"); return TSR_EARG; }
    /* bandtype: 0 low, 1 high, 2 band, 3 stop */
    int bt;
    if (!strcmp(btype, "low") || !strcmp(btype, "lowpass")) bt = 0;
    else if (!strcmp(btype, "high") || !strcmp(btype, "highpass")) bt = 1;
    else if (!strcmp(btype, "band") || !strcmp(btype, "bandpass")) bt = 2;
    else if (!strcmp(btype, "stop") || !strcmp(btype, "bandstop")) bt = 3;
    else { fn_set_error("iirfilter: invalid btype '%s'", btype); return TSR_EARG; }
    /* read Wn (scalar for low/high, 2-seq for band/stop); apply fs normalization */
    double wn0 = 0.0, wn1 = 0.0; int wn_n = 0;
    if (args[1].kind == 1) { wn0 = args[1].num; wn_n = 1; }
    else if (args[1].kind == 3) { int64_t nw; double *w = fn_arg_doubles(&args[1], &nw); if (!w) return TSR_ENOMEM; if (nw >= 1) wn0 = w[0]; if (nw >= 2) { wn1 = w[1]; } wn_n = (int)nw; fn_free_doubles(w, nw); }
    if (has_fs) { double half = fs_in / 2.0; wn0 /= half; wn1 /= half; }
    if ((bt <= 1 && wn_n != 1) || (bt >= 2 && wn_n < 2)) { fn_set_error("iirfilter: Wn must be scalar for low/high, length-2 for band/stop"); return TSR_EARG; }
    /* prototype */
    double complex *z = NULL, *p = NULL; int64_t nz = 0, np_ = 0; double k = 1.0;
    int rc = iir_get_ap(ftype, N, rp, rs, &z, &nz, &p, &np_, &k);
    if (rc != TSR_OK) return rc;
    /* pre-warp */
    double w0, w1;
    if (!analog) { double fsd = 2.0; w0 = 2.0 * fsd * tan(M_PI * wn0 / fsd); w1 = 2.0 * fsd * tan(M_PI * wn1 / fsd); }
    else { w0 = wn0; w1 = wn1; }
    /* transform (grow z,p as needed): worst case band/stop doubles + appends 'degree' */
    int64_t cap = 2 * (nz + np_) + 2 * np_ + 8;
    double complex *zz = (double complex *)malloc((size_t)cap * sizeof(double complex));
    double complex *pp = (double complex *)malloc((size_t)cap * sizeof(double complex));
    if (!zz || !pp) { free(z); free(p); free(zz); free(pp); return TSR_ENOMEM; }
    int64_t nzz = 0, npp = 0;
    const int64_t degree = np_ - nz;                 /* relative degree of the prototype */
    if (bt == 0) {                                   /* lp2lp */
        for (int64_t i = 0; i < nz; i++) zz[nzz++] = w0 * z[i];
        for (int64_t i = 0; i < np_; i++) pp[npp++] = w0 * p[i];
        for (int64_t i = 0; i < degree; i++) k *= w0;
    } else if (bt == 1) {                            /* lp2hp */
        k *= creal(iir_prodneg(z, nz) / iir_prodneg(p, np_));
        for (int64_t i = 0; i < nz; i++) zz[nzz++] = w0 / z[i];
        for (int64_t i = 0; i < np_; i++) pp[npp++] = w0 / p[i];
        for (int64_t i = 0; i < degree; i++) zz[nzz++] = 0.0;
    } else {                                         /* band/stop: bw, wo from warped pair */
        double bw = w1 - w0, wo = sqrt(w0 * w1);
        if (bt == 2) {                               /* lp2bp */
            for (int64_t i = 0; i < nz; i++) { double complex zl = z[i] * bw / 2.0, s = csqrt(zl * zl - wo * wo); zz[nzz++] = zl + s; zz[nzz++] = zl - s; }
            for (int64_t i = 0; i < np_; i++) { double complex pl = p[i] * bw / 2.0, s = csqrt(pl * pl - wo * wo); pp[npp++] = pl + s; pp[npp++] = pl - s; }
            for (int64_t i = 0; i < degree; i++) zz[nzz++] = 0.0;
            for (int64_t i = 0; i < degree; i++) k *= bw;
        } else {                                     /* lp2bs */
            k *= creal(iir_prodneg(z, nz) / iir_prodneg(p, np_));
            for (int64_t i = 0; i < nz; i++) { double complex zh = (bw / 2.0) / z[i], s = csqrt(zh * zh - wo * wo); zz[nzz++] = zh + s; zz[nzz++] = zh - s; }
            for (int64_t i = 0; i < np_; i++) { double complex ph = (bw / 2.0) / p[i], s = csqrt(ph * ph - wo * wo); pp[npp++] = ph + s; pp[npp++] = ph - s; }
            for (int64_t i = 0; i < degree; i++) zz[nzz++] = I * wo;
            for (int64_t i = 0; i < degree; i++) zz[nzz++] = -I * wo;
        }
    }
    free(z); free(p);
    /* bilinear_zpk (digital) */
    if (!analog) {
        double fsd = 2.0, fs2 = 2.0 * fsd;
        double complex num = 1.0, den = 1.0;
        for (int64_t i = 0; i < nzz; i++) num *= (fs2 - zz[i]);
        for (int64_t i = 0; i < npp; i++) den *= (fs2 - pp[i]);
        k *= creal(num / den);
        for (int64_t i = 0; i < nzz; i++) zz[i] = (fs2 + zz[i]) / (fs2 - zz[i]);
        for (int64_t i = 0; i < npp; i++) pp[i] = (fs2 + pp[i]) / (fs2 - pp[i]);
        int64_t bdeg = npp - nzz;
        for (int64_t i = 0; i < bdeg; i++) zz[nzz++] = -1.0;
    }
    /* zpk2tf -> (b, a) */
    double *bb = (double *)malloc((size_t)(nzz + 1) * sizeof(double));
    double *aa = (double *)malloc((size_t)(npp + 1) * sizeof(double));
    rc = TSR_OK;
    if (!bb || !aa) rc = TSR_ENOMEM;
    else if ((rc = zpk2tf_real(zz, (int)nzz, pp, (int)npp, k, bb, aa)) == TSR_OK) {
        double *ob = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){nzz + 1});
        double *oa = ob ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){npp + 1}) : NULL;
        if (!ob || !oa) rc = TSR_ENOMEM;
        else { for (int64_t i = 0; i <= nzz; i++) ob[i] = bb[i]; for (int64_t i = 0; i <= npp; i++) oa[i] = aa[i]; }
    }
    free(zz); free(pp); free(bb); free(aa);
    return rc;
}

/* iirdesign(wp, ws, gpass, gstop, analog=False, ftype='ellip', output='ba', fs=None): order selection
   (buttord/cheb1ord/cheb2ord/ellipord) then iirfilter. Wraps the same-TU statics. output='ba' only. */
static int iid_iirdesign(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx;
    const tsr_arg *wp = &args[0], *ws = &args[1];
    /* wp, ws: numbers or arrays read through their dtype and strides; SciPy wants one or two elements each and
       the same shape for both */
    int64_t lwp = 1, lws = 1; double wp0 = 0.0, ws0 = 0.0;
    for (int k = 0; k < 2; k++) {
        const tsr_arg *a = k ? ws : wp; int64_t *len = k ? &lws : &lwp; double *first = k ? &ws0 : &wp0;
        if (a->kind == 1) *first = a->num;
        else if (a->kind == 3) {
            if (a->arr.dtype == TSR_C128) { fn_set_error("iirdesign: wp and ws must be real"); return TSR_EARG; }
            double *v = fn_arg_doubles(a, len); if (!v) return TSR_ENOMEM;
            *first = *len > 0 ? v[0] : 0.0; fn_free_doubles(v, *len);
            if (a->arr.ndim != 1) *len = -1;
        } else { fn_set_error("iirdesign: wp and ws must be numbers or arrays"); return TSR_EARG; }
    }
    if (lwp != lws || lwp < 1 || lwp > 2) { fn_set_error("iirdesign: wp and ws must have one or two elements each, and the same shape"); return TSR_EARG; }
    const int nwp = (int)lwp;
    int band_type = 2 * (nwp - 1) + 1;                        /* 1 lp, 3 bs base */
    if (wp0 >= ws0) band_type += 1;                           /* -> 2 hp, 4 bp */
    const char *btype = band_type == 1 ? "low" : band_type == 2 ? "high"   /* r_iirfilter's short tokens */
                      : band_type == 3 ? "stop" : "band";
    if (nwp != 1) { fn_set_error("iirdesign: only scalar wp/ws (lowpass/highpass) is supported"); return TSR_EARG; }
    const char *ftype = (nargs > 5 && args[5].kind == 2 && args[5].str) ? args[5].str : "ellip";
    fn_routine ord = NULL;
    if      (!strcmp(ftype, "butter")) ord = r_buttord;
    else if (!strcmp(ftype, "cheby1")) ord = r_cheb1ord;
    else if (!strcmp(ftype, "cheby2")) ord = r_cheb2ord;
    else if (!strcmp(ftype, "ellip"))  ord = r_ellipord;
    else { fn_set_error("iirdesign: invalid IIR filter type '%s'", ftype); return TSR_EARG; }
    tsr_arg none; memset(&none, 0, sizeof none); none.kind = 0;
    tsr_arg oa[6]; memset(oa, 0, sizeof oa);
    oa[0] = *wp; oa[1] = *ws; oa[2] = args[2]; oa[3] = args[3];
    oa[4] = (nargs > 4) ? args[4] : none;                     /* analog */
    oa[5] = (nargs > 7) ? args[7] : none;                     /* fs */
    tsr_result ro[2]; memset(ro, 0, sizeof ro);
    int rc = ord(NULL, oa, 6, ro, 2);
    if (rc != TSR_OK) { fn_results_free(ro, 2); return rc; }
    tsr_arg fa[9]; memset(fa, 0, sizeof fa);
    fa[0].kind = 1; fa[0].flags = 1;
    fa[0].ival = (ro[0].kind == 5) ? ro[0].ival : sig_d2i64(ro[0].num);
    fa[0].num = (double)fa[0].ival;                           /* N */
    if (nwp == 1) {                                           /* lp/hp: Wn must be a SCALAR (ord may return a 1-array) */
        fa[1].kind = 1;
        fa[1].num = (ro[1].kind == 3 && ro[1].arr.ndim >= 1 && ro[1].arr.shape[0] > 0 && ro[1].arr.dtype == TSR_F64) ? ((const double *)ro[1].arr.data)[0] : ro[1].num;
    } else { fa[1].kind = 3; fa[1].arr = ro[1].arr; }         /* bp/bs: 2-element Wn array */
    fa[2] = args[2]; fa[3] = args[3];                         /* rp=gpass, rs=gstop */
    fa[4].kind = 2; fa[4].str = btype;                        /* iirfilter: btype at arg 4 */
    fa[5] = (nargs > 4) ? args[4] : none;                     /* iirfilter: analog at arg 5 */
    fa[6].kind = 2; fa[6].str = ftype;
    fa[7].kind = 2; fa[7].str = "ba";
    fa[8] = (nargs > 7) ? args[7] : none;                     /* fs */
    rc = r_iirfilter(NULL, fa, 9, res, nres);
    fn_results_free(ro, 2);
    return rc;
}

/* ---- envelope (scipy.signal.envelope), 1-D; bp_in passed as two scalar args bp_lo, bp_hi ---- */
static int env_ifft_padded(const double *a, int64_t L, int64_t n_out, double *out)
{
    double *buf = (double *)calloc((size_t)(2 * (n_out > 0 ? n_out : 1)), sizeof(double));
    if (!buf) return -1;
    int64_t cp = L < n_out ? L : n_out;
    for (int64_t i = 0; i < cp; i++) { buf[2 * i] = a[2 * i]; buf[2 * i + 1] = a[2 * i + 1]; }
    tsr_fft(n_out, 1, 1, buf, out);
    free(buf);
    return 0;
}
/* irfft(Z, n=n_out) of the nz-bin spectrum Z (interleaved): bins past the end of Z are zero, as NumPy pads */
static int env_irfft(const double *Z, int64_t nz, int64_t n_out, double *out_real)
{
    double *full = (double *)malloc((size_t)(2 * n_out) * sizeof(double));
    double *tmp = (double *)malloc((size_t)(2 * n_out) * sizeof(double));
    if (!full || !tmp) { free(full); free(tmp); return -1; }
    int64_t half = n_out / 2;
    for (int64_t k = 0; k <= half; k++) { full[2 * k] = k < nz ? Z[2 * k] : 0.0; full[2 * k + 1] = k < nz ? Z[2 * k + 1] : 0.0; }
    for (int64_t k = half + 1; k < n_out; k++) { int64_t s = n_out - k; full[2 * k] = s < nz ? Z[2 * s] : 0.0; full[2 * k + 1] = s < nz ? -Z[2 * s + 1] : 0.0; }
    tsr_fft(n_out, 1, 1, full, tmp);
    for (int64_t i = 0; i < n_out; i++) out_real[i] = tmp[2 * i];
    free(full); free(tmp);
    return 0;
}
static int env_resample_freq(const double *X, int64_t n_x, int64_t num, double *out)
{
    double s_fac = (double)n_x / (double)num;
    int64_t m = num < n_x ? num : n_x, m2 = m / 2 + 1;
    double *Y = (double *)calloc((size_t)(2 * num), sizeof(double));
    if (!Y) return -1;
    for (int64_t k = 0; k < m2; k++) { Y[2 * k] = X[2 * k]; Y[2 * k + 1] = X[2 * k + 1]; }
    if (m2 < m) { int64_t cnt = m - m2; for (int64_t j = 0; j < cnt; j++) { int64_t yi = num - cnt + j, xi = n_x - cnt + j; Y[2 * yi] = X[2 * xi]; Y[2 * yi + 1] = X[2 * xi + 1]; } }
    if (m % 2 == 0) {
        if (num < n_x) { int64_t yi = num - m / 2, xi = n_x - m / 2; Y[2 * yi] += X[2 * xi]; Y[2 * yi + 1] += X[2 * xi + 1]; }
        else if (n_x < num) { int64_t a = m / 2, b = num - m / 2; Y[2 * a] /= 2; Y[2 * a + 1] /= 2; Y[2 * b] = Y[2 * a]; Y[2 * b + 1] = Y[2 * a + 1]; }
    }
    for (int64_t i = 0; i < 2 * num; i++) Y[i] /= s_fac;
    tsr_fft(num, 1, 1, Y, out);
    free(Y);
    return 0;
}
static int r_envelope(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 1) { fn_set_error("envelope: z must be a 1-D array"); return TSR_EARG; }
    const int is_complex = (args[0].arr.dtype == TSR_C128);
    int64_t n; double complex *z = read_carr(&args[0], &n); if (!z) return TSR_ENOMEM;
    const int64_t n2 = n / 2, nph = (n + 1) / 2;
    int64_t start = 1, stop = nph;                            /* bp_in default (1, None) */
    if (nargs > 1) { if (args[1].kind == 1) start = sig_i64(&args[1]); else if (args[1].kind == 0) start = -n2; }
    if (nargs > 2 && args[2].kind == 1) stop = sig_i64(&args[2]);
    int64_t n_out = (nargs > 3 && args[3].kind == 1) ? sig_i64(&args[3]) : n;
    /* SciPy: a non-empty z, n_out > 0 and -n//2 <= bp_in[0] < bp_in[1] <= (n+1)//2 (Python floor division) */
    if (n < 1) { free(z); fn_set_error("envelope: z.shape[axis] not > 0"); return TSR_EARG; }
    if (n_out < 1) { free(z); fn_set_error("envelope: n_out is not a positive integer or None"); return TSR_EARG; }
    if (!(-((n + 1) / 2) <= start && start < stop && stop <= nph)) {
        free(z); fn_set_error("envelope: `-n//2 <= bp_in[0] < bp_in[1] <= (n+1)//2` does not hold for n=%lld", (long long)n); return TSR_EARG; }
    if (!sig_alloc_ok(n_out, 6 * sizeof(double), "envelope")) { free(z); return TSR_ENOMEM; }
    const int squared = (nargs > 4 && (args[4].kind == 4 || args[4].kind == 1)) ? (args[4].num != 0.0) : 0;
    int residual = 1;                                         /* 0 none, 1 lowpass, 2 all */
    if (nargs > 5) { const tsr_arg *r = &args[5]; if (r->kind == 0) residual = 0; else if (r->kind == 2 && r->str) residual = (strcmp(r->str, "all") == 0) ? 2 : 1; }
    const double fak = (double)n_out / (double)n;
    int rc = TSR_OK;
    double *Z = (double *)calloc((size_t)(2 * n), sizeof(double));
    double *zbb = (double *)malloc((size_t)(2 * (n_out > 0 ? n_out : 1)) * sizeof(double));
    int64_t L = stop - start; if (L < 0) L = 0;
    double *gather = (double *)malloc((size_t)(2 * (L > 0 ? L : 1)) * sizeof(double));
    double *zenv = (double *)malloc((size_t)(n_out > 0 ? n_out : 1) * sizeof(double));
    if (!Z || !zbb || !gather || !zenv) { rc = TSR_ENOMEM; goto edone; }
    if (is_complex) {
        double *zin = (double *)malloc((size_t)(2 * n) * sizeof(double));
        if (!zin) { rc = TSR_ENOMEM; goto edone; }
        for (int64_t i = 0; i < n; i++) { zin[2 * i] = creal(z[i]); zin[2 * i + 1] = cimag(z[i]); }
        tsr_fft(n, 1, 0, zin, Z); free(zin);
    } else {
        double *zin = (double *)calloc((size_t)(2 * n), sizeof(double));
        double *Zf = (double *)malloc((size_t)(2 * n) * sizeof(double));
        if (!zin || !Zf) { free(zin); free(Zf); rc = TSR_ENOMEM; goto edone; }
        for (int64_t i = 0; i < n; i++) zin[2 * i] = creal(z[i]);
        tsr_fft(n, 1, 0, zin, Zf);
        for (int64_t k = 0; k <= n2; k++) { Z[2 * k] = Zf[2 * k]; Z[2 * k + 1] = Zf[2 * k + 1]; }
        if (start > 0) { for (int64_t k = start; k < stop; k++) { Z[2 * k] *= 2; Z[2 * k + 1] *= 2; } }
        else if (stop > 0) { for (int64_t k = 1; k < stop; k++) { Z[2 * k] *= 2; Z[2 * k + 1] *= 2; } }
        free(zin); free(Zf);
    }
    for (int64_t k = 0; k < L; k++) { int64_t idx = ((start + k) % n + n) % n; gather[2 * k] = Z[2 * idx]; gather[2 * k + 1] = Z[2 * idx + 1]; }
    if (env_ifft_padded(gather, L, n_out, zbb) != 0) { rc = TSR_ENOMEM; goto edone; }
    for (int64_t i = 0; i < n_out; i++) { double re = zbb[2 * i] * fak, im = zbb[2 * i + 1] * fak; zenv[i] = squared ? (re * re + im * im) : hypot(re, im); }
    if (residual == 0) {
        double *o = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){n_out});
        if (!o) rc = TSR_ENOMEM; else for (int64_t i = 0; i < n_out; i++) o[i] = zenv[i];
        goto edone;
    }
    if (!(start <= 0 && 0 < stop)) { for (int64_t k = 0; k < L; k++) { int64_t idx = ((start + k) % n + n) % n; Z[2 * idx] = 0; Z[2 * idx + 1] = 0; } }
    else { for (int64_t i = 0; i < stop; i++) { Z[2 * i] = 0; Z[2 * i + 1] = 0; } for (int64_t i = ((start % n) + n) % n; i < n; i++) { Z[2 * i] = 0; Z[2 * i + 1] = 0; } }
    if (residual == 1) {
        if (stop > 0) { for (int64_t i = stop; i < nph; i++) { Z[2 * i] = 0; Z[2 * i + 1] = 0; } }
        else { for (int64_t i = ((start % n) + n) % n; i < n; i++) { Z[2 * i] = 0; Z[2 * i + 1] = 0; } for (int64_t i = 0; i < nph; i++) { Z[2 * i] = 0; Z[2 * i + 1] = 0; } }
    }
    if (is_complex) {
        double *zres = (double *)malloc((size_t)(2 * (n_out > 0 ? n_out : 1)) * sizeof(double));
        if (!zres) { rc = TSR_ENOMEM; goto edone; }
        if (env_resample_freq(Z, n, n_out, zres) != 0) { free(zres); rc = TSR_ENOMEM; goto edone; }
        double *o = (double *)fn_result_array(&res[0], TSR_C128, 2, (int64_t[]){2, n_out});
        if (!o) { free(zres); rc = TSR_ENOMEM; goto edone; }
        for (int64_t i = 0; i < n_out; i++) { o[2 * i] = zenv[i]; o[2 * i + 1] = 0.0; }
        for (int64_t i = 0; i < n_out; i++) { o[2 * (n_out + i)] = zres[2 * i]; o[2 * (n_out + i) + 1] = zres[2 * i + 1]; }
        free(zres);
    } else {
        int64_t m = n < n_out ? n : n_out;
        if (n_out != n && m % 2 == 0) { int64_t h = m / 2; double f = (n_out < n) ? 2.0 : 0.5; Z[2 * h] *= f; Z[2 * h + 1] *= f; }
        double *rr = (double *)malloc((size_t)(n_out > 0 ? n_out : 1) * sizeof(double));
        if (!rr || env_irfft(Z, n, n_out, rr) != 0) { free(rr); rc = TSR_ENOMEM; goto edone; }
        double *o = (double *)fn_result_array(&res[0], TSR_F64, 2, (int64_t[]){2, n_out});
        if (!o) { free(rr); rc = TSR_ENOMEM; goto edone; }
        for (int64_t i = 0; i < n_out; i++) o[i] = zenv[i];
        for (int64_t i = 0; i < n_out; i++) o[n_out + i] = fak * rr[i];
        free(rr);
    }
edone:
    free(Z); free(zbb); free(gather); free(zenv); free(z);
    return rc;
}

/* ---- firwin_2d (scipy.signal.firwin_2d): calls r_firwin (synthetic args); windows boxcar/hann/hamming ---- */
static int fw2_firwin(int64_t M, double fc, const char *window, double fs, double **out, int64_t *outn)
{
    tsr_arg syn[6]; memset(syn, 0, sizeof syn);
    double cutbuf = fc;
    syn[0].kind = 1; syn[0].flags = 1; syn[0].ival = M; syn[0].num = (double)M;
    syn[1].kind = 3; syn[1].arr.data = &cutbuf; syn[1].arr.ndim = 1; syn[1].arr.dtype = TSR_F64;
    syn[1].arr.shape[0] = 1; syn[1].arr.strides[0] = (int64_t)sizeof(double); syn[1].arr.offset = 0;
    syn[2].kind = 2; syn[2].str = window;
    syn[3].kind = 4; syn[3].num = 1.0;
    syn[4].kind = 4; syn[4].num = 1.0;
    syn[5].kind = 1; syn[5].num = fs;
    tsr_result lr; memset(&lr, 0, sizeof lr);
    int rc = r_firwin(NULL, syn, 6, &lr, 1);
    if (rc != TSR_OK) return rc;
    int64_t n = lr.arr.ndim ? lr.arr.shape[0] : 0;
    double *o = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!o) { fn_results_free(&lr, 1); return TSR_ENOMEM; }
    memcpy(o, (const char *)lr.arr.data + lr.arr.offset, (size_t)n * sizeof(double));
    fn_results_free(&lr, 1);
    *out = o; *outn = n;
    return TSR_OK;
}
static double fw2_interp(double x, const double *fp, int64_t n)
{
    if (n == 1) return fp[0];
    if (x != x) return x;
    if (x <= 0.0) return fp[0];
    if (x >= 1.0) return fp[n - 1];
    double t = x * (double)(n - 1);
    int64_t i = (int64_t)floor(t);
    if (i >= n - 1) i = n - 2;
    double frac = t - (double)i;
    return fp[i] + frac * (fp[i + 1] - fp[i]);
}
static int fw2_read_hsize(const tsr_arg *a, int64_t *h0, int64_t *h1)
{
    if (a->kind == 5 && a->count >= 2) {
        if (a->items[0].kind != 1 || a->items[1].kind != 1) return -1;
        *h0 = sig_i64(&a->items[0]); *h1 = sig_i64(&a->items[1]);
        return 0;
    }
    if (a->kind == 3 && a->arr.ndim == 1 && a->arr.shape[0] >= 2) {
        int64_t nn; double *v = fn_arg_doubles(a, &nn);
        if (!v) return -1;
        *h0 = sig_d2i64(v[0]); *h1 = sig_d2i64(v[1]); fn_free_doubles(v, nn);
        return 0;
    }
    return -1;
}
static int r_firwin_2d(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    int64_t h0, h1;
    if (fw2_read_hsize(&args[0], &h0, &h1) != 0 || h0 < 1 || h1 < 1) { fn_set_error("firwin_2d: hsize must be a 2-element integer sequence"); return TSR_EARG; }
    if (!sig_alloc_ok(tsr_count_mul(h0, h1), 8 * sizeof(double), "firwin_2d")) return TSR_ENOMEM;   /* the h0 x h1 result (and 8*max(h) taps) */
    if (nargs < 3 || args[2].kind != 1) { fn_set_error("firwin_2d: fc is required"); return TSR_EARG; }
    const double fc = args[2].num;
    const double fs = (nargs > 3 && args[3].kind == 1) ? args[3].num : 2.0;
    const int circular = (nargs > 4 && (args[4].kind == 4 || args[4].kind == 1)) ? (args[4].num != 0.0) : 0;
    int rc = TSR_OK;
    if (circular) {
        if (args[1].kind != 2 || !args[1].str) { fn_set_error("firwin_2d: circular window must be a string"); return TSR_EARG; }
        int64_t n_r = (h0 > h1 ? h0 : h1) * 8, wn;
        double *wr = NULL;
        rc = fw2_firwin(n_r, fc, args[1].str, fs, &wr, &wn);
        if (rc != TSR_OK) return rc;
        double *out = (double *)fn_result_array(&res[0], TSR_F64, 2, (int64_t[]){h1, h0});
        if (!out) rc = TSR_ENOMEM;
        else for (int64_t row = 0; row < h1; row++) {
            double f2 = (h1 == 1) ? -1.0 : -1.0 + 2.0 * (double)row / (double)(h1 - 1);
            for (int64_t col = 0; col < h0; col++) {
                double f1 = (h0 == 1) ? -1.0 : -1.0 + 2.0 * (double)col / (double)(h0 - 1);
                out[row * h0 + col] = fw2_interp(sqrt(f1 * f1 + f2 * f2), wr, wn);
            }
        }
        free(wr);
        return rc;
    }
    if (args[1].kind != 5 || args[1].count < 2 || args[1].items[0].kind != 2 || args[1].items[1].kind != 2) { fn_set_error("firwin_2d: window must be a 2-element sequence of strings"); return TSR_EARG; }
    double *row = NULL, *col = NULL; int64_t rn, cn;
    rc = fw2_firwin(h0, fc, args[1].items[0].str, fs, &row, &rn);
    if (rc != TSR_OK) return rc;
    rc = fw2_firwin(h1, fc, args[1].items[1].str, fs, &col, &cn);
    if (rc != TSR_OK) { free(row); return rc; }
    double *out = (double *)fn_result_array(&res[0], TSR_F64, 2, (int64_t[]){h0, h1});
    if (!out) rc = TSR_ENOMEM;
    else for (int64_t i = 0; i < h0; i++) for (int64_t j = 0; j < h1; j++) out[i * h1 + j] = row[i] * col[j];
    free(row); free(col);
    return rc;
}

/* ---- istft (scipy.signal.istft, legacy; default axes) ---- */
static int istft_window(const tsr_arg *warg, int64_t nperseg, double *win)
{
    if (warg && warg->kind == 3) {
        int64_t n; double *w = fn_arg_doubles(warg, &n);
        if (!w) return TSR_ENOMEM;
        if (n != nperseg) { fn_free_doubles(w, n); fn_set_error("istft: window must have length nperseg"); return TSR_EARG; }
        for (int64_t i = 0; i < nperseg; i++) win[i] = w[i];
        fn_free_doubles(w, n);
        return TSR_OK;
    }
    tsr_arg syn[2]; memset(syn, 0, sizeof syn);
    if (warg && (warg->kind == 2 || warg->kind == 5)) syn[0] = *warg;
    else { syn[0].kind = 2; syn[0].str = "hann"; }
    syn[1].kind = 1; syn[1].flags = 1; syn[1].ival = nperseg; syn[1].num = (double)nperseg;
    tsr_result wr; memset(&wr, 0, sizeof wr);
    int rc = r_get_window(NULL, syn, 2, &wr, 1);
    if (rc != TSR_OK) return rc;
    if (wr.kind != 3 || wr.arr.ndim != 1 || wr.arr.shape[0] != nperseg) { fn_results_free(&wr, 1); fn_set_error("istft: could not build window"); return TSR_EARG; }
    const double *wd = (const double *)wr.arr.data;
    for (int64_t i = 0; i < nperseg; i++) win[i] = wd[i];
    fn_results_free(&wr, 1);
    return TSR_OK;
}
static int r_istft(const void *ctx, const tsr_arg *args, int nargs, tsr_result *res, int nres)
{
    (void)ctx; (void)nres;
    if (args[0].kind != 3 || args[0].arr.ndim != 2) { fn_set_error("istft: Zxx must be a 2-D array"); return TSR_EARG; }
    const int64_t F = args[0].arr.shape[0], nseg = args[0].arr.shape[1];
    if (F < 1) { fn_set_error("istft: Zxx must have at least one frequency row"); return TSR_EARG; }
    const double fs = (nargs > 1 && args[1].kind == 1) ? args[1].num : 1.0;
    const int onesided = (nargs > 6 && args[6].kind == 4) ? (args[6].num != 0.0) : 1;
    const int boundary = (nargs > 7 && args[7].kind == 4) ? (args[7].num != 0.0) : 1;
    const int psd = (nargs > 10 && args[10].kind == 2 && args[10].str && !strcmp(args[10].str, "psd"));
    const int64_t n_default = onesided ? 2 * (F - 1) : F;
    int64_t nperseg = (nargs > 3 && args[3].kind == 1) ? sig_i64(&args[3]) : n_default;
    if (nperseg < 1) { fn_set_error("istft: nperseg must be positive"); return TSR_EARG; }
    int64_t nfft = (nargs > 5 && args[5].kind == 1) ? sig_i64(&args[5])
                   : ((onesided && nperseg == n_default + 1) ? nperseg : n_default);
    if (nfft < nperseg) { fn_set_error("istft: nfft must be >= nperseg"); return TSR_EARG; }
    int64_t noverlap = (nargs > 4 && args[4].kind == 1) ? sig_i64(&args[4]) : nperseg / 2;
    if (noverlap >= nperseg) { fn_set_error("istft: noverlap must be less than nperseg"); return TSR_EARG; }
    if (noverlap < 0) { fn_set_error("istft: noverlap must be non-negative"); return TSR_EARG; }
    if (!sig_alloc_ok(nfft, 8 * sizeof(double), "istft")) return TSR_ENOMEM;
    const int64_t nstep = nperseg - noverlap;
    /* read the 2-D Zxx into row-major zc[f*nseg + t] respecting its strides. */
    double complex *zc = (double complex *)malloc((size_t)(F * nseg) * sizeof(double complex));
    if (!zc) return TSR_ENOMEM;
    { const tsr_array *za = &args[0].arr; const char *base = (const char *)za->data + za->offset;
      for (int64_t f = 0; f < F; f++) for (int64_t t = 0; t < nseg; t++) {
          const char *p = base + f * za->strides[0] + t * za->strides[1];
          double re, im = 0.0;
          if (za->dtype == TSR_C128) { re = *(const double *)p; im = *(const double *)(p + 8); }
          else if (za->dtype == TSR_F64) re = *(const double *)p;
          else if (za->dtype == TSR_F32) re = *(const float *)p;
          else re = 0.0;
          zc[f * nseg + t] = re + I * im;
      } }
    double *win = (double *)malloc((size_t)nperseg * sizeof(double));
    const int64_t outlen = nperseg + (nseg - 1) * nstep;
    double *full = (double *)malloc((size_t)(2 * nfft) * sizeof(double));
    double *seg = (double *)malloc((size_t)(2 * nfft) * sizeof(double));
    double *xre = (double *)calloc((size_t)(outlen > 0 ? outlen : 1), sizeof(double));
    double *xim = (double *)calloc((size_t)(outlen > 0 ? outlen : 1), sizeof(double));
    double *norm = (double *)calloc((size_t)(outlen > 0 ? outlen : 1), sizeof(double));
    int rc = TSR_OK;
    if (!win || !full || !seg || !xre || !xim || !norm) rc = TSR_ENOMEM;
    else rc = istft_window(&args[2], nperseg, win);
    if (rc == TSR_OK) {
        double winsum = 0.0, winsq = 0.0;
        for (int64_t i = 0; i < nperseg; i++) { winsum += win[i]; winsq += win[i] * win[i]; }
        const double scalef = psd ? sqrt(fs * winsq) : winsum;
        for (int64_t t = 0; t < nseg; t++) {
            for (int64_t k = 0; k < 2 * nfft; k++) full[k] = 0.0;
            if (onesided) {
                full[0] = creal(zc[0 * nseg + t]); full[1] = cimag(zc[0 * nseg + t]);
                for (int64_t k = 1; k <= nfft / 2; k++) {
                    double vr = 0.0, vi = 0.0;
                    if (k < F) { vr = creal(zc[k * nseg + t]); vi = cimag(zc[k * nseg + t]); }
                    full[2 * k] = vr; full[2 * k + 1] = vi;
                    full[2 * (nfft - k)] = vr; full[2 * (nfft - k) + 1] = -vi;
                }
            } else {
                int64_t m = F < nfft ? F : nfft;
                for (int64_t k = 0; k < m; k++) { full[2 * k] = creal(zc[k * nseg + t]); full[2 * k + 1] = cimag(zc[k * nseg + t]); }
            }
            tsr_fft(nfft, 1, 1, full, seg);
            for (int64_t i = 0; i < nperseg; i++) {
                double re = seg[2 * i] * scalef, im = seg[2 * i + 1] * scalef;
                int64_t pos = t * nstep + i;
                xre[pos] += re * win[i]; xim[pos] += im * win[i];
                norm[pos] += win[i] * win[i];
            }
        }
        const int64_t start = boundary ? nperseg / 2 : 0;
        int64_t L = (boundary ? outlen - nperseg / 2 : outlen) - start;
        if (L < 0) L = 0;                      /* no segments: SciPy's boundary slice of the short output is empty */
        double *tout = (double *)fn_result_array(&res[0], TSR_F64, 1, (int64_t[]){L});
        double *xout = onesided ? (double *)fn_result_array(&res[1], TSR_F64, 1, (int64_t[]){L})
                                : (double *)fn_result_array(&res[1], TSR_C128, 1, (int64_t[]){L});
        if (!tout || !xout) rc = TSR_ENOMEM;
        else for (int64_t i = 0; i < L; i++) {
            double nv = norm[start + i], d = (nv > 1e-10) ? nv : 1.0;
            tout[i] = (double)i / fs;
            if (onesided) xout[i] = xre[start + i] / d;
            else { xout[2 * i] = xre[start + i] / d; xout[2 * i + 1] = xim[start + i] / d; }
        }
    }
    free(zc); free(win); free(full); free(seg); free(xre); free(xim); free(norm);
    return rc;
}

static const fn_def DEFS[] = {
    ROUTINE("signal.find_peaks", 1, "x, height=None, threshold=None, distance=None, prominence=None, width=None, wlen=None, rel_height=0.5, plateau_size=None", "out", r_find_peaks, NULL, "Indices of local maxima satisfying the given criteria (scipy.signal.find_peaks; peak indices)."),
    ROUTINE("signal.minimum_phase", 1, "h, method='homomorphic', n_fft=None, half=True", "out", r_minimum_phase, NULL, "Minimum-phase FIR from a linear-phase filter (scipy.signal.minimum_phase)."),
    ROUTINE("signal.decimate", 1, "x, q, n=None, ftype='iir', axis=-1, zero_phase=True", "out", r_decimate, NULL, "Downsample a 1-D signal after an anti-aliasing filter (scipy.signal.decimate)."),
    ROUTINE("signal.stft", 3, "x, fs=1.0, window='hann', nperseg=256, noverlap=None, nfft=None, detrend=False, return_onesided=True, boundary='zeros', padded=True, axis=-1, scaling='spectrum'", "f, t, Zxx", r_stft, NULL, "Short-time Fourier transform (scipy.signal.stft, 1-D)."),
    ROUTINE("signal.iirfilter", 2, "N, Wn, rp=None, rs=None, btype='band', analog=False, ftype='butter', output='ba', fs=None", "b, a", r_iirfilter, NULL, "IIR filter design from order and critical frequencies, output ba (scipy.signal.iirfilter)."),
    ROUTINE("signal.iirdesign", 2, "wp, ws, gpass, gstop, analog=False, ftype='ellip', output='ba', fs=None", "b, a", iid_iirdesign, NULL, "Complete IIR filter design by order selection, output ba (scipy.signal.iirdesign)."),
    ROUTINE("signal.envelope", 1, "z, bp_lo=1, bp_hi=None, n_out=None, squared=False, residual='lowpass'", "out", r_envelope, NULL, "Analytic-signal envelope and residual (scipy.signal.envelope; bp_in split into bp_lo, bp_hi)."),
    ROUTINE("signal.firwin_2d", 1, "hsize, window[], fc=None, fs=2, circular=False, pass_zero=True, scale=True", "out", r_firwin_2d, NULL, "2-D FIR filter design by the window method (scipy.signal.firwin_2d)."),
    ROUTINE("signal.istft", 2, "Zxx, fs=1.0, window='hann', nperseg=None, noverlap=None, nfft=None, input_onesided=True, boundary=True, time_axis=-1, freq_axis=-2, scaling='spectrum'", "t, x", r_istft, NULL, "Inverse short-time Fourier transform (scipy.signal.istft, legacy, default axes)."),
    ROUTINE("signal.convolve", 1, "a, v, mode='full'", "out", r_convolve, NULL, "1-D convolution of two sequences, modes full/same/valid (scipy.signal.convolve)."),
    ROUTINE("signal.lfilter", 1, "b, a, x", "out", r_lfilter, NULL, "Filter a 1-D signal with an IIR or FIR filter (scipy.signal.lfilter; zero initial state)."),
    ROUTINE("signal.sosfilt", 1, "sos, x, axis=-1, zi=None", "out", r_sosfilt, NULL, "Filter a 1-D signal through a cascade of second-order sections (scipy.signal.sosfilt; zero initial state)."),
    ROUTINE("signal.lfilter_zi", 1, "b, a", "out", r_lfilter_zi, NULL, "Steady-state step-response initial conditions for lfilter (scipy.signal.lfilter_zi)."),
    ROUTINE("signal.filtfilt", 1, "b, a, x, axis=-1, padtype='odd', padlen=None, method='pad', irlen=None", "out", r_filtfilt, NULL, "Zero-phase forward-backward IIR filtering with odd padding (scipy.signal.filtfilt; 1-D)."),
    ROUTINE("signal.sosfilt_zi", 1, "sos", "out", r_sosfilt_zi, NULL, "Per-section steady-state initial conditions for sosfilt (scipy.signal.sosfilt_zi)."),
    ROUTINE("signal.sosfiltfilt", 1, "sos, x, axis=-1, padtype='odd', padlen=None", "out", r_sosfiltfilt, NULL, "Zero-phase forward-backward SOS filtering with odd padding (scipy.signal.sosfiltfilt; 1-D)."),
    ROUTINE("signal.freqz", 2, "b, a=1, worN=512, whole=False", "w, h", r_freqz, NULL, "Frequency response of a digital filter (scipy.signal.freqz)."),
    ROUTINE("signal.zpk2tf", 2, "z, p, k", "b, a", r_zpk2tf, NULL, "Transfer-function (b, a) from zeros, poles and gain (scipy.signal.zpk2tf)."),
    ROUTINE("signal.zpk2sos", 1, "z, p, k, pairing=None, analog=False", "out", r_zpk2sos, NULL, "Second-order sections from zeros, poles and gain (scipy.signal.zpk2sos, pairing='nearest')."),
    ROUTINE("signal.tf2sos", 1, "b, a, pairing=None, analog=False", "out", r_tf2sos, NULL, "Second-order sections from transfer-function coefficients (scipy.signal.tf2sos, pairing='nearest')."),
    ROUTINE("signal.butter", 2, "N, Wn, btype='low', analog=False, output='ba', fs=None", "b, a", r_butter, NULL, "Butterworth IIR filter design, digital lowpass/highpass, output 'ba' (scipy.signal.butter)."),
    ROUTINE("signal.cheby1", 2, "N, rp, Wn, btype='low', analog=False, output='ba', fs=None", "b, a", r_cheby1, NULL, "Chebyshev type I IIR filter design, digital lowpass/highpass, output 'ba' (scipy.signal.cheby1)."),
    ROUTINE("signal.cheby2", 2, "N, rs, Wn, btype='low', analog=False, output='ba', fs=None", "b, a", r_cheby2, NULL, "Chebyshev type II IIR filter design, digital lowpass/highpass, output 'ba' (scipy.signal.cheby2)."),
    ROUTINE("signal.fftconvolve", 1, "in1, in2, mode='full', axes=None", "out", r_fftconvolve, NULL, "N-D convolution of two arrays, modes full/same/valid (scipy.signal.fftconvolve; real)."),
    ROUTINE("signal.oaconvolve", 1, "in1, in2, mode='full', axes=None", "out", r_oaconvolve, NULL, "N-D convolution by the overlap-add method, modes full/same/valid (scipy.signal.oaconvolve; real)."),
    ROUTINE("signal.correlate", 1, "in1, in2, mode='full', method='auto'", "out", r_correlate, NULL, "N-D cross-correlation of two arrays, modes full/same/valid (scipy.signal.correlate; real)."),
    ROUTINE("signal.detrend", 1, "data, axis=-1, type='linear', bp=0, overwrite_data=False", "out", r_detrend, NULL, "Remove a constant or piecewise-linear least-squares trend along an axis (scipy.signal.detrend)."),
    ROUTINE("signal.savgol_coeffs", 1, "window_length, polyorder, deriv=0, delta=1.0, pos=None, use='conv'", "out", r_savgol_coeffs, NULL, "Savitzky-Golay filter coefficients (scipy.signal.savgol_coeffs)."),
    ROUTINE("signal.savgol_filter", 1, "x, window_length, polyorder, deriv=0, delta=1.0, axis=-1, mode='interp', cval=0.0", "out", r_savgol_filter, NULL, "Apply a Savitzky-Golay filter to a 1-D signal (scipy.signal.savgol_filter)."),
    ROUTINE("signal.square", 1, "t, duty=0.5", "out", r_square, NULL, "Square-wave of period 2pi with the given duty cycle (scipy.signal.square)."),
    ROUTINE("signal.sawtooth", 1, "t, width=1", "out", r_sawtooth, NULL, "Sawtooth/triangle wave of period 2pi with the given rising width (scipy.signal.sawtooth)."),
    ROUTINE("signal.chirp", 4, "t, f0, t1, f1, method='linear', phi=0, vertex_zero=True", "out", r_chirp, NULL, "Frequency-swept cosine (linear/quadratic/logarithmic/hyperbolic) (scipy.signal.chirp)."),
    ROUTINE("signal.gausspulse", 1, "t, fc=1000, bw=0.5, bwr=-6", "out", r_gausspulse, NULL, "Gaussian-modulated sinusoid, in-phase component (scipy.signal.gausspulse)."),
    ROUTINE("signal.unit_impulse", 1, "shape, idx=None", "out", r_unit_impulse, NULL, "Unit impulse: zeros with a single 1 at idx (scipy.signal.unit_impulse)."),
    ROUTINE("signal.normalize", 2, "b, a", "b, a", r_signal_normalize, NULL, "Normalize a transfer-function representation (scipy.signal.normalize)."),
    ROUTINE("signal.tf2zpk", 3, "b, a", "z, p, k", r_tf2zpk, NULL, "Zeros, poles and gain from transfer-function coefficients (scipy.signal.tf2zpk)."),
    ROUTINE("signal.sos2tf", 2, "sos", "b, a", r_sos2tf, NULL, "Transfer function (b, a) from a second-order-sections cascade (scipy.signal.sos2tf)."),
    ROUTINE("signal.tf2ss", 4, "num, den", "A, B, C, D", r_tf2ss, NULL, "Controller-canonical state-space from transfer-function coefficients (scipy.signal.tf2ss)."),
    ROUTINE("signal.abcd_normalize", 4, "A, B, C, D", "A, B, C, D", r_abcd_normalize, NULL, "Validate and 2-D-normalize state-space matrices (scipy.signal.abcd_normalize)."),
    ROUTINE("signal.ss2tf", 2, "A, B, C, D, input=0", "num, den", r_ss2tf, NULL, "Transfer function (num, den) from a state-space system (scipy.signal.ss2tf)."),
    ROUTINE("signal.cont2discrete", 5, "A, B, C, D, dt, method='zoh', alpha=None", "Ad, Bd, Cd, Dd, dt", r_cont2discrete, NULL, "Continuous to discrete state-space conversion (scipy.signal.cont2discrete)."),
    ROUTINE("signal.zpk2ss", 4, "z, p, k", "A, B, C, D", r_zpk2ss, NULL, "State-space (A, B, C, D) from zeros, poles and gain (scipy.signal.zpk2ss)."),
    ROUTINE("signal.ss2zpk", 3, "A, B, C, D, input=0", "z, p, k", r_ss2zpk, NULL, "Zeros, poles and gain from a single-output state-space system (scipy.signal.ss2zpk)."),
    ROUTINE("signal.unique_roots", 2, "p, tol=1e-3, rtype='min'", "unique, multiplicity", r_unique_roots, NULL, "Unique roots and multiplicities from a list of roots (scipy.signal.unique_roots)."),
    ROUTINE("signal.invres", 2, "r, p, k, tol=1e-3, rtype='avg'", "b, a", r_invres, NULL, "Transfer function (b, a) from a partial-fraction expansion, positive powers (scipy.signal.invres)."),
    ROUTINE("signal.invresz", 2, "r, p, k, tol=1e-3, rtype='avg'", "b, a", r_invresz, NULL, "Transfer function (b, a) from a partial-fraction expansion, negative powers of z (scipy.signal.invresz)."),
    ROUTINE("signal.residue", 3, "b, a, tol=1e-3, rtype='avg'", "r, p, k", r_residue, NULL, "Partial-fraction expansion of b(s)/a(s), positive powers (scipy.signal.residue)."),
    ROUTINE("signal.residuez", 3, "b, a, tol=1e-3, rtype='avg'", "r, p, k", r_residuez, NULL, "Partial-fraction expansion of b(z)/a(z), negative powers of z (scipy.signal.residuez)."),
    ROUTINE("signal.lp2lp", 2, "b, a, wo=1.0", "b, a", r_lp2lp, NULL, "Transform a lowpass analog prototype to a different cutoff (scipy.signal.lp2lp)."),
    ROUTINE("signal.lp2hp", 2, "b, a, wo=1.0", "b, a", r_lp2hp, NULL, "Transform a lowpass analog prototype to highpass (scipy.signal.lp2hp)."),
    ROUTINE("signal.lp2bp", 2, "b, a, wo=1.0, bw=1.0", "b, a", r_lp2bp, NULL, "Transform a lowpass analog prototype to bandpass (scipy.signal.lp2bp)."),
    ROUTINE("signal.lp2bs", 2, "b, a, wo=1.0, bw=1.0", "b, a", r_lp2bs, NULL, "Transform a lowpass analog prototype to bandstop (scipy.signal.lp2bs)."),
    ROUTINE("signal.bilinear", 2, "b, a, fs=1.0", "b, a", r_bilinear, NULL, "Bilinear transform of an analog filter to a digital filter (scipy.signal.bilinear)."),
    ROUTINE("signal.freqs", 2, "b, a, worN", "w, h", r_freqs, NULL, "Analog filter frequency response at the given frequencies (scipy.signal.freqs)."),
    ROUTINE("signal.freqs_zpk", 2, "z, p, k, worN", "w, h", r_freqs_zpk, NULL, "Analog zpk frequency response at the given frequencies (scipy.signal.freqs_zpk)."),
    ROUTINE("signal.freqz_zpk", 2, "z, p, k, worN=512, whole=False", "w, h", r_freqz_zpk, NULL, "Digital zpk frequency response on a linear grid (scipy.signal.freqz_zpk)."),
    ROUTINE("signal.sosfreqz", 2, "sos, worN=512, whole=False", "w, h", r_sosfreqz, NULL, "Frequency response of a second-order-sections cascade (scipy.signal.sosfreqz)."),
    ROUTINE("signal.group_delay", 2, "b, a, w=512, whole=False", "w, gd", r_group_delay, NULL, "Group delay of a digital filter (scipy.signal.group_delay)."),
    ROUTINE("signal.bode", 3, "num, den, w", "w, mag, phase", r_bode, NULL, "Bode magnitude (dB) and phase (deg) of a continuous system (scipy.signal.bode)."),
    ROUTINE("signal.dbode", 3, "num, den, worN=512, whole=False", "w, mag, phase", r_dbode, NULL, "Bode magnitude (dB) and phase (deg) of a discrete system (scipy.signal.dbode)."),
    ROUTINE("signal.lsim", 3, "A, B, C, D, U, T, interp=True", "tout, yout, xout", r_lsim, NULL, "Simulate a continuous-time state-space system (scipy.signal.lsim)."),
    ROUTINE("signal.impulse", 2, "A, B, C, D, T", "tout, yout", r_impulse, NULL, "Impulse response of a continuous-time state-space system (scipy.signal.impulse)."),
    ROUTINE("signal.step", 2, "A, B, C, D, T", "tout, yout", r_step, NULL, "Step response of a continuous-time state-space system (scipy.signal.step)."),
    ROUTINE("signal.dlsim", 3, "A, B, C, D, dt, U", "tout, yout, xout", r_dlsim, NULL, "Simulate a discrete-time state-space system (scipy.signal.dlsim)."),
    ROUTINE("signal.dimpulse", 2, "A, B, C, D, dt, n=100", "tout, yout", r_dimpulse, NULL, "Impulse response of a discrete-time state-space system (scipy.signal.dimpulse)."),
    ROUTINE("signal.dstep", 2, "A, B, C, D, dt, n=100", "tout, yout", r_dstep, NULL, "Step response of a discrete-time state-space system (scipy.signal.dstep)."),
    ROUTINE("signal.iirnotch", 2, "w0, Q, fs=2.0", "b, a", r_iirnotch, NULL, "Second-order notch digital filter (scipy.signal.iirnotch)."),
    ROUTINE("signal.iirpeak", 2, "w0, Q, fs=2.0", "b, a", r_iirpeak, NULL, "Second-order peak digital filter (scipy.signal.iirpeak)."),
    ROUTINE("signal.iircomb", 2, "w0, Q, ftype='notch', fs=2.0, pass_zero=False", "b, a", r_iircomb, NULL, "Notching or peaking digital comb filter (scipy.signal.iircomb)."),
    ROUTINE("signal.hilbert", 1, "x, N=None", "out", r_hilbert, NULL, "Analytic signal of a real sequence via the FFT (scipy.signal.hilbert)."),
    ROUTINE("signal.hilbert2", 1, "x, N=None", "out", r_hilbert2, NULL, "2-D analytic signal of a real matrix via the 2-D FFT (scipy.signal.hilbert2)."),
    ROUTINE("signal.periodogram", 2, "x, fs=1.0, window='boxcar', nfft=None, detrend='constant', return_onesided=True, scaling='density'", "f, Pxx", r_periodogram, NULL, "Power spectral density estimate from a single segment (scipy.signal.periodogram)."),
    ROUTINE("signal.welch", 2, "x, fs=1.0, window='hann', nperseg=None, noverlap=None, nfft=None, detrend='constant', return_onesided=True, scaling='density', axis=-1, average='mean'", "f, Pxx", r_welch, NULL, "Welch's averaged-periodogram power spectral density estimate (scipy.signal.welch)."),
    ROUTINE("signal.csd", 2, "x, y, fs=1.0, window='hann', nperseg=None, noverlap=None, nfft=None, detrend='constant', return_onesided=True, scaling='density', axis=-1, average='mean'", "f, Pxy", r_csd, NULL, "Cross power spectral density by Welch's method (scipy.signal.csd)."),
    ROUTINE("signal.coherence", 2, "x, y, fs=1.0, window='hann', nperseg=None, noverlap=None, nfft=None, detrend='constant', axis=-1", "f, Cxy", r_coherence, NULL, "Magnitude-squared coherence by Welch's method (scipy.signal.coherence)."),
    ROUTINE("signal.spectrogram", 3, "x, fs=1.0, window='tukey', nperseg=None, noverlap=None, nfft=None, detrend='constant', return_onesided=True, scaling='density', axis=-1, mode='psd'", "f, t, Sxx", r_spectrogram, NULL, "Spectrogram (per-segment PSD over time) by Welch's segmenting; default window periodic Tukey(0.25) (scipy.signal.spectrogram, mode='psd')."),
    ROUTINE("windows.general_cosine", 1, "M, a, sym=True", "out", r_win_general_cosine, NULL, "Generic weighted sum of cosines window (scipy.signal.windows.general_cosine)."),
    ROUTINE("windows.general_hamming", 1, "M, alpha, sym=True", "out", r_win_general_hamming, NULL, "Generalized Hamming window (scipy.signal.windows.general_hamming)."),
    ROUTINE("windows.hann", 1, "M, sym=True", "out", r_win_hann, NULL, "Hann window (scipy.signal.windows.hann)."),
    ROUTINE("windows.hamming", 1, "M, sym=True", "out", r_win_hamming, NULL, "Hamming window (scipy.signal.windows.hamming)."),
    ROUTINE("windows.blackman", 1, "M, sym=True", "out", r_win_blackman, NULL, "Blackman window (scipy.signal.windows.blackman)."),
    ROUTINE("windows.blackmanharris", 1, "M, sym=True", "out", r_win_blackmanharris, NULL, "Minimum 4-term Blackman-Harris window (scipy.signal.windows.blackmanharris)."),
    ROUTINE("windows.nuttall", 1, "M, sym=True", "out", r_win_nuttall, NULL, "Nuttall's minimum 4-term Blackman-Harris window (scipy.signal.windows.nuttall)."),
    ROUTINE("windows.flattop", 1, "M, sym=True", "out", r_win_flattop, NULL, "Flat top window (scipy.signal.windows.flattop)."),
    ROUTINE("windows.boxcar", 1, "M, sym=True", "out", r_win_boxcar, NULL, "Rectangular window (scipy.signal.windows.boxcar)."),
    ROUTINE("windows.triang", 1, "M, sym=True", "out", r_win_triang, NULL, "Triangular window (scipy.signal.windows.triang)."),
    ROUTINE("windows.bartlett", 1, "M, sym=True", "out", r_win_bartlett, NULL, "Bartlett (triangular, zero-ended) window (scipy.signal.windows.bartlett)."),
    ROUTINE("windows.cosine", 1, "M, sym=True", "out", r_win_cosine, NULL, "Simple cosine (half-period sine) window (scipy.signal.windows.cosine)."),
    ROUTINE("windows.lanczos", 1, "M, sym=True", "out", r_win_lanczos, NULL, "Lanczos (sinc) window (scipy.signal.windows.lanczos)."),
    ROUTINE("windows.bohman", 1, "M, sym=True", "out", r_win_bohman, NULL, "Bohman window (scipy.signal.windows.bohman)."),
    ROUTINE("windows.barthann", 1, "M, sym=True", "out", r_win_barthann, NULL, "Bartlett-Hann window (scipy.signal.windows.barthann)."),
    ROUTINE("windows.parzen", 1, "M, sym=True", "out", r_win_parzen, NULL, "Parzen window (scipy.signal.windows.parzen)."),
    ROUTINE("windows.kaiser", 1, "M, beta, sym=True", "out", r_win_kaiser, NULL, "Kaiser window with shape beta (scipy.signal.windows.kaiser)."),
    ROUTINE("windows.kaiser_bessel_derived", 1, "M, beta, sym=True", "out", r_win_kbd, NULL, "Kaiser-Bessel derived window (scipy.signal.windows.kaiser_bessel_derived)."),
    ROUTINE("windows.taylor", 1, "M, nbar=4, sll=30, norm=True, sym=True", "out", r_win_taylor, NULL, "Taylor window (scipy.signal.windows.taylor)."),
    ROUTINE("windows.chebwin", 1, "M, at, sym=True", "out", r_win_chebwin, NULL, "Dolph-Chebyshev window (scipy.signal.windows.chebwin)."),
    ROUTINE("windows.gaussian", 1, "M, std, sym=True", "out", r_win_gaussian, NULL, "Gaussian window with standard deviation std (scipy.signal.windows.gaussian)."),
    ROUTINE("windows.general_gaussian", 1, "M, p, sig, sym=True", "out", r_win_general_gaussian, NULL, "Generalized Gaussian window (scipy.signal.windows.general_gaussian)."),
    ROUTINE("windows.exponential", 1, "M, center=None, tau=1.0, sym=True", "out", r_win_exponential, NULL, "Exponential (Poisson) window (scipy.signal.windows.exponential)."),
    ROUTINE("windows.tukey", 1, "M, alpha=0.5, sym=True", "out", r_win_tukey, NULL, "Tukey (tapered cosine) window (scipy.signal.windows.tukey)."),
    ROUTINE("windows.dpss", 1, "M, NW, Kmax=None, sym=True, norm=None", "out", r_win_dpss, NULL, "Discrete prolate spheroidal (Slepian) sequences (scipy.signal.windows.dpss)."),
    ROUTINE("signal.correlation_lags", 1, "in1_len, in2_len, mode='full'", "out", r_correlation_lags, NULL, "Lag indices for the output of signal.correlate (scipy.signal.correlation_lags)."),
    ROUTINE("signal.resample", 1, "x, num, t=None, axis=0, window=None, domain='time'", "out", r_resample, NULL, "Resample a real signal to num samples via the FFT (scipy.signal.resample; window=None)."),
    ROUTINE("signal.firwin", 1, "numtaps, cutoff, window='hamming', pass_zero=True, scale=True, fs=None", "out", r_firwin, NULL, "FIR filter design by the window method (scipy.signal.firwin)."),
    ROUTINE("signal.kaiser_atten", 1, "numtaps, width", "out", r_kaiser_atten, NULL, "Kaiser-window attenuation (dB) for a filter length and transition width (scipy.signal.kaiser_atten)."),
    ROUTINE("signal.kaiser_beta", 1, "a", "out", r_kaiser_beta, NULL, "Kaiser-window shape beta for a given attenuation (scipy.signal.kaiser_beta)."),
    ROUTINE("signal.kaiserord", 2, "ripple, width", "numtaps, beta", r_kaiserord, NULL, "Kaiser filter length and beta for a ripple and transition width (scipy.signal.kaiserord)."),
    ROUTINE("signal.buttord", 2, "wp, ws, gpass, gstop, analog=False, fs=None", "ord, wn", r_buttord, NULL, "Butterworth filter order selection, lowpass/highpass (scipy.signal.buttord)."),
    ROUTINE("signal.cheb1ord", 2, "wp, ws, gpass, gstop, analog=False, fs=None", "ord, wn", r_cheb1ord, NULL, "Chebyshev type I filter order selection, lowpass/highpass (scipy.signal.cheb1ord)."),
    ROUTINE("signal.cheb2ord", 2, "wp, ws, gpass, gstop, analog=False, fs=None", "ord, wn", r_cheb2ord, NULL, "Chebyshev type II filter order selection, lowpass/highpass (scipy.signal.cheb2ord)."),
    ROUTINE("signal.ellipord", 2, "wp, ws, gpass, gstop, analog=False, fs=None", "ord, wn", r_ellipord, NULL, "Elliptic filter order selection, lowpass/highpass (scipy.signal.ellipord)."),
    ROUTINE("signal.firwin2", 1, "numtaps, freq, gain, nfreqs=None, window='hamming', antisymmetric=False, fs=None", "out", r_firwin2, NULL, "FIR filter design by frequency sampling (scipy.signal.firwin2)."),
    ROUTINE("signal.sos2zpk", 3, "sos", "z, p, k", r_sos2zpk, NULL, "Zeros, poles and gain from a second-order-sections cascade (scipy.signal.sos2zpk)."),
    ROUTINE("signal.deconvolve", 2, "signal, divisor", "quotient, remainder", r_deconvolve, NULL, "Deconvolve a divisor out of a signal by polynomial division (scipy.signal.deconvolve)."),
    ROUTINE("signal.buttap", 3, "N", "z, p, k", r_buttap, NULL, "Analog Butterworth lowpass prototype of order N (scipy.signal.buttap)."),
    ROUTINE("signal.lp2lp_zpk", 3, "z, p, k, wo=1.0", "z, p, k", r_lp2lp_zpk, NULL, "Scale an analog lowpass zpk prototype to a new cutoff (scipy.signal.lp2lp_zpk)."),
    ROUTINE("signal.lp2hp_zpk", 3, "z, p, k, wo=1.0", "z, p, k", r_lp2hp_zpk, NULL, "Transform an analog lowpass zpk prototype to highpass (scipy.signal.lp2hp_zpk)."),
    ROUTINE("signal.bilinear_zpk", 3, "z, p, k, fs", "z, p, k", r_bilinear_zpk, NULL, "Bilinear transform of an analog zpk to a digital zpk (scipy.signal.bilinear_zpk)."),
    ROUTINE("signal.lp2bp_zpk", 3, "z, p, k, wo=1.0, bw=1.0", "z, p, k", r_lp2bp_zpk, NULL, "Transform an analog lowpass zpk prototype to bandpass (scipy.signal.lp2bp_zpk)."),
    ROUTINE("signal.lp2bs_zpk", 3, "z, p, k, wo=1.0, bw=1.0", "z, p, k", r_lp2bs_zpk, NULL, "Transform an analog lowpass zpk prototype to bandstop (scipy.signal.lp2bs_zpk)."),
    ROUTINE("signal.cheb1ap", 3, "N, rp", "z, p, k", r_cheb1ap, NULL, "Analog Chebyshev type I lowpass prototype (scipy.signal.cheb1ap)."),
    ROUTINE("signal.cheb2ap", 3, "N, rs", "z, p, k", r_cheb2ap, NULL, "Analog Chebyshev type II lowpass prototype (scipy.signal.cheb2ap)."),
    ROUTINE("signal.gauss_spline", 1, "x, n", "out", r_gauss_spline, NULL, "Gaussian approximation to the B-spline basis of order n (scipy.signal.gauss_spline)."),
    ROUTINE("signal.sepfir2d", 1, "input, hrow, hcol", "out", r_sepfir2d, NULL, "Separable 2-D convolution with symmetric edges (scipy.signal.sepfir2d)."),
    ROUTINE("signal.symiirorder1", 1, "signal, c0, z1, precision=-1.0", "out", r_symiirorder1, NULL, "Symmetric first-order IIR filtering with mirror boundaries (scipy.signal.symiirorder1)."),
    ROUTINE("signal.symiirorder2", 1, "input, r, omega, precision=-1.0", "out", r_symiirorder2, NULL, "Symmetric second-order IIR filtering with mirror boundaries (scipy.signal.symiirorder2)."),
    ROUTINE("signal.cspline1d", 1, "signal, lamb=0.0", "out", r_cspline1d, NULL, "Cubic-spline coefficients of a 1-D signal, lamb=0 (scipy.signal.cspline1d)."),
    ROUTINE("signal.qspline1d", 1, "signal, lamb=0.0", "out", r_qspline1d, NULL, "Quadratic-spline coefficients of a 1-D signal (scipy.signal.qspline1d)."),
    ROUTINE("signal.cspline2d", 1, "signal, lamb=0.0", "out", r_cspline2d, NULL, "Cubic-spline coefficients of a 2-D array, lamb=0 (scipy.signal.cspline2d)."),
    ROUTINE("signal.qspline2d", 1, "signal, lamb=0.0", "out", r_qspline2d, NULL, "Quadratic-spline coefficients of a 2-D array, lamb=0 (scipy.signal.qspline2d)."),
    ROUTINE("signal.cspline1d_eval", 1, "cj, newx, dx=1.0, x0=0.0", "out", r_cspline1d_eval, NULL, "Evaluate a cubic spline at new points (scipy.signal.cspline1d_eval)."),
    ROUTINE("signal.qspline1d_eval", 1, "cj, newx, dx=1.0, x0=0.0", "out", r_qspline1d_eval, NULL, "Evaluate a quadratic spline at new points (scipy.signal.qspline1d_eval)."),
    ROUTINE("signal.vectorstrength", 2, "events, period", "strength, phase", r_vectorstrength, NULL, "Vector strength and mean phase of events over a period (scipy.signal.vectorstrength)."),
    ROUTINE("signal.medfilt", 1, "volume, kernel_size=None", "out", r_medfilt, NULL, "Zero-padded N-D median filter (scipy.signal.medfilt)."),
    ROUTINE("signal.medfilt2d", 1, "input, kernel_size=3", "out", r_medfilt2d, NULL, "Zero-padded 2-D median filter (scipy.signal.medfilt2d)."),
    ROUTINE("signal.order_filter", 1, "a, domain, rank", "out", r_order_filter_sig, NULL, "Rank-order filter over a footprint (scipy.signal.order_filter)."),
    ROUTINE("signal.argrelmax", 1, "data, axis=0, order=1, mode='clip'", "out", r_argrel, &SIG_ARGREL_MAX, "Indices of relative maxima of a 1-D array (scipy.signal.argrelmax)."),
    ROUTINE("signal.argrelmin", 1, "data, axis=0, order=1, mode='clip'", "out", r_argrel, &SIG_ARGREL_MIN, "Indices of relative minima of a 1-D array (scipy.signal.argrelmin)."),
    ROUTINE("signal.argrelextrema", 1, "data, comparator, axis=0, order=1, mode='clip'", "out", r_argrelextrema, NULL, "Indices of relative extrema of a 1-D array by a comparator (scipy.signal.argrelextrema)."),
    ROUTINE("signal.choose_conv_method", 1, "in1, in2, mode='full', measure=False", "out", r_choose_conv_method, NULL, "Faster of 'direct'/'fft' convolution by SciPy's op-count heuristic (scipy.signal.choose_conv_method)."),
    ROUTINE("signal.firls", 1, "numtaps, bands, desired, weight=None, fs=None", "out", r_firls, NULL, "Least-squares linear-phase FIR filter design (scipy.signal.firls)."),
    ROUTINE("signal.remez", 1, "numtaps, bands, desired, weight=None, type='bandpass', fs=1.0", "out", r_remez, NULL,
            "Parks-McClellan optimal FIR filter design via the Remez exchange (scipy.signal.remez)."),
    ROUTINE("signal.convolve2d", 1, "in1, in2, mode='full', boundary='fill', fillvalue=0", "out", r_convolve2d, NULL, "2-D convolution, zero-fill boundary (scipy.signal.convolve2d)."),
    ROUTINE("signal.correlate2d", 1, "in1, in2, mode='full', boundary='fill', fillvalue=0", "out", r_correlate2d, NULL, "2-D cross-correlation, zero-fill boundary (scipy.signal.correlate2d)."),
    ROUTINE("signal.lombscargle", 1, "x, y, freqs", "pgram", r_lombscargle, NULL, "Lomb-Scargle periodogram of unevenly sampled data at the given angular frequencies (scipy.signal.lombscargle)."),
    ROUTINE("signal.lfiltic", 1, "b, a, y, x=None", "zi", r_lfiltic, NULL, "Initial lfilter state from output/input initial conditions (scipy.signal.lfiltic)."),
    ROUTINE("signal.findfreqs", 1, "num, den, N, kind='ba'", "w", r_findfreqs, NULL, "Logarithmically spaced frequency array for an analog response (scipy.signal.findfreqs)."),
    ROUTINE("signal.wiener", 1, "im, mysize=3, noise=None", "out", r_wiener, NULL, "1-D Wiener filter using local mean and variance (scipy.signal.wiener)."),
    ROUTINE("signal.sweep_poly", 1, "t, poly, phi=0", "out", r_sweep_poly, NULL, "Frequency-swept cosine with a polynomial instantaneous frequency (scipy.signal.sweep_poly)."),
    ROUTINE("signal.freqz_sos", 2, "sos, worN, whole=False, fs=2*pi", "w, h", r_freqz_sos, NULL, "Digital frequency response of a second-order-section cascade (scipy.signal.freqz_sos)."),
    ROUTINE("signal.max_len_seq", 2, "nbits, state=None, length=None, taps=None", "seq, state", r_max_len_seq, NULL, "Maximum-length (LFSR) sequence of 0/1 and the final register state (scipy.signal.max_len_seq)."),
    ROUTINE("signal.upfirdn", 1, "h, x, up=1, down=1", "out", r_upfirdn, NULL, "Upsample, FIR filter, then downsample a 1-D signal (scipy.signal.upfirdn)."),
    ROUTINE("signal.gammatone", 2, "freq, ftype, order=None, numtaps=None, fs=None", "b, a", r_gammatone, NULL, "FIR gammatone auditory filter design (scipy.signal.gammatone, ftype='fir')."),
    ROUTINE("signal.check_COLA", 1, "window, nperseg, noverlap, tol=1e-10", "verdict", r_check_cola, NULL, "Whether a window array meets the Constant OverLap Add (COLA) constraint (scipy.signal.check_COLA)."),
    ROUTINE("signal.check_NOLA", 1, "window, nperseg, noverlap, tol=1e-10", "verdict", r_check_nola, NULL, "Whether a window array meets the Nonzero OverLap Add (NOLA) constraint (scipy.signal.check_NOLA)."),
    ROUTINE("signal.band_stop_obj", 1, "wp, ind, passb, stopb, gpass, gstop, type", "n", r_band_stop_obj, NULL, "Non-integer analog band-stop filter order objective (scipy.signal.band_stop_obj)."),
    ROUTINE("signal.freqresp", 2, "system[], w, n=10000", "w, H", r_freqresp, NULL, "Analog LTI frequency response of a (b, a) system at the given frequencies (scipy.signal.freqresp)."),
    ROUTINE("signal.dfreqresp", 2, "system[], w, n=10000, whole=False", "w, H", r_dfreqresp, NULL, "Discrete-time LTI frequency response of a (num, den, dt) system at the given frequencies (scipy.signal.dfreqresp)."),
    ROUTINE("signal.czt_points", 1, "m, w=None, a=1", "out", r_czt_points, NULL, "Points at which the chirp z-transform is sampled, default equally spaced on the unit circle (scipy.signal.czt_points)."),
    ROUTINE("signal.czt", 1, "x, m=None, w=None, a=1", "out", r_czt, NULL, "Chirp z-transform: frequency response around a spiral in the Z plane (scipy.signal.czt)."),
    ROUTINE("signal.zoom_fft", 1, "x, fn, m=None, fs=2, endpoint=False", "out", r_zoom_fft, NULL, "DFT of x only for frequencies in band fn (scipy.signal.zoom_fft)."),
    ROUTINE("signal.peak_prominences", 3, "x, peaks, wlen=-1", "prominences, left_bases, right_bases", r_peak_prominences, NULL, "Prominence and base indices of each peak in a signal (scipy.signal.peak_prominences)."),
    ROUTINE("signal.peak_widths", 4, "x, peaks, rel_height=0.5, prominence_data=None, wlen=None", "widths, width_heights, left_ips, right_ips", r_peak_widths, NULL, "Width of each peak at a relative height of its prominence (scipy.signal.peak_widths)."),
    ROUTINE("signal.resample_poly", 1, "x, up, down, axis=0, window='kaiser', padtype='constant', cval=None", "out", r_resample_poly, NULL, "Polyphase (up/down) resampling of a 1-D signal with the default kaiser FIR (scipy.signal.resample_poly)."),
    ROUTINE("signal.get_window", 1, "window[], Nx, fftbins=True", "out", r_get_window, NULL, "Return a window of length Nx from a name or (name, *params) spec (scipy.signal.get_window)."),
    ROUTINE("signal.besselap", 3, "N, norm='phase'", "z, p, k", r_besselap, NULL, "Analog Bessel filter prototype (z, p, k); norm 'phase' (default) or 'delay' (scipy.signal.besselap)."),
    ROUTINE("signal.ellipap", 3, "N, rp, rs", "z, p, k", r_ellipap, NULL, "Analog elliptic (Cauer) filter prototype (z, p, k) with rp dB passband ripple and rs dB stopband attenuation (scipy.signal.ellipap)."),
    ROUTINE("signal.ellip", 2, "N, rp, rs, Wn, btype='low', analog=False, output='ba', fs=None", "b, a", r_ellip, NULL, "Elliptic (Cauer) IIR filter design, digital lowpass/highpass, output 'ba' (scipy.signal.ellip)."),
    ROUTINE("signal.bessel", 2, "N, Wn, btype='low', analog=False, output='ba', norm='phase', fs=None", "b, a", r_bessel, NULL, "Bessel/Thomson IIR filter design (phase norm), digital lowpass/highpass, output 'ba' (scipy.signal.bessel)."),
};

const fn_table TSR_SCIPY_SIGNAL_TABLE = {DEFS, (int)(sizeof DEFS / sizeof DEFS[0])};
