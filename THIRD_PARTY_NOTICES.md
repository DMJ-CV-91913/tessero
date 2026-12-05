# Third-party code in Tessero

Tessero's own code is under the BSD 3-Clause License (`LICENSE`). The kernel (`csrc/`, copied into `ext/libtessero/` by
`tools/sync-ext.sh`) and the PHP package (`src/`) include the code below, all under permissive licences. The
licence texts ship next to the code (or in `licenses/`); binaries built from this repository must carry this file and
those texts (the release job packs them into `tessero-binaries.tgz` under `lib/licenses/`).

| Component | Version | Licence | Location | Used for |
|---|---|---|---|---|
| SciPy special-function glue: Boost wrappers, cdflib, `_cosine.c`, `wright.cc`, `xsf_wrappers.cpp` (real part), ellint_carlson | SciPy 1.17.1 | BSD-3-Clause (`csrc/third_party/scipy/LICENSE.txt`) | `csrc/third_party/scipy/` | `scipy.special` |
| SciPy QUADPACK (`scipy/integrate/__quadpack.c`) | SciPy 1.17.1 | BSD-3-Clause | `csrc/third_party/scipy/quadpack/` | `scipy.stats` generic moments, entropy, cdf |
| SciPy `brentq` (`scipy/optimize/Zeros/brentq.c`) | SciPy 1.17.1 | BSD-3-Clause | `csrc/third_party/scipy/zeros/` | `scipy.stats` generic ppf |
| SciPy MINPACK (`scipy/optimize/__minpack.c`, C translation of MINPACK by J. J. More, B. S. Garbow and K. E. Hillstrom): `enorm`, `lmpar`, `qrfac`, `qrsolv` unchanged, `lmdif` cut at each function evaluation | SciPy 1.17.1 | BSD-3-Clause (SciPy) and the Minpack Copyright Notice (1999, University of Chicago), both verbatim in the file's header. This product includes software developed by the University of Chicago, as Operator of Argonne National Laboratory. | `csrc/src/scipy_minpack.c` | `scipy.optimize.curve_fit` |
| xsf (SciPy's special-function library) | commit 0d0a593 | BSD-3-Clause (`csrc/third_party/xsf/LICENSE`) | `csrc/third_party/xsf/` | `scipy.special` |
| Boost.Math (the 178 headers used, standalone mode) | commit 5e088ff | Boost Software License 1.0 (`csrc/third_party/boost/LICENSE_1_0.txt`) | `csrc/third_party/boost/` | `scipy.special` (the functions SciPy takes from Boost) |
| NumPy random distributions (`numpy/random/src/distributions/*`) | NumPy 2.4.4 | BSD-3-Clause (`csrc/third_party/numpy/LICENSE.txt`, `csrc/third_party/numpy/random/LICENSE.md`) | `csrc/third_party/numpy/random/` | `numpy.random.Generator` methods, `rvs` of `scipy.stats` distributions |
| FITPACK (P. Dierckx), f2c translation of SciPy's `scipy/interpolate/fitpack/*.f` | SciPy 1.17.1 | BSD-3-Clause, as distributed in SciPy (`csrc/third_party/scipy/LICENSE.txt`); procedure in `csrc/third_party/scipy/fitpack/README.fitpack` | `csrc/third_party/scipy/fitpack/` | `scipy.interpolate` smoothing splines |
| `f2c.h` and the libf2c-style helpers in `fitpack_support.c` | netlib libf2c (`Notice` dated 1997) | f2c permission notice (AT&T, Lucent, Bellcore), verbatim in `csrc/third_party/scipy/fitpack/LICENSE.f2c` (file `Notice` of https://www.netlib.org/f2c/libf2c.zip) | `csrc/third_party/scipy/fitpack/` | runtime support for the translated FITPACK |
| Joe & Kuo Sobol' direction numbers (`new-joe-kuo-6.21201`) | 2008 table | BSD-3-Clause-style licence of F. Y. Kuo and S. Joe (`licenses/LICENSE.joe-kuo-sobol.txt`, from https://web.maths.unsw.edu.au/~fkuo/sobol/licence) | `src/Stats/Qmc/Sobol.php` | `scipy.stats.qmc.Sobol`, `scipy.stats.sobol_indices` |
| MT19937 Mersenne Twister (M. Matsumoto, T. Nishimura) as distributed in NumPy (`numpy/random/src/mt19937`) | NumPy 2.4.4 | BSD-3-Clause (Matsumoto and Nishimura) and MIT (J.-S. Roy, R. J. Wagner, M. Jonsson, I. Wada) (`licenses/LICENSE.mt19937.md`) | `src/Random/MT19937.php` | the legacy `numpy.random.RandomState` stream, `scipy.stats.multiscale_graphcorr` |

## Libraries linked at build or run time (not vendored)

These are not part of this repository and are not shipped in `tessero-binaries.tgz`; they come from the
operating system's package manager (or, for the FFI package's optional BLAS, from a SciPy wheel).

| Library | Licence | How it is used |
|---|---|---|
| LAPACKE and LAPACK (Reference LAPACK) | BSD-3-Clause | `libtessero.so` (Linux) links `liblapacke.so.3` and `libblas.so.3` dynamically (`csrc/Makefile`, `LAPACK`); the extension does the same |
| OpenBLAS | BSD-3-Clause | provides BLAS/LAPACK behind those sonames on most distributions; `src/Native/Blas.php` may also load `libopenblas.so.0` or SciPy's bundled `libscipy_openblas` at run time |
| libgomp (GCC OpenMP runtime) | GPL-3.0-or-later WITH GCC-exception-3.1 | linked dynamically when built with OpenMP (the default on Linux) |
| libstdc++ and libgcc (GCC runtime) | GPL-3.0-or-later WITH GCC-exception-3.1 | linked statically into `libtessero` (`-static-libstdc++ -static-libgcc`; `-static-libgcc` on Windows). The GCC Runtime Library Exception permits distributing the resulting binary under Tessero's licence because it is produced by GCC, an eligible compilation process |

Code written for Tessero that follows SciPy's or NumPy's Python/Cython code line by line (and therefore is a
derived work under their BSD-3-Clause licence) says so in its header: `csrc/third_party/scipy/cython_ports.hpp`
(the Cython inline functions behind `scipy.special` ufuncs), `csrc/cxx/stats_dist.*` and `csrc/cxx/dist_*.cpp`
(`rv_continuous`/`rv_discrete` and the distributions of `scipy/stats/_continuous_distns.py`,
`_discrete_distns.py`, `_levy_stable`), `csrc/cxx/stats_fn_*.cpp` (the `scipy.stats` functions),
`csrc/src/np_*.c` (NumPy functions and `Generator` methods).

## Local modifications

Every change to vendored code is marked in the source with `Tessero` (`grep -rn "Tessero" csrc/third_party`).

**Build glue (no change in results).**

- `numpy/include/numpy/npy_shim.h` (new) replaces `Python.h`, `npy_common.h` and `npy_math.h` for the random
  distributions; `numpy/random/distributions.h` includes it.
- `scipy/sf_error.h` (new) stands in for SciPy's error reporting, which raises Python warnings: errors are not
  reported (Tessero returns the same values SciPy returns with warnings ignored).
- `scipy/boost_special_functions.h`: no Python API; Boost evaluation errors return the value SciPy returns.
- `scipy/quadpack/quadpack.h` (new): the prototypes of `__quadpack.h` without the Python glue.
- `scipy/wright.cc`: the unused `Python.h` include removed. `scipy/gen_harmonic.h`: `<cinttypes>` added.
- `scipy/xsf_wrappers.h` (new): the subset of `xsf_wrappers.h` that `_cosine.c` needs.
- Boost's `throw_on_error` handlers format the offending value with `std::stringstream` before throwing;
  `csrc/cxx/boost_error_format.hpp` (Tessero's, included before any Boost header) specialises
  `boost::math::policies::detail::prec_format` for the floating-point and integer types to format with `snprintf`.
  The message text is byte-identical (same precision, same `%g` conversion), the exceptions and SciPy's catch
  blocks are unchanged, and no iostream/locale code runs on an error path (under Valgrind it crashed in the
  statically linked libstdc++).

**Changes on inputs where SciPy's own code is undefined or never finishes.** Outside those inputs the results
are unchanged; the parity fixtures verify that.

- `xsf/xsf/specfun/specfun.h`, spheroidal wave functions (`aswfa`, `cbk`, `qstar`, `rmn1`, `rmn2l`, `rmn2so`,
  `rmn2sp`, `rswfp`, `rswfo`, `segv`): the fixed work arrays (100 to 300 elements) are sized for the loop bounds
  (`TSR_SPH_BUF`); the originals overrun them for large `c` (heap corruption in SciPy). Define
  `TSR_XSF_ORIGINAL_BUFFERS` for the original sizes (used by `tools/parity/ub_scan.py` under AddressSanitizer).
  The registry additionally returns NaN for |m|, |n| > 1000 or finite |c| > 1000 (`guard:` in
  `spec/special.yaml`).
- `xsf/xsf/specfun/specfun.h`, `qstar`: for m = 0 the original reads `ap[-1]`; Tessero returns NaN.
- `xsf/xsf/specfun/specfun.h`, `jynbh` and `jyndd`: `k * k` and `n * n` are formed in `int` and overflow once
  they pass 46340 (orders n above about 46000, reached from the `jn_zeros` family through `jyzo`; standalone fuzz
  driver, CI). Tessero computes them with `tsr_wrap_mul`, the wrapped value SciPy's x86-64 builds produce: defined,
  and the results are unchanged.
- `xsf/xsf/faddeeva.h`, `w_im_y100` and `erfcx_y100`: for a NaN argument the originals reach their final return
  through `(int)NaN`, which is undefined behaviour (UBSan, nightly fuzzing); Tessero takes that return directly
  (NaN, and 1.0 for `erfcx_y100`), the value x86-64 already produced.
- `xsf/xsf/specfun/specfun.h`, the spheroidal work arrays (`cbk`, `rmn2l`, `rmn2so`, `rmn2sp`, `rswfp`, `rswfo`,
  `segv`, ...): every buffer is value-initialised (`new T[n]()`, and `calloc(1, size)` for the `malloc(size)` of
  `sphd_wave.h` and `par_cyl.h`, with the original size expression). The originals leave some uninitialised, and
  for a few inputs a result then depends on whatever the allocator hands back (found in `obl_rad2_cv(10, 50,
  -1.5, -2.5, 2.5)`: -inf, or NaN under `MALLOC_PERTURB_=165`). With zero-filled buffers Tessero's result is
  deterministic; rows where SciPy's own result depends on the garbage are undefined in the fixtures
  (`docs/project/reference-deviations.md`).
- `xsf/xsf/cephes/hyp2f1.h`: when |c| ≥ 2^53, `c + aid == c` and the recurrence on c calls `hyp2f1` with the same
  arguments forever (SciPy overflows the stack and crashes); Tessero returns NaN on exactly that path.
- `boost/math/special_functions/hypergeometric_1F1.hpp`: for |b| ≥ 2^52 (and b = −∞) every `float_next(b)` step is
  still a negative integer, so the recursion never ends (SciPy crashes); Tessero returns NaN on exactly that path.
- `boost/math/special_functions/hypergeometric_1F1.hpp`, the final rescaling by e^log_scaling: for x = +inf the inner
  evaluation can return log_scaling near 2^63, and the loops that remove it 707 at a time ran about 10^16 times
  (SciPy hangs, e.g. `hyp1f1(0.5, 1.5, inf)`). Tessero computes their step count and stops multiplying once the
  result is inf, NaN or 0, which no further step changes: bit for bit the original loops' result, in a few steps.
- `boost/math/distributions/hypergeometric.hpp` (`check_x` and `range`) and
  `boost/math/distributions/detail/hypergeometric_cdf.hpp`: the lower limit of the support is computed as
  `(int64)(n + r) - (int64)N`, which is signed overflow once the counts exceed INT64_MAX -- reachable from
  `stats.fisher_exact` when wrapped int64 margins land in a valid-looking range (UBSan at `hypergeometric.hpp:71`).
  The subtraction is done in uint64 instead, where wrapping is defined and produces the same bits x86-64 builds
  already produced, so no result changes.
- `boost/math/distributions/detail/hypergeometric_cdf.hpp`: the CDF and SF advance one support point per term, and
  the parameters that reach them can be wrapped int64 margins whose support is about 1e18 wide (`stats.fisher_exact`
  over a table of huge cells; SciPy's own ufunc has the same shape). The sum stops after 2^24 terms and returns NaN,
  so the call returns instead of running for hours.
- `boost/math/distributions/detail/hypergeometric_pdf.hpp` (`hypergeometric_pdf_lanczos_imp`, populations above
  104729): the loop that folds the largest exponent into the second largest subtracts one multiple per step, about
  N steps when a count is small (5 s for N = 1e9; endless for wrapped int64 margins, where the subtraction stops
  changing a double). The first 2^20 steps are unchanged, so every input that finished within them gives the same
  bits. Past that, a run of q steps on one pair is taken at once by the same identity (`fmod` for the exponent,
  `pow(b0, q)` for the base, the e-factors folded into the bases first so their int counters cannot overflow). A run
  longer than 2^42 steps returns NaN: b0's rounding raised to that power is a relative error above 2^-10, so the
  double-precision result would carry no correct digit. A backstop of 4096 further steps also returns NaN and is not
  reached by the Euclid-like recurrence. Boost's early exit on an underflowing base (a 0) is unchanged.
- `scipy/boost_special_functions.h`, `user_overflow_error`: SciPy sets Python's `OverflowError` and returns 0;
  Tessero records the same message as the call's error, and the registry raises it after the element loop.
- `scipy/cython_ports.hpp`, the `_unsafe` wrappers (`yn`, `kn`, `expn`, `bdtrc`, `bdtri`, `nbdtr*`, `pdtri`,
  `smirnov*`): Cython's `<int>n` of an order outside int (+-inf, |n| >= 2^31) is undefined behaviour in C.
  `tsr_int_cast` returns INT_MIN there, which is what SciPy's x86-64 wheels get from `cvttsd2si`, so the results
  are the x86-64 reference on every compiler and target. `yn` then needs one more step, because cephes negates
  INT_MIN: for those orders Tessero returns SciPy's x86-64 result directly (-inf for 0 <= x < inf, NaN
  otherwise); a gcc-11 build had returned Y_2(x).
- `xsf/xsf/par_cyl.h` (`pbdv`, `pbvv`) sizes its work array from `abs((int)v) + 2`: undefined for |v| >= 2^31,
  and a ~2^64-byte `calloc` for |v| >= 2^31 - 2, which fails, so SciPy returns NaN. The registry returns NaN for
  those orders without calling it (`guard:` in `spec/special.yaml`; `pbdv_seq`/`pbvv_seq` raise for a
  non-finite order, as SciPy's `int(v)` does).
- `scipy/cdflib.c`, `cumtnc` (non-central t, used by `nctdtridf` and `nctdtrinc`): SciPy's forward sum never ends
  when the partial sum stays negative or is NaN. The sum is stopped only when it provably cannot end (the rest of
  the series is bounded by 2(|d| + |e|)/(1 − λ/i) and the partial sum lies below minus that bound), with 10⁹
  terms as a backstop; a thread-local flag (`tsr_cdflib_runaway`) makes the rest of that evaluation return at
  once, and the wrappers in `cython_ports.hpp` return NaN. Marked `capped:` in `spec/special.yaml`; the inputs
  are listed in `tools/parity/crashes-special.json`.
