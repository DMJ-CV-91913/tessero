# Fuzzing

Fuzz targets for the kernel's untrusted-input entry points. Each target is an `LLVMFuzzerTestOneInput`
(`fuzz/fuzz_<name>.c`) that CI builds under clang libFuzzer (`make -C csrc fuzz`) and that builds everywhere
under the standalone ASan+UBSan mutation driver (`make -C csrc fuzz-standalone`, `fuzz/driver.c`). Corpora live
in `fuzz/corpus/<name>/` and are replayed first so a crash in a committed seed is caught deterministically.

## Targets

`FUZZ_TARGETS` (no function registry, built with `-DTSR_NO_REGISTRY`):
`slice npy mmap_plan json npy_write sort`.

`FUZZ_REG_TARGETS` (drive public routines through `tsr_fn_routine`; link the whole kernel, C + C++ + LAPACK):
`einsum hist textio dtype routines abi`.

| target | entry points |
|--------|--------------|
| `npy_write` | `tsr_npy_write_header` + round-trip through `tsr_npy_header` |
| `sort` | `tsr_sort`, `tsr_sort_simd`, `tsr_sort_runs`: identical bytes and the documented order, with tiling past the parallel threshold, DAZ/FTZ and a forced heapsort depth (docs/project/sort-design.md) |
| `einsum` | `np.einsum` (subscripts + 1-3 small operands) |
| `hist` | `np.histogram`, `np.histogram_bin_edges`, `np.histogram2d`, `np.histogramdd` |
| `textio` | `np.loadtxt`, `np.genfromtxt`, `np.fromfile` (content in a private temp file) |
| `dtype` | `.npy` descr parser, `io_dtype`, `np.promote_types`/`can_cast`/`result_type` dtype tables |
| `abi` | the input gate (ADR 0016): malformed `tsr_arg`/`tsr_array`/operand sets sent to random routines and to `tsr_fn_ufunc`/`gufunc`/`random`/`rvs` must be refused; valid ones run on exactly-sized blocks |
| `routines` | every registry routine (slot from the first bytes), fuzzed arg kinds; file-opening routines denied |

`shape_sweep` (`fuzz/shape_sweep.c`, `make -C csrc shape-sweep`) is the deterministic complement of `routines`: every
routine and generalised ufunc called with zero-length axes in the leading, middle and trailing positions ((0),
(0,9), (9,0), (0,9,9), (9,0,9), (9,9,0), an int64 (9,9,0)) and with 0-d / 1-d arrays whose shape past ndim holds junk,
in five argument layouts (all arrays that shape; a valid 9x9 or 9-vector first; that shape first, valid vectors
after; sequence arguments of two such arrays), about 40,000 calls, each in a forked child under ASan + UBSan + leak
checks with a 20 s limit. Any read past a block, leak, crash or hang is one `FAIL` line; `build/shape_sweep NAME
LAYOUT SHAPE` repeats that call in process with the sanitizer's report (`SWEEP_N=n` makes the valid array n x n,
`SWEEP_ONLY=prefix` limits the sweep). It found 29 routines that took lengths from one axis while the data had a
zero-length axis elsewhere (2026-11); each now refuses through `fn_arg_short` (fn.h). `np.meshgrid` with a valid
9x9 `xi` (layout 1) is 9 grids of 9^9 values, 3.5e9 in all (about 28 GB), and outlives the time limit: large work,
not a hang (measured n x n for n = 4..8: n^(n+1) values, 1.6 s at n = 8; every zero-length meshgrid call completes in
under 0.3 s).

The shared harness helpers are in `fuzz/fuzz_common.h`: a byte reader (edge-value doubles: NaN, Inf, huge,
subnormal, size-like), `tsr_arg` builders backed by exact-size heap blocks (so ASan sees overreads), and the
oracle -- every result is well formed, freed once, and `tsr_allocated()` returns to where it started (no leaked
kernel allocation, including on error paths). A 256 MiB `tsr_set_budget` makes size-like arguments fail cleanly.

## Determinism and reproducers

The standalone driver is deterministic: corpus files load in sorted order, mutation comes only from the seeded
generator, so `-seed=N -runs=M` over a fixed corpus replays the same inputs. It prints the seed, replayed-corpus
count, run count, elapsed time and execs/s. `-timeout=SEC` caps a single input; `-artifact_prefix=P` writes the
crashing or timing-out input to `P{crash,timeout}-<run>` before the process dies, and `./fuzz_<t> <file>` replays
exactly that input. CI should pass the same `-seed` it records.

`TSR_FUZZ_ONLY=npoly.,signal.` restricts the `routines` target to routines whose names start with one of the
comma-separated prefixes (slot numbers then index the reduced table, so a saved input replays with the same setting).

`FUZZ_DEFS=-DFUZZ_SKIP_KNOWN` steers the registry targets around the open findings below (`FUZZ_SKIP_KNOWN`
blocks in the harnesses plus `fuzz/known_ubsan.supp`) so a long run keeps exploring past them. The default build
(and CI without `FUZZ_DEFS`) reports them. Each entry is removed once the maintainer's fix lands.

Throughput measured on the shared host (gcc 13, ASan+UBSan, nice -19, 1 thread): `npy_write` ~120k execs/s,
`dtype` ~100k, `einsum`/`hist` 3-15k, `textio` ~6k (temp-file I/O per input), `routines` ~20k.

## Open findings

None. C-O1 (the batch C campaign's csgraph overflow) is fixed in batch D below. Bytes of new findings are hex; run
`printf '<hex>' | xxd -r -p > in && ./fuzzsa_routines -runs=0 in` (default routine table, no `TSR_FUZZ_ONLY`).

The float->int cast class (F11) is closed in the batch A, batch B and batch C files; `fuzz/known_ubsan.supp` keeps it
suppressed under `FUZZ_SKIP_KNOWN` per source file for every other file (it no longer has a blanket
`float-cast-overflow:*`), so a cast in a fixed file is fatal in every run.

The `routines` harness remains productive: these are the classes found so far, not an exhaustive audit of the
registry routines. Most are one systemic gap -- a public routine trusts an argument (a size, an order, a
coefficient-array length, a rank, a NaN/Inf number) without validating it before using it to index or allocate.

## Fixed findings

CI standalone driver, 16 Nov 2026 (vendored `xsf/specfun/specfun.h`). Regression check in `tests/test_main.c`
(`test_bessel_airy_zeros`). The input was not kept (the upload step looked only for libFuzzer's `crash-*`; it now
takes the standalone driver's files too).

| id | routine(s) | was | now |
|----|-----------|-----|-----|
| G-U1 | `special.jn_zeros`, `jnp_zeros`, `yn_zeros`, `ynp_zeros`, `jnyn_zeros` (`jyzo` -> `jyndd` -> `jynbh`) | `k * k` (jynbh) and `n * n` (jyndd) in `int` overflowed past 46340, so orders above about 46000 (UBSan at specfun.h:3492, k = 1426355) | `tsr_wrap_mul`: the wrapped product SciPy's x86-64 builds compute: defined, results unchanged |

CI libFuzzer `routines`, 18 Nov 2026 (main and the v0.4.0 tag, 60 s per target). Regression check in
`tests/test_main.c` (`test_int_edge_offsets_powers`); reproducers `fuzz/corpus/routines/regress_G_U2_*` and
`regress_G_U3_*` (the CI crash inputs).

| id | routine(s) | was | now |
|----|-----------|-----|-----|
| G-U2 | `linalg.trace`, `linalg.diagonal` (offset); `linalg.tensorinv` (ind) | the number was cast to `int` (undefined outside int) and the offset negated: UBSan at `np_linalg.c:1310`, offset = -2147483648 | `fn_arg_i64`; an offset past the matrix on either side is the empty diagonal, as in NumPy; NaN, infinite or out-of-int64 numbers are refused |
| G-U3 | `splinalg.matrix_power`, `linalg.matrix_power` (power) | `p = -p` overflowed at INT64_MIN (UBSan at `scipy_sparse_linalg.c:206`), and a float power outside int64 was cast to it | `fn_arg_i64`, and the magnitude taken as unsigned: any int64 power works (64 squarings at most); NaN, infinite or out-of-int64 floats are refused |
| G-U4 | `special.h1vp`, `h2vp` and every complex Bessel/Hankel order path through vendored `xsf/amos/amos.h` | xsf's `besh` and `besj` bound the order by `d1mach[1]` where AMOS bounds it by `I1MACH(9)`, so an order past INT_MAX reached `(int)fnu` (float-cast-overflow at `amos.h:5900`, order 4e9; reported by the standalone driver, whose sanitizer set includes float-cast-overflow) | `tsr_x86_int` at the 14 order casts: the value SciPy's x86-64 builds compute (INT_MIN), so defined and unchanged; reproducer `regress_G_U4_*` |

CI libFuzzer `routines`, 27 Nov 2026 (scheduled nightly at `65ee8f32`, 30 min, `FUZZ_SKIP_KNOWN`). Both findings sit
on one input path: UBSan stops at the first report, so G-U5 hid G-U6. Reproducer
`fuzz/corpus/routines/G-U5-fisher-exact-margins-overflow` (the CI crash input, sha1 `11ca25f5...`), replayed by every
`routines` run.

| id | routine(s) | was | now |
|----|-----------|-----|-----|
| G-U5 | `stats.fisher_exact` (`cxx/stats_fn_tests.cpp`, `f_fisher_exact`) | the int64 margins and products overflowed: `c00 + c10`, `(n + 1) * (n1 + 1)` (UBSan at `stats_fn_tests.cpp:1193`, `5993497313227843585 * 5993497313227843585`) | every int64 `+` and `*` goes through wrapping helpers, which is what numpy's int64 scalar arithmetic does: the value is unchanged and the UB is gone |
| G-U6 | `stats.fisher_exact` -> vendored `boost/math/distributions/hypergeometric.hpp` (`check_x`, `range`) and `detail/hypergeometric_cdf.hpp` | counts past INT64_MAX made `(int64)(n + r) - (int64)N` signed overflow (UBSan at `hypergeometric.hpp:71`, `-6459749447253864448 - 9176464918103217152`) | the subtraction is done in uint64, where wrapping is defined and gives the bits x86-64 builds already produced: results unchanged (Tessera local modification, `THIRD_PARTY_NOTICES.md`) |

PR #57 CI follow-up (`np_shape.c`, `np_linalg.c`, `cxx/special_complex.inc`). Regression checks in `tests/test_main.c`;
reproducers `fuzz/corpus/routines/regress_*` (default table, CI seed 1).

| id | routine(s) | was | now |
|----|-----------|-----|-----|
| E-1 | `np.roll` | a scalar shift with `axis=()` read `axes[0]` uninitialised and indexed `tot[]` with it (`np_shape.c:687`) | the shift broadcasts against the axes as in NumPy: zero axes, nothing rolls (a copy) |
| E-2 | `slinalg.invhilbert` | O(n^3) work (three O(n) binomials per entry) with no bound: a CI timeout | n above 700 refused (about 2^30 multiplies); entries overflow to inf near n = 270 anyway |
| E-3 | `special.sph_harm_y`, `special.lambertw` | orders and the branch index cast to int unchecked; xsf negated m = INT_MIN and its int recurrence overflowed beyond n = 645 | orders beyond +-645, NaN or infinite give NaN; a NaN or huge `k` is refused |
| E-4 | `linalg.eigvals`, `eig` and every `dgeev` / `dgees` caller (16 sites: Schur, roots, polynomial roots, signal, sparse `eigs`) | a NaN or infinite matrix reached the system LAPACKE, which corrupted the caller's heap on its NaN-check path before returning -5 (libFuzzer on main; ASan bad-free at `np_linalg.c:726`) | the matrix is checked with `fn_all_finite` first and LAPACKE is not called; the routine reports the same failure as before |
| E-5 | `sparse.diags` (and every diagonal builder: `eye`, `identity`, `spdiags`) | a huge offset inferred a 2^30-row shape and the CSR builder scanned every row for a single entry: a CI timeout (libFuzzer on main, `scipy_sparse.c:301`) | only the rows a diagonal crosses are scanned (empty rows still fill indptr), and a shape whose indptr cannot fit the budget or the machine is refused first |

Scheduled nightly `fuzz routines`, 1 Dec 2026 (`af209735`, 30 min, `FUZZ_SKIP_KNOWN`). A per-input timeout, no crash
and no artifact (the upload glob covers `crash-*` only). Regression check in `tests/test_main.c`
(`test_fisher_exact_margin_bound`); the input is not kept, because a timeout artifact was never uploaded.

| id | routine(s) | was | now |
|----|-----------|-----|-----|
| E-6 | `stats.fisher_exact` -> vendored `boost/math/distributions/detail/hypergeometric_cdf.hpp` | the CDF and SF advance one support point per term, and wrapped int64 margins can describe a support about 1e18 wide: `[[2e18, 2e18], [2e18, 2e18]]` ran 27 s, past the 25 s per-input cap | the sum stops after 2^24 terms and reports NaN past it, so the call returns in milliseconds (Tessera local modification, `THIRD_PARTY_NOTICES.md`) |

Scheduled nightly `fuzz routines`, 4 Dec 2026 (`6cd36607`), and the push CI `fuzz (libFuzzer, 60 s)`, 4 Dec 2026
(`5cd35324`). Regression checks in `tests/test_main.c` (`test_binned_dd_no_dims`, `test_fisher_exact_pmf_runs`);
reproducers `fuzz/corpus/routines/regress_E7_*` and `regress_E8_*` (default table, `FUZZ_SKIP_KNOWN`; each fails on
the unpatched tree and replays clean). Neither is the `np_shape.c:2588` signed overflow noted on 26 Nov.

| id | routine(s) | was | now |
|----|-----------|-----|-----|
| E-7 | `stats.binned_statistic_dd` | a sample of shape `(N, 0)` has no dimensions, and the routine read the first row of an empty list of bin edges (UBSan reference binding to null, `cxx/stats_fn_corr.cpp:1930`) | refused before any per-dimension read, with SciPy's message (`object of too small depth for desired array`, or the empty-reduction message when `N` is 0 and `range` is not given) |
| E-8 | `stats.fisher_exact` -> vendored `boost/math/distributions/detail/hypergeometric_pdf.hpp` | the pmf's exponent loop subtracts one multiple per step, about N steps for a population N and a small count: a wrapped-margin table timed out at 26 s, `[[1, 1e9], [1, 1]]` takes 5 s | after 2^20 unchanged steps a run is taken at once by the same identity (`fmod`, `pow`), so the call returns in milliseconds with a value as accurate as before, or NaN for a run past 2^42 steps, where double precision cannot carry it (Tessera local modification, `THIRD_PARTY_NOTICES.md`) |

Scheduled nightly `fuzz routines`, 5 Dec 2026 (`4cc53849`). Regression check in `tests/test_main.c` (geomspace /
logspace of an empty start with `num` = 2^58, in a child under an alarm on POSIX); reproducer
`fuzz/corpus/routines/regress_E9_*` (the CI input; default table, `FUZZ_SKIP_KNOWN`).

| id | routine(s) | was | now |
|----|-----------|-----|-----|
| E-9 | `np.geomspace`, `np.logspace` (`np_numeric.c` `linspace_core`) | an empty `start` / `stop` with `num` from a 0-d integer array (about 2^31) gives an empty `(num, 0)` result, but the core looped `num` times over the empty row: libFuzzer timeout after 25 s | an empty broadcast tail skips the loop, so the call returns at once with the same empty result |

Scheduled nightly `fuzz routines`, 7 Dec 2026 (`384f939c`). Regression checks in `tests/test_main.c` (mismatched Q / R
for all three routines, `p` = INT64_MAX, `k` = 1e300, `p` = NaN); reproducer `fuzz/corpus/routines/regress_E10_*`
(the CI input; default table, `FUZZ_SKIP_KNOWN`).

| id | routine(s) | was | now |
|----|-----------|-----|-----|
| E-10 | `slinalg.qr_delete`, `qr_insert`, `qr_update` (`np_linalg.c` `sl_qr_reconstruct`, `sl_arg_int`) | A = Q R was rebuilt reading R as `Q.shape[1]` rows without checking `R.shape[0]`: an R with fewer rows was read past its end (ASan heap-buffer-overflow at `sl_qr_reconstruct`); a NaN or out-of-range double `k` / `p` was cast to int64 unchecked (UBSan), `qr_delete` ignored a failed `p` conversion, and its `k + p` bound could overflow | R must have as many rows as Q has columns (SciPy refuses the mismatch too); `k` / `p` that are NaN or outside int64 are refused; the bound is checked without the sum. Valid inputs take the same path with the same arithmetic |

Scheduled nightly `fuzz routines`, 23 to 25 Dec 2026 (`8d0bfd5e`). Regression checks in `tests/test_main.c` (SciPy's
values for shapes that broadcast from either side, along both axes, with even and two-point lengths and in 3-D; shapes
that do not broadcast refused); reproducer `fuzz/corpus/routines/regress_E15_*` (the CI input; default table,
`FUZZ_SKIP_KNOWN`).

| id | routine(s) | was | now |
|----|-----------|-----|-----|
| E-15 | `np.simpson` (`np_numeric.c` `r_simpson`) | an n-D `x` was checked only along `axis` and then read with `y`'s shape: shorter in another dimension, it was read past its end (ASan heap-buffer-overflow in `rd_f64`); longer, its extra rows were ignored | `x` and `y` broadcast off the axis as in SciPy, and shapes that do not broadcast are refused. A 1-D `x`, or an `x` of `y`'s shape, takes the same path with the same arithmetic |

Scheduled nightly `fuzz routines`, 21 and 22 Dec 2026 (`8d0bfd5e`): two libFuzzer timeouts. Regression checks in
`tests/test_main.c` (in a child under an alarm); reproducers `fuzz/corpus/routines/regress_E16_*` and `regress_E17_*`
(the CI inputs).

| id | routine(s) | was | now |
|----|-----------|-----|-----|
| E-16 | `cluster.kmeans` (`scipy_cluster.c` `r_kmeans`) | the loop ends when the mean distortion changes by at most `thresh`: never for a negative `thresh` (the CI input), nor when rounding makes the code book alternate (values that differ only in their last digits). SciPy's loop is the same | it also ends one pass after an earlier code book comes back, when later passes can only repeat. Unchanged wherever it returned before |
| E-17 | `stats.poisson_means_test` (`cxx/stats_fn_tests2.cpp`) | every pair of the two ranges of counts was visited: 1.8e11 pairs for the CI input (4e9 events), and a range past 2^53 never ended | above 2^24 pairs each second count takes its share from running sums over the first (the statistic grows with it); a range of more than 2^21 counts is a `MemoryError`, as the pair matrix is in SciPy. Up to 2^24 pairs the path and its arithmetic are the same |

Scheduled nightly `fuzz routines`, 30 Dec 2026 (`d7137218`): a UBSan float-cast-overflow in `np.round`. Regression
check in `tests/test_main.c`; reproducer `fuzz/corpus/routines/regress_E18_*` (the CI input).

| id | routine(s) | was | now |
|----|-----------|-----|-----|
| E-18 | `np.round` / `np.around` (`np_numeric.c` `r_round`) | a `uint8` array with `decimals` below -308: `10**|decimals|` is `inf`, so `rint(x / inf) * inf` is NaN, and the cast to `uint8` was undefined (UBSan float-cast-overflow; the CI input was a 0-d `uint8` 0 with `decimals = -4097`) | when `10**|decimals|` is not finite every value is 0, as the `int32` and `int64` branches do; NumPy returns the same zeros |

Batch D (`scipy_csgraph.c`, `np_linalg.c`, `cxx/dist_disc.cpp`, vendored `xsf/specfun/specfun.h`). Regression checks in
`tests/test_main.c` (`test_fuzz_batch_d`); reproducers `fuzz/corpus/routines/D-*` (default table; each fails on the
unpatched tree and replays clean). `scipy_csgraph.c` is off the `float-cast-overflow` suppression list.

| id | routine(s) | was | now |
|----|-----------|-----|-----|
| C-O1 | `csgraph.depth_first_order`, `breadth_first_order`, `breadth_first_tree`, `depth_first_tree` | `i_start` neither range-checked nor converted safely: `vis[start]` stored past the one-byte-per-node block (heap overflow at :215, and at :272 in `csg_bfs_pred` from CI libFuzzer) | `i_start` is a Python int in `[0, n)` (`fn_arg_i64`), else refused |
| D-N1 | `csgraph.min_weight_full_bipartite_matching` | NaN/inf weights broke the potentials (no column chosen, `j1 = -1`), and the unmatched `p[j] = 0` wrote the result at index -1; an infeasible graph returned a matching through missing edges | finite weights below the no-edge cost required; "no full matching exists" (SciPy's ValueError) when none exists |
| D-N2 | `csgraph.csgraph_to_dense` | `indptr` values indexed `data`/`indices` unchecked; `n_nodes * n_nodes` could overflow | `indptr` must start at 0, never decrease and stay within the data (a valid CSR); `n_nodes` bounded |
| D-N3 | `csgraph.construct_dist_matrix`, `reconstruct_path` | predecessors not matching the graph's shape were read past their end | shape checked against the graph |
| D-N4 | `csgraph.maximum_flow`, `yen` | node indices, capacities and `K` cast from doubles unchecked (NaN/huge) | checked conversions; capacities must be integers (SciPy) |
| D-T1 | `slinalg.invpascal` | O(n^4) symmetric / O(n^3) triangular work (`sl_binom` per entry, O(k) each): CI standalone fuzz (seed 1) timed out | one binomial row per k with `sl_binom`'s exact arithmetic (bit-identical), O(n^2) / O(n^3); symmetric refused above n = 1860 (2^30 multiply-adds) |
| D-U1 | `stats.nchypergeom_wallenius` (BiasedUrn recursion and table method) | pointers `p1`/`p2` stepped below the start of the buffer (UB) | integer offsets into the buffer: same elements, same order, bit-identical |
| D-U2 | `special.hyperu` (`chgubi`), `special.pro_rad*`/`obl_rad*` (`rmn1`, `rmn2l`) | `(int)` of a non-finite value then int arithmetic that overflowed (`15 - INT_MIN`, `2 * (INT_MIN + 25)`) | vendored helpers (Tessera local modification) give x86-64's cvttsd2si result and two's-complement wrapping explicitly: defined, and bit-identical to SciPy's fixtures |

Batch C (`scipy_interpolate.c`, `scipy_cluster_hier.c`). Regression checks in `tests/test_main.c`
(`test_fuzz_batch_c`); reproducers committed as `fuzz/corpus/routines/A-N*` and `C-N*` (default table) and
replaying clean. Integer arguments in both files go through `fn_arg_i64` (a float is SciPy's TypeError; NaN, the
infinities and out-of-range values never reach a cast), so both files are off the `float-cast-overflow` suppression
list. Every routine that takes a linkage matrix validates it with SciPy's `_is_valid_linkage` checks first.

| id | routine(s) | was | now (as SciPy) |
|----|-----------|-----|----------------|
| A-N1 | `interpolate.splantider` (and `splder`) | `(t, c, k)` sizes unchecked: the cumulative pass read `c` past its end (one recorded input also reached freed memory) | sizes checked against `len(t) - k - 1`; negative `n` is the other direction (SciPy); order 0 returns the input; repeated internal knots raise SciPy's "not differentiable" error; `n * len(t)` above 2^28 refused |
| A-N2 | `hierarchy.fcluster` (and every routine that reads a linkage matrix: cophenet, correspond, cut_tree, inconsistent, is_monotonic, leaders, leaves_list, maxdists, num_obs_linkage, optimal_leaf_ordering, to_mlab_linkage, ...) | child ids taken from Z unchecked: `incon_collect` recursed through out-of-range or repeated ids, read past Z and its scratch buffer, and recursed once per level | SciPy's linkage refusals ("contains negative indices", "uses non-singleton cluster before it is formed", "uses the same cluster more than once", ...), plus finite ids; the depth walk is iterative and bounded by m |
| C-N1 | `interpolate.BPoly` | `x` shorter than `c.shape[1] + 1` read past its end (`pp_interval`, `x[i+1]`); `m = 0` indexed `x[-1]` | SciPy's `_PPolyBase` checks: 1-D `x`, at least 2 breakpoints, `c.shape[1] == len(x) - 1`, monotonic `x` |
| C-N2 | `interpolate.BPoly` | an empty first axis of `c` wrote `binom[0]` into a 0-byte block | "polynomial must be at least of order 0" |
| C-N1 (same class) | `interpolate.PPoly` | the same unchecked `x` and `c` shapes | the same checks |
| C-N3 | `hierarchy.cophenet` (any routine on a one-row Z) | a one-row Z joining a leaf with itself wrote the result at index -1 | "Linkage 'Z' uses the same cluster more than once." (SciPy leaves a one-row Z unchecked) |

Batch B (`np_polynomial.c`, `np_poly.c`, `scipy_signal.c`). Each reproducer is committed as a `routines` corpus file
(`fuzz/corpus/routines/<id>-*`) and now replays clean; its `FUZZ_SKIP_KNOWN` entry is gone. The systemic
float->int cast of numeric arguments (F11's class) is closed in these three files: `scipy_signal.c` converts every
integer argument through `sig_i64` / `sig_i32` (NaN, the infinities and out-of-range values become a sentinel below
every lower bound the routines check) and bounds sizes taken from arguments with `sig_alloc_ok` before they reach an
allocation; the polynomial modules check orders and degrees with `npoly_int` (an integer, NumPy's TypeError
otherwise). `fuzz/known_ubsan.supp` keeps its `float-cast-overflow:*` line for the files of the class that are still
open; the batch B campaigns ran with a suppression list that leaves these three files out, so a cast there is fatal.

| id | routine(s) | was | now |
|----|-----------|-----|-----|
| F16 F17 F19 F25 F28 F29 F32 | `npoly.*` (chebint, chebmulx, lag2poly, chebdiv, chebmul, hermeint, herm2poly, ...) | an empty coefficient series, a NaN / huge order or degree, mismatched 2-D/3-D points indexed or sized buffers out of bounds | NumPy's errors ("Coefficient array is empty", IndexError, "... must be an integer"); orders whose quadratic work or memory is out of reach are refused |
| F12 F14 F22 F37 | `signal.lp2bp_zpk` / `lp2hp_zpk` / `lp2bs_zpk` / `bilinear_zpk` (and `lp2lp_zpk`) | more zeros than poles: negative degree, complex stores past the zero buffer | SciPy's "Improper transfer function. Must have at least as many poles as zeros." |
| F30 | `signal.zpk2sos` | N-d root arrays walked with the first stride only | read in C order through every stride (`read_carr`); unpairable roots refused |
| F21 | `signal.lp2lp` (and lp2hp/lp2bp/lp2bs, normalize, tf2zpk, tf2sos, freqs, bode, group_delay, freqz) | an empty `b` or `a` read `a[0]` / sized `calloc(-1)` | refused |
| F35 | `signal.iirdesign` | `wp`/`ws` read as raw doubles at `data[0]` | read through dtype and strides; SciPy's one-or-two-elements, same-shape rule |
| F38 | `signal.dbode` | a 0-d or empty `num`/`den` indexed `shape[0] - 1` | refused |
| F39 | `signal.welch`, `csd`, `coherence`, `spectrogram`, `stft` | a negative / NaN `nperseg` reached `calloc` | SciPy's segment checks (`nperseg` >= 1, `noverlap` < `nperseg`, `nfft` >= `nperseg`) and a size bound |
| F26 | `signal.peak_widths`, `peak_prominences` | a peak index outside `x` dereferenced | SciPy's "peak ... is not a valid index for `x`"; `rel_height` < 0 refused |
| F3  | `signal.stft` | the input copy (a `tsr_alloc` block) released with `free()`: 64 bytes leaked per call | released with `fn_free_doubles` |
| F24 | `windows.tukey` | the alpha >= 1 (Hann) leak, already fixed by the bugfix stream; the reproducer is the same path | committed as corpus; NaN `alpha` and a NaN / huge `M` now refused |
| F27 | `windows.chebwin` | O(M^2) direct cosine sum (minutes at M = 65536) | the FFT form SciPy uses above M = 4096 (the direct sum, unchanged, below) |
| F11 (part) | `signal.firwin_2d` | NaN `hsize` cast to int64 | checked conversion and a size bound |

Found by the batch B campaigns themselves (`TSR_FUZZ_ONLY` restricted to these modules, no skip entries), fixed in
the same change and committed as `fuzz/corpus/routines/N*` (slot bytes rewritten to the default table):

| id | routine | was | now |
|----|---------|-----|-----|
| N1  | `signal.cspline1d` (and `symiirorder1`) | an empty signal wrote `out[-1]` | empty result / SciPy's "did not converge" |
| N2  | `signal.symiirorder2` | fewer than two samples read `x[1]` | SciPy's "did not converge" |
| N3  | `signal.envelope` | `n_out` > len(z) read the spectrum past its end | zero-padded as `irfft(Z, n=n_out)`; band and `n_out` checks |
| N4  | `signal.findfreqs` | a 1-slot pole buffer leaked when there were no poles (LeakSanitizer at exit: no input saved, so a C test only) | released |
| N5  | `windows.taylor` | `nbar` cast unchecked (9.3e18); quadratic work | checked; work bound |
| N6  | `signal.medfilt` / `medfilt2d` | kernel sizes cast unchecked, `prod(kernel)` bytes allocated | checked; the zero-padded box is never materialised |
| N7  | `signal.remez` | band edges outside [0, fs/2] sized the grid; a one-point grid overflowed the candidate list | edges validated; list sized for both endpoints |
| N8  | `signal.find_peaks` | a uint8/bool condition array read 8 bytes per element | read by dtype |
| N9  | `windows.dpss` | M = 4096 ran a full O(M^3) eigensolve past the timeout | only the Kmax eigenpairs above 1024 points |
| N10 | `signal.filtfilt` / `lfilter_zi` | an empty `b` or `a` indexed `b[0]` | refused |
| N11 | `signal.convolve` | an empty `v` in 'same' mode read past the result | SciPy's "v cannot be empty" |
| N12 | `signal.correlate` (N-d convolve/correlate) | an empty `in2` in 'same' mode read past the result | SciPy's "second array argument cannot be empty" |
| N13 | `windows.dpss` | M = 4096 with Kmax = 4096 ran inverse iteration for every vector past the timeout | refused above Kmax * M^2 = 2^32 (M > 1024) |

Batch A (`np_numeric.c`, `np_io.c`, `np_sets.c`, `scipy_ndimage.c`, `scipy_sparse.c`, `scipy_fft.c`,
`spatial_distance.c`, `mmap.c`, `stats_fn_desc.cpp`, `stats_fn_tests.cpp`). Regression checks in
`tests/test_main.c` (`test_fuzz_batch_a`); reproducers committed as `fuzz/corpus/<target>/regress_F*` (crafted
anew where the recorded input no longer reached the bug with the current harness) and replaying clean; their
`FUZZ_SKIP_KNOWN` blocks (incl. the special.* integer clamp and the ndimage 0-d skip) and suppressions are gone.
Integer-valued arguments go through the checked conversions in `src/fn.h` (`fn_arg_i64` with an error,
`fn_dbl_i64` / `fn_num_i64` where the caller range-checks): no float->int cast of an unchecked double remains in
these files.

| id | routine(s) | was | status: behaviour now (as SciPy / NumPy) | corpus |
|----|-----------|-----|------------------------------------------|--------|
| F1  | `np.fromfile` text, integer dtype | NaN/huge value cast to the integer type | fixed: integers parsed as integers (`300` -> 44 in uint8), `2.7` / `nan` raise "could not be read to its end due to unmatched data" | textio/regress_F1_fromfile_int_nan |
| F2  | `special.ellip_harm` / `_2` / `ellip_normal` | `p < 1` indexed `z[-1]` | fixed: NaN unless `n >= 0` and `1 <= p <= 2n+1` | routines/regress_F2_* |
| F4  | `tsr_npy_write_header` | wrote headers the reader refuses | fixed: refuses (TSR_ESHAPE) a dimension >= 9223372036854775800 or a byte count beyond int64; the npy_write oracle now requires every written header to parse | npy_write/regress_F4_int64max_dim |
| F5  | `np.einsum` | a 0-length label bound to a longer axis read out of bounds | fixed: sizes 0 and n (n != 1) are a broadcast error; 0 against 1 gives 0 | einsum/regress_F5_zero_axis |
| F6  | `np.loadtxt` / `np.genfromtxt` | `memcpy` from NULL for an empty file | fixed: no copy of 0 values | textio/regress_F6_genfromtxt_empty |
| F7  | `np.histogram` / `_bin_edges` | `(bins+1)*8` wrapped | fixed: "array is too big" | hist/regress_F7_bins_overflow |
| F8  | `np.einsum` | non-contiguous dots misparsed (`olab` unset); a short output `.` read past the string | fixed: NumPy's "'.' that is not part of an ellipsis" error | einsum/regress_F8_* |
| F9  | `np.histogram` estimator bins | `ceil((last-first)/width)` cast unchecked | fixed: NaN / infinity raise as `int()` does, beyond int64 "array is too big" | hist/regress_F9_estimator_quotient |
| F10 | `np.fromfile` | offset/count NaN cast; `size - offset` overflow | fixed: integral offset/count required, negative offset "Invalid argument", past the end "negative dimensions are not allowed" | textio/regress_F10_* |
| F11 (part) | `ndimage.find_objects` | NaN label cast to int64 | fixed: NaN / out-of-range labels are background; max_label bounded | routines/regress_F11_find_objects_nan |
| F13 | `stats.boxcox_normplot` / `yeojohnson_normplot` / `probplot` | empty sample offset a NULL pointer | fixed: empty results (`probplot`: r = 0.0); `N` integral and >= 0, `lb > la`, positive data for Box-Cox | routines/regress_F13_* |
| F15 | `ndimage` rank/morphology filters | 0-d input indexed `stride[-1]` | fixed: a 0-d input is one element (filters return it, morphological_laplace 0); window volume and origin checked | routines/regress_F15_* |
| F18 | `stats.ecdf` | a NaN never advanced the tie loop (minutes) | fixed: 1-D only, NaN refused | routines/regress_F18_ecdf |
| F20 | `special.pbvv_seq` / `pbdv_seq` | one recurrence per order (quadratic); `(int)v` of NaN/1e300 | fixed: one xsf recurrence as SciPy's `_specfun` call; NaN / infinity / too large refused | routines/regress_F20_* |
| F23 | `special.mathieu_odd_coef` / `_even_coef` | an order ~1e18 indexed `fc[256]` | fixed: at most 251 coefficients, `m` integral and in int range, NaN/inf predictor raises | routines/regress_F23_mathieu_odd_coef_1e18 |
| F31 F33 | `sparse.eye` / `eye_array` / `identity` / `diags` / `spdiags` | dense m*n intermediate, product overflow | fixed: CSR built directly (no dense matrix), dimensions within int32 indices, offsets/shape validated, offsets count must match | routines/regress_F31_*, regress_F33_* |
| F34 | `stats.chisquare` / `power_divergence` | length 1 against an empty side read the empty side | fixed: broadcasts to length 0 (statistic 0, p NaN) | routines/regress_F34_chisquare |
| F36 | `distance.minkowski_distance` | 0-d input indexed `shape[-1]` | fixed: 0-d and length-1 axes broadcast; mismatched rows refused (they were read past y) | routines/regress_F36_minkowski_distance_0d |
| F40 | `scipyfft.fht` | 0-d input indexed `shape[-1]` | fixed: refused (SciPy raises IndexError) | routines/regress_F40_fht_0d |
| CI | `linalg.svd` / `slinalg.svd` / `linalg.lstsq` (np_linalg.c) | dgesdd / dgelsd looped on a matrix with NaN or infinity (CI libFuzzer hang) | fixed: the SVD drivers check the input and report NumPy's "SVD did not converge" (also procrustes) | routines/regress_svd_nonfinite_hang |

Found by the batch A campaigns themselves in the batch A files (routine slot restricted to the batch A routines,
`FUZZ_SKIP_KNOWN`), fixed in the same change and covered by the campaign corpus replay:

| routine(s) | was | now |
|-----------|-----|-----|
| `np.copyto` / `put` / `putmask` / `place` / `fill_diagonal` / `put_along_axis` | a number as the destination: stored through a NULL `arr.data` | "must be an array" |
| `special.erf_zeros` / `fresnel*_zeros`, `pbdn_seq` | fixed `[260]` / `[300]` stack buffers overflowed | heap buffers; nt <= 1000 (deflation is at least quadratic) |
| `special.bernoulli` / `euler` | quadratic recurrence (minutes at n = 65536) | SciPy's specfun bernob / eulerb (linear) |
| `special.mathieu_*_coef` | specfun's int `m * m` overflowed (m > 46340); a huge q made fcoef index `fc[km - 1]` wildly | refused / fcoef's 251 NaNs |
| `special.*_zeros` (Bessel, Kelvin, Airy) | scans from x = 0 for large orders; full scans for impossible counts | start below the first zero, value-only scan, nt bounds |
| `special.multigammaln`, `np.newton_cotes`, `stats.lmoment` | unbounded loops on a large d / rn / order | SciPy's a > (d-1)/2 check and bounds; lmoment skips the NaN-overwritten moments |
| `np.round` (negative decimals), `np.unpackbits`, `special.factorial2`, int sums | float->int casts of NaN / 2^63 | checked |
| `np.gradient` (edge_order < 1), `np.polyint` (2-D k), `integrate.cumulative_simpson` (empty axis, mismatched x) | read past the input | NumPy / SciPy errors |
| `stats.binomtest`, `cumfreq` / `relfreq`, `multivariate_normal` / `_t`, `dirichlet`, `multinomial`, `matrix_normal`, `wishart`, ... | k / n beyond int64 cast; NaN bin index; argument shapes never compared (read past x) | checked |
| `ndimage` labels / masks / origins / sizes, geometric transforms, EDT, watershed, find_objects | short labels and masks read past their end; origins drove index overflow; NaN coordinates cast; an empty input sampled `in[0]`; sampling 0 underflowed the EDT envelope; negative watershed input indexed the cost queue | validated (SciPy's "invalid origin", "input and labels must have the same shape", ...); mirror/reflect folded in O(1) |

