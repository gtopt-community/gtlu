# Newton systems of interior point methods: `gtlu::qd`

`<gtlu/quasi_definite.hpp>` factors K = [-H A^T; A D], the system an interior
point method solves at every iteration.  The README describes the method, the
header each option.  This page is about its use, and about where it helps.

## Use in an interior point method

```cpp
#include <gtlu/quasi_definite.hpp>

// once per problem; `lower` is the lower triangle of K, with its diagonal
auto sym = gtlu::qd::analyze(lower, n1,
                             {.orderings = {nested_dissection},
                              .max_threads = 4});
if (!sym) { /* sym.error().message */ }
gtlu::qd::Numeric f(*sym);

// at every iteration
if (auto ok = f.factor(values, reg); !ok) { /* not finite */ }
x = b;
f.solve(x);                 // no refinement
// then correct x with the residual b - K x, for K without the replaced
// pivots: a few steps of refinement, or gtlu::fgmres
```

- Measure the error of each direction.  When refinement stalls, factor the
  same values once with `gtlu::qd::NumericDD`, made from the same `sym`, and
  solve with that factor.  It costs 1.5 to 9 times the cycles of `Numeric`,
  more for large fronts, so use it for the inaccurate directions only.
- `stats()` tells of a factor that lost its accuracy: a count of negative
  pivots other than n1, or replaced pivots.
- `Symbolic::flops()` is known before the first factor.  For very large
  factors compare with the solver you have.

## Measured in HiPO

Setup: a fork of HiGHS 1.16.1 with `gtlu::qd` as a second backend of HiPO,
its interior point solver, against the factorisation HiPO has.  `reduction`
is 4.  An inaccurate direction is computed again with `NumericDD`; when the
factor needs more than 3e9 operations, the factorisation of HiPO takes over
at the first inaccurate direction instead.  The development version of
`gtlu::qd` was used, before it was moved to gtlu 0.5.0.  4 threads, except
where 1 is given.

Rule: the machine was shared.  A time counts only from repetitions in which
other work disturbed none of the variants compared; the median per LP is
taken, then the sum over the LPs.  An LP without such a repetition has no
valid time and is left out.  Cycles are user CPU cycles of the whole solve,
median of all repetitions of every LP; they vary by 8 to 18 % with the load.
IPM is the time of HiPO without crossover.

| LPs | threads | HiPO's own | `gtlu::qd` | remarks |
|---|---|---|---|---|
| 79 of power systems and MIPLIB, used during development | 4 | 6137e9 cycles | 4441e9 cycles | 28 % fewer; fewer on 61 of 79 |
| the 64 of them with a valid time | 4 | IPM 244 s, whole 388 s | IPM 181 s, whole 278 s | |
| 12 of the 79: unit commitment, one day | 4 | 4126e9 cycles | 2915e9 cycles | 29 % fewer; fewer on all 12 |
| the 4 of them with a valid time | 4 | IPM 72 s | IPM 65 s | faster on 2 of 4 |
| 33 with a valid time, of 36 of power systems not used before | 4 | IPM 85 s, whole 127 s | IPM 50 s, whole 89 s | IPM faster on 27, slower on 4, one of them 1.6 times |
| 3 unit commitment, one day | 1 | | | **13 to 15 % more cycles** |
| 2 unit commitment, one week | 4 | | | **no clear gain**: 9 % fewer and 1 % more cycles |

What it means:

- It helps small and medium LPs with 4 threads, and the accuracy of the
  directions.  On the one-day LPs with 1 thread, 2 or 3 directions stay
  inaccurate instead of 31 to 41.
- It does not help LPs with very large factors.
- With 1 thread, measure on your own LPs first.
