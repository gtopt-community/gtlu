# Design: maximum bipartite matching and structural rank

## Publications

Bibliographic references cited from memory. None of these publications was
opened while writing this module; check the details before relying on them.

- J. E. Hopcroft and R. M. Karp, "An n^{5/2} algorithm for maximum matchings
  in bipartite graphs", SIAM Journal on Computing 2(4), 1973, pp. 225-231
  (from memory, not opened). The algorithm: phases, each augmenting along a
  maximal set of vertex-disjoint shortest augmenting paths; O(sqrt(V))
  phases.
- C. Berge, "Two theorems in graph theory", Proceedings of the National
  Academy of Sciences 43(9), 1957, pp. 842-844 (from memory, not opened). A
  matching is maximum if and only if it has no augmenting path: the stopping
  test.
- H. W. Kuhn, "The Hungarian method for the assignment problem", Naval
  Research Logistics Quarterly 2, 1955, pp. 83-97 (from memory, not opened).
  Background of the "Hungarian tree": an alternating tree that cannot grow
  and holds no free vertex of the other side. Used for discarding.
- D. Koenig's theorem, 1931 (from memory, not opened): in a bipartite graph
  the largest matching and the smallest vertex cover have the same size. Used
  by the tests only.

## Independence statement

- The code was written by an AI model (Claude, Anthropic) from general
  knowledge of the algorithms above, with its own structure and names.
- While writing it, no existing implementation of bipartite matching, maximum
  transversal or structural rank was opened, searched or read, locally or on
  the web. This includes the library this module is meant for, its tests and
  reviews of it, CSparse, SuiteSparse, BTF, KLU, MC21, Eigen and SciPy. No
  web access was used at all.
- The session in which it was written had project notes in its context. They
  name the library this module is meant for and its licence goals. They
  contain no matching code and no description of its matching algorithm.
- Limit of this statement: a language model is trained on a large body of
  public text and code, which may include implementations of this well-known
  algorithm. Nothing was knowingly reproduced from one, but the absence of
  such material from the training data cannot be asserted.
- The interface (compressed-column input, result arrays, -1 for unmatched,
  optional workspace, identity rule) was given as a written specification, and
  so was the request to leave out exhausted alternating trees. Searching from
  either side came from profiling this module.

## Choices

**Search state on one side only.** A matched row leads to exactly one column,
its partner, so an alternating path that starts at a column is stored as a
sequence of columns. The row between two of them is the entry under the first
one's cursor, so flipping a path needs no second stack. The same code, with
the roles exchanged, searches from the rows.

**Phase.** Breadth-first search starts from all free vertices of one side and
stops at the first free vertex of the other. That fixes the shortest path
length; vertices labelled beyond that layer are unlabelled again, so the
depth-first search needs no special case for the last layer. The depth-first
search steps only from layer d to layer d + 1 and uses an explicit stack.
Cursors only move forward within a phase, so a phase is linear in the entries
it touches. The far side needs no "visited" mark: once a path is flipped, its
far vertices belong to partners one layer closer to the root and no longer
satisfy the layer test.

**Either side.** An augmenting path joins a free column and a free row and
reads the same in both directions, so the shortest ones, and a maximal
disjoint set of them, can be found from either side. The number of phases does
not depend on the side, but the work does. In random square patterns with a
few entries per column, the last free columns that can still be matched reach
nearly the whole matrix, while the free rows reach a small part of it. The
solver therefore tries the other side from time to time, with half the work of
the last phase as budget, and changes over if that is enough. It needs a
row-wise copy of the pattern, built only once the phases have done about as
much work as the copy costs.

**Discarding hopeless vertices.** Let S be the set of columns that a search
from a free column r reaches along alternating paths, and suppose it ends
without meeting a free row (a Hungarian tree). Then every row with an entry in
a column of S is matched, and its partner is in S.

1. No augmenting path uses S now. A path that starts at a free column and
   enters S does so through a row whose partner is in S; from there each step
   leads to another row of S's columns, hence to another partner in S. It can
   never arrive at a free row. By reversal, the same holds for the rows
   matched into S.
2. It stays so. Augmenting along a path that avoids S and its rows changes no
   partner in S, so S keeps the two properties above, and step 1 applies again
   after every later augmentation.

So S and its rows can be left out of all later searches, and by Berge's
theorem the matching found in what remains is maximum for the whole graph. The
argument needs only that S is closed in this sense, not that it came from one
root. The solver finds all such columns at once: it walks back from every free
row without stopping, and the columns it does not meet are exactly those from
which no free row can be reached. They form a closed set. The same is done for
rows when searching from the rows.

This cannot help where every vertex still lies on some alternating path to a
free one, and in random patterns with three or more entries per column that is
the case until the last augmentation. There, the gain comes from searching
from the other side.

**Bound on the cardinality.** After the first phase, the non-empty rows and
columns are counted. If the matching reaches the smaller count, the phase that
would prove it maximum is not needed.

**Cost.** O((entries + rows + cols) * sqrt(rows + cols)) worst case. The
Hopcroft-Karp phase bound holds because each phase still flips a maximal set
of vertex-disjoint shortest augmenting paths of the whole graph: discarded
vertices are on none, and the side does not matter. Trials and discarding are
charged to phase work already done: a trial costs at most half a phase and is
due after four phases' worth of work; a discarding pass costs O(size) and is
due after 4 * size work. The wait doubles after each attempt that did not
help. All decisions use counts of entries, never time, so they are
deterministic.

**Known limitation.** The benchmark's "staircase" (disjoint chains of length
2, 3, 4, ..., one phase each) is built to approach the worst case: about 1400
phases at n = 1e6, which takes tens of seconds. Nothing that is searched is
hopeless there and both sides cost the same, so neither measure helps; the
unsuccessful attempts add about 10 %.

**Greedy start and the identity guarantee.** Step 1 matches every column j
that contains row j. Step 2 gives each remaining column its first free row.
Step 1 looks at nothing but the diagonal, so if all min(rows, cols) diagonal
entries are present it produces the identity whatever the entry order. That
matching already has the largest possible size, so the solver returns before
step 2 and before any search. If the diagonal is only partly present, the
result is a maximum matching, but columns may be moved off the diagonal, even
where another maximum matching would keep more of it.

**Determinism.** Everything runs in index order; there is no randomness,
hashing or threading, and workspace contents are always initialised before
use. The result does depend on the order of the entries within a column.

**Errors.** The pattern is checked completely, in O(cols + entries), before
the solver touches it. Problems are reported as a `Status`; caller-provided
outputs are untouched in that case. `col_ptr.size()` is compared without
computing `cols + 1` in the index type. `structural_rank` returns status and
cardinality, since a bare number could not report malformed input.

**Memory.** Four arrays per side and one path array, only when a search is
needed; the row-wise copy (rows + 1 and entries) only when the search is long
enough to use it. Workspace buffers grow and never shrink. No recursion: stack
use does not depend on the size of the problem.

## Tests

`test/matching/test_matching.cpp` needs only the standard library. Optimality is
checked by exhaustive enumeration of reachable row subsets (small patterns)
and by building a vertex cover of the same size as the matching (all sizes).

Small patterns finish before a change of side or a discarding pass is due, so
the suite is also built with `GTLU_MATCHING_EAGER`, which does both in every
phase (`gtlu_matching_eager_test`).

    cmake -S . -B build -DGTLU_BUILD_BENCH=ON && cmake --build build
    ctest --test-dir build -R matching --output-on-failure
    build/gtlu_matching_bench

Add `-DGTLU_SANITIZER=address,undefined` for AddressSanitizer and
UndefinedBehaviorSanitizer.
