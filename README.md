# nonogram-solver-20261202

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/iqbalmaulana25/nonogram-solver-20261202/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/iqbalmaulana25/nonogram-solver-20261202/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

A nonogram solver for the [make.fun](https://make.fun/c/nonogram-solver-01-run-20261202)
competition `nonogram-solver-01-run-20261202` ("Build the best nonogram
solver, 2 December 2026", $150 in prizes). One run of `main.ts` answers all
10 puzzles of a set, each scored 0 to 1,000 by the sealed checker.

## Strategy

Written from scratch in plain TypeScript (Node 22, no dependencies):

- **Exact line solving.** Each row/column is solved by a forward/backward
  placement DP that finds every cell all consistent placements agree on.
  All scratch arrays are allocated once per puzzle and reused, so a search
  node costs no allocation.
- **Full probing.** Every unknown cell is tried both ways (with
  dirty-seeded trial propagation); a side that contradicts rules the other
  value in, and cells both trials agree on are set. Probing runs only while
  the grid is nearly determined (under 3,000 unknowns) — on wide-open
  60–70 grids it costs ~1 s a pass and moves one cell, so it is skipped
  there and the search budget is spent on branching instead.
- **Depth-first search.** Branches over whole-line placements when the
  most constrained line has few of them, else over one cell, trying the
  majority placement value first. All budgets are counted in work units
  (line solves / search nodes), never wall-clock time, so two runs write
  byte-identical output.
- **Self-limiting.** Per-puzzle work caps keep a whole 10-puzzle run far
  inside the 60 s wall even when the four 60–70 puzzles resist: an
  unsolved puzzle still yields a valid-format partial grid instead of
  timing the run out.

## Local grade

From the unpacked kit directory (process driver, this machine's Node):

```
node --import ~/workspace/makefun/dispatcher-import.mjs cli/makefun.mjs grade-local --kit . --bot <repo> --driver process
```

Practice set: **score 600,000** (house baseline line-guess 1.0.0: 200,000),
10/10 answered, wall 12.4 s / 10.6 s of the 60 s budget (slowest 21%),
L1 regrade reproduced byte for byte. Solved: i001–i006 (up to 49×40).
The four 60–70 puzzles (i007–i010) resist propagation + probing + search
(the kit's own reference search also finds no solution there in 2M line
solves), so they are answered with valid partial grids.
