// Nonogram solver — my own implementation, written from scratch.
// Strategy: exact line solving by forward/backward placement DP, propagated
// to a fixed point over rows and columns, full probing (every unknown cell
// tried both ways) at every search node, then depth-first search branching
// over whole-line placements when the most constrained line has few, else
// over one cell, trying the majority placement value first. All scratch arrays are allocated once per puzzle and reused, so a
// search node costs no allocation. All budgets are counted in work units
// (line solves / search nodes), never wall-clock time, so two runs on the
// same set write byte-identical output.
//
// Usage: node main.ts  (reads /input/<id>/puzzle.txt, writes
// /output/<id>/solution.txt; MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Scratch buffers, allocated once per puzzle and reused by every line solve.
// ---------------------------------------------------------------------------
function newScratch(maxL, maxK) {
  return {
    emp: new Int32Array(maxL + 1),
    fil: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canEmpty: new Uint8Array(maxL),
    diff: new Int32Array(maxL + 1),
    fwdC: new Float64Array((maxK + 1) * (maxL + 1)),
    bwdC: new Float64Array((maxK + 1) * (maxL + 2)),
    counts: new Float64Array(maxL),
    rowBuf: new Int8Array(maxL),
    rowOut: new Int8Array(maxL),
    colBuf: new Int8Array(maxL),
    colOut: new Int8Array(maxL),
  };
}

// ---------------------------------------------------------------------------
// One line, solved exactly.
// `line` is an Int8Array of UNKNOWN/FILLED/EMPTY, `clue` an array of block
// lengths. Writes the cells every consistent placement agrees on into `out`
// (same encoding) and returns true, or false when no placement fits.
// ---------------------------------------------------------------------------
function solveLine(line, clue, out, S) {
  const L = line.length;
  const k = clue.length;
  const emp = S.emp;
  const fil = S.fil;
  emp[0] = 0;
  fil[0] = 0;
  for (let i = 0; i < L; i++) {
    emp[i + 1] = emp[i] + (line[i] === EMPTY ? 1 : 0);
    fil[i + 1] = fil[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emp[b] - emp[a] === 0;
  const noFilled = (a, b) => fil[b] - fil[a] === 0;

  // fwd[j][i]: first j blocks fit inside the prefix [0, i).
  const W1 = L + 1;
  const fwd = S.fwd;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  // Boundary column: no block fits in an empty prefix. The DP loop below
  // never writes fwd[j][0] (j >= 1), so stale values from an earlier call
  // with a different line length would corrupt this one.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j][i]: blocks j..k-1 fit inside the suffix [i, L).
  const W2 = L + 2;
  const bwd = S.bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  // Boundary columns: no remaining block fits in an empty (or past-the-end)
  // suffix. The DP loop below never writes bwd[j][L] or bwd[j][L+1], so
  // stale values from an earlier call would corrupt this one.
  for (let j = 0; j < k; j++) {
    bwd[j * W2 + L] = 0;
    bwd[j * W2 + L + 1] = 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // A cell can be empty iff some split of the blocks leaves it out.
  // (A cell already known FILLED can never be empty — the split test below
  // does not look at the cell itself, so decided cells are passed through
  // unchanged at the end.)
  const canEmpty = S.canEmpty;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // A cell can be filled iff some block can start at a position covering it.
  // Difference array over all valid block starts, one pass per block.
  const diff = S.diff;
  for (let i = 0; i <= L; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] !== UNKNOWN) {
      out[c] = line[c];
      run += diff[c];
      continue;
    }
    run += diff[c];
    const canFill = run > 0;
    const canEmp = canEmpty[c] === 1;
    if (!canFill && !canEmp) return false;
    out[c] = canFill && canEmp ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// Count, for one line, in how many consistent placements each cell is
// filled (capped). Used only to order branch values: try the majority value
// first. Same DP tables as solveLine, but counting placements. Returns the
// total number of placements, or 0 when the line is contradictory.
function placementFillCounts(line, clue, S) {
  const L = line.length;
  const k = clue.length;
  const CAP = 1e9;
  const emp = S.emp;
  const fil = S.fil;
  emp[0] = 0;
  fil[0] = 0;
  for (let i = 0; i < L; i++) {
    emp[i + 1] = emp[i] + (line[i] === EMPTY ? 1 : 0);
    fil[i + 1] = fil[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emp[b] - emp[a] === 0;
  const noFilled = (a, b) => fil[b] - fil[a] === 0;
  const add = (a, b) => Math.min(CAP, a + b);
  const W1 = L + 1;
  const fwd = S.fwdC;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // boundary: see solveLine
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let n = 0;
      if (line[i - 1] !== FILLED) n = add(n, fwd[base + i - 1]);
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) n = add(n, fwd[s]);
        else if (s >= 1 && line[s - 1] !== FILLED) n = add(n, fwd[prev + s - 1]);
      }
      fwd[base + i] = n;
    }
  }
  const total = fwd[k * W1 + L];
  if (total === 0) return 0;
  const W2 = L + 2;
  const bwd = S.bwdC;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) {
    bwd[j * W2 + L] = 0;
    bwd[j * W2 + L + 1] = 0;
  } // boundary: see solveLine
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let n = 0;
      if (line[i] !== FILLED) n = add(n, bwd[base + i + 1]);
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) n = add(n, bwd[k * W2 + e]);
        else if (e < L && line[e] !== FILLED) n = add(n, bwd[next + e + 1]);
      }
      bwd[base + i] = n;
    }
  }
  const counts = S.counts;
  for (let c = 0; c < L; c++) counts[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== FILLED ? fwd[j * W1 + s - 1] : 0;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] : e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1] : 0;
      if (!right) continue;
      const ways = Math.min(CAP, left * right);
      for (let c = s; c < e; c++) counts[c] = Math.min(CAP, counts[c] + ways);
    }
  }
  return total;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point.
// `grid` is changed in place. Returns 'solved' | 'stuck' | 'contradiction'.
// `work` counts line solves (deterministic budget unit).
// ---------------------------------------------------------------------------
function propagate(puzzle, grid, maxWork, S, seedRow = -1, seedCol = -1) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (seedRow < 0) {
    rowDirty.fill(1);
    colDirty.fill(1);
  } else {
    rowDirty[seedRow] = 1;
    colDirty[seedCol] = 1;
  }
  const rowBuf = S.rowBuf;
  const rowOut = S.rowOut;
  const colBuf = S.colBuf;
  const colOut = S.colOut;
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > maxWork) return { status: 'stuck', work };
      // The scratch buffers are maxL-long; solveLine takes L from the
      // array's length, so pass a view of exactly this line's length.
      if (!solveLine(rowBuf.subarray(0, W), rows[y], rowOut.subarray(0, W), S)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > maxWork) return { status: 'stuck', work };
      if (!solveLine(colBuf.subarray(0, H), cols[x], colOut.subarray(0, H), S)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  // A full grid is solved only if every line actually matches its clue
  // (a fully decided line is skipped above, so check explicitly).
  return { status: verifyGrid(puzzle, grid) ? 'solved' : 'contradiction', work };
}

// Whether a grid with no unknown cell satisfies every clue.
function verifyGrid(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const got = [];
    let run = 0;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === FILLED) run++;
      else if (run > 0) {
        got.push(run);
        run = 0;
      }
    }
    if (run > 0) got.push(run);
    if (!same(got, rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const got = [];
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === FILLED) run++;
      else if (run > 0) {
        got.push(run);
        run = 0;
      }
    }
    if (run > 0) got.push(run);
    if (!same(got, cols[x])) return false;
  }
  return true;
}

// Enumerate every placement of a line's blocks consistent with its known
// cells, up to `cap` placements. Each placement is an Int8Array of
// FILLED/EMPTY for the whole line. Returns null when more than `cap`
// placements exist (caller falls back to cell branching).
function enumeratePlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  // filPref[i]: FILLED cells in [0, i); minTail[j]: shortest span blocks
  // j..k-1 can occupy (lengths plus mandatory separators).
  const filPref = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) filPref[i + 1] = filPref[i] + (line[i] === FILLED ? 1 : 0);
  const minTail = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) minTail[j] = minTail[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (j, pos) => {
    if (out.length >= cap) return;
    if (j === k) {
      if (filPref[L] - filPref[pos] > 0) return; // uncovered FILLED cell
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= L - minTail[j + 1]; s++) {
      // A FILLED cell before s can never be covered now: no later start helps.
      if (filPref[s] - filPref[pos] > 0) return;
      // The block must not cover an EMPTY cell.
      let ok = true;
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      // The mandatory separator after the block must not be FILLED.
      const e = s + len;
      if (j + 1 < k && e < L && line[e] === FILLED) continue;
      // After the last block, no FILLED cell may remain anywhere (the
      // recursion's final check starts past the separator, so check here).
      if (j + 1 === k) {
        let tailFilled = false;
        for (let i = e; i < L; i++) {
          if (line[i] === FILLED) {
            tailFilled = true;
            break;
          }
        }
        if (tailFilled) continue;
      }
      for (let i = s; i < e; i++) cur[i] = FILLED;
      rec(j + 1, e + 1);
      for (let i = s; i < e; i++) cur[i] = EMPTY;
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out.length >= cap ? null : out;
}

// ---------------------------------------------------------------------------
// Search: propagate, probe the most constrained line (shallow depth only),
// then branch: over every placement of that line when it has few, else over
// one cell, trying the majority placement value first. Deterministic:
// budgets counted in nodes / line solves.
// ---------------------------------------------------------------------------
function branchLine(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = null;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    let firstPos = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) {
          first = y * W + x;
          firstPos = x;
        }
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = { cell: first, isRow: true, index: y, pos: firstPos, unknowns: n };
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    let firstPos = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) {
          first = y * W + x;
          firstPos = y;
        }
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = { cell: first, isRow: false, index: x, pos: firstPos, unknowns: n };
    }
  }
  return best;
}

function lineCells(puzzle, grid, isRow, index, S) {
  const { width: W, height: H } = puzzle;
  if (isRow) {
    const out = S.rowBuf;
    for (let x = 0; x < W; x++) out[x] = grid[index * W + x];
    return out.subarray(0, W);
  }
  const out = S.colBuf;
  for (let y = 0; y < H; y++) out[y] = grid[y * W + index];
  return out.subarray(0, H);
}

// Full probing: line solving, then every unknown cell tried both ways.
// A side that contradicts rules the other value in (adopting that trial's
// whole propagated grid); cells both trials agree on are set. Repeats full
// passes until one moves nothing. `budget.probeTotal` caps the line solves
// spent inside one call (deterministic). Returns 'solved' | 'stuck' |
// 'contradiction'.
function probe(puzzle, grid, budget, S) {
  const { width: W, height: H } = puzzle;
  let work = 0;
  let r = propagate(puzzle, grid, budget.work, S);
  work += r.work;
  if (r.status !== 'stuck') return { status: r.status, work };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work > budget.probeTotal) return { status: 'stuck', work };
      const y = (cell / W) | 0;
      const x = cell % W;
      const trials = [];
      let solvedGrid = null;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const t = propagate(puzzle, g, budget.probeWork, S, y, x);
        work += t.work;
        if (t.status === 'contradiction') trials.push(null);
        else if (t.status === 'solved') {
          solvedGrid = g;
          trials.push(g);
        } else trials.push(g);
      }
      if (solvedGrid) {
        grid.set(solvedGrid);
        return { status: 'solved', work };
      }
      if (trials[0] === null && trials[1] === null) return { status: 'contradiction', work };
      let changed = false;
      if (trials[0] === null) {
        grid.set(trials[1]);
        changed = true;
      } else if (trials[1] === null) {
        grid.set(trials[0]);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && trials[0][i] !== UNKNOWN && trials[0][i] === trials[1][i]) {
            grid[i] = trials[0][i];
            changed = true;
          }
        }
        if (changed) {
          const t = propagate(puzzle, grid, budget.work, S);
          work += t.work;
          if (t.status !== 'stuck') return { status: t.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

function solvePuzzle(puzzle, budget) {
  const maxL = Math.max(puzzle.width, puzzle.height);
  let maxK = 0;
  for (const c of [...puzzle.rows, ...puzzle.cols]) maxK = Math.max(maxK, c.length);
  const S = newScratch(maxL, maxK);
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const state = { nodes: 0, out: false, probeWork: 0 };
  const dfs = (g, depth) => {
    if (state.out) return null;
    state.nodes++;
    if (state.nodes > budget.nodes) {
      state.out = true;
      return null;
    }
    const r = propagate(puzzle, g, budget.work, S);
    if (r.status === 'contradiction') return null;
    if (r.status === 'solved') return g;
    // Full probing only pays when the grid is nearly determined: then each
    // trial is cheap and deductions are dense. On a wide-open grid (the
    // 60-70 tier: ~4000 unknowns) a probe pass costs ~1s and moves one
    // cell, starving the search, so skip it there entirely. The 3000
    // threshold separates the tiers: 40-50 puzzles have at most 2500 cells
    // and always probe; 60-70 puzzles have at least 3600 and never do.
    let unknown = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) unknown++;
    if (unknown < 3000 && state.probeWork < budget.probePuzzleTotal) {
      const p = probe(puzzle, g, budget, S);
      state.probeWork += p.work;
      if (p.status === 'solved') return g;
      if (p.status === 'contradiction') return null;
    }
    const bl = branchLine(puzzle, g);
    if (!bl) return null;
    const cells = lineCells(puzzle, g, bl.isRow, bl.index, S);
    const clue = bl.isRow ? puzzle.rows[bl.index] : puzzle.cols[bl.index];
    const total = placementFillCounts(cells, clue, S);
    // Branch over whole-line placements when the line has few of them:
    // each branch settles the entire line at once.
    if (total > 1 && total <= 256) {
      const placements = enumeratePlacements(cells, clue, 257);
      if (placements) {
        for (const p of placements) {
          const g2 = g.slice();
          for (let i = 0; i < p.length; i++) {
            const cell = bl.isRow ? bl.index * puzzle.width + i : i * puzzle.width + bl.index;
            g2[cell] = p[i];
          }
          const sol = dfs(g2, depth + 1);
          if (sol) return sol;
          if (state.out) return null;
        }
        return null;
      }
    }
    // Otherwise branch on one cell, majority placement value first.
    let order = [FILLED, EMPTY];
    if (total > 0 && S.counts[bl.pos] * 2 < total) order = [EMPTY, FILLED];
    for (const v of order) {
      const g2 = g.slice();
      g2[bl.cell] = v;
      const sol = dfs(g2, depth + 1);
      if (sol) return sol;
      if (state.out) return null;
    }
    return null;
  };
  const solved = dfs(grid, 0);
  return solved ?? grid;
}

// ---------------------------------------------------------------------------
// Driver: one run answers every instance in the input directory.
// ---------------------------------------------------------------------------
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets per puzzle, in deterministic units (not wall time). The caps
// are sized so a whole 10-puzzle run stays far inside the 60 s wall even
// when the four 60-70 puzzles resist: small puzzles solve in ~2 s total,
// each big one burns at most its node budget and then yields a valid (if
// unscored) partial grid instead of timing the run out.
const BUDGET = { work: 1000000, probeWork: 200000, probeTotal: 150000, probePuzzleTotal: 500000, nodes: 600 };

for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle, BUDGET);
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), out.join('\n') + '\n');
}
