import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';

function solve(width, height, clues, limit, attempt) {
  const cells = new Uint8Array(width * height); // 0 unknown, 1 empty, 2 filled
  const lines = clues.map((runs, i) => {
    const row = i < height;
    const size = row ? width : height;
    const indices = Uint16Array.from({ length: size }, (_, p) =>
      row ? i * width + p : p * width + i - height);
    const offsets = [0];
    for (let j = 0; j < runs.length; j++) {
      offsets.push(offsets[j] + runs[j] + Number(j + 1 < runs.length));
    }
    return { indices, runs, offsets, stride: size - offsets.at(-1) + 1 };
  });
  const lineCount = lines.length;
  const maxSide = Math.max(width, height);
  const tightness = new Float64Array(lineCount);
  const count = (maxSide + 1) ** 2;
  const suffix = new Float64Array(count);
  const prefix = new Float64Array(count);
  const empties = new Uint8Array(maxSide + 1);
  const emptyWays = new Float64Array(maxSide);
  const filledDelta = new Int16Array(maxSide + 1);
  const pending = new Uint8Array(lineCount);
  const queue = [];
  const trail = [];
  let work = limit;
  let progress = 0;

  // Each deduction carries the active guesses sufficient to justify it.
  const reasons = Array(cells.length).fill(0n);
  const probeBit = 1n << BigInt(cells.length);
  const activeBits = ~probeBit;
  let conflict = 0n;
  function dependsOn(indices) {
    let cause = 0n;
    for (const p of indices) if (cells[p]) cause |= reasons[p];
    return cause;
  }

  function enqueue(i) {
    if (pending[i]) return;
    pending[i] = 1;
    queue.push(i);
  }

  function touch(cell) {
    enqueue((cell / width) | 0);
    enqueue(height + cell % width);
  }

  function set(cell, value, cause) {
    cells[cell] = value;
    reasons[cell] = cause;
    trail.push(cell);
  }

  function rewind(mark) {
    while (queue.length) pending[queue.pop()] = 0;
    while (trail.length > mark) {
      const cell = trail.pop();
      cells[cell] = 0;
      touch(cell);
    }
  }

  const rowMessage = new Float64Array(cells.length);
  const colMessage = new Float64Array(cells.length);
  const weights = new Float64Array(maxSide + 1);
  const runWeight = new Float64Array(count);
  const damping = attempt === 2 ? 0.7 : 0.5;

  // State (r,s) places r runs and consumes s extra dots. Runs consume their
  // mandatory separator, except for the last one. Each completion is one path.
  function line(i, belief = false) {
    const { indices, runs, offsets, stride } = lines[i];
    const n = indices.length;
    const k = runs.length;
    const size = (k + 1) * stride;
    const into = i < height ? rowMessage : colMessage;
    const from = i < height ? colMessage : rowMessage;
    let unknown = false;
    weights[0] = 1;
    for (let p = 0; p < n; p++) {
      const cell = indices[p];
      empties[p + 1] = empties[p] + Number(cells[cell] === 1);
      if (belief) {
        unknown ||= cells[cell] === 0;
        weights[p + 1] = weights[p] * (cells[cell] ? 1 : Math.exp(from[cell]));
      }
    }
    work -= n;
    if (belief && !unknown) return true;
    work -= belief ? 2 * size : size;
    if (work < 0) return false;

    for (let r = k; r >= 0; r--) {
      const start = offsets[r];
      const len = runs[r];
      const separator = r + 1 < k;
      for (let s = stride - 1; s >= 0; s--) {
        const j = r * stride + s;
        const p = start + s;
        let ways = s + 1 < stride && cells[indices[p]] !== 2 ? suffix[j + 1] : 0;
        if (r < k) {
          const end = p + len;
          const allowed = empties[p] === empties[end] && (!separator || cells[indices[end]] !== 2);
          const weight = allowed ? (belief ? weights[end] / weights[p] : 1) : 0;
          runWeight[j] = weight;
          ways += suffix[j + stride] * weight;
        } else if (p === n) {
          ways = 1;
        }
        suffix[j] = ways;
      }
    }
    const total = suffix[0];
    if (!total) {
      if (!belief) conflict = dependsOn(indices);
      return false;
    }
    if (!belief) tightness[i] = Math.log(total);

    prefix.fill(0, 0, size);
    emptyWays.fill(0, 0, n);
    filledDelta.fill(0, 0, n + 1);
    prefix[0] = 1;
    for (let r = 0; r <= k; r++) {
      const start = offsets[r];
      const len = runs[r];
      const separator = r + 1 < k;
      for (let s = 0; s < stride; s++) {
        const j = r * stride + s;
        const ways = prefix[j];
        if (!ways) continue;
        const p = start + s;
        if (s + 1 < stride && suffix[j + 1] && cells[indices[p]] !== 2) {
          prefix[j + 1] += ways;
          emptyWays[p] += ways * suffix[j + 1];
        }
        if (r < k && runWeight[j] && suffix[j + stride]) {
          const weightedPrefix = ways * runWeight[j];
          prefix[j + stride] += weightedPrefix;
          const end = p + len;
          filledDelta[p]++;
          filledDelta[end]--;
          if (separator) emptyWays[end] += weightedPrefix * suffix[j + stride];
        }
      }
    }

    let covering = 0;
    let cause;
    for (let p = 0; p < n; p++) {
      covering += filledDelta[p];
      const cell = indices[p];
      if (cells[cell]) continue;
      if (belief) {
        // Remove the cell's incoming message before damping its outgoing one.
        const empty = emptyWays[p] / total;
        const odds = Math.log(Math.max(1e-12, 1 - empty) / Math.max(1e-12, empty)) - from[cell];
        into[cell] = (1 - damping) * into[cell] + damping * Math.max(-4, Math.min(4, odds));
      } else if (!covering || !emptyWays[p]) {
        cause ??= dependsOn(indices);
        set(cell, covering ? 2 : 1, cause);
        enqueue(i < height ? height + cell % width : (cell / width) | 0);
      }
    }
    return true;
  }

  function propagate() {
    while (queue.length) {
      const i = queue.pop();
      pending[i] = 0;
      if (!line(i)) return false;
    }
    return true;
  }

  function trial(cell, value) {
    const mark = trail.length;
    assign(cell, value, probeBit);
    if (!propagate()) {
      rewind(mark);
      return null;
    }
    const assignments = trail.slice(mark).map(p => [p, cells[p], reasons[p]]);
    rewind(mark);
    return assignments;
  }

  function apply(assignments, assumption = 0n) {
    for (const [p, value, cause] of assignments) {
      assign(p, value, (cause & activeBits) | ((cause & probeBit) ? assumption : 0n));
    }
  }

  function assign(p, value, cause) {
    set(p, value, cause);
    touch(p);
  }

  function search() {
    const forks = [];
    while (work >= 0) {
      if (!propagate()) {
        if (work < 0) break;
        // Skip choices independent of the contradiction and force its
        // deepest implicated guess to take the other value.
        let fork = forks.pop();
        while (fork && !(fork.bit & conflict)) fork = forks.pop();
        if (!fork) break;
        rewind(fork.mark);
        assign(fork.cell, fork.value, conflict & ~fork.bit);
        continue;
      }
      progress = Math.max(progress, trail.length);
      if (progress === cells.length) return cells;

      work -= cells.length;
      for (let i = 0; i < lineCount && work >= 0; i++) {
        line(attempt === 1 ? lineCount - 1 - i : i, true);
      }
      if (work < 0) break;
      // Probe both values of a few high-confidence cells. Shared deductions
      // survive either value; otherwise keep an explicit backtracking fork.
      const probes = [];
      const probeCount = 3;
      for (let p = 0; p < cells.length; p++) {
        if (cells[p]) continue;
        const odds = rowMessage[p] + colMessage[p];
        const pressure = tightness[(p / width) | 0] + tightness[height + p % width];
        const offset = attempt === 2 ? (Math.imul(p + 4297, 0x9e3779b1) >>> 12) / 1048576 - 0.5 : 0;
        const rank = -Math.abs(odds) + (attempt === 1 ? 0.25 * pressure : 0.35 * offset);
        if (probes.length === probeCount && probes.at(-1).rank <= rank) continue;
        const guess = { p, rank, preferred: odds >= 0 ? 2 : 1 };
        let j = probes.length;
        while (j && probes[j - 1].rank > rank) j--;
        probes.splice(j, 0, guess);
        if (probes.length > probeCount) probes.pop();
      }

      let best = -1;
      let next;
      let alternate;
      let forced = false;
      for (const { p, preferred } of probes) {
        const a = trial(p, 3 - preferred);
        if (work < 0) break;
        if (a && a.length + trail.length === cells.length) {
          apply(a);
          return cells;
        }
        if (!a) {
          assign(p, preferred, conflict & activeBits);
          forced = true;
          break;
        }
        const b = trial(p, preferred);
        if (work < 0) break;
        if (b && b.length + trail.length === cells.length) {
          apply(b);
          return cells;
        }
        if (!b) {
          apply(a, conflict & activeBits);
          forced = true;
          break;
        }

        const other = new Map(a.map(row => [row[0], row]));
        const common = [];
        for (const [cell, value, cause] of b) {
          const match = other.get(cell);
          if (match?.[1] === value) common.push([cell, value, cause | match[2]]);
        }
        if (common.length) {
          apply(common);
          forced = true;
          break;
        }
        const gain = Math.min(a.length, b.length) + 0.2 * Math.max(a.length, b.length);
        if (gain > best) {
          best = gain;
          next = b;
          alternate = [p, 3 - preferred];
        }
      }
      if (work < 0) break;
      if (!forced) {
        const [cell, value] = alternate;
        const bit = 1n << BigInt(forks.length);
        forks.push({ mark: trail.length, cell, value, bit });
        apply(next, bit);
      }
    }
    return null;
  }

  for (let i = 0; i < lineCount; i++) enqueue(i);
  const grid = search();
  return { grid, progress: progress / cells.length, work: limit - Math.max(0, work) };
}

const puzzles = [];
for (let i = 1; i <= 10; i++) {
  const id = 'i' + String(i).padStart(3, '0');
  const [dimensions, ...lines] = readFileSync('/input/' + id + '/puzzle.txt', 'utf8').trim().split(/\r?\n/);
  const [width, height] = dimensions.trim().split(/\s+/).map(Number);
  const clues = lines.map(line => line.trim() === '0' ? [] : line.trim().split(/\s+/).map(Number));
  const side = Math.max(width, height);
  const allowance = side <= 30 ? 10_000_000 : side <= 50 ? 100_000_000 : 155_000_000;
  puzzles.push({ id, width, height, clues, allowance, grid: null, progress: 0 });
}

// Budget by DP states and cells visited, with one shared ceiling for the set.
let remaining = 1_650_000_000;
for (let attempt = 0; attempt < 3; attempt++) {
  // Give the final pass to the puzzles that came closest to completion first.
  if (attempt === 2) puzzles.sort((a, b) => b.progress - a.progress);
  for (const p of puzzles) {
    if (p.grid || remaining <= 0) continue;
    const allowance = Math.min(remaining, attempt === 2 ? 1.5 * p.allowance : p.allowance);
    const result = solve(p.width, p.height, p.clues, allowance, attempt);
    p.grid = result.grid;
    p.progress = Math.max(p.progress, result.progress);
    remaining -= result.work;
  }
}

for (const { id, width, height, grid } of puzzles) {
  let answer = '';
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) answer += grid?.[y * width + x] === 2 ? '#' : '.';
    answer += '\n';
  }
  const dir = '/output/' + id;
  mkdirSync(dir, { recursive: true });
  writeFileSync(dir + '/solution.txt', answer);
}
