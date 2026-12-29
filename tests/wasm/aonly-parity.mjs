// Native vs WASM search parity for the A-only shape: one thread, a fixed node
// cap and an external model, over the positions of `aonly_oracle.tsv`.
//
// Both builds need the same features. `scripts/build-wasm.sh` turns the default
// ones (quick-draw) off, so the native binary has to as well:
//
//   scripts/build-wasm.sh aonly1024
//   CARGO_TARGET_DIR=target/native-parity cargo build --release --locked -p attic \
//     --no-default-features --features aonly_1024_i8_progress8
//   node tests/wasm/aonly-parity.mjs target/native-parity/release/attic \
//     dist/wasm/aonly1024/engine.mjs /path/to/nn.bin [nodes] [positions-per-bucket]
//
// All fixture positions run by default. The bucket column belongs to the model
// named in `aonly_oracle.PROVENANCE.md`; with another model it only selects.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { copyFile, mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';

const TIMEOUT = 30_000;
const args = process.argv.slice(2);
const nodes = Number(args[3] ?? 10_000);
const perBucket = args[4] === undefined ? Infinity : Number(args[4]);
const valid = args.length >= 3 && args.length <= 5 && Number.isInteger(nodes) && nodes > 0 && perBucket > 0;
if (!valid) {
  console.error('usage: node aonly-parity.mjs <native> <engine.mjs> <nn.bin> [nodes] [positions-per-bucket]');
  process.exit(2);
}
const [nativePath, enginePath, modelPath] = args.slice(0, 3).map(path => resolve(path));

const fixture = new URL('../../crates/attic-eval/tests/data/aonly_oracle.tsv', import.meta.url);
const rows = (await readFile(fixture, 'utf8')).split('\n').filter(Boolean).map((line, index) => {
  const [sfen, , bucket] = line.split('\t');
  return { sfen, bucket: Number(bucket), row: index + 1 };
});
// Evenly spaced within each bucket, so a smaller run is deterministic.
const positions = [0, 1, 2, 3, 4, 5, 6, 7].flatMap(bucket => {
  const all = rows.filter(row => row.bucket === bucket);
  assert(all.length > 0, `the fixture has no position in bucket ${bucket}`);
  const count = Math.min(all.length, Math.ceil(perBucket));
  return Array.from({ length: count }, (_, i) => all[Math.floor((i * all.length) / count)]);
});

/** A USI endpoint: `ask` sends commands and resolves with the lines up to the reply. */
function channel(name, send) {
  let pending;
  let failure;
  const log = [];
  const settle = (error, lines) => {
    if (!pending) return;
    const { resolve, reject, timer } = pending;
    pending = undefined;
    clearTimeout(timer);
    if (error) reject(error);
    else resolve(lines);
  };
  const describe = reason => new Error(`${name}: ${reason}\n${log.slice(-12).join('\n')}`);
  return {
    note(line) {
      log.push(line);
      if (log.length > 40) log.shift();
    },
    receive(line) {
      this.note(line);
      if (!pending) return;
      pending.lines.push(line);
      if (line.startsWith('info string eval load failed')) settle(describe('the model did not load'));
      else if (pending.isReply(line)) settle(undefined, pending.lines);
    },
    fail(reason) {
      failure ??= describe(reason);
      settle(failure);
    },
    ask(commands, isReply) {
      return new Promise((resolve, reject) => {
        if (failure) return reject(failure);
        const timer = setTimeout(() => settle(describe(`no reply to "${commands.at(-1)}"`)), TIMEOUT);
        pending = { resolve, reject, timer, isReply, lines: [] };
        try {
          for (const command of commands) send(command);
        } catch (error) {
          settle(describe(error.message));
        }
      });
    },
  };
}

/** What has to agree: every scored PV line without its timing fields, and the bestmove. */
function outcome(lines) {
  return lines
    .filter(line => /^bestmove |^info (?!string ).* score /.test(line))
    .map(line => line.replace(/ (?:time|nps|hashfull) \d+/g, ''));
}

const work = await mkdtemp(join(tmpdir(), 'aonly-parity-'));
let child;
let engine;
let native;
let wasm;
try {
  // Its own directory: no `engine_options.txt` or `eval_options.txt` can reach the native side.
  await copyFile(modelPath, join(work, 'nn.bin'));
  const model = await readFile(modelPath);

  child = spawn(nativePath, [], { cwd: work, stdio: ['pipe', 'pipe', 'pipe'] });
  native = channel('native', command => child.stdin.write(`${command}\n`));
  createInterface({ input: child.stdout }).on('line', line => native.receive(line));
  createInterface({ input: child.stderr }).on('line', line => native.note(line));
  child.on('error', error => native.fail(error.message));
  child.on('close', (code, signal) => native.fail(`exited (${signal ?? code})`));
  child.stdin.on('error', error => native.fail(error.message));

  const { default: createAttic } = await import(pathToFileURL(enginePath));
  let timer;
  engine = await Promise.race([
    createAttic({ printErr: line => wasm?.note(line) }),
    new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error('the WASM engine did not start')), TIMEOUT);
    }),
  ]).finally(() => clearTimeout(timer));
  wasm = channel('wasm', command => engine.postMessage(command));
  engine.addMessageListener(line => wasm.receive(line));
  engine.FS.mkdirTree('/eval');
  engine.FS.writeFile('/eval/nn.bin', model);

  const sides = [[native, work], [wasm, '/eval']];
  await Promise.all(sides.map(async ([side, evalDir]) => {
    await side.ask(['usi'], line => line === 'usiok');
    await side.ask([
      'setoption name Threads value 1',
      'setoption name USI_Hash value 16',
      'setoption name MultiPV value 1',
      `setoption name EvalDir value ${evalDir}`,
      'setoption name USI_OwnBook value false',
      // The default interval would let the wall clock choose which PV lines print.
      'setoption name PvInterval value 0',
      'isready',
    ], line => line === 'readyok');
  }));

  let searched = 0;
  let total = 0;
  const started = performance.now();
  for (const { sfen, bucket, row } of positions) {
    // `usinewgame` clears the hash and histories, so each position stands alone.
    const commands = ['usinewgame', `position sfen ${sfen}`, `go nodes ${nodes}`];
    const [expected, actual] = (await Promise.all(
      sides.map(([side]) => side.ask(commands, line => line.startsWith('bestmove '))),
    )).map(outcome);
    assert.deepEqual(actual, expected, `row ${row}, bucket ${bucket}: ${sfen}`);
    const count = expected.findLast(line => / nodes \d+/.test(line))?.match(/ nodes (\d+)/)[1];
    if (count !== undefined) total += Number(count);
    if (Number(count) >= nodes) searched += 1;
  }
  // Mated and declared positions answer without searching; most must not.
  assert(searched > positions.length / 2, `only ${searched}/${positions.length} positions reached the node cap`);
  const seconds = ((performance.now() - started) / 1000).toFixed(1);
  console.log(
    `A-only native/WASM parity: ${positions.length} positions, buckets 0-7, ${searched} to the ${nodes}-node cap, `
      + `${total} nodes a side, ${seconds}s`,
  );
} catch (error) {
  console.error(error);
  process.exitCode = 1;
} finally {
  // One side failing leaves the other waiting; settle it so its timer cannot hold the process.
  native?.fail('closed');
  wasm?.fail('closed');
  engine?.terminate();
  child?.kill('SIGKILL');
  await rm(work, { recursive: true, force: true });
}
