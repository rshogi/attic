import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';

const [entry, evalFile] = process.argv.slice(2);
const { default: createAttic } = await import(pathToFileURL(entry));
const oldExitCode = process.exitCode;
process.exitCode = 42;
const engine = await createAttic();
const engineExitCode = process.exitCode;
process.exitCode = oldExitCode;
const received = [];
let wait;
engine.addMessageListener(line => {
  received.push(line);
  wait?.(line);
});

function until(predicate, send) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      wait = undefined;
      reject(new Error('USI response timed out: ' + received.slice(-12).join('\n')));
    }, 30_000);
    wait = line => {
      if (!predicate(line)) return;
      clearTimeout(timer);
      wait = undefined;
      resolve(line);
    };
    send();
  });
}

try {
  assert.equal(engineExitCode, 42, 'engine must not change the host exit status');
  await until(line => line === 'usiok', () => engine.postMessage('usi'));
  assert(received.some(line => line.startsWith('id name Attic ')));
  assert(received.includes('option name USI_Hash type spin default 64 min 1 max 1024'));
  if (evalFile) {
    engine.FS.mkdirTree('/eval');
    engine.FS.writeFile('/eval/nn.bin', await readFile(evalFile));
  }
  const send = command => engine.postMessage(command);
  send('setoption name Threads value 2');
  send('setoption name USI_Hash value 16');
  send('setoption name EvalDir value /eval');
  send('setoption name USI_OwnBook value false');
  send('setoption name MultiPV value 3');
  await until(line => line === 'readyok', () => send('isready'));
  send('position startpos');
  const best = await until(line => line.startsWith('bestmove '), () => send('go depth 3'));
  assert.match(best, /^bestmove [1-9][a-i][1-9][a-i]/);
  assert(received.some(line => /\bmultipv 3\b.*\bpv /.test(line)));
  send('position startpos');
  await until(line => line.startsWith('bestmove '), () => {
    send('go infinite');
    setTimeout(() => send('stop'), 150);
  });
  console.log('Attic WASM handshake, MultiPV and stop passed');
} finally {
  engine.terminate();
}
