export default async function createAttic(options = {}) {
  // Keep Emscripten's bootstrap a standalone asset. Every pthread starts
  // that same file, including when an app bundler renames it with a hash.
  const runtime = new URL('./attic.js', import.meta.url);
  const { default: createModule } = await import(/* @vite-ignore */ runtime.href);
  const listeners = new Set();
  const node = globalThis.process?.versions?.node ? globalThis.process : undefined;
  let hostExitCode;
  const module = await createModule({
    ...options,
    ...(node
      ? {
          // Emscripten treats proxied main startup as a CLI exit. Only restore
          // the status around that synchronous call, not across module loading.
          onRuntimeInitialized() { hostExitCode = node.exitCode; },
          postRun() { node.exitCode = hostExitCode; },
        }
      : { mainScriptUrlOrBlob: runtime.href }),
    print(line) {
      options.print?.(line);
      for (const listener of listeners) listener(line);
    },
  });
  let terminated = false;
  return {
    FS: module.FS,
    addMessageListener: listener => listeners.add(listener),
    removeMessageListener: listener => listeners.delete(listener),
    postMessage(command) {
      if (terminated) throw new Error('Attic has been terminated');
      if (/[\r\n\0]/.test(command)) throw new Error('Expected a single USI command');
      module.ccall('attic_command', null, ['string'], [command]);
    },
    terminate() {
      if (terminated) return;
      terminated = true;
      listeners.clear();
      module.PThread.terminateAllThreads();
    },
  };
}
