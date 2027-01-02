export function phase(label) {
  const start = performance.now();
  return (done, total) => {
    const seconds = done ? Math.ceil((performance.now() - start) / 1000 * (total - done) / done) : 0;
    postMessage({progress:label + ' ' + done + ' / ' + total + (seconds ? '（この工程は残り約' + seconds + '秒）' : '')});
  };
}

// Retain local blobs so another song can start a new worker offline.
// The URLs belong to the parent worker and expire when it is terminated.
async function resource(path, type) {
  const response = await fetch(path);
  if (!response.ok) throw new Error('Missing ' + path);
  return URL.createObjectURL(new Blob([await response.blob()], {type}));
}

export async function prepareStages(model, threads) {
  const script = await resource('stage-worker.js', 'text/javascript');
  const wasm = await resource('ort-wasm-simd-threaded.wasm', 'application/wasm');
  const mjs = await resource('ort-wasm-simd-threaded.mjs', 'text/javascript');
  const wasmPaths = {wasm, mjs};
  return async (task, data, transfer = []) => {
    const worker = new Worker(script, {type:'module'});
    try {
      return await new Promise((resolve, reject) => {
        worker.onerror = event => reject(new Error(event.message));
        worker.onmessage = ({data}) => {
          if (data.progress) postMessage(data);
          else if (data.error) reject(new Error(data.error));
          else resolve(data);
        };
        worker.postMessage({task, threads, wasmPaths, model, ...data}, transfer);
      });
    } finally {
      worker.terminate();
    }
  };
}
