import {separateVocals} from './vocals.mjs';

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
  let separatedAt = -Infinity;
  return async (task, data, transfer = []) => {
    // Worker termination is asynchronous. Give the separator's threaded
    // WASM heap time to retire before allocating GAME, counting resampling
    // and preview work toward the interval.
    if (task === 'game' && threads > 1) {
      const remaining = 2200 - (performance.now() - separatedAt);
      if (remaining > 0) await new Promise(resolve => setTimeout(resolve, remaining));
    }
    const worker = new Worker(script, {type:'module'});
    try {
      if (task === 'separate' && threads > 4) {
        const session = await remoteSession(worker, {task:'scnet', threads, wasmPaths, model});
        const mono = await separateVocals(data.channels, session, true, phase('ボーカル分離中'), true, true);
        // These input buffers would normally be transferred to the
        // short-lived worker. Drop the PCM before loading the next model.
        for (const buffer of transfer) buffer.transfer?.(0);
        return {mono};
      }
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
      if (task === 'separate') separatedAt = performance.now();
    }
  };
}

// Keep the network on its own worker so the caller can transform audio
// while a previous window runs. Only the spectral data crosses the boundary.
function remoteSession(worker, config) {
  const pending = new Map();
  let next = 0, failure;
  function fail(error) {
    failure = error;
    for (const item of pending.values()) item.reject(error);
    pending.clear();
  }
  function call(data, transfer = []) {
    if (failure) return Promise.reject(failure);
    return new Promise((resolve, reject) => {
      const id = next++;
      pending.set(id, {resolve, reject});
      worker.postMessage({...data, id}, transfer);
    });
  }
  worker.onerror = event => fail(new Error(event.message));
  worker.onmessage = ({data}) => {
    if (data.error) return fail(new Error(data.error));
    pending.get(data.id)?.resolve(data);
    pending.delete(data.id);
  };
  return call(config).then(({inputs}) => ({
    inputs,
    async run(feeds) {
      const {output} = await call({feeds}, [Object.values(feeds)[0].data.buffer]);
      return output;
    },
  }));
}
