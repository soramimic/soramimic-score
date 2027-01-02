// Each stage owns a temporary WebAssembly heap. The parent worker keeps
// the selected files, transcript and notes between runs.
import {load, fetchModel} from '@audio/neural-runtime';
import {env, pipeline} from './node_modules/@huggingface/transformers/dist/transformers.web.min.js';
import {separateVocals} from './vocals.mjs';
import {vocalGraph} from './scnet.mjs';
import {openGame, gameNotes} from './game.mjs';
import {emissions, kanaTimes} from './kana.mjs';
import {localFiles, whisperCache} from './whisper.mjs';
import {speechRanges} from './speech.mjs';

import {phase} from './staged.mjs';

async function recognize({files, modelName, revision, url, voice}) {
  const store = await self.caches?.open('transformers-cache').catch(() => undefined);
  env.allowLocalModels = false;
  env.customCache = whisperCache(localFiles(store, files), url, fetchModel);
  env.useCustomCache = true;
  const recognizer = await pipeline('automatic-speech-recognition', modelName, {
    revision, device:'wasm', dtype:'q8',
    session_options:{enableCpuMemArena:false, enableMemPattern:false},
  });
  const ranges = speechRanges(voice, true);
  const report = phase('歌詞を認識中');
  const groups = [];
  for (const [i, [start, end]] of ranges.entries()) {
    report(i, ranges.length);
    const result = await recognizer(voice.subarray(start, end), {
      language:'ja', task:'transcribe', chunk_length_s:28, stride_length_s:4, return_timestamps:true,
    });
    groups.push({start, end, chunks:result.chunks});
  }
  return groups;
}

self.onmessage = async ({data}) => {
  try {
    const {channels, threads, wasmPaths, model} = data;
    env.backends.onnx.wasm.wasmPaths = wasmPaths;
    env.backends.onnx.wasm.numThreads = threads;
    const options = {backend:'wasm', threads, wasmPaths};
    const lowMemory = {...options, sessionOptions:{enableCpuMemArena:false, enableMemPattern:false}};
    if (data.task === 'game' || data.task === 'validate') {
      const game = await openGame(data.gameFiles, bytes => load(bytes, options));
      if (data.task === 'validate') return postMessage({ready:true});
      const notes = await gameNotes(game, data.original, phase('GAME で音符を検出中'));
      return postMessage({notes});
    }
    if (data.task === 'whisper') return postMessage({groups:await recognize(data)});
    if (data.task === 'align') {
      const ctc = await load(await data.file.arrayBuffer(), lowMemory);
      const scores = await emissions(ctc, data.voice, phase('カナの時刻を推定中'));
      if (data.refine) return postMessage({scores}, [scores.buffer]);
      return postMessage({times:kanaTimes(scores, data.kana)});
    }
    if (data.task !== 'scnet' && data.task !== 'separate') throw new Error('Unknown inference stage');
    const session = await load(vocalGraph(new Uint8Array(await model.arrayBuffer())), lowMemory);
    if (data.task === 'scnet') {
      self.onmessage = async ({data}) => {
        try {
          const output = await session.run(data.feeds);
          postMessage({id:data.id, output}, [Object.values(output)[0].data.buffer]);
        } catch (error) {
          postMessage({error:String(error)});
        }
      };
      return postMessage({id:data.id, inputs:session.inputs});
    }
    const mono = await separateVocals(channels, session, true, phase('ボーカル分離中'), true);
    postMessage({mono}, [mono.buffer]);
  } catch (error) {
    postMessage({error:String(error)});
  }
};
