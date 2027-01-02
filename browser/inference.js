export {splitPitch, phrasePitches} from './game.mjs';
import {lyricReading, lyricWord, refine} from './refine.mjs';
import {chibiChunks, repeatedWords} from './chibi.mjs';
import {sha256} from '@noble/hashes/sha2';
import {bytesToHex} from '@noble/hashes/utils';
import {prepareStages, phase} from './staged.mjs';
import {prepareWhisperFiles, whisperCache} from './whisper.mjs';
import {separateVocals} from './vocals.mjs';
import {models, REVISIONS} from '@audio/neural-separate';
import {load, fetchModel} from '@audio/neural-runtime';
import resample from '@audio/resample-sinc';
import {env, pipeline} from './node_modules/@huggingface/transformers/dist/transformers.web.min.js';
import {MODEL_URL, track, segment} from './swift.mjs';
import {emissions, kanaTimes} from './kana.mjs';
import {openGame, releaseGame, gameNotes} from './game.mjs';
import {speechRanges, trimLoops} from './speech.mjs';

const base = new URL('./', self.location.href).href;
env.allowLocalModels = false;
env.backends.onnx.wasm.wasmPaths = base;
const logical = navigator.hardwareConcurrency || 1;
const parallel = new URL(self.location.href).searchParams.get('parallel') === '1';
const threads = !self.crossOriginIsolated ? 1 : parallel && logical >= 12
  ? Math.min(8, Math.floor(logical / 2)) : Math.min(4, logical);
env.backends.onnx.wasm.numThreads = threads;
const status = progress => postMessage({progress});

let verifier, runStage, deferred, staged, gameFiles;
let session, recognizer, activeAsr, dictionary, tracker, game;
const options = {backend:'wasm', threads, wasmPaths:base};
export async function prepare(split, auto, files = [], asr = 'base', fast = false) {
  staged = split && fast;
  if (verifier && (!auto || asr !== 'hybrid')) {
    verifier.recognizer.free();
    verifier = null;
  }
  deferred = gameFiles = undefined;
  if (game) {
    releaseGame(game);
    game = null;
  }
  if (!split && !auto && !files.length) return;
  if (staged && session) {
    await session.free();
    session = null;
  }
  if (split && !(staged ? runStage : session)) {
    status('ボーカル分離モデルを読み込み中…');
    const {repo, file} = models.scnet;
    const bytes = await fetchModel('https://huggingface.co/' + repo + '/resolve/' + REVISIONS.scnet + '/' + file);
    if (staged) runStage = await prepareStages(new Blob([bytes]), threads);
    else session = await load(bytes, {...options,
      sessionOptions:{enableCpuMemArena:false, enableMemPattern:false}});
  }
  if (files.length) {
    status('GAME を読み込み中…');
    try {
      if (staged) {
        // Validate the files without retaining a second WASM heap.
        await runStage('validate', {gameFiles:files});
        gameFiles = files;
      } else {
        game = await openGame(files, bytes => load(bytes, options));
      }
    } catch (error) {
      throw Object.assign(new Error('GAME', {cause:error}), {game:true});
    }
  } else if (!tracker) {
    status('音高推定モデルを読み込み中…');
    try {
      tracker = await load(await fetchModel(MODEL_URL), options);
    } catch {
      // The bundled YIN detector is always available, even offline.
      tracker = null;
    }
  }
  if (recognizer && (!auto || activeAsr !== asr || (staged && asr === 'small'))) {
    if (activeAsr === 'chibi') recognizer.recognizer.free();
    else await recognizer.dispose();
    recognizer = null;
  }
  if (auto && !recognizer) {
    status('日本語の読み辞書を準備中…');
    dictionary ??= await new Promise((resolve, reject) => {
      kuromoji.builder({dicPath:'dict/'}).build((err, value) => err ? reject(err) : resolve(value));
    });
    status('歌詞認識モデルを読み込み中…');
    if (asr === 'chibi') {
      const runtime = await import(new URL('chibi/js/asr-v2.mjs', base).href);
      recognizer = await loadChibi(runtime);
      activeAsr = asr;
      return;
    }
    if (asr === 'hybrid' && !verifier) {
      const runtime = await import(new URL('chibi/js/asr-v2.mjs', base).href);
      verifier = await loadChibi(runtime);
    }
    const small = asr === 'small' || asr === 'hybrid';
    const [model, revision] = small
      ? ['Xenova/whisper-small', '2d67713f236afa48a18992566e7647f6ca848e13']
      : ['Xenova/whisper-base', '64da57285918e20ea79ea5c88eed7197933abaa8'];
    const root = `https://huggingface.co/${model}/resolve/${revision}/`;
    const url = root + 'onnx/encoder_model_quantized.onnx';
    const store = await self.caches?.open('transformers-cache').catch(() => undefined);
    activeAsr = asr;
    if (small && staged) {
      const {files} = await prepareWhisperFiles(store, root);
      deferred = {files, url, modelName:model, revision};
      return;
    }
    env.customCache = whisperCache(store, url, fetchModel);
    env.useCustomCache = true;
    recognizer = await pipeline('automatic-speech-recognition', model, {
      revision, device:'wasm', dtype:'q8',
      ...(small ? {session_options:{enableCpuMemArena:false, enableMemPattern:false}} : {}),
    });
  }
}

async function loadChibi(runtime) {
  if (self.crypto?.subtle) return runtime.load();
  // Cache Storage and SubtleCrypto may be absent in a private HTTP preview.
  // Use the same pinned model and digest as the package's secure loader.
  const {default:catalog} = await import(new URL('chibi/js/catalog.mjs', base).href);
  const spec = catalog.models.find(m => m.name === 'chibi-asr-v2');
  const file = spec.files.find(f => f.type === 'int8');
  const bytes = await fetchModel(`https://huggingface.co/${spec.repository}/resolve/${spec.revision}/${file.file}`);
  if (bytes.length !== file.size || bytesToHex(sha256(bytes)) !== file.sha256) {
    throw new Error('Invalid chibi-asr-v2 model');
  }
  return runtime.load(bytes);
}

export async function vocals(channels, split, fast) {
  if (split && fast) {
    // Release the separator's WASM heap before resampling and starting GAME.
    const {mono} = await runStage('separate', {channels}, channels.map(c => c.buffer));
    return {voice:resample(mono, {from:44100,to:16000}), original:gameFiles ? mono : undefined};
  }
  const mono = split ? await separateVocals(channels, session, fast, phase('ボーカル分離中'))
                     : new Float32Array(channels[0].length);
  if (!split) {
    for (const channel of channels) {
      for (let i=0; i<mono.length; i++) mono[i] += channel[i] / channels.length;
    }
  }
  return {voice:resample(mono, {from:44100,to:16000}), original:game ? mono : undefined};
}

export async function melody(voice, detectNotes, original) {
  if (gameFiles) {
    const {notes} = await runStage('game', {gameFiles, original}, [original.buffer]);
    return {notes, source:'browser-game'};
  }
  if (game) {
    const notes = await gameNotes(game, original, phase('GAME で音符を検出中'));
    return {notes, source:'browser-game'};
  }
  status('音高と音符の区切りを推定中…');
  if (tracker) {
    try {
      const frames = await track(tracker, voice);
      const notes = segment(voice, frames);
      if (notes.length) return {notes, source:'browser-swiftf0'};
    } catch {
      tracker.free();
      tracker = null;
    }
  }
  return {notes:detectNotes(resample(voice, {from:16000,to:8000})), source:'browser-yin'};
}

function tokenize(text) {
  return dictionary.tokenize(text).map(lyricWord);
}

function transcriptLine(chunk, offset = 0) {
  const [from, to] = chunk.timestamp;
  const text = trimLoops(chunk.text.trim(), from == null || to == null ? Infinity : to - from);
  const timestamp = chunk.timestamp.map(t => t == null ? null : t + offset);
  return {text, ...lyricReading(tokenize(text)), timestamp};
}

async function whisperGroups(voice) {
  status('歌詞認識モデルを読み込み中…');
  const {groups} = await runStage('whisper', {...deferred, voice});
  return groups.map(({start, end, chunks}) => ({start, end,
    lines:chunks.map(chunk => transcriptLine(chunk, start / 16000)).filter(line => line.text)}));
}

export async function verifyLyrics(voice, file) {
  const groups = await whisperGroups(voice);
  try {
    const {scores} = await runStage('align', {file, voice, refine:true});
    status('歌詞を再確認中…');
    const words = repeatedWords(groups, dictionary);
    let verified = 0;
    const lines = refine(groups, scores, tokenize, (start, end) => {
      verified++;
      return chibiChunks(verifier, voice.subarray(start, end), () => {}, words)[0]?.text ?? '';
    });
    const times = kanaTimes(scores, lines.map(l => l.alignmentKana ?? l.kana).join(''));
    if (times) return {lines, times, verified};
  } catch (error) {
    console.warn(error);
  }
  return {lines:groups.flatMap(g => g.lines), times:null, verified:0};
}

export async function recognize(voice) {
  if (deferred) return (await whisperGroups(voice)).flatMap(g => g.lines);
  const progress = phase('歌詞を認識中');
  if (activeAsr === 'chibi') {
    return chibiChunks(recognizer, voice, progress).map(chunk => transcriptLine(chunk));
  }
  const lines = [];
  const ranges = speechRanges(voice);
  const chunks = ranges.reduce((n, [a, b]) =>
    n + 1 + Math.ceil(Math.max(0, b - a - 28 * 16000) / (20 * 16000)), 0);
  let done = 0;
  if (chunks) progress(0, chunks);
  for (const [start, end] of ranges) {
    const result = await recognizer(voice.subarray(start, end), {
      streamer:{put() {}, end() { progress(++done, chunks); }},
      language:'ja', task:'transcribe', chunk_length_s:28, stride_length_s:4, return_timestamps:true,
    });
    for (const chunk of result.chunks) {
      const line = transcriptLine(chunk, start / 16000);
      if (line.text) lines.push(line);
    }
  }
  return lines;
}

export async function align(file, voice, kana) {
  let model;
  try {
    status('カナの時刻推定モデルを読み込み中…');
    if (staged) {
      const {times} = await runStage('align', {file, voice, kana});
      return times;
    }
    model = await load(await file.arrayBuffer(), {...options,
      sessionOptions:{enableCpuMemArena:false, enableMemPattern:false}});
    return kanaTimes(await emissions(model, voice, phase('カナの時刻を推定中')), kana);
  } catch (error) {
    console.warn(error);
    return null;
  } finally {
    model?.free();
  }
}
