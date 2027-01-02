import separate, {models, REVISIONS} from '@audio/neural-separate';
import {load, fetchModel} from '@audio/neural-runtime';
import resample from '@audio/resample-sinc';
import {env, pipeline} from './node_modules/@huggingface/transformers/dist/transformers.web.min.js';
const base = new URL('./', self.location.href).href;
env.allowLocalModels = false;
env.backends.onnx.wasm.wasmPaths = base;
const threads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
env.backends.onnx.wasm.numThreads = threads;
const status = progress => postMessage({progress});

let session, recognizer, dictionary;
export async function prepare(split, auto) {
  if (split && !session) {
    status('ボーカル分離モデルを読み込み中…');
    const {repo, file} = models.scnet;
    const bytes = await fetchModel('https://huggingface.co/' + repo + '/resolve/' + REVISIONS.scnet + '/' + file);
    session = await load(bytes, {backend:'wasm', threads, wasmPaths:base,
      sessionOptions:{enableCpuMemArena:false, enableMemPattern:false}});
  }
  if (auto && !recognizer) {
    status('日本語の読み辞書を準備中…');
    dictionary ??= await new Promise((resolve, reject) => {
      kuromoji.builder({dicPath:'dict/'}).build((err, value) => err ? reject(err) : resolve(value));
    });
    status('歌詞認識モデルを読み込み中…');
    recognizer = await pipeline('automatic-speech-recognition', 'Xenova/whisper-base', {
      revision:'64da57285918e20ea79ea5c88eed7197933abaa8', device:'wasm', dtype:'q8',
    });
  }
}

export async function analyze(channels, split, auto, fast = false) {
  if (split) {
    const {stems} = await separate(channels, {
      sampleRate:44100, model:'scnet', targets:['vocals'],
      // Keep at least the 10% crossfade at each segment boundary.
      step:fast ? 0.85 : 0.5,
      session:() => ({...session, free:undefined}),
      progress:({chunk,totalChunks}) => status('ボーカル分離中 ' + chunk + ' / ' + totalChunks),
    });
    channels = stems.vocals;
  }
  const mono = new Float32Array(channels[0].length);
  for (const channel of channels) {
    for (let i=0; i<mono.length; i++) mono[i] += channel[i] / channels.length;
  }
  const voice = resample(mono, {from:44100,to:16000});
  if (split) {
    const preview = voice.slice();
    postMessage({vocals:preview}, [preview.buffer]);
  }
  const lines = [];
  if (auto) {
    status('歌詞を認識中…');
    const result = await recognizer(voice, {
      language:'ja', task:'transcribe', chunk_length_s:28, stride_length_s:4, return_timestamps:true,
    });
    for (const chunk of result.chunks) {
      const text = chunk.text.trim();
      const kana = dictionary.tokenize(text).map(t => t.pronunciation || t.reading || t.surface_form)
        .join('').replace(/[^ぁ-ゖァ-ヴー]/gu,'');
      if (text) lines.push({text, kana, timestamp:chunk.timestamp});
    }
    postMessage({transcript:lines});
  }
  return {lines:lines.filter(line => line.kana), samples:resample(voice,{from:16000,to:8000})};
}
