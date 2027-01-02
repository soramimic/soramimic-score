import assert from 'node:assert/strict';
import {speechRanges, trimLoops} from '../browser/speech.mjs';
import {segment, track} from '../browser/swift.mjs';

const rate = 16000;
const voice = new Float32Array(50 * rate);
assert.deepEqual(speechRanges(voice), []);
voice[rate] = 0.1;
voice[45 * rate] = 0.1;
const ranges = speechRanges(voice);
assert.equal(ranges.length, 2);
assert.equal(ranges[1][0] - ranges[0][1], 20 * rate);
assert.ok(ranges[0][1] >= 5 * rate && ranges[1][0] <= 41 * rate);
assert.deepEqual(speechRanges(voice, true), ranges);
voice.fill(0.01);
assert.deepEqual(speechRanges(voice, true), [[0, 25 * rate], [25 * rate, voice.length]]);
assert.deepEqual(speechRanges(voice), [[0, voice.length]]);

voice.fill(0, 23 * rate, 23.5 * rate);
const [[, cut], [resume]] = speechRanges(voice, true);
assert.equal(cut, resume);
assert.ok(cut >= 23 * rate && cut <= 23.5 * rate);
for (const length of [28 * rate, 28 * rate + 1, 240 * rate + 3]) {
  const windows = speechRanges(new Float32Array(length).fill(0.2), true);
  assert.equal(windows.length, Math.ceil(length / (28 * rate)));
  let cursor = 0;
  for (const [start, end] of windows) {
    assert.equal(start, cursor);
    assert.ok(end - start >= 14 * rate && end - start <= 28 * rate);
    cursor = end;
  }
  assert.equal(cursor, length);
}

// Return a frame identifier so a duplicated or missing overlap is visible.
const samples = Float32Array.from({length: 3012 * 256 + 100}, (_, i) => Math.floor(i / 256));
const frames = await track({
  async run({audio}) {
    const n = Math.floor(audio.data.length / 256);
    const data = Float32Array.from({length:n}, (_, i) => audio.data[i * 256]);
    return {pitch:{data}, confidence:{data:new Float32Array(n).fill(1)}};
  },
}, samples);
assert.equal(frames.hz.length, 3012);
assert.ok(frames.hz.every((hz, i) => hz === i));
await assert.rejects(track({
  async run() { return {pitch:{data:[]}, confidence:{data:[]}}; },
}, samples), /Invalid SwiftF0/);

const audio = new Float32Array(100 * 256).fill(0.3);
const hz = new Float32Array(100).fill(220);
const confidence = new Float32Array(100).fill(0.9);
const notes = () => segment(audio, {hz, confidence});
assert.equal(notes().length, 1);
audio.fill(0, 40 * 256, 60 * 256);
const attacks = notes();
assert.deepEqual(attacks.map(note => note[2]), [57, 57]);
assert.ok(attacks[0][1] < attacks[1][0]);
assert.ok(attacks.every(([start, end, , q]) => start < end && q > 0 && q <= 1));
audio.fill(0);
assert.deepEqual(notes(), []);

// Exercise the worker message protocol without loading any model or audio.
const {readFileSync} = await import('node:fs');
const {runInNewContext} = await import('node:vm');
const worker = readFileSync(new URL('../browser/worker.js', import.meta.url), 'utf8');
const calls = {vocals:0, recognize:0, melody:0};
const messages = [];
const pipeline = {
  prepare() {},
  vocals() { calls.vocals++; return {voice:new Float32Array(2)}; },
  recognize() { calls.recognize++; return [{text:'test', kana:'テスト'}]; },
  melody() { calls.melody++; return {notes:[], source:'browser-swiftf0'}; },
};
const scope = {
  self:{}, importScripts() {}, detectNotes() {}, pipeline, console,
  postMessage(message) { messages.push(message); },
  fetch() { return {arrayBuffer() {}}; },
  loadPyodide() {
    return {
      unpackArchive() {},
      runPython:() => () => ({toJs:() => ({}), destroy() {}}),
    };
  },
};
await runInNewContext(worker.replace("import('./inference.js')", 'pipeline'), scope);
const send = data => scope.self.onmessage({data:{fileId:1, split:true, fast:false, auto:true, lyrics:'', ...data}});
await send({prepare:true});
await send({lyrics:'あ'});
assert.deepEqual(calls, {vocals:1, recognize:0, melody:1});
await send({});
await send({lyrics:'い'});
assert.equal(messages.at(-1).hasReading, false);
await send({});
assert.equal(messages.at(-1).hasReading, true);
assert.equal(messages.at(-1).reused, true);
assert.deepEqual(calls, {vocals:1, recognize:1, melody:1});
await send({fast:true});
assert.equal(messages.at(-1).reused, false);
await send({fileId:2, fast:true});
await send({reset:true});
await send({fileId:2, fast:true});
assert.deepEqual(calls, {vocals:4, recognize:4, melody:4});

assert.equal(trimLoops('あ'.repeat(79)), 'あ'.repeat(79));
assert.equal(trimLoops('あいうえおかきく'.repeat(11)), 'あいうえおかきく'.repeat(11));
assert.equal(trimLoops('前' + 'あいう'.repeat(100) + '後'), '前' + 'あいう'.repeat(4) + '後');

// A brief high-confidence glitch should not become a separate note.
audio.fill(0.3);
hz.fill(440, 42, 45);
assert.deepEqual(notes().map(n => n[2]), [57]);
hz.fill(440, 50);
assert.deepEqual(notes().map(n => n[2]), [57, 69]);
audio.fill(0);
audio.fill(0.3, 0, 2 * 256);
assert.deepEqual(notes(), []);

// Local ONNX selection is atomic, including cleanup after a partial failure.
const {openGame, gameNotes, roundPitches, splitPitch, phrasePitches} = await import('../browser/game.mjs');
const models = ['encoder','segmenter','bd2dur','estimator'].map(name =>
  ({name:name + '.onnx', arrayBuffer:async () => name}));
let released = 0;
await assert.rejects(openGame(models.slice(1), () => assert.fail()), /Missing GAME/);
await assert.rejects(openGame(models, async name => {
  if (name === 'bd2dur') throw new Error('bad graph');
  return {free() { released++; }};
}), /bad graph/);
assert.equal(released, 2);

// Only a borderline pitch can follow a strong pitch class in another
// octave. Preserve timing, presence, range and ordinary short-clip rounding.
{
  const rows = pitches => pitches.map((p, i) => [i, i + .5, p, 1]);
  const stable = Array(30).fill(72);
  const uncertain = [60.55, 59.45, 60.95, 58.49];
  assert.deepEqual(roundPitches(rows([...stable, ...uncertain])),
                   rows([...stable, 60, 60, 61, 58]));
  assert.deepEqual(roundPitches(rows([72, 60.55])), rows([72, 61]));
  const extremes = [...Array(32).fill(11), ...Array(32).fill(8), -.49, 127.49];
  assert.deepEqual(roundPitches(rows(extremes)).slice(-2).map(n => n[2] + 0), [0, 127]);
}

let windowIndex = 0;
const fake = {
  encoder:{run({waveform}) {
    assert.equal(waveform.data.length, 15 * 44100);
    return {maskT:{data:[1], dims:[1,1]}};
  }},
  segmenter:{run() { return {}; }},
  bd2dur:{run() {
    const data = windowIndex++ ? [0.5,1,13.5] : [13.5,1,0.5];
    return {durations:{data}, maskN:{data:[1,1,1]}};
  }},
  estimator:{run() {
    return {scores:{data:[55,64.2,71]}, presence:{data:[0,1,0]}};
  }},
};
const calls2 = [];
const stitched = await gameNotes(fake, new Float32Array(28 * 44100), (i,n) => calls2.push([i,n]));
assert.deepEqual(calls2, [[0,2],[1,2]]);
assert.deepEqual(stitched, [[13.5,14.5,64,1]]);

// Both estimates pass their own midpoint gate. Trimming at the later
// start must not leave a fraction of a sample from the earlier estimate.
windowIndex = 0;
const seam = {...fake, bd2dur:{run() {
  const data = windowIndex++ ? [.5000003,1.2,13.2999997] : [13.5,.8,.7];
  return {durations:{data}, maskN:{data:[1,1,1]}};
}}};
const joined = await gameNotes(seam, new Float32Array(28 * 44100), () => {});
assert.equal(joined.length, 1);
assert.ok(Math.abs(joined[0][0] - 13.5000003) < 1e-8);
assert.ok(Math.abs(joined[0][1] - 14.7000003) < 1e-8);

const overflow = Array.from({length:20}, (_,i) => i % 2 ? 'go, go now, go now!' : 'go now go now.').join(' ');
assert.equal(trimLoops(overflow, 2).match(/[a-z]+/gi).length, 12);
assert.equal(trimLoops(overflow, 30), trimLoops(overflow));

const {emissions, kanaTimes} = await import('../browser/kana.mjs');
const id = s => s.charCodeAt(0) - 0x30a0;
const peaks = new Float32Array(93 * 5).fill(-100);
[0,id('ア'),0,id('ア'),id('イ')].forEach((token,i) => { peaks[i * 93 + token] = 0; });
assert.deepEqual(kanaTimes(peaks, 'あアイ'), [.02,.06,.08]);
assert.equal(kanaTimes(peaks.subarray(0, 186), 'アア'), null);
assert.equal(kanaTimes(peaks, 'abc'), null);
const probe = new Float32Array(501 * 320);
probe[500 * 320] = 1;
const output = await emissions({async run({audio}) {
  const data = new Float32Array(599 * 93);
  data[50 * 93] = audio.data[16000];
  return {emissions:{data, dims:[1,599,93]}};
}}, probe, () => {});
assert.equal(output.length, 501 * 93);
assert.equal(output[0], 0);
assert.equal(output[500 * 93], 1);

import {chibiChunks, repeatedWords} from '../browser/chibi.mjs';
const recording = new Float32Array(61 * rate);
recording.set([-1.2, .5, 1.2]);
recording[60 * rate] = .125;
const windows = [], progress = [];
const chunks = chibiChunks({
  recognize(pcm) {
    windows.push(pcm.length);
    if (windows.length === 1) assert.deepEqual([...pcm.slice(0, 3)], [-32768, 16384, 32767]);
    return {text:' あ '};
  },
}, recording, (...step) => progress.push(step));
assert.deepEqual(windows, [30 * rate, rate]);
assert.deepEqual(chunks, [{text:'あ', timestamp:[0, 30]}, {text:'あ', timestamp:[60, 61]}]);
assert.deepEqual(progress.at(-1), [3, 3]);

// Recheck only the three least supported windows and retain their original
// positions even when recognition runs in a different order.
import {lyricReading, lyricWord, refine} from '../browser/refine.mjs';
{
  const particle = lyricWord({surface_form:'を', pos:'助詞', pronunciation:'ヲ'});
  const today = lyricWord({surface_form:'今日', reading:'キョウ', pronunciation:'キョー'});
  const loan = lyricWord({surface_form:'キー', reading:'キー', pronunciation:'キー'});
  assert.deepEqual(lyricReading([today, particle, loan]),
    {kana:'キョーオキー', alignmentKana:'キョーヲキー', writtenKana:'キョウオキー'});
  const literal = lyricWord({surface_form:'ヲ', pos:'名詞'});
  assert.deepEqual(lyricReading([literal]), {kana:'ヲ'});
  assert.deepEqual(lyricReading([literal, particle]), {kana:'ヲオ', alignmentKana:'ヲヲ'});
  const scores = new Float32Array(93).fill(-20);
  scores[0] = 0;
  scores[82] = 12; // ヲ
  const groups = [{start:0, end:320, lines:[{text:'あ', kana:'ア'}]}];
  const words = s => s === 'を' ? [particle] : [['あ', 'ア']];
  assert.deepEqual(refine(groups, scores, words, () => 'を'),
    [{text:'を', kana:'オ', alignmentKana:'ヲ', timestamp:[0, .02]}]);
}

{
  const scores = new Float32Array(93 * 4).fill(-20);
  const groups = [0, 1, 2, 3].map(i => {
    scores[i * 93] = 0;
    scores[i * 93 + (i ? 4 : 2)] = i + 8;
    return {start:i * 320, end:(i + 1) * 320, lines:[{text:'あ', kana:'あ'}]};
  });
  const calls = [];
  const words = s => [...s].map(c => [c, c]);
  const lines = refine(groups, scores, words, start => {
    calls.push(start);
    return start === 640 ? '' : 'い';
  });
  assert.deepEqual(calls, [960, 640, 320]);
  assert.deepEqual(lines.map(l => l.kana), ['あ', 'い', 'あ', 'い']);
  assert.deepEqual(lines[1].timestamp, [.02, .04]);
  assert.equal(lines[0], groups[0].lines[0]);
  assert.equal(lines[2], groups[2].lines[0]);
}

// Strong matches on both sides of shared words can come from opposite
// models. Do not replace the entire phrase when only one part is better.
{
  const scores = new Float32Array(93 * 3).fill(-20);
  for (const [i, id] of [2, 4, 6].entries()) {
    scores[i * 93] = 0;
    scores[i * 93 + id] = 10;
  }
  const tokenize = s => [...s].map(c => [c, c]);
  const groups = [{start:0, end:960, lines:[{text:'あいえ', kana:'あいえ'}]}];
  assert.equal(refine(groups, scores, tokenize, () => 'おいう')[0].text, 'あいう');
}

{
  const groups = ['青空 夕日 夕日', '青空'].map(text => ({lines:[{text}]}));
  const words = repeatedWords(groups, {
    tokenize:text => text.split(' ').map(surface_form => ({surface_form, pos:'名詞'})),
  });
  assert.deepEqual(words, ['青空']);
  const calls = [];
  const model = {recognize(pcm, options) {
    calls.push(options);
    if (options) throw Error('unsupported character');
    return {text:'あ'};
  }};
  assert.equal(chibiChunks(model, Float32Array.of(.1), () => {}, words)[0].text, 'あ');
  assert.deepEqual(calls, [{words:['青空']}, undefined]);
}

// Segment-level repetition is only discarded with independent evidence
// across the entire window. An ordinary repeat elsewhere must survive.
{
  const lines = Array.from({length:10}, (_, i) =>
    ({text:'あ', kana:'ア', timestamp:[2 * i, 2 * i + 2]}));
  const groups = [{start:0, end:320000, lines},
    {start:320000, end:320320, lines:[{text:'い', kana:'イ'}]}];
  const scores = new Float32Array(1001 * 93).fill(-10);
  for (let i = 0; i <= 1000; i++) scores[i * 93] = 0;
  scores[1000 * 93 + 4] = 10;
  const check = () => refine(groups, scores, s => s ? [[s, s]] : [], () => '');
  assert.deepEqual(check(), groups[1].lines);
  scores[999 * 93 + 2] = 1;
  assert.equal(check().length, 11);
  scores[999 * 93 + 2] = -10;
  lines[4].timestamp[0] += .2;
  assert.equal(check().length, 11);
  lines[4].timestamp[0] -= .2;
  lines[3].text = 'い';
  assert.equal(check().length, 11);
}

// An attack and sustain within one detector note can have different periods.
{
  const voice = Float32Array.from({length:8000}, (_, i) =>
    Math.sin(2 * Math.PI * (i < 4000 ? 440 : 493.88) * i / 16000));
  assert.equal(splitPitch(voice, 0, .25, 69), 69);
  assert.equal(splitPitch(voice, .25, .5, 69), 71);
  assert.equal(splitPitch(voice, .3, .35, 69), 69);
  assert.equal(splitPitch(new Float32Array(8000), .25, .5, 69), 69);
}

// A matching context is not enough to overwrite a deliberate variation.
{
  const rows = Array.from({length:80}, (_, i) =>
    [i * .25, (i + 1) * .25, i === 20 ? 67 : 69]);
  const keys = rows.map(x => x[2]);
  const voice = new Float32Array(20 * 16000);
  assert.deepEqual(phrasePitches(voice, rows, 240), keys);
  for (let i = 80000; i < 84000; i++) voice[i] = Math.sin(2 * Math.PI * 440 * i / 16000);
  assert.deepEqual(phrasePitches(voice, rows, 240), Array(80).fill(69));
  assert.deepEqual(rows.map(x => x[2]), keys);
  assert.deepEqual(phrasePitches(voice, rows, null), keys);
  const other = rows.map(([s, e, k], i) => [s, e, i >= 40 ? 76 : k]);
  assert.deepEqual(phrasePitches(voice, other, 240), other.map(x => x[2]));
}
