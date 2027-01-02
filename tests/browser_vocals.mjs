import assert from 'node:assert/strict';
import {separateVocals} from '../browser/vocals.mjs';
import separate, {models} from '../browser/node_modules/@audio/neural-separate/separate.js';

// Simulate an estimate with a different gain in each window so a seam,
// an incorrect denominator or a dropped tail changes the expected samples.
function estimator(vocalOnly = false) {
  let iteration = 0;
  return {
    async run({mix_spec}) {
      const spec = mix_spec.data;
      const data = new Float32Array(spec.length * (vocalOnly ? 1 : 4));
      const gain = .25 * ++iteration;
      for (let i = 0; i < spec.length; i++) data[data.length - spec.length + i] = spec[i] * gain;
      return {result:{data}};
    },
  };
}

const size = models.scnet.segment;
for (const [length, count, fast] of [[5555, 1, true], [size + 1000, 2, false], [2 * size, 2, true]]) {
  const channels = Array.from({length:count}, (_, c) =>
    Float32Array.from({length}, (_, i) => .1 + Math.sin(i * .01 + c) * .3));
  const reference = estimator();
  const {stems} = await separate(channels, {
    sampleRate:44100, model:'scnet', targets:['vocals'],
    step:fast ? .85 : .7, session:() => reference,
  });
  const expected = new Float32Array(length);
  for (const ch of stems.vocals) {
    for (let i = 0; i < length; i++) expected[i] += ch[i] / 2;
  }
  const progress = [];
  const actual = await separateVocals(channels, estimator(), fast, (i, n) => progress.push([i,n]));
  assert.deepEqual(progress.at(-1), [progress.length - 1, progress.length]);
  assert.ok(expected.some(x => x !== 0));
  assert.ok(Buffer.from(actual.buffer).equals(Buffer.from(expected.buffer)), 'unexpected waveform difference');
  if (fast) {
    const vocals = await separateVocals(channels, estimator(true), fast, () => {}, true);
    assert.ok(Buffer.from(vocals.buffer).equals(Buffer.from(expected.buffer)));
    if (count === 2) {
      // Complete the second window before the first. Only two windows
      // may be in flight, and the output must still be in sample order.
      const model = estimator(true);
      let active = 0, peak = 0, calls = 0;
      const delayed = {async run(feeds) {
        peak = Math.max(peak, ++active);
        const first = ++calls === 1;
        const output = await model.run(feeds);
        if (first) await new Promise(resolve => setTimeout(resolve, 0));
        active--;
        return output;
      }};
      const piped = await separateVocals(channels, delayed, true, () => {}, true, true);
      assert.equal(peak, 2);
      assert.equal(calls, progress.length);
      assert.ok(Buffer.from(piped.buffer).equals(Buffer.from(expected.buffer)));
      const failed = {async run() { throw new Error('model failure'); }};
      await assert.rejects(separateVocals(channels, failed, true, () => {}, true, true), /model failure/);
    }
  }
}

// Never apply the channel layout of the pinned graph to a different model.
const {vocalGraph} = await import('../browser/scnet.mjs');
assert.throws(() => vocalGraph(new Uint8Array([8, 8])), /Unsupported SCNet/);
