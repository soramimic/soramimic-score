import assert from 'node:assert/strict';
import {omitAttentionOutputs, whisperCache} from '../browser/whisper.mjs';

// A small ONNX envelope with an opaque initializer containing tag-like bytes.
const field = (tag, bytes) => [tag * 8 + 2, bytes.length, ...bytes];
const output = name => field(12, field(1, [...new TextEncoder().encode(name)]));
const attention = output('encoder_attentions.0');
const weights = field(5, attention);
const model = (tag, primary = 'last_hidden_state') => new Uint8Array([
  8, 8, ...field(7, [...weights, ...output(primary), tag, ...attention.slice(1), ...output('extra')])
]);
const original = model(98);
const cache = {
  async match(key) { return new Response(key === 'config' ? 'ok' : original); }
};
const view = whisperCache(cache, 'encoder', () => assert.fail('unexpected fetch'));
assert.equal(await (await view.match('config')).text(), 'ok');
const bytes = new Uint8Array(await (await view.match('encoder')).arrayBuffer());
assert.deepEqual(bytes, model(106));
assert.deepEqual(omitAttentionOutputs(bytes), model(106));
assert.deepEqual(original, model(98));
assert.deepEqual(omitAttentionOutputs(model(98, 'other')), model(98, 'other'));
const uncached = whisperCache(undefined, 'encoder', async () => original.slice());
assert.equal(await uncached.match('other'), undefined);
assert.deepEqual(new Uint8Array(await (await uncached.match('encoder')).arrayBuffer()), model(106));
// Transformers.js attaches .catch() even if Cache Storage is unavailable.
await uncached.put('config', new Response('ok')).catch(assert.fail);
