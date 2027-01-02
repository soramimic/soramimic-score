import protobuf from 'protobufjs/minimal.js';

// Read only the envelopes of length-delimited protobuf fields, skipping
// weights and operators without decoding or copying their contents.
function* fields(bytes, number) {
  const reader = protobuf.Reader.create(bytes);
  while (reader.pos < reader.len) {
    const pos = reader.pos;
    const tag = reader.uint32();
    if (tag === number * 8 + 2) {
      const data = reader.bytes();
      yield {pos, data};
    } else reader.skipType(tag & 7);
  }
}

export function omitAttentionOutputs(bytes) {
  // ModelProto.graph (7), GraphProto.output (12), ValueInfoProto.name (1).
  // GraphProto.value_info (13) has the same type as output. Keep attention
  // tensors internal so ORT can reuse their memory across encoder layers.
  const decoder = new TextDecoder();
  for (const {data:graph} of fields(bytes, 7)) {
    const outputs = [];
    for (const {pos, data} of fields(graph, 12)) {
      const name = fields(data, 1).next().value;
      if (!name || graph[pos] !== 12 * 8 + 2) return bytes;
      outputs.push([pos, decoder.decode(name.data)]);
    }
    if (!outputs.some(([, name]) => name === 'last_hidden_state')) return bytes;
    for (const [pos, name] of outputs) {
      if (/^encoder_attentions\.\d+$/.test(name)) graph[pos] = 13 * 8 + 2;
    }
  }
  return bytes;
}

// Adapt just the pinned Whisper encoders in memory. The shared browser
// cache always stores the original responses.
export function whisperCache(cache, encoderURL, load) {
  return {
    async match(key) {
      const hit = await cache?.match(key);
      if (key !== encoderURL) return hit;
      const bytes = hit ? new Uint8Array(await hit.arrayBuffer()) : await load(key);
      return new Response(omitAttentionOutputs(bytes));
    },
    async put(key, response) { return cache?.put(key, response); },
  };
}

// Keep the prepared files available even on origins without Cache Storage.
// Only instantiate the large WASM sessions once separation has finished.
export async function prepareWhisperFiles(store, root, request = fetch) {
  const files = new Map();
  for (const file of ['tokenizer.json', 'tokenizer_config.json', 'config.json',
                      'generation_config.json', 'preprocessor_config.json',
                      'onnx/encoder_model_quantized.onnx', 'onnx/decoder_model_merged_quantized.onnx']) {
    const url = root + file;
    if (await store?.match(url)) continue;
    const response = await request(url);
    if (!response.ok) throw new Error('Missing ' + file);
    if (store) {
      try {
        await store.put(url, response);
        continue;
      } catch {
        // Cache quota can be lower than the size of a single model.
        if (response.bodyUsed) {
          const retry = await request(url);
          if (!retry.ok) throw new Error('Missing ' + file);
          files.set(url, await retry.blob());
          continue;
        }
      }
    }
    files.set(url, await response.blob());
  }
  return {files, ...localFiles(store, files)};
}

export function localFiles(store, files) {
  return {
    async match(url) {
      return files.has(url) ? new Response(files.get(url)) : store?.match(url);
    },
    async put(url, response) { return store?.put(url, response); },
  };
}
