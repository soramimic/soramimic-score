import separate, {models} from '@audio/neural-separate';

// SCNet expects one scale for the whole mix. Compute it without retaining
// another copy of the track. The browser supplies mono or stereo at 44.1 kHz.
function levels(left, right = left) {
  let sum = 0;
  for (let i = 0; i < left.length; i++) sum += (left[i] + right[i]) / 2;
  const mean = sum / left.length;
  let variance = 0;
  for (let i = 0; i < left.length; i++) variance += ((left[i] + right[i]) / 2 - mean) ** 2;
  return [mean, Math.sqrt(variance / Math.max(1, left.length - 1)) + 1e-8];
}

// Blend windows in order. Both strides leave at least the fade length
// but less than half a window of overlap. When inference runs in another
// worker we can prepare one more window while awaiting the current one.
export async function separateVocals(channels, session, fast, progress, vocalOnly = false, pipeline = false) {
  const length = channels[0].length;
  const mono = new Float32Array(length);
  if (!length) return mono;
  const [mean, scale] = levels(...channels);
  const size = models.scnet.segment;
  const stride = Math.floor(size * (fast ? .85 : .7));
  const overlap = size - stride;
  const pad = length > 2 * overlap ? overlap : 0;
  const fade = Math.floor(size * .1);
  const count = 1 + Math.max(0, Math.ceil((length + 2 * pad - size) / stride));
  async function windowAt(k) {
    const start = k * stride - pad;
    const n = Math.min(size, length + pad - start);
    const input = channels.map(channel => {
      const part = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const j = start + i;
        const index = j < 0 ? -j : j >= length ? 2 * length - 2 - j : j;
        part[i] = (channel[index] - mean) / scale;
      }
      return part;
    });
    // The library handles the final partial window and stereo duplication.
    const {stems} = await separate(input, {
      sampleRate:44100,
      ...(vocalOnly ? {
        model:{url:'local', targets:['vocals']}, modelType:'complex',
        window:'ones', normalized:true, segment:size, frames:models.scnet.frames,
      } : {model:'scnet'}),
      targets:['vocals'], standardize:false,
      step:1, session:() => ({...session, free:undefined}),
    });
    return {vocals:stems.vocals, start, n};
  }
  let previous, pending;
  for (let k = 0; k < count; k++) {
    progress(k, count);
    const current = pending ?? windowAt(k);
    const last = k === count - 1;
    if (pipeline && !last) {
      pending = windowAt(k + 1);
      pending.catch(() => {}); // Both windows can fail together.
    }
    const {vocals, start, n} = await current;
    const end = Math.min(last ? n : stride, length - start);
    for (let i = Math.max(0, -start); i < end; i++) {
      const before = previous && i < overlap ? Math.min(1, (overlap - i - 1) / (fade - 1)) : 0;
      const after = previous ? Math.min(1, i / (fade - 1)) : 1;
      for (let c = 0; c < 2; c++) {
        const prior = before ? previous[c][stride + i] * before : 0;
        const value = (prior + vocals[c][i] * after) / (before + after);
        // Match the float32 rounding of per-channel reconstruction and gain.
        mono[start + i] += Math.fround(Math.fround(value) * scale) / 2;
      }
    }
    previous = vocals;
  }
  return mono;
}
