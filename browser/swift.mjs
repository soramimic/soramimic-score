// SwiftF0 0.3.0. Keep the frame grid across calls, including the context
// needed by the spectrogram and the convolutional layers at both edges.
const HOP = 256, PERIOD = HOP / 16000;
export const MODEL_URL = 'https://raw.githubusercontent.com/lars76/swift-f0/9495fd31a532c28aa799fb24b93df77dd8bd7d31/swift_f0/model.onnx';

function tensor(data, dims = []) {
  return {data, dims, type:'float32'};
}

export async function track(session, samples) {
  const n = Math.floor(samples.length / HOP);
  const hz = new Float32Array(n), confidence = new Float32Array(n);
  for (let i = 0; i < n; i += 1500) {
    const first = Math.max(0, i - 11), end = Math.min(i + 1500, n);
    const audio = samples.subarray(first * HOP, (end + 10) * HOP);
    const result = await session.run({
      audio:tensor(audio, [1, audio.length]),
      fmin:tensor(Float32Array.of(70)), fmax:tensor(Float32Array.of(1100)),
    });
    for (let j = i; j < end; j++) {
      hz[j] = result.pitch.data[j - first];
      confidence[j] = result.confidence.data[j - first];
      if (!Number.isFinite(hz[j]) || !Number.isFinite(confidence[j])) {
        throw new Error('Invalid SwiftF0 output');
      }
    }
  }
  return {hz, confidence};
}

// Apply the confidence head's bias in logit space without modifying the
// downloaded model. The model masks frequencies outside the requested range.
export function segment(samples, {hz, confidence}, bias = 0.75) {
  const n = hz.length, level = new Float32Array(n), weight = new Float32Array(n);
  let previous = 0;
  for (let i = 0; i < n; i++) {
    let power = 0, peak = 0;
    for (let j = i * HOP; j < (i + 1) * HOP; j++) {
      power += samples[j] ** 2;
      peak = Math.max(peak, Math.abs(samples[j]));
    }
    level[i] = 10 * Math.log10(1e-14 + (power + previous) / (2 * HOP));
    previous = power;
    const c = confidence[i];
    if (peak >= 0.001 && hz[i] > 0 && c > 0) weight[i] = c / (c + (1 - c) * Math.exp(-bias));
  }

  // Score each output semitone directly. Cap the cost of a pitch outlier
  // so a short slide cannot dominate the stable portion of a note.
  // Starting a note costs four frames. A local energy dip favors
  // a rest, allowing two attacks at the same pitch to remain distinct.
  const costs = new Float64Array(53).fill(Infinity), starts = new Int32Array(costs.length);
  const pitch = new Int16Array(n).fill(-1), back = new Int32Array(n);
  let best = 0;
  for (let i = 0; i < n; i++) {
    const w = weight[i], c = Math.max(0.01, Math.min(w, 0.99));
    const midi = w ? 69 + 12 * Math.log2(hz[i] / 440) : 0;
    let left = level[i], right = level[i];
    for (let j = 1; j <= 4; j++) {
      if (i >= j) left = Math.max(left, level[i - j]);
      if (i + j < n) right = Math.max(right, level[i + j]);
    }
    const cost = Math.log((1 - c) / c) + Math.max(0, Math.min(left, right) - level[i] - 2);
    let next = best;
    for (let k = 0; k < costs.length; k++) {
      if (costs[k] > best + 4) {
        costs[k] = best + 4;
        starts[k] = i;
      }
      costs[k] += cost + w * Math.min(1, Math.abs(35 + k - midi));
      if (costs[k] < next) {
        next = costs[k];
        back[i] = starts[k];
        pitch[i] = k;
      }
    }
    best = next;
  }
  const notes = [];
  for (let end = n; end > 0;) {
    const bin = pitch[end - 1];
    if (bin < 0) { end--; continue; }
    const start = back[end - 1];
    let quality = 0;
    for (let j = start; j < end; j++) quality += weight[j];
    if (end - start >= 3) notes.push([start * PERIOD, end * PERIOD, 35 + bin, quality / (end - start)]);
    end = start;
  }
  return notes.reverse();
}
