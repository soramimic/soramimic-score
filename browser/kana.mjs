// ReazonSpeech kana projection, blank followed by U+30A1..U+30FC.
// Each 12-second window contributes its middle ten seconds at 50 Hz.
const width = 93;
export async function emissions(model, voice, progress) {
  const result = new Float32Array(Math.floor(voice.length / 320) * width);
  const audio = new Float32Array(192000);
  for (let i = 0; i < result.length; i += 500 * width) {
    progress(i / (500 * width), Math.ceil(result.length / (500 * width)));
    const pos = i / width * 320;
    const first = Math.max(0, pos - 16000);
    audio.fill(0);
    audio.set(voice.subarray(first, pos + 176000), first - pos + 16000);
    const {emissions} = await model.run({audio:{type:'float32', dims:[1, audio.length], data:audio}});
    if (emissions.dims.join(',') !== '1,599,93') throw new Error('Invalid kana projection');
    const count = Math.min(500 * width, result.length - i);
    result.set(emissions.data.subarray(50 * width, 50 * width + count), i);
  }
  return result;
}

export function kanaTimes(scores, text) {
  const frames = scores.length / width, states = text.length * 2 + 1;
  // Fall back to segment timing if the transcription cannot fit this audio.
  if (!text || text.length > frames || states * frames > 64000000) return null;
  const ids = new Uint8Array(states);
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    const kana = c >= 0x3041 && c <= 0x3096 ? c + 96 : c;
    if (kana < 0x30a1 || kana > 0x30fc || 'ヮヰヵヷヸヹヺ・'.includes(String.fromCharCode(kana))) return null;
    ids[i * 2 + 1] = kana - 0x30a0;
  }
  // Viterbi path through alternating blanks and characters. Adjacent
  // copies of the same character need an intervening blank.
  const back = new Uint8Array(frames * states);
  const best = new Float64Array(states).fill(-Infinity);
  best[0] = 0;
  for (let t = 0; t < frames; t++) {
    for (let j = Math.min(states - 1, 2 * t + 1); j >= 0; j--) {
      let from = j;
      if (j && best[j - 1] > best[from]) from = j - 1;
      if (j > 1 && ids[j] && ids[j] !== ids[j - 2] && best[j - 2] > best[from]) from = j - 2;
      best[j] = best[from] + scores[t * width + ids[j]];
      back[t * states + j] = j - from;
    }
  }
  let j = states - 1;
  if (best[j - 1] > best[j]) j--;
  if (!Number.isFinite(best[j])) return null;
  const times = new Array(text.length);
  for (let t = frames - 1; t >= 0; t--) {
    if (j % 2) times[(j - 1) / 2] = t / 50;
    j -= back[t * states + j];
  }
  return times;
}
