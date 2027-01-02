// Use bounded full-context windows. The model's attention memory grows
// quadratically with duration. Keep absolute offsets across silent windows.
export function chibiChunks(model, voice, progress) {
  const rate = 16000, step = 30 * rate;
  const total = Math.ceil(voice.length / step);
  const chunks = [];
  for (let i = 0; i < voice.length; i += step) {
    progress(i / step, total);
    const samples = voice.subarray(i, i + step);
    if (!samples.some(v => Math.abs(v) > 1e-6)) continue;
    const pcm = Int16Array.from(samples, v =>
      Math.max(-32768, Math.min(32767, Math.round(v * 32768))));
    const text = model.recognize(pcm).text.trim();
    if (text) chunks.push({text, timestamp:[i / rate, (i + pcm.length) / rate]});
  }
  if (total) progress(total, total);
  return chunks;
}
