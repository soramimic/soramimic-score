// Only suggest words independently recognized in multiple windows.
export function repeatedWords(groups, dictionary) {
  const counts = new Map();
  for (const {lines} of groups) {
    const seen = new Set();
    for (const line of lines) {
      for (const {surface_form:word, pos} of dictionary.tokenize(line.text)) {
        if (['名詞', '形容詞', '動詞', '副詞'].includes(pos) &&
            /^[ぁ-ゖァ-ヴー一-龯々]{2,16}$/u.test(word)) seen.add(word);
      }
    }
    for (const word of seen) counts.set(word, (counts.get(word) ?? 0) + 1);
  }
  return [...counts].filter(([, n]) => n >= 2).slice(0, 64).map(([word]) => word);
}

function recognize(model, pcm, words) {
  if (words.length) {
    try {
      return model.recognize(pcm, {words});
    } catch {
      // A dictionary word can contain a character outside the model vocabulary.
    }
  }
  return model.recognize(pcm);
}

// Use bounded full-context windows. The model's attention memory grows
// quadratically with duration. Keep absolute offsets across silent windows.
export function chibiChunks(model, voice, progress, words = []) {
  const rate = 16000, step = 30 * rate;
  const total = Math.ceil(voice.length / step);
  const chunks = [];
  for (let i = 0; i < voice.length; i += step) {
    progress(i / step, total);
    const samples = voice.subarray(i, i + step);
    if (!samples.some(v => Math.abs(v) > 1e-6)) continue;
    const pcm = Int16Array.from(samples, v =>
      Math.max(-32768, Math.min(32767, Math.round(v * 32768))));
    const text = recognize(model, pcm, words).text.trim();
    if (text) chunks.push({text, timestamp:[i / rate, (i + pcm.length) / rate]});
  }
  if (total) progress(total, total);
  return chunks;
}
