// Remove only complete 20-second Whisper strides. Keep four seconds of
// context on each side and return the original timeline for timestamps.
export function speechRanges(samples, independent = false) {
  const stride = 20 * 16000, context = 4 * 16000;
  let start = 0, quietStart = 0;
  const ranges = [];
  for (let i = 0; i <= samples.length; i++) {
    if (i < samples.length && Math.abs(samples[i]) <= 1e-6) continue;
    if (i === samples.length && quietStart === 0) return [];
    if (i - quietStart < stride) { quietStart = i + 1; continue; }
    const left = quietStart ? quietStart + context : 0;
    const right = i === samples.length ? i : i - context;
    const skip = Math.floor((right - left) / stride) * stride;
    if (skip > 0) {
      if (left > start) ranges.push([start, left]);
      start = left + skip;
    }
    quietStart = i + 1;
  }
  if (start < samples.length) ranges.push([start, samples.length]);
  if (!independent) return ranges;
  const windows = [];
  const step = 28 * 16000;
  for (const [start, end] of ranges) {
    for (let i = start; i < end; i += step) windows.push([i, Math.min(end, i + step)]);
  }
  return windows;
}

// A stalled decoder can fill a chunk with hundreds of identical tokens.
// Keep short refrains and never run this on user-supplied text.
export function trimLoops(text, duration = Infinity) {
  const trimmed = text.replace(/(.{1,24}?)\1{11,}/gu, (run, unit) =>
    Array.from(run).length >= 80 ? unit.repeat(4) : run);
  // Ignore small variations in a runaway English loop, but keep real
  // refrains when timing is unknown or the words fit in the segment.
  if (!(duration > 0 && Number.isFinite(duration))) return trimmed;
  return trimmed.replace(/[a-zA-Z][a-zA-Z' ,.!?]{79,}/gu, run => {
    const words = Array.from(run.matchAll(/[a-zA-Z]+(?:'[a-zA-Z]+)*/g));
    const budget = Math.max(12, Math.ceil(duration * 6));
    if (words.length < 2 * budget) return run;
    const unique = new Set(words.map(word => word[0].toLowerCase()));
    if (unique.size * 8 > words.length) return run;
    return run.slice(0, words[budget].index);
  }).trim();
}
