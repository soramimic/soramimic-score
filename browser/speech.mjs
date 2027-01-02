// Remove only complete 20-second Whisper strides. Keep four seconds of
// context on each side and return the original timeline for timestamps.
export function speechRanges(samples) {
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
  return ranges;
}

// A stalled decoder can fill a chunk with hundreds of identical tokens.
// Keep short refrains and never run this on user-supplied text.
export function trimLoops(text) {
  return text.replace(/(.{1,24}?)\1{11,}/gu, (run, unit) =>
    Array.from(run).length >= 80 ? unit.repeat(4) : run);
}
