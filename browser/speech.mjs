// Choose quiet cuts without adding Whisper calls. Each cut is on a 40 ms
// grid. Score 240 ms of local power and penalize deviations from an even
// split so a quiet intro or outro cannot leave a very short window.
function quietWindows(samples, start, end) {
  const hop = 640, min = 350, max = 700; // 14–28 seconds
  const span = (end - start) / hop;
  const count = Math.ceil(span / max);
  if (count <= 1) return [[start, end]];
  const penalty = length => ((length - span / count) / 100) ** 2;
  let paths = [{at:0, score:0, cuts:[start]}];
  for (let k = 1; k < count; k++) {
    const next = [];
    const lo = Math.max(k * min, Math.ceil(span - (count - k) * max));
    const hi = Math.min(k * max, Math.floor(span - (count - k) * min));
    for (let at = lo; at <= hi; at++) {
      let parent, best = Infinity;
      for (const path of paths) {
        const length = at - path.at;
        if (length < min || length > max) continue;
        const score = path.score + penalty(length);
        if (score < best) { best = score; parent = path; }
      }
      if (!parent) continue;
      const cut = start + at * hop;
      let power = 0;
      for (let i = cut - 3 * hop; i < cut + 3 * hop; i++) power += samples[i] ** 2;
      const score = best + Math.log(1e-5 + power / (6 * hop));
      next.push({at, score, cuts:[...parent.cuts, cut]});
    }
    paths = next;
  }
  for (const path of paths) path.score += penalty(span - path.at);
  const {cuts} = paths.reduce((a, b) => a.score <= b.score ? a : b);
  return cuts.map((from, i) => [from, cuts[i + 1] ?? end]);
}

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
  return ranges.flatMap(([start, end]) => quietWindows(samples, start, end));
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
