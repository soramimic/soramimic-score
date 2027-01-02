// YIN cumulative mean normalized difference, 8 kHz mono, 10 ms hop.
function detectNotes(samples) {
  const hop = 80, windowSize = 200, maxLag = 115;
  const difference = new Float64Array(maxLag + 1);
  const frames = [];
  let peak = 0;
  for (const value of samples) peak = Math.max(peak, Math.abs(value));
  const floor = Math.max(0.001, peak * 0.025);

  function estimate(start) {
    let energy = 0;
    for (let i = start; i < start + windowSize; i++) energy += samples[i] ** 2;
    if (energy < floor ** 2 * windowSize) return null;
    let total = 0;
    for (let lag = 1; lag <= maxLag; lag++) {
      let sum = 0;
      for (let i = start; i < start + windowSize; i++) {
        sum += (samples[i] - samples[i + lag]) ** 2;
      }
      total += sum;
      difference[lag] = total ? sum * lag / total : 1;
      const k = lag - 1;
      if (k < 7 || difference[k] > 0.25 || difference[k] > difference[k + 1]) continue;
      const left = difference[k - 1] - difference[k];
      const right = difference[k + 1] - difference[k];
      const period = k + 0.5 * (left - right) / (left + right || 1);
      return {pitch: 69 + 12 * Math.log2(8000 / period / 440), quality: 1 - difference[k]};
    }
    return null;
  }

  for (let start = 0; start + windowSize + maxLag <= samples.length; start += hop) {
    frames.push(estimate(start));
  }
  // Fill short tracking dropouts only when both sides agree on pitch.
  for (let i = 1; i < frames.length; i++) {
    if (frames[i] || !frames[i - 1]) continue;
    let j = i + 1;
    while (j < frames.length && !frames[j]) j++;
    const before = frames[i - 1], after = frames[j];
    if (j - i <= 2 && after && Math.abs(before.pitch - after.pitch) < 0.6) {
      frames.fill({pitch:(before.pitch + after.pitch) / 2,
                   quality:Math.min(before.quality, after.quality)}, i, j);
    }
    i = j;
  }

  const notes = [];
  for (let start = 0; start < frames.length;) {
    if (!frames[start]) { start++; continue; }
    let end = start + 1;
    while (end < frames.length && frames[end]) end++;
    if (end - start >= 6) {
      const path = smoothPitches(frames, start, end);
      for (let i = start; i < end;) {
        let j = i, quality = 0;
        while (j < end && path[j - start] === path[i - start]) quality += frames[j++].quality;
        if (j - i >= 6) {
          notes.push([i ? (i + 1) / 100 : 0, (j + 1) / 100, path[i - start], quality / (j - i)]);
        }
        i = j;
      }
    }
    start = end;
  }
  return notes;
}

// Minimize squared semitone error plus a cost per note change. A brief
// excursion during vibrato should cost less than leaving and returning.
function smoothPitches(frames, start, end) {
  const low = 35, count = 52, change = 5;
  const costs = new Float64Array(count);
  const previous = new Uint8Array((end - start) * count);
  let best = 0;
  for (let i = start; i < end; i++) {
    const from = best, switchCost = costs[from] + change;
    for (let p = 0; p < count; p++) {
      previous[(i - start) * count + p] = costs[p] <= switchCost ? p : from;
      costs[p] = Math.min(costs[p], switchCost) + (frames[i].pitch - low - p) ** 2;
      if (!p || costs[p] < costs[best]) best = p;
    }
  }
  const path = new Uint8Array(end - start);
  for (let i = path.length - 1; i >= 0; i--) {
    path[i] = low + best;
    best = previous[i * count + best];
  }
  return path;
}
