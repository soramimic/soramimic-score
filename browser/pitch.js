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
      if (k < 7 || difference[k] > 0.18 || difference[k] > difference[k + 1]) continue;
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
  const notes = [];
  let run = [], first = 0;
  function flush() {
    if (run.length >= 6) {
      const pitch = Math.round(run.reduce((s, f) => s + f.pitch, 0) / run.length);
      const quality = run.reduce((s, f) => s + f.quality, 0) / run.length;
      notes.push([first ? (first + 1) / 100 : 0,
                  Math.min(samples.length / 8000, (first + run.length + 1) / 100), pitch, quality]);
    }
    run = [];
  }
  for (const [i, frame] of frames.entries()) {
    if (!frame || (run.length && Math.abs(frame.pitch - run[0].pitch) > 0.8)) flush();
    if (!frame) continue;
    if (!run.length) first = i;
    run.push(frame);
  }
  flush();
  return notes;
}
