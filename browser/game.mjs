// OpenVPI GAME 1.0.3 medium ONNX, Japanese, one segmentation pass.
const modules = ['encoder', 'segmenter', 'bd2dur', 'estimator'];

export function releaseGame(sessions) {
  for (const session of Object.values(sessions)) session.free();
}

export async function openGame(files, load) {
  const sessions = {};
  const selected = modules.map(name => files.find(f => f.name === name + '.onnx'));
  if (selected.some(f => !f)) throw new Error('Missing GAME model');
  try {
    for (const [index, file] of selected.entries()) {
      sessions[modules[index]] = await load(await file.arrayBuffer());
    }
    return sessions;
  } catch (error) {
    releaseGame(sessions);
    throw error;
  }
}

const rate = 44100;
const float = (value, dims = []) => ({type:'float32', dims, data:Float32Array.of(value)});
const int = (value, dims = []) => ({type:'int64', dims, data:BigInt64Array.of(BigInt(value))});

async function extract(model, samples) {
  const {x_seg, x_est, maskT} = await model.encoder.run({
    waveform:{type:'float32', data:samples, dims:[1,samples.length]},
    duration:float(samples.length / rate, [1]),
  });
  const empty = {type:'bool', data:new Uint8Array(maskT.data.length), dims:maskT.dims};
  const {boundaries} = await model.segmenter.run({
    x_seg, maskT, language:int(2, [1]), known_boundaries:empty, prev_boundaries:empty,
    t:float(0, [1]), threshold:float(0.5), radius:int(4),
  });
  const {durations, maskN} = await model.bd2dur.run({boundaries, maskT});
  const {scores, presence} = await model.estimator.run({
    x_est, maskT, maskN, boundaries, threshold:float(0.2),
  });
  return {durations, scores, presence, maskN};
}

// For borderline estimates, use stable pitches in the same recording
// as a prior. A pitch halfway between semitones contributes no vote.
// Keep the original rounding on short clips and for clear estimates.
export function roundPitches(notes) {
  const counts = new Float64Array(12);
  const weight = distance => (1 - 2 * distance) ** 2;
  for (const [, , pitch] of notes) {
    const nearest = Math.round(pitch);
    counts[nearest % 12] += weight(Math.abs(pitch - nearest));
  }
  const total = counts.reduce((a, b) => a + b, 0);
  const floor = .01 * total;
  return notes.map(([start, end, pitch, presence]) => {
    const nearest = Math.round(pitch);
    const distance = Math.abs(pitch - nearest);
    const other = nearest + Math.sign(pitch - nearest);
    let key = nearest;
    if (total >= 24 && distance >= .3 && other >= 0 && other <= 127) {
      // Exclude this note from its own vote. Compare only the two
      // semitones bracketing the detector's estimate.
      const here = floor + counts[nearest % 12] - weight(distance);
      const there = floor + counts[other % 12];
      if (distance + .08 * Math.log(there / here) > .5) key = other;
    }
    return [start, end, key, presence];
  });
}

export async function gameNotes(model, samples, progress) {
  const step = 14 * rate;
  const total = Math.ceil(samples.length / step);
  const notes = [];
  // Give each window a second of context. Only keep notes whose midpoint
  // belongs to this window, trimming overlaps between adjacent estimates.
  for (let start = 0; start < samples.length; start += step) {
    progress(start / step, total);
    const left = Math.max(0, start - rate);
    const part = samples.subarray(left, start + step + rate);
    const {durations, scores, presence, maskN} = await extract(model, part);
    let time = left / rate;
    for (let i = 0; i < durations.data.length; i++) {
      if (!maskN.data[i]) continue;
      const end = Math.min(samples.length / rate, time + durations.data[i]);
      const mid = (time + end) / 2;
      const pitch = scores.data[i];
      if (!Number.isFinite(end) || end < time) throw new Error('Invalid GAME duration');
      if (presence.data[i] && end > time && mid >= start / rate && mid < (start + step) / rate) {
        if (!(Math.round(pitch) >= 0 && Math.round(pitch) <= 127)) throw new Error('Invalid GAME pitch');
        // Adjacent windows sum float32 durations from different origins.
        // Treat onsets less than one input sample apart as the same attack.
        while (notes.length && time - notes.at(-1)[0] < 1 / rate) notes.pop();
        if (notes.length) notes.at(-1)[1] = Math.min(time, notes.at(-1)[1]);
        // GAME supplies a presence flag but no calibrated probability.
        notes.push([time, end, pitch, 1]);
      }
      time = end;
    }
  }
  return roundPitches(notes);
}
