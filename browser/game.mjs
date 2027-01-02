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

function periodicity(voice, start, end, key) {
  const lag = Math.round(16000 / (440 * 2 ** ((key - 69) / 12)));
  const scores = [];
  for (let i = 0; i < 5; i++) {
    // Skip the start of a consonant. Use 36 ms of audio centered on
    // each probe and compare samples one candidate period apart.
    const center = Math.round(16000 * (start + .03 + i / 4 * (end - start - .048)));
    const first = center - Math.floor(lag / 2) - 288;
    const stop = Math.min(first + 576, voice.length - lag);
    let cross = 0, power = 0;
    for (let j = Math.max(0, first); j < stop; j++) {
      const a = voice[j], b = voice[j + lag];
      cross += a * b;
      power += a * a + b * b;
    }
    scores.push(2 * cross / (power + 1e-8));
  }
  return scores.sort((a, b) => a - b)[2];
}

// A single GAME sustain may cover several sung syllables. Compare nearby
// periods on the separated 16 kHz voice after the syllable boundaries settle.
export function splitPitch(voice, start, end, pitch) {
  if (end - start < .07 || pitch < 36 || pitch > 96) return pitch;
  const support = key => periodicity(voice, start, end, key);
  const original = support(pitch);
  if (original >= .9) return pitch;
  let best = original, key = pitch;
  for (let candidate = pitch - 3; candidate <= pitch + 3; candidate++) {
    if (candidate === pitch) continue;
    const score = support(candidate);
    if (score > best) { best = score; key = candidate; }
  }
  return best >= .65 && best - original > .1 ? key : pitch;
}

// Find repeated passages by counting matching pitches at pulse offsets.
// Keep only the strongest offsets so comparison memory stays linear.
function repeatOffsets(notes, pulse) {
  const bins = new Map();
  for (let i = 0; i < notes.length; i++) {
    const [start, , key] = notes[i];
    for (let j = 0; j < i; j++) {
      const dt = start - notes[j][0];
      if (dt <= 6) break;
      if (notes[j][2] !== key) continue;
      const shift = Math.round(dt / pulse);
      if (Math.abs(dt / pulse - shift) < .22) bins.set(shift, (bins.get(shift) || 0) + 1);
    }
  }
  return [...bins].sort((a, b) => b[1] - a[1]).slice(0, 50).flatMap(([n]) => [-n * pulse, n * pulse]);
}

export function phrasePitches(voice, notes, rate) {
  const n = notes.length;
  const result = notes.map(note => note[2]);
  if (n < 48 || n > 4096 || !(rate > 0)) return result;
  const matches = new Int32Array(n), sums = new Float64Array(n + 1);
  const best = new Float64Array(n), measured = new Map();
  function support(i, key) {
    const id = i * 128 + key;
    if (!measured.has(id)) measured.set(id, periodicity(voice, notes[i][0], notes[i][1], key));
    return measured.get(id);
  }
  for (const shift of repeatOffsets(notes, 60 / rate)) {
    let j = 0;
    for (let i = 0; i < n; i++) {
      const t = notes[i][0] + shift;
      while (j + 1 < n && notes[j][0] + notes[j + 1][0] < 2 * t) j++;
      const close = Math.abs(notes[j][0] - t) < .075;
      matches[i] = close ? j : -1;
      sums[i + 1] = sums[i] + (close ? Number(notes[i][2] === notes[j][2]) : -.25);
    }
    for (let i = 0; i < n; i++) {
      if (matches[i] < 0) continue;
      const [start, end, key] = notes[i], candidate = notes[matches[i]][2];
      if (end - start < .07 || key < 36 || key > 96 ||
          candidate === key || Math.abs(candidate - key) > 3) continue;
      // Exclude this note from the vote and reward matches on both sides.
      let similarity = 0;
      for (const width of [5, 10, 20]) {
        const left = sums[i] - sums[Math.max(0, i - width)];
        const right = sums[Math.min(n, i + width + 1)] - sums[i + 1];
        similarity += (left + right + Math.min(left, right)) / (9 * width);
      }
      if (similarity < .45) continue;
      const gain = support(i, candidate) - support(i, key);
      const score = similarity + gain;
      if (gain > .05 && score > best[i]) {
        best[i] = score;
        result[i] = candidate;
      }
    }
  }
  return result;
}
