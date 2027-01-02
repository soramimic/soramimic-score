import {kanaTimes} from './kana.mjs';

// Compare readings at their CTC alignment frames. The blank is the
// competing "no character" event. Limit the impact of single outliers.
function timedWords(scores, words, times) {
  let j = 0;
  return words.map(word => {
    const [text, kana] = word;
    const start = times[j];
    let score = 0, support = 0;
    for (const c of kana) {
      const code = c.charCodeAt(0);
      const id = code - (code < 0x30a0 ? 0x3040 : 0x30a0);
      const frame = Math.round(times[j++] * 50) * 93;
      const value = scores[frame + id] - scores[frame] + 6;
      score += Math.max(-8, value);
      support += Math.max(0, value);
    }
    return {word, text, kana, start, score, support};
  });
}

// Find matching words in time order. Use the primary transcript unless
// the secondary reading has a clear acoustic advantage between anchors.
function reconcile(scores, words, times, other, otherTimes) {
  if (!times?.length || !otherTimes?.length) return words;
  const a = timedWords(scores, words, times);
  const b = timedWords(scores, other, otherTimes);
  const match = (x, y) => x.kana && x.text === y.text && x.kana === y.kana &&
    Math.abs(x.start - y.start) <= 0.7;
  const n = a.length, m = b.length;
  if (n * m > 1000000) return words;
  const dp = Array.from({length:n + 1}, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = match(a[i], b[j]) ? 1 + dp[i + 1][j + 1] :
        Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  const out = [];
  const total = slice => slice.reduce((v, w) => v + w.score, 0);
  let from = 0, alt = 0;
  function append(i, j) {
    const left = a.slice(from, i), right = b.slice(alt, j);
    out.push(...(total(right) > total(left) + 10 ? right : left));
    from = i + 1;
    alt = j + 1;
  }
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (match(a[i], b[j])) {
      append(i, j);
      out.push(a[i++]);
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) i++;
    else j++;
  }
  append(n, m);
  return out.map(w => w.word);
}

// Rank windows by how much likely speech is unexplained by the aligned
// reading. Use the same six-logit allowance as in the word comparison.
function gap(scores, words, times) {
  let sum = 0;
  for (let i = 0; i < scores.length; i += 93) {
    let best = -Infinity;
    for (let j = 1; j < 93; j++) best = Math.max(best, scores[i + j]);
    sum += Math.max(0, best - scores[i] + 6);
  }
  for (const word of timedWords(scores, words, times)) {
    sum -= word.support;
  }
  return sum;
}

function reading(words) {
  return words.map(w => w[1]).join('');
}

// Keep dictionary labels for acoustic alignment. The sung particle has
// the same length, so each CTC timestamp still addresses one character.
export function lyricWord(token) {
  const {surface_form:text, pronunciation, reading, pos} = token;
  const kana = (pronunciation || reading || text).replace(/[^ぁ-ゖァ-ヴー]/gu, '');
  // A written vowel can have its own note even when pronounced long.
  if (kana.includes('ー') && reading?.length === kana.length) {
    const written = kana.replaceAll('ー', (_, i) =>
      'アイウエオ'.includes(reading[i]) ? reading[i] : 'ー');
    if (written !== kana) return [text, kana, kana, written];
  }
  return text === 'を' && pos === '助詞' && kana === 'ヲ'
    ? [text, kana, 'オ'] : [text, kana];
}

export function lyricReading(words) {
  const alignmentKana = reading(words);
  const kana = words.map(([, label, sung = label]) => sung).join('');
  const writtenKana = words.map(([, label, sung = label, written = sung]) => written).join('');
  return {kana, ...(kana !== alignmentKana && {alignmentKana}),
    ...(kana !== writtenKana && {writtenKana})};
}

// A stalled decoder can repeat one line on a fixed clock throughout an
// instrumental window. Keep refrains if any frame favors a kana over blank.
function blankLoop(lines, frames) {
  if (lines.length < 8 || frames.length < 12 * 50 * 93) return false;
  const [first, end] = lines[0].timestamp ?? [];
  if (first == null || end == null || end <= first) return false;
  const step = end - first;
  for (const [i, line] of lines.entries()) {
    const [a, b] = line.timestamp ?? [];
    if (line.text !== lines[0].text || a == null || b == null ||
        Math.abs(a - first - i * step) > .02 || Math.abs(b - a - step) > .02) return false;
  }
  for (let i = 0; i < frames.length; i += 93) {
    for (let j = 1; j < 93; j++) {
      if (!(frames[i] > frames[i + j])) return false;
    }
  }
  return true;
}

export function refine(groups, scores, tokenize, recognize) {
  const ranked = [];
  const replacements = new Map();
  for (const group of groups) {
    const {start, end, lines} = group;
    const frames = scores.subarray(Math.round(start / 320) * 93, Math.round(end / 320) * 93);
    if (blankLoop(lines, frames)) {
      replacements.set(group, []);
      continue;
    }
    const words = lines.flatMap(line => tokenize(line.text));
    const times = kanaTimes(frames, reading(words));
    if (times) ranked.push({group, frames, words, times, gap:gap(frames, words, times)});
  }
  ranked.sort((a, b) => b.gap - a.gap);
  for (const {group, frames, words, times} of ranked.slice(0, 3)) {
    const other = tokenize(recognize(group.start, group.end));
    const otherTimes = kanaTimes(frames, reading(other));
    const merged = reconcile(frames, words, times, other, otherTimes);
    const kana = reading(merged);
    const text = merged.map(w => w[0]).join('');
    if (!kana || text === group.lines.map(l => l.text).join('')) continue;
    replacements.set(group, [{text, ...lyricReading(merged), timestamp:[group.start / 16000, group.end / 16000]}]);
  }
  return groups.flatMap(group => replacements.get(group) ?? group.lines);
}
