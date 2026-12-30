function classificationScores(expected, predicted) {
  const counts = new Map();
  const classes = new Set([...expected, ...predicted]);
  for (const label of classes) counts.set(label, { total: 0, correct: 0 });
  let correct = 0;
  for (let i = 0; i < expected.length; i += 1) {
    const actual = counts.get(expected[i]);
    actual.total += 1;
    counts.get(predicted[i]).total += 1;
    if (expected[i] === predicted[i]) {
      actual.correct += 1;
      correct += 1;
    }
  }
  const f1 = Array.from(counts.values()).reduce((sum, entry) => sum + 2 * entry.correct / entry.total, 0);
  return { accuracy: correct / expected.length, macro_f1: f1 / counts.size };
}

self.onmessage = ({ data: { task, expected, predicted } }) => {
  if (task === 'tabular-classification') {
    self.postMessage(classificationScores(expected, predicted));
    return;
  }
  let absolute = 0;
  let squared = 0;
  for (let i = 0; i < expected.length; i += 1) {
    const error = expected[i] - predicted[i];
    absolute += Math.abs(error);
    squared += error ** 2;
  }
  self.postMessage({ mae: absolute / expected.length, rmse: Math.sqrt(squared / expected.length) });
};
