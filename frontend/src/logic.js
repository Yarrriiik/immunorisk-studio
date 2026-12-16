// Pure presentation helpers. Zero stays filled; a changed input invalidates a preview.
export function filled(values) {
  return Object.values(values).filter(
    (v) => v !== null && String(v).trim() !== "",
  ).length;
}
export function fingerprint(input) {
  return JSON.stringify({
    ...input,
    values: Object.fromEntries(
      Object.entries(input.values).sort(([a], [b]) => a.localeCompare(b)),
    ),
  });
}
export function changes(before, after) {
  return [...new Set([...Object.keys(before), ...Object.keys(after)])]
    .filter((k) => (before[k] ?? null) !== (after[k] ?? null))
    .sort();
}
export function regressionScale(a, b) {
  const lo = Math.floor(Math.min(a, b) - 1),
    hi = Math.ceil(Math.max(a, b) + 1);
  return { lo, hi, x: (v) => 60 + ((v - lo) / (hi - lo)) * 480 };
}
