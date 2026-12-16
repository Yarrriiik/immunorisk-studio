import { test } from "node:test";
import assert from "node:assert/strict";
import { filled, fingerprint, changes, regressionScale } from "../src/logic.js";
test("zero counts as input but blanks and null do not", () =>
  assert.equal(filled({ a: 0, b: "0", c: " ", d: null }), 2));
test("preview identity ignores feature insertion order but detects revision and case changes", () => {
  const input = {
    cohort: "sepsis",
    case_id: "A",
    revision: 1,
    values: { b: 2, a: 0 },
  };
  assert.equal(
    fingerprint(input),
    fingerprint({ ...input, values: { a: 0, b: 2 } }),
  );
  assert.notEqual(fingerprint(input), fingerprint({ ...input, revision: 2 }));
});
test("removed, added and zero-valued scenario changes are retained", () =>
  assert.deepEqual(changes({ a: 1, b: 0 }, { a: 0, c: 2 }), ["a", "b", "c"]));
test("negative and equal regression answers always fit the comparison axis", () => {
  for (const [a, b] of [
    [-8, -3],
    [6, 6],
    [6, 8],
  ]) {
    const s = regressionScale(a, b);
    assert(s.x(a) > 60 && s.x(a) < 540);
    assert(s.x(b) > 60 && s.x(b) < 540);
  }
});
