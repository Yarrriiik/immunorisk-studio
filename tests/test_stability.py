import pytest

from src.web import stability
from src.web.stability import Trial, summarize, trials


def test_trials_respect_aliases_repeats_zero_and_bounds():
    fields = {"Возраст": 0., "age": 0., "Шкала Глазго": 3., "Шкала Глазго.1": 15.,
              "Пол": "женский", "HGB Гемоглобин": 99.}
    plan = list(trials("sepsis", fields, 1, set(), {"Пол"}))
    assert len([t for t in plan if t.value is None]) == 5
    assert Trial(("Возраст", "age")) in plan
    assert {t for t in plan if t.value is not None} == {
        Trial(("Шкала Глазго",), 4.), Trial(("Шкала Глазго.1",), 14.)}
    assert not list(trials("sepsis", {"age": 0., "Возраст": 0.}, 1, set(), set()))
    assert not list(trials("ihd", {"СД": 0., "sex": "Женский"}, 2, set(), {"sex"}))
    assert Trial(("age",)) not in list(trials("ihd", {"age": 30., "СД": 0.}, 1, {"age"}, set()))


def test_single_indicator_may_vary_but_cannot_be_omitted():
    assert list(trials("sepsis", {"Возраст": 40.}, 1, set(), set())) == [
        Trial(("Возраст",), 36.), Trial(("Возраст",), 44.)]
    tiny = summarize("original", {}, [], [])
    assert tiny.status == "insufficient" and tiny.max_shift is None


def binary(p):
    return dict(task="classification", positive_probability=p, threshold=.2,
                predicted_label=int(p >= .2), source_class_labels=[0, 1])


def test_flip_at_saved_threshold_kept_even_with_larger_nonflip():
    report = summarize("original", binary(.2), [Trial(("a",)), Trial(("b",)), Trial(("c",), 1)],
                       [binary(.199), binary(.8), binary(.21)])
    assert report.flips == 1 and report.max_shift == pytest.approx(.6)
    assert report.omissions == 2 and report.variations == 1
    assert report.examples[0].fields == ["a"] and report.examples[0].flipped
    assert len(report.examples) == 3


def test_multiclass_tracks_the_original_winner_by_label():
    def answer(p, q):
        probs = [dict(label="b", probability=q), dict(label="a", probability=p)]
        return dict(task="multiclass", predicted_label="a" if p > q else "b",
                    probabilities=probs, top3=sorted(probs, key=lambda x: -x["probability"]))
    report = summarize("experimental", answer(.6, .4), [Trial(("a",))], [answer(.1, .9)])
    assert report.flips == 1 and report.max_shift == pytest.approx(.5)


def test_failed_batch_never_becomes_a_zero_or_breaks_the_saved_answer():
    snapshot = {"input": {"cohort": "sepsis", "values": {"Возраст": 10.}},
                "quality": {"filled_feature_names": ["Возраст"]}, "prediction": binary(.2)}
    contract = {"min_present_features": 1, "features": []}
    stability.attach(snapshot, contract, None, lambda _: [binary(.99)] * 3)
    assert snapshot["stability"][0]["status"] == "unavailable"
    assert snapshot["stability"][0]["max_shift"] is None
    assert snapshot["prediction"] == binary(.2)
    stability.attach(snapshot, contract, None, lambda _: [binary(.2)] * 3)
    report = snapshot["stability"][0]
    assert report["status"] == "ready" and report["max_shift"] == 0 and not report["examples"]
