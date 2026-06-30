import pytest

from src.cohorts.targets import COHORTS, COHORT_TARGETS, CohortTarget, validate_cohort_registry


def test_registry_has_explicit_active_and_disabled_cohorts():
    validate_cohort_registry()
    assert set(COHORT_TARGETS) == {"sepsis", "peritonitis", "ihd", "il2_postcovid"}
    assert all(config.disabled_reason for config in COHORTS.values() if not config.enabled)


def test_registry_rejects_incomplete_active_cohort():
    invalid = CohortTarget("bad", "Bad", None, None)
    with pytest.raises(ValueError, match="target_col"):
        validate_cohort_registry({"bad": invalid})
