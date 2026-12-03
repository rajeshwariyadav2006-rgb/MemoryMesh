"""Tests for hybrid deterministic + Ollama fact extractor."""

from memorymesh.extractor import FactExtractor, normalize_comparable_value


def test_extract_context_and_transition():
    ext = FactExtractor(use_ollama=False)
    claim, ctx = ext.extract(
        "Server A migrated to Python 3.12 in production because Python 3.10 reached end-of-life."
    )
    assert claim.subject == "Server A"
    assert claim.attribute == "python_version"
    assert claim.value == "Python 3.12"
    assert claim.is_transition is True
    assert claim.reason == "Python 3.10 reached end-of-life"
    assert ctx.normalized_attributes().get("environment") == "production"


def test_extract_dependency_and_uncertainty():
    ext = FactExtractor(use_ollama=False)
    dep_claim, _ = ext.extract("Reporting Service depends on PostgreSQL.")
    assert dep_claim.attribute == "dependency"
    assert dep_claim.value == "PostgreSQL"
    assert len(dep_claim.dependencies) == 1

    unc_claim, _ = ext.extract("Maybe Server A uses Redis in production.")
    assert len(unc_claim.uncertainty_markers) >= 1
    assert unc_claim.extraction_confidence < 0.55


def test_value_normalization():
    assert normalize_comparable_value("python_version", "Python 3.12") == "3.12"
    assert normalize_comparable_value("python_version", "v3.12") == "3.12"
    assert normalize_comparable_value("database", "Postgres") == "postgresql"
