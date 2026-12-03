"""Automated Pytest validation of the 57-scenario benchmark & baseline comparison."""

from memorymesh.evaluation import run_benchmark


def test_50_plus_scenarios_and_baseline_comparison():
    report = run_benchmark()

    assert report["total_scenarios"] >= 50
    assert report["decision_accuracy"] >= 0.90
    assert report["contradiction_precision"] >= 0.85
    assert report["contradiction_recall"] >= 0.85
    assert report["false_positive_conflict_rate"] <= 0.05
    assert report["temporal_retrieval_accuracy"] >= 0.90
    assert report["context_retrieval_accuracy"] >= 0.90
    assert report["provenance_completeness"] == 1.0
    assert report["dependency_detection_rate"] == 1.0
    assert report["historical_preservation_rate"] == 1.0
    assert report["missing_timestamps_uninvented"] is True

    # Must outperform naive append-only baseline significantly
    bc = report["baseline_comparison"]
    assert bc["memorymesh_decision_accuracy"] > bc["baseline_decision_accuracy"]
    assert bc["memorymesh_temporal_retrieval_accuracy"] >= bc["baseline_temporal_retrieval_accuracy"]
