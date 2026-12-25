"""The research report and README must match the saved results, and their links must work."""
import json
import re

import pandas as pd
import pytest

from src.config import ROOT

RESULTS = ROOT / "reports" / "results"
REPORT = (ROOT / "reports" / "research_report.md").read_text(encoding="utf-8")


def row(label, table):
    """Cells of the first row starting with this label in the given numbered table."""
    part = REPORT.split(f"**Table {table}.**")[1]
    line = next(x for x in part.splitlines() if x.replace("*", "").startswith(f"| {label} |"))
    return [c.strip(" *") for c in line.strip("|").split("|")][1:]


def read(name, **options):
    return pd.read_csv(RESULTS / f"{name}.csv", **options)


def test_model_comparison():
    m = read("cv_fold_metrics").groupby(["model", "features", "variant"])["pr_auc"].mean()
    for name in ("Logistic regression", "Random forest", "SVM", "Gradient boosting", "KNN", "Decision tree"):
        expected = [f"{m[name, f, v]:.3f}" for f in ("core", "turbidity") for v in ("default", "tuned")]
        assert row(name, 1) == expected


def test_leakage_table_and_inflation():
    values = [float(x) for x in row("Random rows", 2) + row("At new stations, in a new year", 2)]
    text = read("leakage_check").round(3).to_csv()
    assert all(f"{v:g}" in text for v in values)
    assert f"{values[0] / values[2] - 1:.0%}" == "46%" and "inflation of 46%" in REPORT


def test_experiments():
    e = read("experiments_turbidity", index_col=0)
    for label, name in {"Remove turbidity": "E3 LR without turbidity", "Use turbidity only": "E3 LR turbidity only",
                        "Select the best 4 inputs": "E4 best 4 inputs", "Class weighting": "E5 class weighting",
                        "No log transform": "E6 no log transform", "Delete outliers from training": "E6 outliers deleted",
                        "Add brackish stations": "E6 brackish stations added"}.items():
        effect, interval = row(label, 3)
        assert float(effect) == pytest.approx(e.loc[name, "gain"])
        assert [float(x) for x in interval.split(" to ")] == pytest.approx([e.loc[name, "low"], e.loc[name, "high"]])


def test_final_results():
    t = read("final_test_results")
    t = t[t["model"] == "final"].set_index("test")
    dev = json.loads((RESULTS / "final_choice.json").read_text())["final"]["held_out_development"]
    for i, name in ((1, "Virginia 2025"), (2, "Indiana")):
        r = t.loc[name]
        assert row("PR-AUC", 4)[i] == f"{r.pr_auc:.3f} ({r.pr_auc_low:.3f} to {r.pr_auc_high:.3f})"
        assert row("ROC-AUC", 4)[i] == f"{r.roc_auc:.3f}"
        for label, key in (("Recall", "recall"), ("Precision", "precision")):
            assert row(label, 4)[i] == f"{r[key]:.1%} ({100 * r[key + '_low']:.1f} to {100 * r[key + '_high']:.1f})"
        assert row("F1 / F2", 4)[i] == f"{r.f1:.2f} / {r.f2:.2f}"
        assert row("Accuracy", 4)[i] == f"{r.accuracy:.1%}"
        assert row("Samples raising an alert", 4)[i] == f"{r.alert_share:.1%}"
    assert row("F1 / F2", 4)[0] == f"{dev['f1']:.2f} / {dev['f2']:.2f}"
    assert row("Accuracy", 4)[0] == f"{dev['accuracy']:.1%}"


def test_importance():
    t = read("importance_folds", index_col=[0, 1, 2])["mean"]
    shap = read("shap_by_subset", index_col=0).loc["Virginia 2025"]
    for label in ("Turbidity", "Season", "Temperature", "Dissolved oxygen", "Conductance", "pH"):
        shuffled, removed, size = row(label, 5)
        # Saved to four decimals, so a final 5 may round either way.
        assert float(shuffled) == pytest.approx(t["LR", "shuffled", label], abs=0.00051)
        assert float(removed) == pytest.approx(t["LR", "refitted without", label], abs=0.00051)
        assert float(size) == pytest.approx(shap[label], abs=0.0051)


def test_citations_are_complete():
    body, references = REPORT.split("## References")
    listed = {int(x) for x in re.findall(r"^(\d+)\. ", references, re.M)}
    cited = {int(n) for group in re.findall(r"\[(\d+(?:, \d+)*)\]", body) for n in group.split(", ")}
    assert cited == listed


def test_local_links_exist():
    for file in [ROOT / "README.md", ROOT / "data" / "README.md", *(ROOT / "reports").glob("*.md")]:
        for link in re.findall(r"\]\(([^)#]+)\)", file.read_text(encoding="utf-8")):
            if "://" not in link:
                assert (file.parent / link).exists(), f"{file.name}: {link}"
