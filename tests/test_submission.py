import numpy as np
import pandas as pd
import pytest

from src.submission import validate_submission
from src.charts import render_december_chart


def _template():
    return pd.DataFrame({"load_id": [f"TE-{i:06d}" for i in range(1, 12001)]})


def test_submission_schema_count_and_template_order():
    template = _template()
    submission = pd.DataFrame({"load_id": template.load_id, "predicted_rate": np.full(12000, 100.0)})
    validate_submission(submission, template)
    assert list(submission.columns) == ["load_id", "predicted_rate"]


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0.0, -1.0])
def test_submission_rejects_nonpositive_or_nonfinite_predictions(bad):
    template = _template()
    submission = pd.DataFrame({"load_id": template.load_id, "predicted_rate": np.full(12000, 100.0)})
    submission.loc[0, "predicted_rate"] = bad
    with pytest.raises(ValueError, match="finite and positive"):
        validate_submission(submission, template)


def test_submission_rejects_wrong_id_order():
    template = _template()
    submission = pd.DataFrame({"load_id": template.load_id, "predicted_rate": np.full(12000, 100.0)})
    submission.loc[[0, 1], "load_id"] = submission.loc[[1, 0], "load_id"].to_numpy()
    with pytest.raises(ValueError, match="IDs/order"):
        validate_submission(submission, template)


def test_chart_renderer_requires_all_december_dates(tmp_path):
    frame = pd.DataFrame({"date": pd.date_range("2025-12-01", periods=31),
                          "predicted_rate": np.linspace(800, 825, 31)})
    path = tmp_path / "chart.png"
    render_december_chart(frame, path)
    assert path.is_file()
    with pytest.raises(ValueError, match="31 December"):
        render_december_chart(frame.iloc[:-1], tmp_path / "bad.png")
