import pathlib
import sys

import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prepare import icd9_group, age_band, load  # noqa: E402


@pytest.mark.parametrize("code,group", [("428", "Circulatory"), ("785", "Circulatory"), ("486", "Respiratory"),
                                        ("250.83", "Diabetes"), ("V57", "Other"), ("820", "Injury"),
                                        ("?", "Missing"), ("174", "Neoplasms")])
def test_icd9_group(code, group):
    assert icd9_group(code) == group


def test_age_band():
    assert age_band("[30-40)") == "<40" and age_band("[80-90)") == "80+" and age_band("[60-70)") == "60-79"


@pytest.mark.skipif(not (ROOT / "data/diabetic_data.csv").exists(), reason="run data/download.sh")
def test_load_excludes_deaths_and_hospice():
    d, info = load(ROOT / "data/diabetic_data.csv")
    assert not d.discharge_disposition_id.isin(["11", "13", "14", "19", "20", "21"]).any()
    assert info["n_after_exclusions"] == 99340
    assert set(d.y.unique()) == {0, 1}
