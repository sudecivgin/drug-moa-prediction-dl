import pandas as pd
import pytest

from cellmoa.metadata import (CHANNELS, IMAGE_COLUMNS, SchemaError, batch_from_path, build_index,
                              image_paths, load_image_table, load_moa_table, summarize)


def _write_tables(tmp_path):
    rows = []
    for i, (cmpd, conc, folder) in enumerate([
        ("taxol", 1.0, "Week1/Week1_22123"), ("taxol", 0.3, "Week2/Week2_24121"),
        ("AZ138", 1.0, "Week1/Week1_22123"), ("unlabelled", 1.0, "Week1/Week1_22123"),
        ("DMSO", 0.0, "Week1/Week1_22123"),
    ]):
        r = {IMAGE_COLUMNS["plate"]: folder.split("/")[1], IMAGE_COLUMNS["well"]: f"B0{i}",
             IMAGE_COLUMNS["replicate"]: 1, IMAGE_COLUMNS["compound"]: cmpd,
             IMAGE_COLUMNS["concentration"]: conc}
        for c in CHANNELS:
            r[IMAGE_COLUMNS[f"file_{c}"]] = f"{c}_{i}.tif"
            r[IMAGE_COLUMNS[f"dir_{c}"]] = folder
        rows.append(r)
    pd.DataFrame(rows).to_csv(tmp_path / "image.csv", index=False)
    pd.DataFrame({"compound": ["taxol", "taxol", "AZ138"], "concentration": [1.0, 0.3, 1.0],
                  "moa": ["Microtubule stabilizers"] * 2 + ["Eg5 inhibitors"]}).to_csv(tmp_path / "moa.csv", index=False)


def test_build_index_keeps_labelled_and_controls(tmp_path):
    _write_tables(tmp_path)
    index = build_index(load_image_table(tmp_path / "image.csv"), load_moa_table(tmp_path / "moa.csv"))
    assert sorted(index["compound"]) == ["AZ138", "DMSO", "taxol", "taxol"]
    assert index.loc[index["compound"] == "DMSO", "is_control"].all()
    assert set(index["batch"]) == {"Week1", "Week2"}
    assert "taxol@0.3" in set(index["treatment"])
    assert summarize(index).loc["Microtubule stabilizers", "treatments"] == 2


def test_image_paths_follow_channel_order(tmp_path):
    _write_tables(tmp_path)
    row = load_image_table(tmp_path / "image.csv").iloc[0]
    paths = image_paths(row, "/data")
    assert [p.name for p in paths] == [f"{c}_0.tif" for c in CHANNELS]
    assert str(paths[0]).startswith("/data/Week1/Week1_22123")


def test_schema_error_lists_found_columns(tmp_path):
    pd.DataFrame({"foo": [1]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(SchemaError, match="Found: \\['foo'\\]"):
        load_image_table(tmp_path / "bad.csv")


@pytest.mark.parametrize("folder,expected", [("Week10/Week10_40111", "Week10"), ("week3_x", "Week3"), ("x", "unknown")])
def test_batch_from_path(folder, expected):
    assert batch_from_path(folder) == expected
