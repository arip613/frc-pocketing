import json

from frcpocket import expertRater


def test_every_design_on_a_composed_page_can_be_ingested(tmp_path, monkeypatch):
    monkeypatch.setattr(expertRater, "outDir", tmp_path)
    monkeypatch.setattr(expertRater, "ratingsPath", tmp_path / "ratings.jsonl")
    monkeypatch.setattr(expertRater, "drawingsPath", tmp_path / "drawings.jsonl")
    rows = [json.loads(line) for line in (expertRater.sheetRoot / "H1/candidates.jsonl").open()][:3]
    ids = [f"sheet:H1:{row['sheet']}:{row['candidate']}" for row in rows]
    (tmp_path / "ids.txt").write_text("\n".join(ids))
    expertRater.compose([tmp_path / "ids.txt"], "plate-rater-part99.html")
    export = {"rater": "someone", "version": "x", "ratings": [{"id": i, "rating": 7} for i in ids],
              "drawings": [{"id": ids[0], "strokes": [{"kind": "rib", "points": [[0, 0], [1, 1]], "width": 0.2}]}]}
    (tmp_path / "export.json").write_text(json.dumps(export))
    expertRater.ingest([tmp_path / "export.json"])
    assert [json.loads(line)["id"] for line in (tmp_path / "ratings.jsonl").open()] == ids
    assert json.loads((tmp_path / "drawings.jsonl").read_text())["id"] == ids[0]
