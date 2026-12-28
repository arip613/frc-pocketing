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


def test_versus_pairs_plates_and_keeps_the_picked_ones_apart(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(expertRater, "ratingsPath", tmp_path / "ratings.jsonl")
    picked = json.loads((expertRater.sheetRoot / "H1/candidates.jsonl").open().readline())["sheet"]
    rows = [(f"sheet:old:p{k}:1", 4) for k in range(20)] + [(f"sheet:new:p{k}:1", 6) for k in range(20)]
    rows += [("sheet:old:alone:1", 9), ("sheet:new:p0:1", 5), ("sheet:new:p1:2", 1)]  # unpaired, a changed mind, not design A
    rows += [(f"sheet:old:{picked}:1", 1), (f"sheet:new:{picked}:1", 9)]
    (tmp_path / "ratings.jsonl").write_text("".join(json.dumps({"id": i, "rating": r}) + "\n" for i, r in rows))
    leads = expertRater.versus(["old", "new"])
    count, lead, low, high = leads["fair plates", "new"]
    assert count == 20 and abs(lead - 1.95) < 1e-9 and low > 1.5 and high <= 2.0
    assert leads["hand-drawn plates", "new"][:2] == (1, 8.0)
