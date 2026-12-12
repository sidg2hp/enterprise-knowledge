from fastapi.testclient import TestClient

from finance import DEMO_CSV, analyze_transactions
from finance_api import MAX_BYTES
from main import app


def test_sample_runs_through_the_finance_api():
    client = TestClient(app)
    sample = client.get("/finance/sample")
    assert sample.status_code == 200
    response = client.post("/finance/analyze", files={"file": ("demo.csv", sample.content)})
    assert response.status_code == 200
    report = response.json()
    assert report["accepted"] == 8
    assert report["unscored"] == 6
    assert report["flagged"] == [
        {"row": 7, "currency": "INR", "amount": "1280", "baseline": "105",
         "threshold": "315", "prior_count": 5},
    ]
    assert report["rejected"][0] == {"row": 9, "reason": "Duplicate transaction ID."}
    assert report["rejected"][1]["row"] == 10
    assert "demo-a" not in response.text


def test_history_is_time_ordered_and_never_combines_currencies():
    lines = DEMO_CSV.splitlines()
    rows = [lines[0], lines[6], *lines[1:6], lines[7].replace(",INR", ",USD")]
    report = analyze_transactions("\n".join(rows))
    assert report["accepted"] == 7
    assert report["unscored"] == 6
    assert report["flagged"][0]["row"] == 2
    assert report["flagged"][0]["baseline"] == "105"


def test_api_reports_unsupported_files_without_echoing_input():
    client = TestClient(app)
    malformed = client.post("/finance/analyze", files={"file": ("bad.csv", b"private field\n123")})
    assert malformed.status_code == 422
    assert "private field" not in malformed.text
    invalid_csv = client.post("/finance/analyze", files={"file": ("bad.csv", b'"unterminated')})
    assert invalid_csv.status_code == 422
    binary = client.post("/finance/analyze", files={"file": ("bad.csv", b"\xff\xfe")})
    assert binary.status_code == 422
    large = client.post("/finance/analyze", files={"file": ("large.csv", b"x" * (MAX_BYTES + 1))})
    assert large.status_code == 413
