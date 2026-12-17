"""Check what the web page is given, and that bad requests are explained."""

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from app import Handler, price_report  # noqa: E402
from simulator import DemandSimulator  # noqa: E402


def test_simulated_report_matches_the_known_best_price():
    report = price_report({"elasticity": 2, "unit_cost": 20, "min_price": 10, "max_price": 100})
    assert report["truth"]["price"] == pytest.approx(40, abs=0.05)
    assert report["truth"]["share"] > 0.98
    assert len(report["prices"]) == len(report["demand"])


def test_csv_report_has_no_known_truth():
    csv = DemandSimulator().generate(10, 100)[["price", "demand"]].to_csv(index=False)
    report = price_report({"csv": csv, "unit_cost": 20})
    assert report["truth"] is None and report["rows"] == 250


@pytest.mark.parametrize(
    "request_,message",
    [
        ({"min_price": 50, "max_price": 20}, "below the highest"),
        ({"unit_cost": "cheap"}, "must be a number"),
        ({"elasticity": 0}, "Elasticity"),
        ({"csv": "cost\n1\n"}, "missing columns"),
        ({"csv": ""}, "No columns"),
    ],
)
def test_bad_input_is_explained(request_, message):
    with pytest.raises(ValueError, match=message):
        price_report(request_)


@pytest.fixture
def url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.mark.parametrize(
    "path,headers,status",
    [
        ("/api/price", {"Content-Type": "application/json"}, 400),
        ("/api/price", {"Content-Type": "text/plain"}, 415),
        ("/api/price", {"Content-Type": "application/json", "Host": "evil.example"}, 404),
        ("/../src/app.py", {"Content-Type": "application/json"}, 404),
    ],
)
def test_server_refuses_bad_requests(url, path, headers, status):
    request = urllib.request.Request(url + path, json.dumps({"unit_cost": -1}).encode(), headers)
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request)
    assert error.value.code == status
