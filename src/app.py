"""Local web interface. Run `python src/app.py` and open http://127.0.0.1:8050."""

from __future__ import annotations

import argparse
import io
import json
import logging
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

from demand_model import DemandModeler
from main import check_prices, load_sales
from optimizer import optimize_price
from simulator import DemandSimulator
from utils import setup_logging

LOGGER = logging.getLogger(__name__)
WEB = Path(__file__).resolve().parents[1] / "web"
PAGES = {"/": ("index.html", "text/html"), "/study.json": ("study.json", "application/json")}
MAX_BODY = 10 * 1024 * 1024


@lru_cache(maxsize=8)
def fitted(csv: str | None, elasticity: float, min_price: float, max_price: float) -> tuple[pd.DataFrame, DemandModeler]:
    """Fit once per dataset, so changing only the unit cost answers instantly."""
    if csv is None:
        data = DemandSimulator().generate(min_price, max_price, n_samples=300, elasticity=elasticity)
    else:
        data = load_sales(io.StringIO(csv))
    modeler = DemandModeler()
    modeler.fit(data)
    return data, modeler


def price_report(request: dict) -> dict:
    """Run the engine and return everything the page draws."""

    def number(name: str, default: float | None) -> float | None:
        value = request.get(name)
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{name.replace('_', ' ').capitalize()} must be a number.")
        return float(value)

    csv = request.get("csv")
    if csv is not None and not isinstance(csv, str):
        raise ValueError("The sales data must be CSV text.")
    unit_cost, elasticity = number("unit_cost", 0.0), number("elasticity", 2.0)
    if not 0 < elasticity <= 5:
        raise ValueError("Elasticity must be above 0 and at most 5.")
    sales = load_sales(io.StringIO(csv)) if csv is not None else None
    low, high = check_prices(sales, number("min_price", None), number("max_price", None), unit_cost)

    # CSV models use every observed price, whatever range is allowed
    data, modeler = fitted(csv, elasticity, *((low, high) if csv is None else (0.0, 0.0)))
    best = optimize_price(modeler.predict, low, high, unit_cost)
    slope, slope_se = modeler.estimate_elasticity(data)
    prices = np.linspace(low, high, 361)
    shown = data if len(data) <= 400 else data.sample(400, random_state=0)

    report = {
        "min_price": low,
        "max_price": high,
        "unit_cost": unit_cost,
        "rows": len(data),
        "best": vars(best),
        "prices": prices.tolist(),
        "demand": np.maximum(modeler.predict(prices), 0.0).tolist(),
        "observed": shown[["price", "demand"]].to_numpy().tolist(),
        "elasticity": slope,
        "elasticity_se": slope_se,
        "model": modeler.artifacts.selected_model_name,
        "cv_r2": modeler.artifacts.cv_r2,
        "truth": None,
    }
    if csv is None:
        simulator = DemandSimulator()

        def true_demand(price):
            return simulator.base_demand * (price / simulator.reference_price) ** -elasticity

        truth = optimize_price(true_demand, low, high, unit_cost)
        earned = (best.optimal_price - unit_cost) * true_demand(best.optimal_price)
        report["truth"] = {"price": truth.optimal_price, "share": float(earned / truth.expected_profit)}
    return report


class Handler(BaseHTTPRequestHandler):
    """Serve the page and one JSON endpoint, to this computer only."""

    def reply(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, status: int, data: dict) -> None:
        self.reply(status, json.dumps(data).encode(), "application/json")

    def is_local(self) -> bool:
        """Refuse other sites that point their own domain name at this server."""
        return self.headers.get("Host", "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost")

    def do_GET(self) -> None:
        page = PAGES.get(self.path.split("?")[0])
        if page is None or not self.is_local():
            return self.reply_json(404, {"error": "Not found."})
        self.reply(200, (WEB / page[0]).read_bytes(), page[1])

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if self.path != "/api/price" or not self.is_local():
            return self.reply_json(404, {"error": "Not found."})
        if self.headers.get_content_type() != "application/json":
            return self.reply_json(415, {"error": "Send JSON."})
        if length > MAX_BODY:
            self.close_connection = True
            return self.reply_json(413, {"error": "The file is too large. The limit is 10 MB."})
        try:
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError("Send a JSON object.")
            self.reply_json(200, price_report(request))
        except ValueError as error:  # includes unreadable JSON and CSV
            self.reply_json(400, {"error": str(error)})
        except Exception:
            LOGGER.exception("Request failed")
            self.reply_json(500, {"error": "Something went wrong. The terminal shows the details."})

    def log_message(self, *args) -> None:
        LOGGER.debug(*args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8050)
    port = parser.parse_args().port
    setup_logging()
    LOGGER.info("Open http://127.0.0.1:%s  (Ctrl+C to stop)", port)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
