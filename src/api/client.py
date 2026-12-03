"""
Lightweight Python client for the Churn Prediction API.

Usage:
    from src.api.client import ChurnClient
    c = ChurnClient("http://localhost:8000")
    pred = c.predict({...customer dict...})
    print(pred)
"""
import json
import urllib.request
import urllib.error
from typing import Any, Dict, List, Optional
import pandas as pd


class ChurnClient:
    def __init__(self, base_url: str = "http://localhost:8000", timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(body).encode()
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"API error {e.code}: {e.read().decode()}") from e

    def _get(self, path: str) -> Dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"API error {e.code}: {e.read().decode()}") from e

    def health(self) -> Dict[str, Any]:
        return self._get("/health")

    def metadata(self) -> Dict[str, Any]:
        return self._get("/metadata")

    def predict(self, customer: Dict[str, Any], customer_id: Optional[str] = None) -> Dict[str, Any]:
        result = self._post("/predict", customer)
        if customer_id is not None:
            result["customer_id"] = customer_id
        return result

    def predict_batch(self, customers: List[Dict[str, Any]],
                       threshold: Optional[float] = None) -> Dict[str, Any]:
        body = {"customers": customers}
        if threshold is not None:
            body["threshold"] = threshold
        return self._post("/predict/batch", body)

    def predict_df(self, df: pd.DataFrame, threshold: Optional[float] = None) -> pd.DataFrame:
        """Score an entire DataFrame of raw Telco customers."""
        records = df.to_dict(orient="records")
        resp = self.predict_batch(records, threshold=threshold)
        preds = resp.pop("predictions")
        out = pd.DataFrame([{k: v for k, v in p.items()} for p in preds])
        out.attrs["summary"] = resp["summary"]
        return out
