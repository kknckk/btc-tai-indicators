"""Self-contained PKO BP (`pko-fr`) production inference wrapper for `btc_xgboost_tai_anchor_7d`.

Runtime contract:
- Zero training-library imports (`torch`, `xgboost`, `statsmodels`, `arch` are NOT imported).
- Executes purely via `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])`.
- Level reconstruction (`anchor * exp(r_hat)` or `anchor + E[Delta i]`) is fused inside `artifacts/model.onnx`.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import yaml


class Model:
    """Standardized `pko-fr` model entrypoint (`predict`, `to_onnx`, `explain`)."""

    def __init__(self, package_dir: str | Path | None = None) -> None:
        self.package_dir = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parents[1]
        self.config_path = self.package_dir / "model_config.yaml"
        self.onnx_path = self.package_dir / "artifacts" / "model.onnx"
        self.config: dict[str, Any] = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        feed = {k: np.asarray(v, dtype=np.float32) for k, v in inputs.items()}
        raw_outs = self.session.run(None, feed)
        out_names = [o.name for o in self.session.get_outputs()]
        return dict(zip(out_names, raw_outs))

    def to_onnx(self, out_path: str | Path) -> Path:
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.onnx_path, dst)
        return dst

    def explain(self) -> dict[str, Any]:
        return {
            "model_id": self.config["model_id"],
            "family": self.config["family"],
            "asset": self.config["asset"],
            "horizon": self.config["horizon"],
            "anchor_feature": self.config.get("anchor_feature"),
            "feature_columns": self.config.get("feature_columns", []),
            "onnx_inputs": self.config["onnx_inputs"],
            "onnx_outputs": self.config["onnx_outputs"],
        }
