"""AionModelStore — safe, device-neutral persistence for ``aion-lm-v1`` models.

Stores models directly inside AION's project ``models/`` directory using
zero-pickle compressed NumPy archives (``weights.npz``), so weights trained on
a CUDA GPU pod load directly on a CPU laptop with zero conversion.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path

import numpy as np
import torch

from aion.util import code_version, now_iso, slugify

from .config import AionLMConfig
from .model import AionLM

ARCHITECTURE = "aion-lm-v1"
SCHEMA_VERSION = 1


class AionModelNotFound(Exception):
    pass


class AionModelStore:
    """Save, list, inspect, load, and delete ``aion-lm-v1`` models in a project."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)

    def _root(self, model_id: str) -> Path:
        return self.models_dir / model_id

    def _manifest_path(self, model_id: str) -> Path:
        return self._root(model_id) / "manifest.json"

    def _model_dir(self, model_id: str) -> Path:
        return self._root(model_id) / "model"

    def _training_dir(self, model_id: str) -> Path:
        return self._root(model_id) / "training"

    def save(
        self,
        model: AionLM,
        *,
        name: str,
        stage: str = "pretrain",
        description: str = "",
        dataset_id: str = "",
        dataset_fingerprint: str = "",
        tokenizer_id: str = "",
        tokenizer_fingerprint: str = "",
        metrics: dict | None = None,
        params: dict | None = None,
        parent_model_id: str | None = None,
        model_id: str | None = None,
    ) -> dict:
        """Persist an ``AionLM`` model safely to ``models/<model_id>/``."""
        mid = model_id or f"{slugify(name)}-{uuid.uuid4().hex[:8]}"
        model_dir = self._model_dir(mid)
        training_dir = self._training_dir(mid)
        model_dir.mkdir(parents=True, exist_ok=True)
        training_dir.mkdir(parents=True, exist_ok=True)

        # Save deduplicated state_dict as device-neutral float32 NumPy arrays
        state = model.state_dict()
        arrays: dict[str, np.ndarray] = {}
        hasher = hashlib.sha256()
        for key in sorted(state.keys()):
            if model.cfg.tie_weights and key == "lm_head.weight":
                continue
            arr = state[key].detach().to(device="cpu", dtype=torch.float32).numpy()
            arrays[key] = arr
            hasher.update(key.encode("utf-8"))
            hasher.update(arr.tobytes())

        np.savez(str(model_dir / "weights.npz"), **arrays)
        model_fp = hasher.hexdigest()[:16]

        cfg_dict = model.cfg.to_dict()
        arch_data = {
            "architecture": ARCHITECTURE,
            "config": cfg_dict,
            "param_count": model.param_count(),
            "param_keys": sorted(arrays.keys()),
            "weights_tied": model.cfg.tie_weights,
            "stage": stage,
            "extra_params": params or {},
        }
        (model_dir / "architecture.json").write_text(
            json.dumps(arch_data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        metrics_data = metrics or {}
        (training_dir / "statistics.json").write_text(
            json.dumps(metrics_data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "id": mid,
            "name": name,
            "description": description,
            "architecture": ARCHITECTURE,
            "stage": stage,
            "parent_model_id": parent_model_id,
            "config": cfg_dict,
            "dataset_id": dataset_id,
            "dataset_fingerprint": dataset_fingerprint,
            "tokenizer_id": tokenizer_id,
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "param_count": model.param_count(),
            "weights_tied": model.cfg.tie_weights,
            "params": params or {},
            "status": "experimental",
            "created_at": now_iso(),
            "model_fingerprint": model_fp,
            "metrics": {k: v for k, v in metrics_data.items() if k != "loss_history"},
            "produced_by": code_version(),
        }
        self._manifest_path(mid).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return manifest

    def exists(self, model_id: str) -> bool:
        return self._manifest_path(model_id).is_file()

    def open_manifest(self, model_id: str) -> dict:
        path = self._manifest_path(model_id)
        if not path.is_file():
            raise AionModelNotFound(f"no AionLM model {model_id!r}")
        return json.loads(path.read_text(encoding="utf-8"))

    def load(self, model_id: str, *, device: str | torch.device = "cpu") -> AionLM:
        """Load an ``AionLM`` model from disk onto ``device``."""
        self.open_manifest(model_id)
        arch_data = json.loads(
            (self._model_dir(model_id) / "architecture.json").read_text(encoding="utf-8")
        )
        cfg = AionLMConfig.from_dict(arch_data["config"])
        model = AionLM(cfg)

        npz = np.load(str(self._model_dir(model_id) / "weights.npz"))
        state: dict[str, torch.Tensor] = {}
        for key in npz.files:
            state[key] = torch.from_numpy(np.array(npz[key], copy=True))
        if cfg.tie_weights and "tok_emb.weight" in state:
            state["lm_head.weight"] = state["tok_emb.weight"]
        model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()
        return model

    def list(self) -> list[dict]:
        if not self.models_dir.is_dir():
            return []
        out = []
        for child in sorted(self.models_dir.iterdir()):
            mp = child / "manifest.json"
            if mp.is_file():
                try:
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    if m.get("architecture") == ARCHITECTURE:
                        out.append(m)
                except (json.JSONDecodeError, OSError):
                    pass
        out.sort(key=lambda m: m.get("created_at", ""), reverse=True)
        return out

    def delete(self, model_id: str) -> None:
        root = self._root(model_id)
        if root.is_dir():
            shutil.rmtree(root)

    def set_status(self, model_id: str, status: str) -> dict:
        manifest = self.open_manifest(model_id)
        manifest["status"] = status
        self._manifest_path(model_id).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return manifest
