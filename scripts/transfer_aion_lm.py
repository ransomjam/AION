"""transfer_aion_lm.py — Pack & restore ``aion-lm-v1`` models + matching chat tokenizers.

Creates a self-contained, SHA-256 verified ``.tar.gz`` archive on a GPU pod and
restores it straight into ``workspace/projects/<project>/`` on your laptop so
the model appears immediately in Inference Lab and Evaluation Lab.

Usage
-----
    python scripts/transfer_aion_lm.py pack --project aion-01 --latest --out aion-bundle.tar.gz
    python scripts/transfer_aion_lm.py unpack aion-bundle.tar.gz --project aion-01
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aion.chat import ChatTemplate, DEFAULT_SYSTEM_PROMPT
from aion.engine import AionGenerator, AionModelStore
from aion.inference.config import GenerationConfig
from aion.tokenizers.store import TokenizerStore
from aion.workspace.store import ProjectStore


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_bundle(project_name: str, model_id: str | None, out_path: Path) -> Path:
    project = ProjectStore(ROOT / "workspace").open(project_name)
    ms = AionModelStore(project.dir("models"))
    if model_id is None:
        models = ms.list()
        if not models:
            raise SystemExit("No aion-lm-v1 models found in project.")
        manifest = models[0]
        model_id = manifest["id"]
    else:
        manifest = ms.open_manifest(model_id)

    tok_id = manifest.get("tokenizer_id")
    if not tok_id:
        raise SystemExit(f"Model {model_id} has no tokenizer_id recorded.")
    model_dir = project.dir("models") / model_id
    tok_dir = project.dir("tokenizers") / tok_id
    if not tok_dir.is_dir():
        raise SystemExit(f"Tokenizer directory missing: {tok_dir}")

    checksums: dict[str, str] = {}
    with tarfile.open(out_path, "w:gz") as tar:
        for prefix, base in ((f"models/{model_id}", model_dir), (f"tokenizers/{tok_id}", tok_dir)):
            for f in sorted(base.rglob("*")):
                if f.is_file():
                    arc = f"{prefix}/{f.relative_to(base).as_posix()}"
                    checksums[arc] = _sha256(f)
                    tar.add(f, arcname=arc)
        meta = {
            "format": "aion-lm-bundle-v1",
            "project": project_name,
            "model_id": model_id,
            "model_name": manifest.get("name", model_id),
            "stage": manifest.get("stage", ""),
            "param_count": manifest.get("param_count", 0),
            "tokenizer_id": tok_id,
            "checksums": checksums,
        }
        with tempfile.TemporaryDirectory() as tmp:
            mp = Path(tmp) / "bundle_manifest.json"
            mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            tar.add(mp, arcname="bundle_manifest.json")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Packed {model_id} + {tok_id} -> {out_path} ({size_mb:.2f} MB, {len(checksums)} files)")
    return out_path


def _restore_from_dir(src_dir: Path, project) -> dict:
    manifest_path = src_dir / "bundle_manifest.json"
    if not manifest_path.is_file():
        matches = list(src_dir.rglob("bundle_manifest.json"))
        if not matches:
            raise SystemExit(f"bundle_manifest.json not found inside {src_dir}")
        manifest_path = matches[0]
        src_dir = manifest_path.parent

    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    for arc, expected in meta["checksums"].items():
        actual = _sha256(src_dir / arc)
        if actual != expected:
            raise SystemExit(f"CHECKSUM MISMATCH for {arc}: expected {expected}, got {actual}")

    mid = meta["model_id"]
    tid = meta["tokenizer_id"]
    dst_m = project.dir("models") / mid
    dst_t = project.dir("tokenizers") / tid
    if dst_m.exists():
        shutil.rmtree(dst_m)
    if dst_t.exists():
        shutil.rmtree(dst_t)
    shutil.copytree(src_dir / "models" / mid, dst_m)
    shutil.copytree(src_dir / "tokenizers" / tid, dst_t)
    return meta


def unpack_bundle(bundle_path: Path, project_name: str) -> dict:
    store = ProjectStore(ROOT / "workspace")
    try:
        project = store.open(project_name)
    except Exception:
        project = store.create(project_name, description="AION sovereign project")

    if bundle_path.is_dir():
        meta = _restore_from_dir(bundle_path, project)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with tarfile.open(bundle_path, "r:gz") as tar:
                tar.extractall(tmp_dir, filter="data")
            meta = _restore_from_dir(tmp_dir, project)

    mid = meta["model_id"]
    tid = meta["tokenizer_id"]

    # Smoke verify weights + tokenizer match by running a real greedy generation
    model = AionModelStore(project.dir("models")).load(mid)
    tok = TokenizerStore(project.dir("tokenizers")).load(tid)
    gen = AionGenerator(model, tok, eos_token_id=tok.eos_id)
    prompt = ChatTemplate.render_prompt(
        [{"role": "user", "content": "Hello! Who are you?"}],
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        add_generation_prompt=True,
    )
    res = gen.generate(
        prompt,
        GenerationConfig(
            strategy="greedy",
            max_new_tokens=48,
            max_context_len=model.cfg.max_seq_len,
            stop_token_ids=ChatTemplate.stop_token_ids(tok),
            stop_sequences=ChatTemplate.stop_sequences(),
        ),
    )
    print(f"Restored & verified {mid} ({meta.get('param_count', 0):,} params) into project '{project.id}'")
    print(f"Smoke reply [{res.metrics.tokens_per_sec} tok/s]: {res.generated_text.strip()}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack or unpack an AionLM + tokenizer bundle.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack")
    p_pack.add_argument("--project", default="aion-01")
    p_pack.add_argument("--model-id", default=None)
    p_pack.add_argument("--latest", action="store_true")
    p_pack.add_argument("--out", default="aion-model-bundle.tar.gz")

    p_unp = sub.add_parser("unpack")
    p_unp.add_argument("bundle")
    p_unp.add_argument("--project", default="aion-01")

    args = parser.parse_args()
    if args.cmd == "pack":
        pack_bundle(args.project, None if args.latest else args.model_id, Path(args.out))
    else:
        unpack_bundle(Path(args.bundle), args.project)


if __name__ == "__main__":
    main()
