"""Immutable inputs of Mega-Fusion NS5. Only weights, configs and official training rows."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CUTS = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
BASE = "neorichi/minigolfo-moe128g-ns5-memoria-s101"
REVISION = "d4a569d746a5d0ca694b0e073b584227821d7e72"
TRAIN = "rubenfb23/parametro-golfo-train"
TRAIN_REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
TRAIN_FILE = "train-00000-of-00004.parquet"
TRAIN_SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
TOKENIZER_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
CONFIG_SHA = {
    "ck_010": "800c6e79eb09ab48c9920bf1f9d106a92a96d9076874b053c58fa6677ad72c02",
    "ck_025": "b7fbe81b45c388328e6f32ed1d39f62b73f43287e2d63bca102aee44077a344c",
    "ck_050": "1c8e1a40190e434e8967201718de5e048fa822cdf80c18a25f45d241e66e14bb",
    "ck_075": "664838c4d4e28f439e20238b4d53bb0740b49b889d026e31ebe49a2c94620be7",
    "ck_100": "c5e5ffdcc1c0796f8f99904114afbbd61c05f5c5cdb289c30f7dcf87e0d94268",
}
WEIGHTS_SHA = {
    "ck_010": "0ed9a2601d1c6e76e3852de6aa6893aa951641b8f1efdd88f228accb7aa33a7e",
    "ck_025": "5a372625304c28c30b439004689a54c038e6ab6c21c09a628059a759cbf4dfcf",
    "ck_050": "7db7c47ebb1ad139bc2619890ff364af5d4927c3f9ac7971af522f92429e0c44",
    "ck_075": "45bf74d8ab8c790eecafe3b6c60ddb7a0b21348e29b8674756e51e236b444efb",
    "ck_100": "7323cc6acd740d8066d4589e7ddb544ace6907188aa1b3f83577ba3e2e421bd2",
}
# Number of rows used for counts, calibration start and exclusive end,
# distinct rows already seen by the corresponding NS5 checkpoint.
SPLITS = {
    "ck_010": (62_400, 76_230, 76_480, 76_480),
    "ck_025": (187_200, 190_932, 191_232, 191_232),
    "ck_050": (374_400, 382_164, 382_464, 382_464),
    "ck_075": (499_200, 499_600, 500_000, 500_000),
    "ck_100": (499_200, 499_200, 500_000, 500_000),
}
SEED = 101
WINDOW = 1000
EPOCHS = 4
BATCH = 16
LR = 0.003
WEIGHT_DECAY = 0.02
OUTPUT = ROOT / "resultados/mega-fusion"
CACHE = OUTPUT / "cache"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path: Path, expected: str) -> Path:
    if sha256(path) != expected:
        raise ValueError(f"SHA256 mismatch for {path}")
    return path


def fetch(url: str, dest: Path, expected: str) -> Path:
    """Verify local hits too. Never fetch Python or execute code from a weight repository."""
    if dest.exists():
        return verify(dest, expected)
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
                temp = Path(out.name)
                digest = hashlib.sha256()
                with urlopen(url, timeout=120) as src:
                    while block := src.read(4 << 20):
                        out.write(block)
                        digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError(f"Wrong digest for {dest.name}")
            os.replace(temp, dest)
            return dest
        except (OSError, ValueError, http.client.HTTPException) as err:
            if attempt == 3:
                raise
            print(f"Retrying {dest.name} after {type(err).__name__}", flush=True)
            time.sleep(2**attempt)
        finally:
            if "temp" in locals():
                temp.unlink(missing_ok=True)
    raise RuntimeError("unreachable")


def source_files(cache: Path, cut: str) -> tuple[dict, Path]:
    root = cache / "ns5" / cut
    url = f"https://huggingface.co/{BASE}/resolve/{REVISION}/{cut}"
    config = json.loads(fetch(f"{url}/config.json", root / "config.json", CONFIG_SHA[cut]).read_text())
    _, first, end, _ = SPLITS[cut]
    if config["ngram_filas_ajuste"] != [first, end]:
        raise ValueError(f"Unexpected calibration range for {cut}")
    path = fetch(f"{url}/model.safetensors", root / "model.safetensors", WEIGHTS_SHA[cut])
    return config, path


def training_file(cache: Path) -> Path:
    url = f"https://huggingface.co/datasets/{TRAIN}/resolve/{TRAIN_REVISION}/data/{TRAIN_FILE}"
    return fetch(url, cache / TRAIN_FILE, TRAIN_SHA)


def read_calibration(cache: Path, cut: str):
    """Select only the ordered span used by #255, with no row from the exam."""
    import numpy as np
    import pyarrow.parquet as pq

    n_table, first, end, seen = SPLITS[cut]
    if not (0 < n_table <= first < end <= seen <= 500_000):
        raise ValueError(f"Illegal calibration rows for {cut}")
    file = pq.ParquetFile(training_file(cache))
    if file.metadata.num_rows != 500_000:
        raise ValueError("Invalid training shard length")
    parts = []
    offset = 0
    for i in range(file.num_row_groups):
        stop = offset + file.metadata.row_group(i).num_rows
        if stop > first:
            group = file.read_row_group(i, columns=["tokens"], use_threads=False)
            begin = max(offset, first)
            rows = group.slice(begin - offset, min(end, stop) - begin)
            parts.extend(rows.column("tokens").to_pylist())
        if stop >= end:
            break
        offset = stop
    x = np.asarray(parts, dtype=np.int64)
    if x.shape != (end - first, WINDOW + 1) or x.min() < 0 or x.max() >= 16_384:
        raise ValueError("Invalid calibration rows")
    return x
