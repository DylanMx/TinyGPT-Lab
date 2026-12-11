"""Small I/O primitives for reproducible, local experiment records."""
import csv
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile

import torch


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def json_write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False, newline="\n") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def csv_write(path: Path, rows: list[dict]):
    if not rows:
        raise ValueError("cannot write an empty evidence table")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def now():
    return datetime.now(timezone.utc).isoformat()


def inspect_env(probe_cuda=False):
    packages = {}
    for name in ("torch", "numpy", "tokenizers", "safetensors", "pyarrow", "pytest",
                 "matplotlib", "transformers", "peft", "accelerate", "fastapi", "uvicorn", "httpx"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    result = {"python": platform.python_version(), "os": platform.platform(), "packages": packages,
              "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
              "free_disk_bytes": shutil.disk_usage(".").free, "torch_cuda": torch.version.cuda,
              "matmul_precision": torch.get_float32_matmul_precision()}
    if probe_cuda and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        result["cuda"] = {"device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
                          "free_bytes": free, "total_bytes": total,
                          "native_bf16": torch.cuda.is_bf16_supported(including_emulation=False)}
        result["cuda"]["matmul_probe"] = {}
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            if dtype == torch.bfloat16 and not result["cuda"]["native_bf16"]:
                continue
            matrix = torch.ones(32, 32, device="cuda", dtype=dtype)
            result["cuda"]["matmul_probe"][str(dtype)] = (matrix @ matrix)[0, 0].item()
    return result


class Run:
    def __init__(self, path: Path, config: dict):
        self.path = path
        self.config = config
        self.metadata = {}

    def __enter__(self):
        self.path.mkdir(parents=True, exist_ok=False)
        source = Path(__file__).resolve().parent
        self.metadata = {
            "run_id": self.path.name, "started_utc": now(), "status": "RUNNING",
            "command": [Path(sys.argv[0]).name, *sys.argv[1:]], "config": self.config,
            "source_sha256": {p.relative_to(source).as_posix(): sha256(p) for p in sorted(source.rglob("*.py"))},
            "environment": inspect_env(str(self.config.get("device", "")).startswith("cuda")),
        }
        json_write(self.path / "run.json", self.metadata)
        return self.path

    def __exit__(self, error_type, value, traceback):
        self.metadata.update(ended_utc=now(), status="PASS" if error_type is None else "FAIL",
                             exit_code=0 if error_type is None else 1)
        if value is not None:
            self.metadata["error"] = f"{error_type.__name__}: {value}".replace(str(Path.cwd()), ".")[:2000]
        json_write(self.path / "run.json", self.metadata)
