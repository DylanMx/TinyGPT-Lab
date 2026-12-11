"""Platform-independent retrieval of a pinned corpus or validated local bytes."""
import argparse
from hashlib import file_digest, sha1
import json
from pathlib import Path
import shutil
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import build_opener, HTTPRedirectHandler, Request


class HttpsOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlparse(newurl).scheme != "https":
            raise HTTPError(newurl, code, "non-HTTPS redirect", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify(file, expected):
    if file.stat().st_size != expected["bytes"]:
        raise ValueError(f"upstream length mismatch: {file.name}")
    if "sha256" in expected:
        with file.open("rb") as stream:
            actual = file_digest(stream,"sha256").hexdigest()
        match = actual == expected["sha256"]
    else:
        identity = sha1(f"blob {expected['bytes']}\0".encode("ascii") + file.read_bytes()).hexdigest()
        match = identity == expected["git_blob"]
    if not match:
        raise ValueError(f"upstream checksum mismatch: {file.name}")


def download(url, file, expected):
    if file.exists():
        verify(file, expected)
        return
    if urlparse(url).scheme != "https":
        raise ValueError("expected HTTPS source")
    temporary = file.with_suffix(file.suffix + ".download")
    opener = build_opener(HttpsOnly)
    with opener.open(Request(url,headers={"User-Agent":"TinyGPT-Lab/1.0"}),timeout=40) as response:
        with temporary.open("xb") as output:
            remaining = expected["bytes"]
            while remaining:
                chunk = response.read(min(262144,remaining))
                if not chunk:
                    break
                output.write(chunk)
                remaining -= len(chunk)
            if response.read(1):
                raise ValueError(f"upstream response exceeded locked size: {file.name}")
    verify(temporary,expected)
    temporary.rename(file)


def reuse(source, file, expected):
    if file.exists():
        verify(file, expected)
        return
    verify(source, expected)
    staged = file.with_suffix(file.suffix + ".copying")
    with source.open("rb") as src, staged.open("xb") as out:
        shutil.copyfileobj(src, out, length=1024**2)
    verify(staged, expected)
    staged.rename(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/wikitext2"))
    parser.add_argument("--reuse", type=Path, help="directory containing the official Parquet files")
    args = parser.parse_args()
    manifest = json.loads(Path("configs/corpus.json").read_text(encoding="utf-8"))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for name, expected in manifest["files"].items():
        file = out/f"{name}-00000-of-00001.parquet"
        if args.reuse:
            reuse(args.reuse/file.name,file,expected)
        else:
            download(f"https://huggingface.co/datasets/{manifest['dataset']}/resolve/{manifest['revision']}/{manifest['subset']}/{file.name}",
                     file,expected)
        print(f"{name} {expected['bytes']} {expected['sha256']}")


if __name__ == "__main__":
    main()
