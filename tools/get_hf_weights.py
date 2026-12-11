"""Fetch or reuse the explicitly pinned, free Qwen safetensors snapshot."""
from argparse import ArgumentParser
import json
from pathlib import Path

from get_corpus import download, reuse
from tinygpt.hf_local import snapshot_identity


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("artifacts/hf/qwen"))
    parser.add_argument("--reuse",type=Path,help="copy and verify an already downloaded snapshot")
    args=parser.parse_args()
    spec_path=Path("configs/hf_qwen_identity.json")
    spec=json.loads(spec_path.read_text(encoding="utf8"))
    args.output.mkdir(parents=True,exist_ok=True)
    url=f"https://huggingface.co/{spec['model_id']}/resolve/{spec['revision']}"
    for name,entry in spec["file_identities"].items():
        if Path(name).name!=name:
            raise ValueError("unsafe file name in the model manifest")
        destination=args.output/name
        if args.reuse is None:
            download(f"{url}/{name}",destination,entry)
        else:
            reuse(args.reuse/name,destination,entry)
    ready=snapshot_identity(args.output,spec_path)
    print(json.dumps({"revision":ready["revision"],"verified_files":ready["verified_files"]},indent=2))


if __name__=="__main__":
    main()
