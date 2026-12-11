from argparse import ArgumentParser, Namespace
from pathlib import Path

from tinygpt.config import read_json
from tinygpt.evidence import Run, json_write
from tinygpt.showcase import generate_cli


def main():
    parser = ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    config = read_json(Path("configs/generation_examples.json"))
    with Run(args.run, {"experiment": "TG5-trained-examples", "device": "cpu", "selection": config}) as out:
        rows = []
        for prompt in config["prompts"]:
            for mode in config["modes"]:
                options = {"mode": "greedy", "temperature": 1., "seed": 117, "top_k": None, "top_p": 1.} | mode
                result = generate_cli(Namespace(checkpoint=args.checkpoint, data=Path("data/prepared/wikitext2"),
                                                new=config["new_tokens"], prompt=prompt, device="cpu",
                                                backend="manual", cache="none", **options))
                rows.append({"prompt": prompt, **result})
        json_write(out / "samples.json", rows)


if __name__ == "__main__":
    main()
