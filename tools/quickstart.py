"""Train and reload a tiny CPU model on original local fixture text."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from tinygpt.cache import KVCache
from tinygpt.checkpoint import load_model
from tinygpt.config import read_json
from tinygpt.data import BOS, encode, identity, load_tokenizer, prepare
from tinygpt.evidence import json_write, sha256
from tinygpt.inference import Sampling, generate
from tinygpt.train_core import evaluate_cli, train_cli


def prepare_fixture(root):
    fixture=read_json(Path("examples/quickstart_text.json"))
    raw=root/"raw"
    raw.mkdir()
    members={}
    for name,articles in fixture.items():
        file=raw/f"{name}-00000-of-00001.parquet"
        text=[part for title,body in articles for part in (f" = {title} = ",body)]
        pq.write_table(pa.table({"text":text}),file)
        members[name]={"bytes":file.stat().st_size,"sha256":sha256(file)}
    origin=root/"fixture-source.json"
    json_write(origin,{"dataset":"original local fixture","files":members})
    return prepare(raw,origin,root/"prepared",384)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    root=args.output
    root.mkdir(parents=True,exist_ok=False)
    manifest=prepare_fixture(root)
    config=root/"model.json"
    json_write(config,{"vocab_size":manifest["tokenizer"]["actual_vocab_size"],"d_model":32,"n_heads":4,
                      "n_layers":2,"context":64,"dropout":0,"rope_base":10000})
    training=root/"training.json"
    json_write(training,{"seed":2028,"updates":12,"seconds":60,"width":12,"microbatch":2,
                        "accumulate":1,"learning_rate":.002,"warmup":2,"check_every":6,
                        "precision":"fp32","device":"cpu","backend":"sdpa"})
    prepared=root/"prepared"
    train=SimpleNamespace(training=training,model=config,data=prepared,run=root/"train",
                          artifacts=root/"checkpoints",resume=None,stop_after=None)
    result=train_cli(train)
    checkpoint=Path(result["selected_checkpoint"])
    test=evaluate_cli(SimpleNamespace(data=prepared, checkpoint=checkpoint,
                      split="test",device="cpu",run=root/"test"))
    data_id=identity(prepared)
    model,_=load_model(checkpoint,data_id)
    model.eval()
    token=load_tokenizer(prepared/"tokenizer.json",data_id.tokenizer_sha256)
    prompt=torch.tensor([[BOS,*encode(token,"The lantern")]])
    with torch.inference_mode():
        reference=model(prompt)
        checked={}
        for backend,method in (("manual","dynamic"),("manual","static"),("sdpa","static")):
            cache=KVCache(model,method,1,prompt.size(1)+8)
            candidate=torch.cat((model(prompt[:,:-1],backend=backend,cache=cache),
                                 model(prompt[:,-1:],backend=backend,cache=cache)),dim=1)
            torch.testing.assert_close(candidate,reference,atol=1e-5,rtol=1e-4)
            checked[f"{backend}/{method}"]=(reference-candidate).abs().max().item()
        generated=generate(model,prompt,8,Sampling(),backend="sdpa",
                           cache=KVCache(model,"static",1,prompt.size(1)+8))
    summary={"scope":"DEMO_ONLY","device":"cpu","selected_checkpoint":checkpoint.as_posix(),
             "updates":result["updates"],"fixture_test":test,"cache_max_absolute":checked,
             "generated_ids":generated.token_ids[0],
             "text":token.decode(generated.token_ids[0],skip_special_tokens=True)}
    json_write(root/"summary.json",summary)
    print(summary)


if __name__=="__main__":
    main()
