"""Recompute the released numerical evidence using just the standard library."""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median

ROOT=Path("results")


def table(rel):
    with (ROOT/rel).open(encoding="utf8",newline="") as source:
        return list(csv.DictReader(source))


def read(rel):
    return json.loads((ROOT/rel).read_text(encoding="utf8"))


def near(a,b):
    if not math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10):
        raise ValueError(f"released statistic mismatch: {a} vs {b}")


def timing(index, stamp):
    raw=table("benchmark/raw.csv")
    records=[r for r in raw if int(r["repeat"])>=0]
    near(len(records),index["timed"])
    near(len(raw)-len(records),index["warmups"])
    routes={"manual/none","manual/dynamic","manual/static","sdpa/none","sdpa/static"}
    pairs=defaultdict(dict)
    for r in records:
        group=(r["prompt"],r["new"],r["repeat"])
        if r["path"] in pairs[group] or r["model_sha256"]!=stamp or r["status"]!="ok":
            raise ValueError("duplicate or unverified measurement")
        pairs[group][r["path"]]=r
        n=int(r["new"])
        total,first=float(r["latency_s"]),float(r["ttft_s"])
        if not 0<first<=total or int(r["peak_allocated"])>int(r["peak_reserved"]):
            raise ValueError("invalid time or memory bounds")
        near(r["forward_calls"],n)
        near(r["tokens_per_s"],int(r["batch"])*n/total)
        if n>1:
            near(r["tpot_s"],(total-first)/(n-1))
    cells=Counter((prompt,new) for prompt,new,_ in pairs)
    if len(cells)!=4 or set(cells.values())!={index["repetitions"]}:
        raise ValueError("incomplete prompt/output coverage")
    for per_path in pairs.values():
        if set(per_path)!=routes or any(len({r[k] for r in per_path.values()})!=1 for k in
             ("prompt_sha256","seed","device","model_dtype","batch")):
            raise ValueError("unpaired conditions")
    seen=set()
    for stats in table("benchmark/summary.csv"):
        p,n,route=(stats["prompt"],stats["new"],stats["path"])
        seen.add((p,n,route))
        cell=[paths for (given,wanted,_),paths in pairs.items() if (given,wanted)==(p,n)]
        value=median(float(paths[route]["latency_s"]) for paths in cell)
        baseline=median(float(paths["manual/none"]["latency_s"]) for paths in cell)
        near(stats["latency_ms"],value*1000)
        near(stats["speedup"],baseline/value)
    if seen!={(p,n,route) for p,n in cells for route in routes}:
        raise ValueError("incomplete latency summary")
    return len(records)


def main():
    index=read("provenance.json")
    stamp=index["model_sha256"]
    test=table("language-model/test-batches.csv")
    count=sum(int(r["effective_tokens"]) for r in test)
    nll=math.fsum(float(r["nll_sum"]) for r in test)/count
    near(count,index["heldout"]["effective_tokens"])
    near(nll,index["heldout"]["loss"])
    near(math.exp(nll),index["heldout"]["ppl"])
    trace=table("cache/step-logits.csv")
    near(len(trace),index["cache"]["rows"])
    near(max(float(r["max_absolute"]) for r in trace),index["cache"]["max_absolute"])
    if not all(r["model_sha256"]==stamp and r["within_tolerance"]=="True" for r in trace):
        raise ValueError("cache gate mismatch")
    tasks=read("tasks/summary.json")
    e07=[tasks["e07"][name]["generation"] for name in ("base","full","lora")]
    e08=[tasks["e08"][name] for name in ("base_zero","base_few","adapted_zero")]
    for expected,group in ((96,e07),(72,e08)):
        for condition in group:
            near(condition["total"],expected)
            near(condition["total_fields"],5*expected)
            near(sum(c["total"] for c in condition["by_family"].values()),expected)
            near(sum(c["success"] for c in condition["by_family"].values()),condition["strict_success"])
    print(json.dumps({"status":"PASS","test_tokens":count,"ppl":math.exp(nll),"cache_rows":len(trace),
                      "timed":timing(index["timing"],stamp),"e07_strict":[r["strict_success"] for r in e07],
                      "e08_strict":[r["strict_success"] for r in e08],"historical_raw_task_rescore":"NOT_AVAILABLE_PUBLIC"},indent=2))


if __name__=="__main__":
    main()
