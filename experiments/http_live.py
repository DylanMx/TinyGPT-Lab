"""Run actual loopback HTTP tests against independent uvicorn worker processes."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
from threading import Barrier
from time import perf_counter, sleep

import httpx

from tinygpt.evidence import Run, json_write


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        return sock.getsockname()[1]


@contextmanager
def launch(args,log,deadline,include_hf):
    port=free_port()
    command=[sys.executable,"-u","-m","tinygpt.cli","serve","--checkpoint",str(args.checkpoint),"--data",str(args.data),
             "--device",args.device,"--port",str(port),"--waiting","1","--deadline",str(deadline)]
    if include_hf:
        if args.hf_adapter is None:
            raise ValueError("--hf requires the saved --hf-adapter selected by SFT validation")
        command += ["--hf-spec","configs/hf_qwen_identity.json","--hf-snapshot",str(args.hf_snapshot),
                    "--hf-adapter",str(args.hf_adapter)]
    with log.open("x",encoding="utf-8") as stream:
        process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}",timeout=25,trust_env=False) as client:
                end=perf_counter()+60
                while True:
                    if process.poll() is not None or perf_counter()>end:
                        raise RuntimeError(f"uvicorn could not start; see {log.name}")
                    try:
                        assert client.get("/health",timeout=.5).json()["ready"]
                        break
                    except httpx.TransportError:
                        sleep(.15)
                yield client
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def messages(response):
    tag=None
    payload=None
    started=perf_counter()
    for line in response.iter_lines():
        if line.startswith("event: "):
            tag=line[7:]
        elif line.startswith("data: "):
            payload=json.loads(line[6:])
        elif not line and tag and payload is not None:
            yield {"event":tag,"data":payload,"wall_from_headers_ms":1000*(perf_counter()-started)}
            tag,payload=None,None


def health_after(client,predicate):
    until=perf_counter()+15
    while perf_counter()<until:
        snapshot=client.get("/health").json()
        if predicate(snapshot):
            return snapshot
        sleep(.04)
    raise AssertionError("service state never reached the required cleanup condition")


def audit_server(args,out):
    body={"prompt":"The city was founded in","max_new_tokens":16,"attention":"sdpa","cache":"static"}
    with launch(args,out/"server.log",25,args.hf) as client:
        assert client.get("/").status_code==200
        assert client.get("/benchmark.png").headers["content-type"].startswith("image/png")
        discovered=client.get("/models").json()
        local=next(m for m in discovered if m["model_id"]=="tinygpt-main")
        assert local["stream"] and local["device"]==args.device and len(local["checkpoint_sha256"])==64
        tokens=client.post("/tokenize",json={"prompt":body["prompt"]}).json()
        one=client.post("/generate",json=body)
        assert one.status_code==200
        actual=one.json()
        assert actual["input_tokens"]==tokens["input_tokens"] and actual["generated_tokens"]>0
        assert actual["ttft_s"]<=actual["latency_s"]
        with client.stream("POST","/generate/stream",json=body) as res:
            assert res.status_code==200 and res.headers["content-type"].startswith("text/event-stream")
            collected=list(messages(res))
        deltas=[r for r in collected if r["event"]=="delta"]
        assert collected[0]["event"]=="meta" and collected[-1]["event"]=="final" and deltas
        final=collected[-1]["data"]
        assert final["token_ids"]==actual["token_ids"] and final["text"]==actual["text"]
        assert deltas[-1]["data"]["text_snapshot"]==final["text"]
        assert [r["data"]["token_id"] for r in deltas]==final["token_ids"]
        assert len({r["data"]["request_id"] for r in collected})==1
        assert deltas[0]["wall_from_headers_ms"] < collected[-1]["wall_from_headers_ms"]
        json_write(out/"stream.json",collected)
        empty=client.post("/generate",json=body|{"max_new_tokens":0}).json()
        assert empty["generated_tokens"]==0 and empty["ttft_s"] is None and empty["tpot_s"] is None
        with client.stream("POST","/generate/stream",json=body|{"max_new_tokens":0}) as res:
            assert [row["event"] for row in messages(res)]==["meta","final"]

        rejected=[]
        for change,code in (({"max_new_tokens":True},422),({"temperature":0.0},422),({"cache":"hf"},422),
                            ({"model_id":"unknown"},404),({"path":"artifact"},422),({"prompt":" "},422),
                            ({"prompt":" word"*700},422),({"prompt":"汉"*8192},413)):
            response=client.post("/generate",json=body|change)
            rejected.append(response.status_code)
            assert response.status_code==code,(change.keys(),response.status_code,response.text[:300])
        assert client.post("/generate",content='{"prompt":"ok","temperature":NaN}',headers={"content-type":"application/json"}).status_code==422
        assert client.post("/generate",content='{"prompt":"a","prompt":"b"}',headers={"content-type":"application/json"}).status_code==422
        assert client.post("/generate",content="foo").status_code==415
        assert client.post("/generate",content=(b"a"*1000 for _ in range(20)),
                           headers={"content-type":"application/json"}).status_code==413

        other=body|{"prompt":"The history of mathematics","mode":"sample","top_k":8,"seed":891}
        serial=client.post("/generate",json=other).json()
        def paired(message):
            with httpx.Client(base_url=client.base_url,timeout=20,trust_env=False) as independent:
                return independent.post("/generate",json=message).json()
        with ThreadPoolExecutor(max_workers=2) as pool:
            a,b=list(pool.map(paired,[body,other]))
        assert a["token_ids"]==actual["token_ids"] and b["token_ids"]==serial["token_ids"]
        assert a["request_id"]!=b["request_id"]

        initial=client.get("/health").json()
        long=body|{"max_new_tokens":128,"cache":"none","attention":"manual"}
        with client.stream("POST","/generate/stream",json=long) as res:
            iterator=messages(res)
            assert next(iterator)["event"]=="meta"
            assert next(iterator)["event"]=="delta"
        cleaned=health_after(client,lambda st:st["admitted"]==st["active"]==0 and st["cancelled"]>initial["cancelled"])
        assert client.post("/generate",json=body).json()["token_ids"]==actual["token_ids"]

        starters=Barrier(6)
        def burst(_):
            with httpx.Client(base_url=client.base_url,timeout=25,trust_env=False) as worker:
                starters.wait()
                return worker.post("/generate",json=long).status_code
        with ThreadPoolExecutor(max_workers=6) as pool:
            status=list(pool.map(burst,range(6)))
        assert 429 in status and 200 in status and set(status)<={200,429}
        peak=health_after(client,lambda st:st["active"]==0 and st["admitted"]==0)
        assert peak["peak_active"]==1
        hf_result=None
        if args.hf:
            hf_row=next(row for row in discovered if row["model_id"]=="qwen25-sft")
            hf_body={"model_id":"qwen25-sft","prompt":"请计算 2 加 3。","max_new_tokens":16,"cache":"hf","attention":"hf"}
            other=client.post("/generate",json=hf_body)
            assert other.status_code==200 and other.json()["generated_tokens"]>0
            assert other.json()["ttft_s"] is None and not hf_row["stream"]
            assert client.post("/generate/stream",json=hf_body).status_code==422
            hf_result=other.json()
        return {"identity":discovered,"non_stream":actual,"stream_terminals":sum(r["event"] in ("final","error") for r in collected),
                "delta_count":len(deltas),"first_delta_ms":deltas[0]["wall_from_headers_ms"],
                "last_event_ms":collected[-1]["wall_from_headers_ms"],"validation_http_status":rejected,
                "sampling_isolation":True,"disconnect_cleaned":cleaned,"queue_statuses":status,"peak_active":peak["peak_active"],
                "hf_generate":hf_result,"cpu_and_cuda":"one run per device"}


def deadline_server(args,out):
    body={"prompt":"The city was founded in","max_new_tokens":128,"cache":"none","attention":"manual"}
    with launch(args,out/"deadline-server.log",.045,False) as client:
        with client.stream("POST","/generate/stream",json=body) as request:
            assert request.status_code==200,request.status_code
            seq=list(messages(request))
        assert seq[0]["event"]=="meta" and seq[-1]["event"]=="error" and seq[-1]["data"]["code"]=="deadline"
        final=health_after(client,lambda state:state["active"]==state["admitted"]==0 and state["timed_out"]>=1)
        return {"status":"PASS","after_cleanup":final,"events":seq}


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--data",type=Path,default=Path("data/prepared/wikitext2"))
    parser.add_argument("--hf",action="store_true")
    parser.add_argument("--hf-snapshot",type=Path,default=Path("artifacts/hf/qwen"))
    parser.add_argument("--hf-adapter",type=Path)
    args=parser.parse_args()
    with Run(args.run,{"experiment":"TG9-real-HTTP","device":args.device,"optional_hf":args.hf,
                       "checkpoint":args.checkpoint.as_posix()}) as out:
        evidence=audit_server(args,out)
        evidence["deadline"]=deadline_server(args,out)
        json_write(out/"summary.json",evidence)
        print(args.device,"HTTP through uvicorn passed","deltas",evidence["delta_count"],"queue",evidence["queue_statuses"])
