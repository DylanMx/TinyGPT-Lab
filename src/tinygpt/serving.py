"""Single-process, loopback-only FastAPI service with real streaming and deadlines."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
import json
import logging
import os
from pathlib import Path
from threading import Event
from time import perf_counter
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.requests import ClientDisconnect

from .backends import GenerationRequest, QwenBackend, TinyBackend
from .config import bad_constant, positive, real, unique_pairs
from .inference import Sampling

LOGGER=logging.getLogger("tinygpt.serving")


class TextRequest(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True,allow_inf_nan=False)
    model_id: str=Field(default="tinygpt-main",min_length=1,max_length=32)
    prompt: str=Field(min_length=1,max_length=8192)


class GenerateBody(TextRequest):
    max_new_tokens: int=Field(default=32,ge=0,le=128)
    mode: Literal["greedy","sample"]="greedy"
    temperature: float=Field(default=1.,gt=0,le=100.)
    top_k: int|None=Field(default=None,ge=1)
    top_p: float=Field(default=1.,gt=0,le=1.)
    seed: int=Field(default=117,ge=0,lt=2**63)
    cache: Literal["none","dynamic","static","hf"]="static"
    attention: Literal["manual","sdpa","hf"]="sdpa"


@dataclass(frozen=True)
class ServerLimits:
    waiting: int=2
    deadline: float=30.
    body_bytes: int=16384

    def __post_init__(self):
        positive("waiting",self.waiting,minimum=0)
        real("deadline",self.deadline,0,180,open_low=True)
        positive("body bytes",self.body_bytes)


@dataclass
class Job:
    id: str
    admitted: float
    deadline: float
    backend: object
    request: GenerationRequest
    events: asyncio.Queue
    result: asyncio.Future
    cancelled: Event
    stream: bool


class DeadlineExceeded(Exception):
    pass


class Abandoned(Exception):
    pass


def sse_frame(event,payload):
    return f"event: {event}\ndata: {json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':'))}\n\n"


class Broker:
    def __init__(self,limits):
        self.limits=limits
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="tinygpt-model")
        self.slot=asyncio.Semaphore(1)
        self.pending={}
        self.active=0
        self.finished=0
        self.cancelled=0
        self.timed_out=0
        self.peak_active=0

    def submit(self,backend,params,stream,received_at):
        if len(self.pending)>=self.limits.waiting+1:
            raise HTTPException(429,"queue capacity reached")
        deadline=received_at+self.limits.deadline
        if perf_counter()>=deadline:
            raise HTTPException(504,"request deadline reached")
        job=Job(uuid4().hex,received_at,deadline,backend,params,asyncio.Queue(),
                asyncio.get_running_loop().create_future(),Event(),stream)
        if stream:
            job.events.put_nowait(("meta",{"request_id":job.id,"model_id":backend.meta["model_id"],
                                           "input_tokens":len(params.ids),"max_new_tokens":params.count}))
        task=asyncio.create_task(self.run(job))
        self.pending[job.id]=(job,task)
        return job

    @staticmethod
    def execute(job,emit):
        start=perf_counter()
        if start>=job.deadline:
            raise DeadlineExceeded()
        if job.cancelled.is_set():
            raise Abandoned()
        outcome=job.backend.execute(job.request,lambda:job.cancelled.is_set() or perf_counter()>=job.deadline,emit)
        if perf_counter()>=job.deadline:
            raise DeadlineExceeded()
        if job.cancelled.is_set():
            raise Abandoned()
        return {"request_id":job.id,"model_id":job.backend.meta["model_id"],"input_tokens":len(job.request.ids),
                "generated_tokens":len(outcome.token_ids),"queue_s":start-job.admitted,
                "memory_bytes":None,**asdict(outcome)}

    async def run(self,job):
        owned=False
        loop=asyncio.get_running_loop()
        def emit(data):
            if job.stream and not job.cancelled.is_set() and perf_counter()<job.deadline:
                loop.call_soon_threadsafe(job.events.put_nowait,("delta",{"request_id":job.id,**data}))
        state="completed"
        try:
            await asyncio.wait_for(self.slot.acquire(),timeout=max(0.,job.deadline-perf_counter()))
            owned=True
            self.active+=1
            self.peak_active=max(self.peak_active,self.active)
            # This task belongs to the broker. A client can set the cancellation flag only.
            content=await loop.run_in_executor(self.pool,self.execute,job,emit)
            status=200
        except (DeadlineExceeded,TimeoutError):
            state,status="deadline",504
            self.timed_out+=1
            content={"code":state,"request_id":job.id}
        except Abandoned:
            state,status="cancelled",499
            self.cancelled+=1
            content={"code":state,"request_id":job.id}
        except Exception as error:
            state,status="generation_failed",500
            LOGGER.error("request %s model computation failed (%s)",job.id,type(error).__name__)
            content={"code":state,"request_id":job.id}
        finally:
            if owned:
                self.active-=1
                self.slot.release()
            self.pending.pop(job.id,None)
            self.finished+=1
        if job.stream and not job.cancelled.is_set():
            job.events.put_nowait(("final" if status==200 else "error",content))
        job.result.set_result((status,content))
        LOGGER.info("request %s %s %.3fs",job.id,state,perf_counter()-job.admitted)

    def health(self):
        return {"active":self.active,"admitted":len(self.pending),"finished":self.finished,
                "cancelled":self.cancelled,"timed_out":self.timed_out,"peak_active":self.peak_active}

    async def close(self):
        tasks=[]
        for job,task in self.pending.values():
            job.cancelled.set()
            tasks.append(task)
        if tasks:
            await asyncio.gather(*tasks)
        self.pool.shutdown(wait=True)


async def read_body(request,body_type,limit):
    if not request.headers.get("content-type","").lower().startswith("application/json"):
        raise HTTPException(415,"application/json required")
    header=request.headers.get("content-length")
    if header is not None:
        if not header.isascii() or not header.isdecimal() or len(header)>15:
            raise HTTPException(400,"invalid message length")
        if int(header)>limit:
            raise HTTPException(413,"request too large")
    payload=bytearray()
    try:
        async for chunk in request.stream():
            if len(payload)+len(chunk)>limit:
                raise HTTPException(413,"request too large")
            payload.extend(chunk)
        obj=json.loads(payload,object_pairs_hook=unique_pairs,parse_constant=bad_constant)
        return body_type.model_validate(obj)
    except ClientDisconnect:
        raise HTTPException(499,"client disconnected") from None
    except (UnicodeError,ValueError,ValidationError,RecursionError):
        raise HTTPException(422,"invalid request schema") from None


async def non_stream_response(job,request):
    try:
        while not job.result.done():
            if await request.is_disconnected():
                job.cancelled.set()
                return JSONResponse({"code":"cancelled","request_id":job.id},status_code=499)
            await asyncio.wait((job.result,),timeout=.035)
        status,content=job.result.result()
        return JSONResponse(content,status_code=status)
    except BaseException:
        job.cancelled.set()
        raise


async def stream_response(job):
    terminal=False
    try:
        while True:
            event,data=await job.events.get()
            terminal=event in ("final","error")
            yield sse_frame(event,data)
            if terminal:
                return
    finally:
        if not terminal:
            job.cancelled.set()


def create_app(checkpoint,data,device,*,limits=ServerLimits(),benchmark=None,hf_spec=None,hf_snapshot=None,hf_adapter=None):
    web=Path(__file__).with_name("web")

    @asynccontextmanager
    async def lifetime(app):
        import torch

        torch.set_num_threads(4)
        os.environ.setdefault("HF_HUB_OFFLINE","1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
        first=TinyBackend(checkpoint,data,device)
        available={first.meta["model_id"]:first}
        choices=(hf_spec,hf_snapshot,hf_adapter)
        if any(choices):
            if not all(choices) or device!="cuda":
                raise ValueError("HF serving requires an allowlisted CUDA snapshot, spec and adapter")
            other=QwenBackend(hf_snapshot,hf_spec,hf_adapter,device)
            available[other.meta["model_id"]]=other
        app.state.backends,app.state.broker=available,Broker(limits)
        try:
            yield
        finally:
            await app.state.broker.close()

    app=FastAPI(lifespan=lifetime,docs_url=None,redoc_url=None,openapi_url=None)
    app.mount("/static",StaticFiles(directory=web),name="static")

    @app.get("/")
    async def page():
        return FileResponse(web/"index.html")

    @app.get("/benchmark.png")
    async def historical_benchmark():
        if benchmark is None or not benchmark.is_file():
            raise HTTPException(404,"historical benchmark unavailable")
        return FileResponse(benchmark,media_type="image/png")

    @app.get("/health")
    async def health():
        return {"ready":True,**app.state.broker.health()}

    @app.get("/models")
    async def models():
        return list(backend.meta for backend in app.state.backends.values())

    def resolve(payload):
        backend=app.state.backends.get(payload.model_id)
        if backend is None:
            raise HTTPException(404,"model not available")
        if not payload.prompt.strip():
            raise HTTPException(422,"empty prompt")
        try:
            tokens=backend.tokenize(payload.prompt)
        except ValueError:
            raise HTTPException(422,"invalid prompt") from None
        if len(tokens)>backend.meta["context"]:
            raise HTTPException(422,"prompt exceeds available context")
        return backend,tokens

    @app.post("/tokenize")
    async def tokenize(request:Request):
        payload=await read_body(request,TextRequest,limits.body_bytes)
        backend,tokens=resolve(payload)
        return {"model_id":backend.meta["model_id"],"tokenizer_sha256":backend.meta["tokenizer_sha256"],
                "input_tokens":len(tokens),"token_ids":tokens}

    async def admit(request,stream):
        received_at=perf_counter()
        try:
            payload=await asyncio.wait_for(read_body(request,GenerateBody,limits.body_bytes),timeout=limits.deadline)
        except TimeoutError:
            raise HTTPException(504,"request body deadline reached") from None
        backend,tokens=resolve(payload)
        meta=backend.meta
        if stream and not meta["stream"]:
            raise HTTPException(422,"model does not provide streaming")
        if payload.cache not in meta["cache_modes"] or payload.attention not in meta["attention"] or payload.mode not in meta["sampling"]:
            raise HTTPException(422,"unsupported model or generation option combination")
        if len(tokens)+payload.max_new_tokens>meta["context"]:
            raise HTTPException(422,"prompt plus output exceeds context")
        try:
            sampling=Sampling(payload.mode,payload.temperature,payload.top_k,payload.top_p,payload.seed)
            sampling.check_vocab(meta["vocab_size"])
        except ValueError:
            raise HTTPException(422,"invalid sampling options") from None
        params=GenerationRequest(tokens,payload.max_new_tokens,sampling,payload.cache,payload.attention)
        return app.state.broker.submit(backend,params,stream,received_at)

    @app.post("/generate")
    async def generate(request:Request):
        return await non_stream_response(await admit(request,False),request)

    @app.post("/generate/stream")
    async def generate_stream(request:Request):
        return StreamingResponse(stream_response(await admit(request,True)),media_type="text/event-stream",
                                 headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

    return app


def serve_cli(args):
    import uvicorn

    positive("port",args.port)
    if args.port>65535:
        raise ValueError("invalid port")
    options=ServerLimits(waiting=args.waiting,deadline=args.deadline)
    uvicorn.run(create_app(args.checkpoint,args.data,args.device,limits=options,benchmark=args.benchmark,
                           hf_spec=args.hf_spec,hf_snapshot=args.hf_snapshot,hf_adapter=args.hf_adapter),
                host="127.0.0.1",port=args.port,workers=1,access_log=False)
