"""Typed, bounded generation backends for the optional local service."""
from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Protocol

import torch

from .cache import KVCache
from .checkpoint import load_model
from .config import read_json
from .data import BOS, EOS, encode, identity, load_tokenizer
from .evidence import sha256
from .hf_local import complete_batch, load_pretrained, template_ids
from .inference import Sampling, token_steps


@dataclass(frozen=True)
class GenerationRequest:
    ids: list[int]
    count: int
    sampling: Sampling
    cache: str
    attention: str


@dataclass(frozen=True)
class BackendResult:
    text: str
    token_ids: list[int]
    stop_reason: str
    ttft_s: float | None
    tpot_s: float | None
    latency_s: float


class GenerationBackend(Protocol):
    @property
    def meta(self) -> dict: ...
    def tokenize(self, prompt: str) -> list[int]: ...
    def execute(self, request: GenerationRequest, cancelled: Callable[[], bool],
                delta: Callable[[dict], None]) -> BackendResult: ...


class TinyBackend:
    def __init__(self, checkpoint, data, device):
        data_id = identity(data)
        self.model, state = load_model(checkpoint,data_id,device=device)
        self.model.eval()
        self.tokenizer=load_tokenizer(data/"tokenizer.json",data_id.tokenizer_sha256)
        self.device=device
        self.meta={"model_id":"tinygpt-main","backend":"tinygpt","device":device,
                   "checkpoint_sha256":state["files"]["model.safetensors"],"tokenizer_sha256":data_id.tokenizer_sha256,
                   "context":self.model.config.context,"vocab_size":self.model.config.vocab_size,
                   "dtype":"float32","stream":True,"cache_modes":["none","dynamic","static"],
                   "attention":["manual","sdpa"],"sampling":["greedy","sample"]}

    def tokenize(self,prompt):
        return [BOS,*encode(self.tokenizer,prompt)]

    def execute(self,request,cancelled,delta):
        start=perf_counter()
        ids = torch.tensor([request.ids], dtype=torch.long,device=self.device)
        cache=None if request.cache=="none" else KVCache(self.model,request.cache,1,len(request.ids)+request.count)
        selected=[]
        text=""
        ttft=None
        last=None
        iterator=token_steps(self.model,ids,request.count,request.sampling,backend=request.attention,
                             cache=cache,cancelled=cancelled)
        try:
            for step in iterator:
                token=step[0]
                selected.append(token)
                last=perf_counter()-start
                if ttft is None:
                    ttft=last
                text=self.tokenizer.decode(selected,skip_special_tokens=True)
                delta({"index":len(selected)-1,"token_id":token,"text_snapshot":text,"ttft_s":ttft})
        finally:
            iterator.close()
        elapsed=perf_counter()-start
        stop="eos" if selected and selected[-1]==EOS else "length"
        return BackendResult(text,selected,stop,ttft,(last-ttft)/(len(selected)-1) if len(selected)>1 else None,elapsed)


class QwenBackend:
    def __init__(self, snapshot, spec, adapter, device):
        from peft import PeftModel

        model, self.tokenizer, meta = load_pretrained(snapshot,spec,device,torch.bfloat16)
        locked = read_json(adapter/"identity.json")
        if (locked["base_revision"]!=meta["revision"] or
            locked["base_checkpoint_sha256"]!=meta["verified_files"]["model.safetensors"]["sha256"] or
            locked["tokenizer_sha256"]!=meta["verified_files"]["tokenizer.json"]["sha256"] or
            locked["adapter_sha256"]!=sha256(adapter/"adapter_model.safetensors") or
            locked["adapter_config_sha256"]!=sha256(adapter/"adapter_config.json")):
            raise ValueError("HF service adapter identity mismatch")
        self.model=PeftModel.from_pretrained(model,str(adapter),local_files_only=True,is_trainable=False).eval()
        self.device=device
        self.meta={"model_id":"qwen25-sft","backend":"hf-peft","revision":meta["revision"],
                   "checkpoint_sha256":locked["base_checkpoint_sha256"],"tokenizer_sha256":locked["tokenizer_sha256"],
                   "adapter_sha256":locked["adapter_sha256"],"context":min(512,meta["context"]),"dtype":"bfloat16",
                   "vocab_size":self.model.config.vocab_size,"device":device,"stream":False,
                   "cache_modes":["hf"],"attention":["hf"],"sampling":["greedy"]}

    def tokenize(self,prompt):
        return template_ids(self.tokenizer,[{"role":"user","content":prompt}],True)

    def execute(self,request,cancelled,delta):
        from transformers import StoppingCriteria, StoppingCriteriaList

        class DeadlineStop(StoppingCriteria):
            def __call__(self,input_ids,scores,**kwargs):
                return torch.full((input_ids.size(0),),cancelled(),device=input_ids.device,dtype=torch.bool)
        started=perf_counter()
        output,_=complete_batch(self.model,self.tokenizer,[request.ids],request.count,self.device,
                                stopping_criteria=StoppingCriteriaList([DeadlineStop()]))
        got=output[0]
        return BackendResult(got.text,got.ids,got.stop_reason,None,None,perf_counter()-started)
