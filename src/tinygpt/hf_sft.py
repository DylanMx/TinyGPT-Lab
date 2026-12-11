"""E08 real Qwen/PEFT evidence before enhancement packaging."""
from dataclasses import asdict, replace
from functools import partial
import gc
import json
import os

import torch

from .config import read_json
from .evidence import Run, csv_write, json_write, sha256
from .hf_local import (complete_batch, frozen_fingerprint, load_pretrained, supervised_suffix, template_ids)
from .sft_loop import fit_sft
from .tasks import INSTRUCTION, label_example, pairs, score_outputs, work_orders
from .training import TrainConfig, measure, nll_sum, seed_all


def work_messages(language, text, shots=()):
    result = [{"role":"system","content":INSTRUCTION[language]}]
    for problem, gold in shots:
        result.extend(({"role":"user","content":problem["text"]},
                       {"role":"assistant","content":json.dumps(gold, ensure_ascii=False, separators=(",",":"))}))
    return [*result, {"role":"user","content":text}]


def encode_examples(tokenizer, records, cfg):
    examples, traces = [], []
    for case, expected in records:
        prompt = work_messages(cfg["language"], case["text"])
        answer = json.dumps(expected, ensure_ascii=False, separators=(",",":"))
        prefix = template_ids(tokenizer, prompt, True)
        full = template_ids(tokenizer, [*prompt, {"role":"assistant","content":answer}], False)
        response = supervised_suffix(prefix, full, tokenizer.eos_token_id)
        x,y = label_example(prefix, response, cfg["width"], tokenizer.pad_token_id)
        examples.append((x,y))
        if len(traces) < 3:
            traces.append({"case_id":case["case_id"],"prefix_tokens":len(prefix),"prompt_ids":prefix,
                           "full_ids":full,"target_ids":response,"effective_tokens":len(response),
                           "decoded_target":tokenizer.decode(response,skip_special_tokens=False),
                           "first_supervised_index":len(prefix)-1,"labels":y.tolist(),
                           "absolute_first_assistant":len(prefix)})
    return examples,traces


def training_forward(model, inputs, pad):
    return model(input_ids=inputs, attention_mask=(inputs != pad).long(), use_cache=False).logits


def comparisons(model, tokenizer, inputs, labelled, cfg, folder, few=()):
    folder.mkdir()
    observations = []
    start_rows = []
    for record in inputs:
        ids = template_ids(tokenizer, work_messages(cfg["language"], record["text"], few), True)
        if len(ids)>cfg["max_input_tokens"]:
            raise ValueError("frozen HF test context budget exceeded")
        start_rows.append(ids)
    for i in range(0,len(inputs),cfg["test_batch"]):
        part = start_rows[i:i+cfg["test_batch"]]
        got, elapsed = complete_batch(model,tokenizer,part,cfg["completion_max"],cfg["device"])
        for j, generated in enumerate(got):
            observations.append({"case_id":inputs[i+j]["case_id"],"input_tokens":len(part[j]),
                                 "batch":i//cfg["test_batch"],"batch_wall_seconds":elapsed,
                                 "new_tokens":len(generated.ids),**asdict(generated)})
    json_write(folder/"responses.json",observations)
    summary, rows = score_outputs(observations,labelled)
    summary["input_tokens"] = sum(len(row) for row in start_rows)
    summary["generated_tokens"] = sum(r["new_tokens"] for r in observations)
    summary["length_stops"] = sum(r["stop_reason"]=="length" for r in observations)
    summary["generation_seconds"] = sum({r["batch"]:r["batch_wall_seconds"] for r in observations}.values())
    csv_write(folder/"scores.csv",rows)
    json_write(folder/"score_summary.json",summary)
    return summary


def peft_config(cfg):
    from peft import LoraConfig, TaskType

    return LoraConfig(r=cfg["rank"],lora_alpha=cfg["alpha"],lora_dropout=cfg["dropout"],
                      target_modules=cfg["targets"],bias="none",task_type=TaskType.CAUSAL_LM)


def hf_cli(args):
    from peft import PeftModel, get_peft_model

    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
    cfg = read_json(args.config)
    torch.set_num_threads(4)
    device = cfg["device"]
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[cfg["precision"]]
    with Run(args.run,{"experiment":"E08",**cfg,"snapshot_spec_sha256":sha256(args.identity)}) as out:
        base, tokenizer, model_identity = load_pretrained(args.model,args.identity,device,dtype)
        json_write(out/"model_identity.json",model_identity)
        target_names = [name for name, module in base.named_modules()
                        if isinstance(module,torch.nn.Linear) and name.rsplit(".",1)[-1] in cfg["targets"]]
        if len(target_names)!=2*model_identity["layers"]:
            raise ValueError("HF projection targets did not match the model")
        words = [{"role":"system","content":"请简明回答。"},{"role":"user","content":"请说出 2 加 3 的结果。"}]
        probe,_ = complete_batch(base,tokenizer,[template_ids(tokenizer,words,True)],20,device)
        json_write(out/"pretrained_smoke.json",asdict(probe[0]))
        if not probe[0].text.strip():
            raise AssertionError("the actual base model generated an empty smoke response")
        if not args.tasks.exists() and not args.truth.exists():
            work_orders(args.tasks,args.truth,cfg["seed"],cfg["language"],cfg["per_family"])
        manifest = read_json(args.tasks/"manifest.json")
        if manifest["language"]!=cfg["language"]:
            raise ValueError("SFT dataset language does not match")
        data = {s:pairs(args.tasks,args.truth,s) for s in ("train","validation")}
        sets = {}
        for split, rows in data.items():
            sets[split], traces = encode_examples(tokenizer,rows,cfg)
            json_write(out/f"{split}_label_examples.json",traces)
        base_parameters = tuple(base.named_parameters())
        frozen_hash = frozen_fingerprint(base_parameters)
        forward = partial(training_forward,pad=tokenizer.pad_token_id)
        p1,y1 = sets["validation"][0]
        visible = (y1 != -100).nonzero().flatten()
        terminal = int(visible[-1])+1
        # Append EOS to the forward input once to test HF's internal shift with unshifted labels.
        input_ids = torch.cat((p1[:terminal],y1[visible[-1]:visible[-1]+1])).unsqueeze(0).to(device)
        external = y1[:terminal].unsqueeze(0).to(device)
        internal = torch.cat((torch.full_like(external[:,:1],-100),external),dim=-1)
        with torch.inference_mode():
            logits = base(input_ids,use_cache=False,labels=internal)
            loss_external = nll_sum(logits.logits[:,:-1],external).item()/len(visible)
            denom = abs(logits.loss.item()-loss_external)
        json_write(out/"label_alignment.json",{"hf_internal":logits.loss.item(),"explicit":loss_external,"absolute":denom,
                                               "effective_tokens":len(visible),"targets":target_names})
        if denom > 1e-5:
            raise AssertionError("HF internal/external next-token loss mismatch")
        del logits
        plan = TrainConfig(cfg["seed"],cfg["updates"],cfg["seconds"],cfg["width"],cfg["microbatch"],cfg["accumulate"],
                           cfg["learning_rate"],cfg["warmup"],cfg["check_every"],cfg["precision"],device,
                           eval_batch=cfg["eval_batch"])
        args.artifacts.mkdir(parents=True,exist_ok=False)
        weights_sha=model_identity["verified_files"]["model.safetensors"]["sha256"]
        seed_all(cfg["seed"])
        adapter = get_peft_model(base,peft_config(cfg))
        if any(tensor.requires_grad for _,tensor in base_parameters):
            raise AssertionError("HF base was not fully frozen")
        initial={n:t.detach().cpu().clone() for n,t in adapter.named_parameters() if t.requires_grad}
        if not initial or any(".lora_" not in name for name in initial):
            raise AssertionError("unexpected trainable HF parameter set")
        pilot_dir=out/"pilot"
        pilot_dir.mkdir()
        pilot_cfg=replace(plan,updates=cfg["pilot_updates"],warmup=0,check_every=cfg["pilot_updates"])
        pilot = fit_sft(adapter,sets["train"],sets["validation"],pilot_cfg,forward,pilot_dir,lambda update:None)
        json_write(out/"frozen_main.json",{"config":cfg,"pilot":pilot,"dataset_sha256":sha256(args.tasks/"manifest.json"),
                   "base_sha256":weights_sha,"split_counts":{s:len(part) for s,part in sets.items()},
                   "gpu_free_after_pilot":torch.cuda.mem_get_info()[0] if device=="cuda" else None})
        with torch.no_grad():
            for name, tensor in adapter.named_parameters():
                if name in initial:
                    tensor.copy_(initial[name])
        seed_all(cfg["seed"])
        prior = {}
        validation_ids = input_ids[:,:min(60,input_ids.size(1))]
        def save(update):
            folder = args.artifacts/f"update-{update:06d}"
            adapter.save_pretrained(folder,safe_serialization=True,save_embedding_layers=False)
            was=adapter.training
            adapter.eval()
            with torch.inference_mode():
                prior[update] = adapter(validation_ids,use_cache=False).logits[:,-1].float()
            adapter.train(was)

        formal_dir=out/"formal"
        formal_dir.mkdir()
        trained = fit_sft(adapter,sets["train"],sets["validation"],plan,forward,formal_dir,save,
                          gradient_names=lambda n:".lora_" in n)
        changed = {name:(tensor.detach().cpu()-initial[name]).abs().max().item()
                   for name,tensor in adapter.named_parameters() if name in initial}
        frozen = frozen_fingerprint(base_parameters)==frozen_hash
        if not frozen or not all(value>0 for value in changed.values()):
            raise AssertionError("HF base changed or one or more adapter tensors never updated")
        chosen = args.artifacts/f"update-{trained['best']['update']:06d}"
        adapter_file = chosen/"adapter_model.safetensors"
        identity={"schema":1,"base_checkpoint_sha256":weights_sha,"base_revision":model_identity["revision"],
                  "tokenizer_sha256":model_identity["verified_files"]["tokenizer.json"]["sha256"],
                  "adapter_sha256":sha256(adapter_file),"adapter_config_sha256":sha256(chosen/"adapter_config.json"),
                  "task_sha256":sha256(args.tasks/"manifest.json"),"chosen_update":trained["best"]["update"]}
        json_write(chosen/"identity.json",identity)
        records=read_json(args.tasks/"test.json")
        labelled = pairs(args.tasks,args.truth,"test")
        test_set,_=encode_examples(tokenizer,labelled,cfg)
        shots=tuple(data["train"][i] for i in (0,cfg["per_family"])[:cfg["few_shot"]])
        adapter.eval()
        with adapter.disable_adapter():
            a=comparisons(adapter,tokenizer,records,labelled,cfg,out/"base_zero")
            b=comparisons(adapter,tokenizer,records,labelled,cfg,out/"base_few",shots)
        selected_logits=prior[trained["best"]["update"]]
        del adapter,base,base_parameters,save
        gc.collect()
        if device=="cuda":
            torch.cuda.empty_cache()
        fresh, _, _ = load_pretrained(args.model,args.identity,device,dtype)
        model=PeftModel.from_pretrained(fresh,str(chosen),local_files_only=True,is_trainable=False).eval()
        with torch.inference_mode():
            reloaded=model(validation_ids,use_cache=False).logits[:,-1].float()
            reload_error=(reloaded-selected_logits).abs().max().item()
            torch.testing.assert_close(reloaded,selected_logits,atol=1e-5,rtol=1e-5)
        c=comparisons(model,tokenizer,records,labelled,cfg,out/"adapted_zero")
        task_nll, task_batches=measure(model,test_set,device,cfg["eval_batch"],forward)
        csv_write(out/"adapted_test_nll.csv",task_batches)
        merged=model.merge_and_unload().eval()
        with torch.inference_mode():
            after=merged(validation_ids,use_cache=False).logits[:,-1].float()
            merge_error=(after-reloaded).abs().max().item()
            merge_mismatches=int((~torch.isclose(after,reloaded,**cfg["merge_tolerance"])).sum())
        result={"model_identity":model_identity,"task_manifest":manifest,"frozen_base":frozen,
                "adapter_delta_max":changed,"training":trained,"target_count":len(target_names),
                "selected_adapter":chosen.as_posix(),"adapter_identity":identity,
                "reload_maxabsolute":reload_error,"merge_maxabsolute":merge_error,
                "merge_status":"FAIL" if merge_mismatches else "PASS","merge_mismatches":merge_mismatches,
                "published_adapter_format":"unmerged",
                "paired":{"base_zero":a,"base_few":b,"adapted_zero":c},"adapted_test_nll":task_nll,
                "few_shot_case_ids":[row["case_id"] for row,_ in shots]}
        json_write(out/"summary.json",result)
        return {"run":out.name,"actual_parameters":model_identity["parameter_count"],
                "trained":trained["trainable"],"updates":trained["updates"],"paired":result["paired"],
                "reload_maxabsolute":reload_error,"merge_maxabsolute":merge_error}
