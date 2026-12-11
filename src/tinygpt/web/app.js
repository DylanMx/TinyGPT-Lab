"use strict";

const field = id => document.getElementById(id);
let models = [];
let active;
let activeRun = 0;
const labels = {greedy:"贪心", sample:"采样", none:"无缓存", dynamic:"动态", static:"预分配",
                manual:"手写", sdpa:"SDPA", hf:"HF 原生"};

function options(id, names, preferred) {
  const element = field(id);
  element.replaceChildren(...names.map(name => new Option(labels[name] ?? name, name)));
  if (names.includes(preferred)) element.value = preferred;
}

function selectModel() {
  const selected = models.find(row => row.model_id === field("model").value);
  if (!selected) return;
  options("cache", selected.cache_modes, "static");
  options("attention", selected.attention, "sdpa");
  options("mode", selected.sampling, "greedy");
  enableSampling();
}

function enableSampling() {
  const greedy = field("mode").value !== "sample";
  for (const id of ["temperature", "topk", "topp"]) field(id).disabled = greedy;
}

function update(event, body) {
  if (event === "meta" || event === "final") field("input-count").textContent = body.input_tokens ?? "—";
  if (event === "delta" || event === "final") {
    field("answer").textContent = event === "delta" ? body.text_snapshot : body.text;
    field("output-count").textContent = event === "delta" ? body.index + 1 : body.generated_tokens;
    field("ttft").textContent = body.ttft_s == null ? "—" : Math.round(body.ttft_s * 1000) + " ms";
  }
  if (event === "final") {
    field("tpot").textContent = body.tpot_s == null ? "—" : (body.tpot_s * 1000).toFixed(1) + " ms";
    const rate = body.latency_s > 0 ? " · " + (body.generated_tokens / body.latency_s).toFixed(1) + " tok/s" : "";
    const stop = {length:"达到长度上限", eos:"遇到 EOS"};
    field("finished").textContent = (stop[body.stop_reason] ?? body.stop_reason) + rate;
  }
  if (event === "error") field("finished").textContent = body.code ?? "生成失败";
}

async function readStream(response, run) {
  const decoder = new TextDecoder("utf-8");
  const reader = response.body.getReader();
  let pending = "";
  let terminal = false;
  try {
    while (true) {
      const {done, value} = await reader.read();
      pending += done ? decoder.decode() : decoder.decode(value, {stream: true});
      let end;
      while ((end = pending.indexOf("\n\n")) >= 0) {
        const block = pending.slice(0, end).split("\n");
        pending = pending.slice(end + 2);
        const event = block.find(line => line.startsWith("event: "))?.slice(7);
        const payload = block.find(line => line.startsWith("data: "))?.slice(6);
        if (event && payload && run === activeRun) update(event, JSON.parse(payload));
        terminal ||= event === "final" || event === "error";
      }
      if (done) {
        if (!terminal) throw new Error("流在终止事件前断开");
        return;
      }
    }
  } finally {
    reader.releaseLock();
  }
}

field("model").addEventListener("change", selectModel);
field("mode").addEventListener("change", enableSampling);
field("stop").addEventListener("click", () => active?.abort());
field("request").addEventListener("submit", async event => {
  event.preventDefault();
  const selected = models.find(row => row.model_id === field("model").value);
  if (!selected || active) return;
  const run = ++activeRun;
  active = new AbortController();
  const mode = field("mode").value;
  const payload = {
    model_id: selected.model_id,
    prompt: field("prompt").value,
    max_new_tokens: Number(field("max").value),
    mode,
    cache: field("cache").value,
    attention: field("attention").value
  };
  if (mode === "sample") {
    payload.temperature = Number(field("temperature").value);
    payload.top_p = Number(field("topp").value);
    if (field("topk").value !== "") payload.top_k = Number(field("topk").value);
  }
  for (const id of ["answer","input-count","output-count","ttft","tpot"]) field(id).textContent = "";
  field("generate").disabled = true;
  field("stop").disabled = false;
  field("finished").textContent = "生成中";
  try {
    const response = await fetch(selected.stream ? "/generate/stream" : "/generate", {
      method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify(payload), signal: active.signal
    });
    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.detail || error.code || "请求失败");
    }
    if (selected.stream) await readStream(response, run);
    else update("final", await response.json());
  } catch (error) {
    field("finished").textContent = error.name === "AbortError" ? "已请求停止" : error.message;
  } finally {
    active = undefined;
    field("generate").disabled = false;
    field("stop").disabled = true;
  }
});

async function start() {
  try {
    const replies = await Promise.all([fetch("/health"), fetch("/models")]);
    const health = await replies[0].json();
    models = await replies[1].json();
    options("model", models.map(row => row.model_id), "tinygpt-main");
    selectModel();
    field("health").textContent = health.ready ? "本机模型就绪" : "模型未就绪";
  } catch {
    field("health").textContent = "本机服务暂不可用";
    field("generate").disabled = true;
  }
}
start();
