# License and third-party sources

The original project software and its associated original documentation are available under the [MIT License](LICENSE). Third-party terms apply to external dependencies, data, and models.

| Component | Source and scope |
|---|---|
| WikiText-2 raw | Fixed upstream revision `b08601e04326c79dfdd32d625aee71d232d685c3`. Dataset card lists CC BY-SA 3.0 and GFDL. The repository includes a retrieval script and hashes. [Dataset source](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3) |
| Qwen2.5-0.5B-Instruct | Upstream Apache 2.0, complete fixed revision and member identities in `configs/hf_qwen_identity.json`. Download code acquires the upstream license alongside the files. [Model source](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) |
| Runtime dependencies | Installed by package manager from official indices. See their package license metadata and upstream code. PyTorch and NumPy use BSD-style terms, Transformers/Tokenizers/PEFT and Apache Arrow use Apache 2.0, FastAPI and HTTPX use MIT and BSD-style terms respectively. Dependency binaries are not vendored. |
| Examples and visuals | The small text fixture, synthetic task generator, plots, and local application screenshot originate from this project. The screenshot shows model-generated continuation text from one real request. |

Upstream implementation concepts are cited in the [technical references](docs/references.md). Repository licensing and source availability have different implications. [GitHub licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)
