# QTensor | Role-Constrained Fisher-MILP Edge AI Compression

> **Note:** This repository previously hosted the archived v2.0 Python/Triton client SDK prototype. Current flagship QTensor releases are **zero-Python, zero-`trust_remote_code` pure-PTQ GGUFs** running natively in upstream `llama.cpp`, Ollama, and LM Studio.

* **Live Models (`13,700+` HF Downloads):** [huggingface.co/Qtensor](https://huggingface.co/Qtensor)
* **Product Site & Pricing:** [qtensor.com.au](https://qtensor.com.au)
* **Reproducible Benchmarks:** [Trentzap1/qtensor-benchmarks](https://github.com/Trentzap1/qtensor-benchmarks)
* **Parent R&D Practice:** [ZeroFold](https://zerofold.com.au)
* **Founder & Lead Architect:** [Trent Parsons (LinkedIn)](https://www.linkedin.com/in/trent-i-parsons/)
* **Commercial Inquiries & Pilots:** `consult@qtensor.com.au`

---

## Current Flagship GGUF Lineup

| Model | Repo | Peak VRAM (Verified) | Runtime Requirement |
| :--- | :--- | :---: | :--- |
| **`Qwen3.5-9B`** | [`Qtensor/Qwen3.5-9B-qtensor-GGUF`](https://huggingface.co/Qtensor/Qwen3.5-9B-qtensor-GGUF) | `3.75–5.42 GiB` (`4G` / `6G` + Vision) | Upstream `llama.cpp` |
| **`Gemma 4 12B-IT`** | [`Qtensor/gemma-4-12b-it-qtensor-GGUF`](https://huggingface.co/Qtensor/gemma-4-12b-it-qtensor-GGUF) | `~8 GiB` | Upstream `llama.cpp` |
| **`MiniCPM5-15B-A2.5B`** | [`Qtensor/MiniCPM5-15B-A2.5B-qtensor-GGUF`](https://huggingface.co/Qtensor/MiniCPM5-15B-A2.5B-qtensor-GGUF) | `7.80–14.76 GiB` (`+ DSpark-Q8_0`) | `llama.cpp >= b12847` |
| **`Gemma 4 26B-A4B-IT`** | [`Qtensor/gemma-4-26b-a4b-it-qtensor-GGUF`](https://huggingface.co/Qtensor/gemma-4-26b-a4b-it-qtensor-GGUF) | `~12.54 GiB` | Upstream `llama.cpp` |
| **`Muse-Glimmer-1.5-30B`** | [`Qtensor/Muse-Glimmer-1.5-30B-qtensor-GGUF`](https://huggingface.co/Qtensor/Muse-Glimmer-1.5-30B-qtensor-GGUF) | `15.49 GiB` (Vision + 32K `q8_0` KV) | `llama.cpp >= b13489` |

---

## Commercial Pilots & Custom Compression

For air-gapped fixed-VRAM (4–16 GB) edge compression sprints, reproducible KLD/PPL/task receipts, and custom GGUF compilation:
* **Website & Pricing:** [qtensor.com.au/#pricing](https://qtensor.com.au/#pricing)
* **Contact:** `consult@qtensor.com.au`
* **Founder:** [Trent Parsons (LinkedIn)](https://www.linkedin.com/in/trent-i-parsons/)

---

QTensor Australia (`qtensor.com.au`) is an independent Tasmanian edge AI model compression practice operated by Trent Ian Parsons (`ABN 67 960 245 395 · Launceston, Tasmania, Australia`) and is not affiliated with Qtensor Pty Ltd (WA) or Argonne National Laboratory.

© 2026 QTensor by ZeroFold · Operated by Trent Ian Parsons (`ABN 67 960 245 395`) · All Rights Reserved.
