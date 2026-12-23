# Step 23 · Local inference

## What changed in the application

[All 26 paired cases](comparison.json) used the same Qwen3 4B Instruct 2507 GGUF on an AMD EPYC 9V74 host with a four-core quota. The 22 questions that reached every generator determine the timings below. E7 rejected four unanswerable questions before generation. All 26 count toward the quality score.

| CPU server | Median first token | Median complete response | p95 complete response | Output tokens | Passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ollama 0.40.25 | 5.67 s | 8.40 s | 17.13 s | 563 | 24/26 |
| llama.cpp b13665, automatic settings | 5.97 s | 9.26 s | 17.16 s | 563 | 24/26 |
| llama.cpp b13665, tuned | 5.34 s | 7.44 s | 13.64 s | 554 | 24/26 |

The tuned configuration finished sooner on 18 of 22 calls against Ollama and 20 of 22 against the automatic configuration. The median saving calculated per question was 815 ms and 998 ms respectively. The reductions in the separate group medians were 11.5% and 19.7%. The median of paired differences and the difference of group medians measure different things.

Each setup passed 20 answer checks and four refusal checks. On Q08, all three supplied the correct rotor material and an incompatible insufficient-evidence marker. AeroRAG flagged that answer as invalid. On Q16, all three abstained on an answerable diagram question. These are automatic checks for reference values, required citations and refusals. They cannot rule out unsupported additional claims. Q22 produced a shorter valid answer under the tuned configuration. Across the other 21 generated answers, the text and token counts matched exactly. The median paired saving against Ollama on those 21 was 789 ms.

The automatic llama.cpp server used five threads. The Ollama logs show that this build also invoked llama-server, with batch and microbatch size 512. The comparison includes server versions, templates, scheduling and runtime settings. It cannot isolate wrapper overhead. The host was shared with development work, including a container check during Q12, Q15 and Q18. Excluding those three and the different-length Q22, the tuned server still finished sooner on 15 of 18 calls against Ollama, with a median paired saving of 774 ms. These results cover one single-user CPU run. They do not measure GPU throughput, concurrent serving, cold starts or vLLM. The repository has no dedicated vLLM path.

## MiniLM with ONNX Runtime

AeroRAG uses MiniLM to embed text. The default Extracts option quotes the retrieved sources. Optional text generators run separately. Changing ONNX settings does not change the number of threads allocated to a chat model.

The [CPU tuner](../../evaluation/onnx_tune.py) tests one to four intra-op workers with and without worker spinning. It times uncached individual queries including tokenization, ONNX execution, mean pooling and normalization. Each configuration gets its own warmed session. The order reverses on alternate passes. Any changed vector excludes that candidate. A setting must improve the median by at least 5% with at most 5% additional p95 latency, first in development and then in validation.

[Measurements](onnx.json) use the locked MiniLM FP32 weights on an AMD EPYC 9V74 Linux host with a four-core CPU quota. The 35 development titles and their three-term versions give 70 queries. The 15 other titles, their shorter forms and 12 fixed probes give 42 validation queries. This is a regression workload using the same paper split as Step 19. Each configuration ran four passes.

| Configuration | Development median | Validation median | Validation p95 |
| --- | ---: | ---: | ---: |
| Two threads, spinning on | 3.64 ms | 3.98 ms | 8.64 ms |
| Four threads, spinning on | 3.02 ms | 2.67 ms | 5.61 ms |

The original two-thread setting remains the portable default. On this host the four-thread setting improved median validation latency by 33%. All compared vectors matched exactly. Spinning lets idle workers check for more work before sleeping. It can draw power or compete with simultaneous generation. Check the result on the deployment host.

~~~bash
mkdir -p results/local
.venv/bin/python -m aero.weights
.venv/bin/python -m evaluation.onnx_tune results/local/onnx.json --threads 1 2 3 4 --passes 4
~~~

Set the two variables printed by the tuner in the environment or project .env and restart. The settings for this host were AERO_ONNX_THREADS=4 and AERO_ONNX_SPIN=1. These change execution policy only and preserve the MiniLM cache format.

For a second check we ran full E7 search against 1,593 passages from the 50 existing papers. Each run cleared the query vector cache before each of the 112 questions. We ran the two thread counts in the order 2, 4, 4, 2, 2, 4, 4, 2 on the C++ index. All returned evidence matched exactly. [Median search time](hybrid_onnx.json) fell from 6.94 to 6.08 ms and p95 fell from 13.37 to 12.64 ms. This measures retrieval through reranking and excludes answer generation. After installing the native extra and fetching the [locked corpus](../step19/README.md), run the following command.

~~~bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m evaluation.onnx_retrieval results/local/hybrid_onnx.json
~~~

### Repeat with a fresh index

A [second run](hybrid_repeat.json) rebuilt the graph and all 1,593 passage vectors from the same 50 verified PDFs. It compared the same 112 questions over four passes at each setting. The retrieved evidence was identical in all 896 searches. Median search latency fell 8.2%, from 6.76 to 6.20 ms. The p95 changed little, from 12.82 to 12.78 ms. Total time across the four passes fell 2.8%. One four-thread pass was slower than every two-thread pass. Initial document processing is outside the timer. This repeat used the command above with AERO_ONNX_THREADS=4, AERO_ONNX_SPIN=1 and OMP_THREAD_LIMIT=1 set before building the index.

## Choosing llama.cpp settings

Use a local GGUF and the matching [llama-bench and llama-server binaries](https://github.com/ggml-org/llama.cpp/releases/tag/b13665) on your PATH. This test used Linux x86-64 build 13665, commit 868803eb5, and the [Qwen3 4B Instruct 2507 Q4_K_M](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) weights from Docker Hub ai/qwen3:4b-instruct-2507-q4_K_M. The exact SHA-256 is in [llama.json](llama.json). The original qwen3:4b Ollama tag may have different weights and a different chat template.

~~~bash
MODEL=/path/to/qwen3-4b-instruct-2507-q4_K_M.gguf
sha256sum "$MODEL"
.venv/bin/python -m evaluation.llama_tune "$MODEL" results/local/llama.json \
  --threads 2 3 4 5 --prompt 256 --generate 24 --repeats 2
~~~

The [tuner](../../evaluation/llama_tune.py) first varies thread count with a microbatch of 256 and Flash Attention on. At the fastest thread count it compares microbatches of 64, 128 and 256 with Flash Attention on and off. It adds the median prompt and decode times from two separate measurements to estimate the cost of a short request. This small search does not guarantee a global optimum. Adjust the token counts to match your workload and increase repeats for close calls. CPU-only is the default. The optional --gpu-layers argument fixes the number of layers to offload for the entire sweep.

| Threads | Microbatch | Flash Attention | Prompt tokens/s | Generated tokens/s | Estimated seconds |
| ---: | ---: | --- | ---: | ---: | ---: |
| 2 | 256 | on | 26.86 | 8.21 | 12.45 |
| 4 | 256 | on | 44.67 | 12.58 | 7.64 |
| 4 | 128 | on | 46.33 | 12.36 | 7.47 |

The last two estimates differ by about 2%. The 128 configuration won for this request length. Run the printed server command in a separate terminal. Set AERO_LLAMA_CPP_MODEL=aerorag in the project .env, restart the native API and select llama.cpp in the model menu. The command uses a 4,096-token context, one slot and loopback port 18086. The application keeps Extracts as the default. [Local setup and authentication](../../README.md#local-text-generation-with-llamacpp) describe the provider and optional API key.

## Verify where the model ran

The tuner now explicitly uses `-dev none -ngl 0` for CPU controls. For a GPU run, list the devices reported by the same llama-bench binary and select one from the list. On a machine that lists CUDA0, the following command requests full offload for this model.

~~~bash
llama-bench --list-devices
.venv/bin/python -m evaluation.llama_tune "$MODEL" results/local/llama-gpu.json \
  --device CUDA0 --gpu-layers 99 --threads 2 3 4 5 --prompt 256 --generate 24 --repeats 2
~~~

A positive layer count requires a detected hardware device. Without an explicit device, the tuner selects the first supported local GPU. It checks the JSON device name, verbose layer assignments, model buffers and compute buffers before saving results. The output includes the device and the observed layer count. The suggested server command pins that device. The log checks target b13665 and reject unknown formats. Run the CPU control on the same host for a speed comparison. The existing CPU result above predates these checks.

**[No GPU timing was obtained on this host.](device-check.json)** The official b13665 CUDA 12.8 and Vulkan builds both listed zero devices. In a separate CPU build test, llama-bench accepted `-ngl 99`, exited successfully and printed `offloaded 37/37 layers to GPU`. Its JSON had an empty GPU name and every assignment in the verbose log went to CPU. The tuner rejects this case. The explicit CPU control passed on the same Qwen3 GGUF.

### Check both generation stages in one trial

We also measured the four-thread, 128-microbatch CPU setting with a combined prompt and decode run. The three samples were 8.73, 8.17 and 8.43 s. This includes decoding with the prompt in context. The 7.47 s estimate above adds separately measured stages. Both benchmarks use synthetic tokens and exclude document retrieval and HTTP. The 7.44 s application median instead measures actual E7 requests with varying input and output lengths.

~~~bash
llama-bench -m "$MODEL" -ngl 0 -dev none -t 4 -b 512 -ub 128 -fa on \
  -p 0 -n 0 -pg 256,24 -r 3 -v -o json
~~~

A [separate paired check](combined_cpu.json) repeated the combined workload with the two best microbatch sizes. Run the command above twice with `-r 2`, first with `-ub 128,256` and then with `-ub 256,128`. The medians across four samples each were 8.35 s for 128 and 8.98 s for 256. The timings overlap, so the current 128 setting remains a starting point for this host.

## Reproduce the application comparison

Use the same GGUF for all servers. Place a copy of the [Modelfile](Modelfile) beside the weights and check its FROM filename. With Ollama running locally, import the model under a fresh alias. The following command uses the test alias and assumes the weights have the filename shown above. Skip creation if that name already identifies the same model.

~~~bash
cp results/step23/Modelfile "$(dirname "$MODEL")/Modelfile-aerorag"
ollama create aerorag-chat -f "$(dirname "$MODEL")/Modelfile-aerorag"
~~~

Keep the tuned server running. In a second terminal, use the same model path to run the automatic thread and batch settings on port 18087. Omit this step and the --baseline-port argument on machines with less memory.

~~~bash
llama-server -m "$MODEL" --host 127.0.0.1 --port 18087 --alias aerorag \
  -c 4096 -np 1 -ngl 0 --reasoning off --no-webui
~~~

Run the comparison from the repository root with the native extra, MiniLM and English Tesseract installed. Use a fresh output directory each time.

~~~bash
AERO_OLLAMA_MODEL=aerorag-chat:latest AERO_LLAMA_CPP_MODEL=aerorag \
  AERO_LLAMA_CPP_PORT=18086 AERO_RETRIEVAL_BACKEND=cpp \
  AERO_ONNX_THREADS=4 AERO_ONNX_SPIN=1 OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m evaluation.local_compare results/local/runtime-check --baseline-port 18087
~~~

The [comparison](../../evaluation/local_compare.py) warms each server, precomputes query vectors, interleaves synthetic question categories and rotates provider order. It requires identical retrieved IDs and contexts on each question. It records a paired row after every completed question, then writes comparison.json. Quality includes every question, including correct refusals. Latency comparisons use only questions that reached all models. These times include retrieval, local requests, streaming and citation checks. The trial uses one warm request per question and provider, with one user and no GPU.
