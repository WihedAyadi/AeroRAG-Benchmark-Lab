# Step 23 · Local inference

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
