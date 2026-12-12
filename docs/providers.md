# Optional remote inference

The local workflow needs no API credentials. The provider tests use a mock HTTP transport. No live model or pricing has been validated by those tests.

## Configure an authorized run

1. Use a corpus approved for transmission. Retrieval can select evidence from **any document in the current index**. E1 through E8 send the question and selected text with filenames, sections and pages. E8 can additionally send up to two full PNG assets from that evidence, each at most 8 MB. E0 sends the question alone. A remote judge receives evaluation data including candidate answers and reference material.
2. Copy `.env.example` to `.env` if it does not yet exist. Fill in the chosen provider's API key, text model ID and current positive input and output prices in USD per million tokens. Use a trusted HTTPS base URL with the version path. Read [OpenAI pricing](https://openai.com/api/pricing/) or [Mistral pricing](https://mistral.ai/pricing) for the selected model. Prefer an injected key when available.
3. For image input, configure a model that accepts images and its prices under the same provider's `_VISION_` fields. E8 uses text pricing when no image is in context. Set the `_JUDGE_` fields to use a different judge model. Otherwise the judge uses the text model.
4. Set `AERO_ENABLE_PAID=true`, confirm the cap, restart the API and explicitly select the configured provider. Keep the server private. Its users can trigger paid requests once enabled.

The adapters require a successful authenticated `GET /models` listing the configured ID or alias before each completion. A successful list check establishes visibility only. Start with one public or synthetic query. Compatible endpoints must accept `POST /chat/completions` with temperature 0, `max_tokens` (640 for generation, 2,048 for judging), and SSE content deltas ending in `[DONE]`. The OpenAI adapter requests streamed usage and sends image URL objects. Mistral uses image URL strings. Both embed PNGs as data URLs. Models with different parameter requirements need a separate adapter.

## Budget and failure handling

The API, benchmark and judge share a persistent SQLite ledger. Run all three from the repository root or set the same absolute `AERO_LEDGER` path. The default cumulative cap is USD 5, including outstanding requests. An immediate transaction reserves an estimated maximum before sending anything. It allows one input token per UTF-8 byte plus 512 for formatting, 16,384 per image, and the full output allowance. This is an application estimate. Provider tokenization, image accounting and changing rates can differ. Configure a provider-side limit too when available.

The ledger stores the model, purpose, time, status, held amount, estimates, reported cost and token counts. Only an explicit `usage.cost_usd` is considered a reported cost. Otherwise token counts times the configured prices determine the estimate. Unknown values remain null. Interrupted requests and missing usage without a reported cost keep the full reservation. A failed model check or HTTP 429 releases the reservation. Two consecutive 429s block further requests to that provider. No automatic retries or fallback are performed by the adapter.

Inspect the ledger after a failure with the following command from the repository root.

```sh
.venv/bin/python - <<'PY'
import os, sqlite3
from dotenv import load_dotenv
load_dotenv(".env")
with sqlite3.connect(os.getenv("AERO_LEDGER", ".aero/spend.sqlite3")) as db:
    for row in db.execute("SELECT id, created, provider, model, purpose, status, held, estimated, actual FROM calls ORDER BY id"):
        print(row)
PY
```

After rate limits, respect the provider's waiting period and reconcile costs before starting a new authorized run. Preserve the old ledger for audit and use a fresh ledger path with a cap reflecting the remaining authorized budget. Changing ledger paths creates a separate spending history.
