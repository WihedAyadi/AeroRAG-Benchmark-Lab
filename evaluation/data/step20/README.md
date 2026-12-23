# Step 20 visual descriptions

The six rows of [prototypes.json](prototypes.json) correspond to the class order under `source.classes`. Each is the unit-normalized average of five short, generic descriptions encoded with the SigLIP 2 Base text tower. [The generator](../../visual_prompts.py) lists the descriptions, caption patterns and expected hashes. The pinned text tower and tokenizer come from [the same ONNX release](https://github.com/arbaaz360/siglip2-base-onnx/releases/tag/models-siglip2-base-v3) as the visual encoder. See [SigLIP 2](https://arxiv.org/abs/2502.14786) for model details.

Training and inference use the checked-in vectors. They need neither a text model download nor a tokenizer. To regenerate the vectors from the repository root, run these commands after installing the locked dependencies.

~~~bash
mkdir -p results/local
uv run --no-sync --with sentencepiece==0.2.1 python -m evaluation.visual_prompts results/local/prototypes.json --fetch
~~~

The generator verifies both file digests and uses 64 tokens with right padding and an end token. Floating-point rounding can vary across platforms. No corpus text or reference labels go through the text encoder. The separate caption signal uses the beginning of the published caption and can match multiple classes or none. These cues were developed on the development split.
