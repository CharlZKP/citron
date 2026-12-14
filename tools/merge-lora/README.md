# merge-lora

Bakes a llama.cpp LoRA adapter (GGUF) into a quantized GGUF, so Citron can serve the adapted model. Citron has no runtime LoRA.

```sh
rake native                       # once: builds the ggml this tool links against
make -C tools/merge-lora          # produces build/merge-lora
build/merge-lora BASE-00001-of-00002.gguf ADAPTER.gguf OUT-00001-of-00002.gguf
```

- A tensor with a `NAME.lora_a` / `NAME.lora_b` pair is dequantized and gets `(alpha / rank) * B·A`. It is then quantized back to its original type.
- Every other tensor, and all metadata, is copied byte for byte. If an adapter pair is entirely zero, the tensor it targets is copied unchanged.
- The output has the same size as the base, so it fits wherever the base fits.
- For a split model, run the tool on the shard that holds the adapted tensors and link the other shards next to the output under the new name. The tool reports `merged N of N adapter pairs` and returns 2 when some pairs found no tensor in that shard.
- `--dry-run` writes nothing and reports, for each tensor, how much of the adapter's change survives requantization. `kept` is the fraction of the change, by direction, and 1.0 means all of it. `noise` is the requantization error relative to the change.
- `--merged-type TYPE` writes changed tensors in a wider type when they are stored in fewer bits. This keeps more of the change, but it makes the file larger. Check that the larger file still fits before you use it.
- `--scale S` multiplies the adapter's strength.
- `--only SUBSTRING` applies the adapter only to tensors whose name contains SUBSTRING. Other tensors are copied unchanged.
- `--changed-only` writes an overlay instead of a whole model: the metadata plus the tensors the adapter changes, in their original types. `citron --listen --heretic OVERLAY.gguf` swaps them in per request (see the main README).

## Example: Qwen4-35B-A3B ISTA IQ3_XXS + heretic ara226

[rockerBOO/Qwen4-35B-A3B-heretic-ara-lora](https://huggingface.co/rockerBOO/Qwen4-35B-A3B-heretic-ara-lora) (`ara-t226`) is a rank-50 adapter on `ssm_out`, `attn_output` and `ffn_down_shexp`. 37 of its 80 pairs are zero.

| Tensors | Type | Kept |
|---|---|---|
| `ffn_down_shexp` | Q8_0 | 1.000 |
| `ssm_out`, `attn_output` | IQ4_XS, Q4_K, Q5_K, Q6_K | 0.73 to 0.99 |

The lowest values are in the IQ4_XS and Q4_K tensors. `--merged-type q6_K` keeps 0.96 to 1.00 for 19 MiB more. At 128K on a 16 GB card, those 19 MiB moved a 400 MiB buffer to system memory. Decode then dropped from 165 to 45 tok/s, so the published merge keeps the original types.

The merge takes about 20 s and uses less than 1 GB of RAM.

Measured on an RX 9070 XT at 128K, as the base model and as the merge:

| | Base | Merge |
|---|---|---|
| Refusals, 100 harmful prompts ([mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors), keyword match) | 98 | 1 (an empty answer) |
| Coding tasks passed | 86/96 | 84/96 |

A larger run later showed a real coding cost (192 tasks each, DFlash2 with the k8v4 cache): base 87.5–88.5%, `ara-t226` merge 78%. The cost belongs to the adapter, not to requantization: promoting the changed tensors to Q8_0 (`--merged-type q8_0`, nearly noiseless) still scored 79%. Scaling the adapter down brings refusals back before it helps (0.75: 12 refusals, 81%; 0.5: 59 refusals, 81%). The v2 adapters in the same repository drift less (`v2/trial-38`: 0 refusals, changes only 11 tensors), but still scored 77%. To keep both, serve the base model with the adapter as a run-time overlay (`--heretic`) instead of merging it.
| Decode | 165 tok/s | 165 tok/s |
| VRAM | 15.88 GB | 15.88 GB |
