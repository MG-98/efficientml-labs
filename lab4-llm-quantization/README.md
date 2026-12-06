# Lab 4: LLM quantization (linear quantization and AWQ)

Notebook: [`lab4_llm_quantization_awq.ipynb`](lab4_llm_quantization_awq.ipynb), run on Google Colab (T4 GPU).

**Summary:** quantizing all weights of OPT-1.3B to 3 bits shrinks the model about 10× but raises its
perplexity from 14.47 to 123.88. AWQ (activation-aware weight quantization) brings it back to **17.91**
with every weight still 3-bit, by scaling up the ~1% of weight channels that see the largest activations.

## Contents

**Part A: linear quantization** (from scratch, on small tensors)
- `linear_quantize`: maps floats to n-bit integers with `q = clamp(round(r/S) + Z)`
- Choosing the scale `S` and zero point `Z` from a tensor's min and max
- Symmetric (`Z = 0`), per-output-channel quantization of weights
- An integer-only fully connected layer (`quantized_linear`): int8 multiply, int32 accumulate, then rescale

**Part B: AWQ on OPT-1.3B** (3-bit weights, group size 128)
1. Plain round-to-nearest quantization as the baseline
2. Keeping the 1% most important input channels in FP16, chosen by **activation** size, compared with a random 1%
3. *(Extra experiment)* Measuring how much of each layer's output and quantization error those channels account for
4. Scaling the important channels up before quantization and back down afterwards, for scales 1–7
5. Searching for the best scale per layer, `s = s_X^α` with α ∈ [0, 1), minimizing the block's output error (AWQ)

## Results

Perplexity on the wikitext-2 test set (40 × 2048 tokens; lower is better):

| Method | Perplexity | Model size |
|--------|-----------:|-----------:|
| FP32 baseline | 14.47 | 5043.73 MiB* |
| 3-bit, plain round-to-nearest | 123.88 | 495.06 MiB |
| 3-bit + top 1% channels (by activation) kept in FP16 | 17.16 | 495.06 MiB** |
| 3-bit + random 1% of channels kept in FP16 | 134.21*** | 495.06 MiB** |
| 3-bit + important channels scaled ×2 | 18.95 | 495.06 MiB |
| **3-bit + AWQ scale search** | **17.91** | 495.06 MiB |

Effect of the scale factor (3-bit, important channels scaled up by `s`):

| s | 1 | **2** | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Perplexity | 123.88 | **18.95** | 19.23 | 21.24 | 24.57 | 30.46 | 47.71 |

How much the top 1% of channels matter, measured on the unquantized model and averaged over all 145 linear layers:

| | top 1% (by activation) | random 1% |
|---|---:|---:|
| Share of the layer's output | 8.2% | 1.0% |
| Share of the 3-bit quantization error | 9.0% | 1.0% |

\* 32 bits per parameter plus per-group scale/zero-point overhead.
\** The size estimate ignores the 1% of channels kept in FP16.
\*** The random channels change on every run; another run gave 117.91.
Sizes come from the lab's `get_model_size` helper, which counts every parameter (embeddings included)
at the given bit width. They are estimates, not real checkpoint sizes.

## What I learned

- **Weight importance comes from the activations.** A layer computes `y = Σ W_ij · x_j`, so each weight's
  rounding error is multiplied by its input activation. A few input channels have consistently large
  activations, so the weights connected to them matter most. The top 1% of channels cause about 9× their
  share of the quantization error, and protecting them recovers most of the quality (123.88 → 17.16),
  while protecting a random 1% does nothing.
- **Scaling can protect them without mixed precision.** Multiplying a channel by `s` before quantization
  (and folding `1/s` into the previous operator) cuts its error by about `s`. This works as long as it
  doesn't widen its group's range.
- **There is a sweet spot.** Larger scales make the scaled weights the extremes of their groups, which
  widens the quantization step for every other weight in the group. Perplexity is best at `s ≈ 2` and
  then rises faster and faster (47.71 at `s = 7`).
- **Searching per layer beats any fixed scale.** AWQ's search over `s = s_X^α` reaches 17.91, matching
  the mixed-precision result with all weights at 3 bits.
- **Tests aren't proof.** The provided tests passed while some Part A functions still had bugs (missing
  clamping, a negative scale, truncating instead of rounding, a wrong scale shape). Checking edge cases
  by hand found them.

## Verification

- **Part A:** both provided tests pass. Every function was also checked locally on the CPU against
  hand-computed edge cases: clamping to the bit range, a positive scale and correct zero point, the
  symmetric scale for a negative peak, rounding and the `[oc, 1]` scale shape. All pass.
- **Part B:** the numbers come from the Colab run saved in the notebook. The model doesn't fit on my
  local GPU (GTX 1050, 3 GB), so Part B wasn't rerun locally.

## Reproducing

Open the notebook in Google Colab with a GPU runtime (a T4 is enough) and run all cells. The model is
loaded in FP32 (about 5 GB) and reloaded for each experiment, so a full run takes a few minutes per
experiment. Part A alone runs on any CPU.
