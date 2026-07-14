# B12 — CAT-Net DCT Coefficient Block/Phase Alignment Investigation

**Verdict: SPLIT — mechanism CONFIRMED and fixed; explanatory hypothesis
REFUTED.** The suspected nearest-resample bug is real: it provably destroys
the DCT coefficient plane's block/phase structure on every real photo over
`FDP_CATNET_MAX_EDGE` (virtually all real high-res camera JPEGs). It has been
fixed with a small, obviously-correct change plus a pinned regression test
(`fix/b12-catnet-dct-resample`). **But it does not explain the over-firing
symptom that motivated this investigation** — over-firing on authentic
high-res receipts happens identically on images the bug never touches, and a
controlled A/B shows no directional inflation from the corrupted path. The
practical over-firing problem remains what `IMAGE_PIPELINE_TRAINING_PLAN.md`
already diagnosed: domain shift (CAT-Net trained on natural photographs, not
dense-text documents), not a preprocessing bug.

---

## 1. The invariant (established before running anything)

Read `models/_jpeg_dct.py:67-81` (pre-fix) and the vendored reference,
`models/weights/catnet/CAT-Net/Splicing/data/AbstractDataset.py`.

`AbstractDataset._get_jpeg_info` (lines 38-101) reads `jpeg.coef_arrays[i]`
directly from jpegio and reshapes it as:

```python
coef_view = jpeg.coef_arrays[i].reshape(r//8, 8, c//8, 8).transpose(0, 2, 1, 3)
```

This proves the array is **block-tiled**, not a smooth spatial signal:
position `(row, col)` in the raw `(R, C)` array holds the DCT coefficient at
frequency `(row%8, col%8)` of JPEG block `(row//8, col//8)`. Two array
positions that are numerically adjacent (e.g. `(7, 3)` and `(8, 3)`) can
belong to entirely unrelated blocks and represent unrelated frequencies —
there is no interpolation validity between them the way there is between two
neighboring pixel luminance values.

Equally important: **the vendor pipeline never resamples this array.**
`_create_tensor` (lines 116-119) only pads/crops to the nearest native-
resolution 8×8 grid (`crop_size = (-(-h//8)*8, -(-w//8)*8)`) when no explicit
crop size is given — there is no resize path anywhere in the reference
implementation. HRNet was trained exclusively on this native, block-aligned
layout; its 1/4-resolution internal downsampling happens in *learned feature
space*, after the DCT volume is correctly constructed, not on the raw
coefficient array beforehand.

**Required invariant:** every position `(row, col)` fed into the one-hot
`DCTvol` construction must hold the real coefficient JPEG assigned to
frequency `(row%8, col%8)` of block `(row//8, col//8)` — untouched. Any
transform that isn't exactly aligned to whole 8×8 blocks breaks it, because
the network's convolutional kernels are tuned to the specific periodic
checkerboard pattern that double-quantization imprints on exactly this
layout — that pattern *is* the double-JPEG detection signal.

Our own `_jpegio_subprocess.py` confirms it hands back this same raw,
unmodified jpegio layout (`np.array(c) for c in jpg.coef_arrays`) — so the
same invariant applies to our `coef` array before the resample step.

**The suspected bug, stated precisely (before running anything):** the old
code did `Image.fromarray(coef, mode="F").resize((new_w, new_h),
Image.NEAREST)` with `scale = max_edge / max(h, w)`. For a real 4032×3024
photo this gives `scale ≈ 0.159`, i.e. a source step of `≈6.3px` per output
pixel — not an integer, and critically **not a multiple of 8**. PIL's NEAREST
sampling formula (`src_index ≈ floor((dst_index + 0.5) * src/dst)`) means the
sampled phase `src_index % 8` drifts continuously across the image, so each
output position reads an effectively arbitrary frequency from an effectively
arbitrary nearby block.

---

## 2. Single-image coefficient trace (empirical, mechanism-level)

Real CORD receipt: `cord_images/0077.jpg`, 2304×4096 (long edge 4096, well
over the 640px default).

**Pre-resample** (raw jpegio `coef_arrays[0]`, `4096×2304`, both multiples of
8): checked the DC position (block-local `(0,0)`) and the highest AC position
(block-local `(7,7)`) across all blocks —

| position | fraction exactly zero |
|---|---|
| DC (0,0) | **0.000** — essentially never zero (real image content) |
| AC (7,7) | **1.000** — essentially always zero (typical JPEG sparsity) |

This is the expected signature of a genuine, phase-aligned coefficient
plane: DC carries real average-brightness information; the highest frequency
is almost never populated.

**Post-resample** (old code, `scale=0.15625`, `new_h=640, new_w=360`, source
step `= 6.4px/output-px`, confirmed **not** a multiple of 8):

| position | fraction exactly zero |
|---|---|
| DC (0,0) | **0.937** |
| AC (7,7) | **0.939** |

The two statistics **converge** — "position `(0,0)` of a block" and
"position `(7,7)` of a block" become statistically indistinguishable, because
after the corrupted resample neither position reliably means DC or AC-high
anymore; both are now just sampling the coefficient plane's overall
sparsity (which is mostly zero, since most real AC coefficients are zero).

Direct phase trace (first 40 output columns, `pil_nearest_src_index`):
source column advances by `≈6.4px` per output column, and the phase
`src_col % 8` cycles through `{3, 1, 0, 6, 4}` — a fixed, repeating,
**scrambled** order, never holding a constant phase. Every resampled
"block" mixes fragments of 5 different real source blocks at 5
inconsistent frequencies. Mechanism confirmed directly, not inferred.

---

## 3. A/B raw-output comparison

Compared CAT-Net's raw `sub_score` (99th-percentile mask activation, per
`_mask_to_neural_output`) on:

- **(a)** the full-size original JPEG through the resample path (buggy, as
  shipped)
- **(b)** the same image pre-downscaled in *pixel* space to ≤640px (LANCZOS)
  then re-JPEG'd at q95 — a fresh, native-resolution encode, block-aligned
  by construction (no coefficient-plane resampling at all)

Real weights (`CAT_full_v2.pth.tar`), CPU inference (macOS 13.6.7, no MPS).

| image | orig size | (a) resample | (b) clean re-jpeg | delta (a−b) |
|---|---|---|---|---|
| 0077.jpg | 2304×4096 | 0.2176 | 0.6874 | −0.4698 |
| 0038.jpg | 2304×4096 | 0.0303 | 0.9799 | −0.9495 |
| 0031.jpg | 2304×4096 | 0.3469 | 0.0881 | +0.2587 |
| 0005.jpg | 2304×4096 | 0.5731 | 0.0112 | +0.5620 |
| 0059.jpg | 3024×4032 | 0.0890 | 0.0062 | +0.0829 |

No consistent direction (2/5 resample-higher, 3/5 clean-higher), and both
sides are highly unstable across similarly-sourced authentic receipts (range
0.01–0.98). This alone is inconsistent with a clean "resample inflates
authentic-doc scores" story — extended below to a larger sample.

---

## 4. Fit-pool spot check — does misalignment explain over-firing?

**All 56 authentic CORD JPEGs**, as-shipped (buggy) resample path:

```
mean=0.1683  median=0.0810  stdev=0.2427  max=0.9980  min=0.0030
firing rate @ >= 0.5: 5/56 (8.9%)
firing rate @ >= 0.9: 3/56 (5.4%)
```

Most authentic documents score low (median 0.08) — the resample path is not
systematically inflating the bulk of authentic scores. The three highest
scorers:

| image | long edge | resample path | > 640px (bug applies)? |
|---|---|---|---|
| **0097.jpg** | **616px** | **0.9980** | **No — under the threshold** |
| 0034.jpg | 624px | 0.9469 | No — under the threshold |
| 0040.jpg | 640px | 0.8956 | No — not `>` 640, exactly at threshold |
| 0085.jpg | 2364px | 0.9297 | Yes |

**`0097.jpg`'s score, 0.998, matches the audit's cited figure ("CAT-Net
fires 0.998/conf 0.966 on authentic ones") almost exactly — and this image's
long edge is 616px, under `FDP_CATNET_MAX_EDGE=640`. The resample code path
never runs on it.** The audit's own headline example is unaffected by the
bug under investigation. Two of the three highest-firing authentic images
are native-resolution, never-resampled.

**Controlled A/B on 10 images (all >640px, resample path guaranteed to
apply), resample vs. clean re-jpeg:**

```
mean delta = -0.2255   median = -0.3067   stdev = 0.3530
resample HIGHER (>0.05 margin): 2/10
clean HIGHER (>0.05 margin):    8/10
```

If the resample bug caused authentic-doc over-firing, we would expect
resample scores to be systematically *higher* than the clean reference.
The data shows the opposite tendency (clean scores higher on 8/10 images,
mean delta −0.23) — weak evidence *against* the hypothesis, not for it.

**Conclusion: the over-firing hypothesis is REFUTED.** The audit's own
example is unaffected by the bug; the broader firing-rate distribution and
controlled A/B show no directional inflation from the resample path.
Over-firing on authentic high-res receipts is best explained by the
already-documented domain-shift finding (`IMAGE_PIPELINE_TRAINING_PLAN.md`
line 38): dense, regular 8×8 block structure from printed text looks like
double-compression artifacts to a model trained on natural photographs —
a property of the *content*, not the *resolution* or *preprocessing path*.

---

## 5. The fix (applied despite the refuted hypothesis)

The mechanism itself — feeding the model a coefficient plane whose block/
phase structure has been scrambled — is a genuine input-contract violation
independent of whether it explains the over-firing symptom. It:

- silently discards the actual double-quantization signal on ~95% of real
  high-res JPEGs (53/56 CORD authentics exceed 640px), replacing it with
  effectively-arbitrary noise the network was never trained to interpret;
- adds an extra, uncontrolled source of variance on top of the (separately
  documented) domain-shift unreliability, making an already-noisy signal
  noisier for no benefit.

**Fix (`src/fdp/models/_jpeg_dct.py`):** replaced the arbitrary-ratio pixel
resample (`PIL Image.resize(..., NEAREST)`) with **block-stride
subsampling** — keep every k-th full 8×8 block intact instead of resampling
pixel values. `k = ceil(max(n_blocks_h, n_blocks_w) / max(1, max_edge // 8))`.
Each retained block is a bit-exact copy of its original 64 coefficients in
their correct positions, so phase is preserved by construction, not
approximated. New helper: `_block_stride_subsample(coef, k)`. The RGB stream
is resized (bilinear) to match the new block-derived dimensions — RGB isn't
subject to the block/phase invariant, only the coefficient plane is.

**Verified the fix restores alignment** on the same `0077.jpg` used in §2:

| position | before fix | after fix | original (unresampled) reference |
|---|---|---|---|
| DC (0,0) zero-fraction | 0.937 | **0.000** | 0.000 |
| AC(7,7) zero-fraction | 0.939 | **1.000** | 1.000 |

Post-fix statistics are an exact match to the original, never-resampled
reference (expected — block-stride subsampling produces bit-exact copies of
retained blocks). Output shape for the 4096×2304 test image: `592×336`
(`k=7`), within the 640px budget.

**Regression test:** `tests/test_jpeg_dct.py` (6 tests, all passing) —
pure-numpy unit tests of `_block_stride_subsample` pinning (a) shape
correctness, (b) bit-exact block preservation, (c) the DC/AC sparsity
signature surviving (the exact regression this investigation found broken),
(d) `k=1` identity, (e) the max-edge bound; plus one `importorskip`-gated
integration test through the real `catnet_input_from_jpeg` on a synthetic
JPEG forced through the resample path.

Full suite: **594 passed, 1 skipped** (the skip is pre-existing/unrelated —
`pdfsig` not installed) on a clean run. `tests/test_phase5_edge_cases.py
::test_recompressed_jpeg_pushed_to_review` fails intermittently in
full-suite runs; traced to root cause: its fixture calls
`PIL.Image.effect_noise` (`tests/test_phase5_edge_cases.py:142`), which is
backed by PIL's C extension (`core.effect_noise`) with **no fixed seed** —
its output depends on process-global RNG state, not on anything this
investigation touches. Confirmed unrelated to this change: run in isolation
4/4 times with the B12 fix present, it passed every time; the intermittent
full-suite failure reflects the same pre-existing unseeded-RNG dependency
regardless of which other tests are collected. Pre-existing, out of scope
to fix here (one concern per branch); not touched.

**No calibration or weight changes.** `weights.yaml` / `module_calibration.yaml`
/ `fusion_head.yaml` untouched, per the investigation's hard constraint.

---

## 6. Implication for C1/C5

This fix is a **correctness/hygiene fix**, not a rescue of CAT-Net's
practical reliability on documents. It ensures the model always receives
input matching its trained contract, which is worth doing regardless of
downstream impact — but per §3-4 above, it does **not** address the actual
observed problem (over-firing on authentic high-res receipts), which is
domain shift: CAT-Net's natural-photo training distribution doesn't match
dense printed text.

- **C1 (fine-tune DocTamper)** is unaffected by this finding either way —
  different model, different mechanism.
- **C5 (decide CAT-Net's fate)** — this investigation provides no evidence
  to change course. The already-planned path stands: CAT-Net's viability
  on this domain can only be resolved by fine-tuning on in-domain data (the
  broader C1-C4 program) or formally dropping it; this fix removes one
  confound (corrupted input) so that any *future* fine-tuning or evaluation
  work measures the model's real domain-shift behavior, not an artifact of
  broken preprocessing. It does not by itself justify re-weighting CAT-Net
  upward in fusion or trusting its current authentic-doc scores more.
