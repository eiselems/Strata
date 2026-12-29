# Strata glimmer fork: performance findings (2026-12-29)

Target rig: RTX 3090 24 GB, power-capped at 270 W (deliberate), CUDA 13.5, sm_86 only.
Base: `feat/glimmer-parked-conversations` + uncommitted parking work (committed here as 3f8c7cfe9).
Model: Muse-Glimmer-1.5-30B GSQ-RCO IQ3_S GGUF, DFlash-2 draft, 512k ctx.

## Shipped (env flags in the launch scripts, zero code changes)

| Flag | Effect | Measured |
|---|---|---|
| `GLIMMER_SM86_INT8_PREFILL=1` | Q4_K-tile -> INT8 IMMA prefill (284 TOPS), engages on IQ3_S R4 tiles | +25-28% prefill |
| `GLIMMER_PREFILL_CHUNK=8192` | wider prefill chunks (auto caps at 4096; env clamp allows 8192) | +4.5-4.8% prefill |

Combined, prefill @30k: 1,855 -> **1,946 t/s**; @5k: 1,836 -> **2,002 t/s**; @50k: 1,761 -> **1,844 t/s**.
This closes the prefill gap vs the Ember EXL3 engine (1,864 @30k / 1,809 @50k on the same card).
Quality: greedy visible answers byte-identical 8/8 prompts vs pre-change binary.

## Tested and rejected (keep out of any PR)

- `GLIMMER_PREFILL_CHUNK` launch geometry for decode was NOT the issue; see kernel below.
- Decode verify launch geometry: retiled `k_gen_tiled_intra_sk` / `k_r4_tiled_hetero_pair_intra_sk`
  from <4,2,2> to <1,8,2> (4x CTAs): qkvg got WORSE (278-290 GB/s vs 326-344). <2,4,2> (2x CTAs):
  identical to baseline (321-331 GB/s). The serialized chunk-staging loop (`stage_act_1s` per
  NW_K warp + double `__syncthreads()` per 256-input chunk) is the limiter, not CTA count.
  Baseline geometry is at this kernel's practical ceiling; a real qkvg win needs restructuring
  the staging loop (e.g. persistent CTAs staging once per chunk-batch, or vectorized multi-chunk
  staging), not launch shape.
- `GLIMMER_KVQ_TC_SPLIT=1`: +3-5% decode at 30k, neutral at 50k (single-digit, unproven -> off).
- `GLIMMER_KV_SPLITS_T16=4`: -8% decode regression.
- `GLIMMER_FAST_EXP2`: approximate exp2 - rejected on quality grounds.
- Adaptive draft-chain length: analysis says kMaxDraft=16 is already near-optimal at the observed
  ~0.09/position acceptance (L=8 -> fewer draft forwards but fewer accepted tokens/round, net ~0).

## Decode anatomy (from GLIMMER_PROFILE_OPS, 50k ctx)

Decode round = ~14.7 serial draft forwards + one T=16 target verify, ~2.05 tokens accepted/round,
25-28 ms/round. ffn_gu 10.4 ms @638 GB/s, qt18/21 tiles 6.5/5.3 ms @660-690 GB/s, attn 5.7 ms
(KV-read, scales with ctx), qkvg 4.2 ms @326 GB/s, wo 1.7 ms. Decode is acceptance-bound:
acceptance fraction swings explain the entire 55-100 t/s run-to-run spread at fixed config.

## Notable discoveries

- The suffix (n-gram) drafter is ON by default but only fires on repetitive context; our random
  filler benchmarks never trigger it. Real coding/editing sessions should exceed bench decode.
- Upstream 0.1.93/0.1.94 engine binaries ship WITHOUT parking - the local build stays required.
- `kMaxChunk` auto-clamps to 4096 but the env clamp allows 8192 - the extra width is where the
  +4.5% came from. Upstream could consider raising the auto cap (PR candidate, trivial).

## PR candidates for upstream (in order of ease)

1. `GLIMMER_PREFILL_CHUNK=8192` validation + auto-cap raise for >=24 GB Ampere (+4.5% prefill, zero risk).
2. `GLIMMER_SM86_INT8_PREFILL` engagement on IQ3_S R4 tiles (works; document + default-on for 24 GB sm_86).
3. Negative-result data for the tiled pair kernel (saves the next person the retile attempt).

## Repro

Bench harness: calibrated cache-defeating runs, server-reported timings, ~500-token gens.
Reference JSONs live next to this file. Baseline (pre-tuning day): prefill 1,486/1,414/1,447/1,381
t/s at 5k/15k/30k/50k; decode 58-77 t/s (acceptance noise band, unchanged by everything above).
