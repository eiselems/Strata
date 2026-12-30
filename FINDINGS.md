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

## Tree-shaped drafting: measured verdict (2026-12-29, 3,840 rounds)

Built `GLIMMER_TREE_DIAG=1`: a device-side rank histogram inside the cond-loop graph. For
every verify row of every speculative round it records the rank of the target's greedy argmax
within the drafter's 16-candidate list for that position (`df_cands[15][16]`). Aggregated over
3,840 rounds of greedy generation:

| row | selector-hit (r0) | rank-1 rescue | not-in-top16 |
|-----|------|------|------|
| 1   | 155  | 35   | 22   |
| 2   | 124  | 34   | 44   |
| 5   | 57   | 13   | 113  |
| 8   | 33   | 10   | 132  |
| 12  | 21   | 14   | 140  |
| 15  | 18   | 10   | 156  |

- E[commit/round] of the current linear chain: **2.02 tokens** (matches all API-level benches).
- Rank-1 rescue opportunities: **6% of rounds**. A 2-branch tree caps at ~+5-8% decode BEFORE
  the verify-efficiency loss of 2xT=8 vs 1xT=16 (one launch -> two, worse per-launch efficiency),
  which likely cancels it entirely.
- The drafter's top-16 misses the target argmax completely at 62-88% of deep rows (5+): the
  ceiling for ANY candidate-selection scheme is drafter quality, not selection strategy.

**Why the intuition from EAGLE/Medusa doesn't transfer:** those drafters are autoregressive - a
branch requires extra serial draft forwards, so branching genuinely buys decoded tokens. DFlash-2
is a Medusa-style BLOCK drafter: all 16 positions are predicted in parallel from mask embeddings
in ONE forward, and the selector chain picks from precomputed per-position top-k lists at zero
marginal cost. The block already IS the degenerate tree (all nodes share one root). The residual
rank-1 mass (~6%) is what's left after harvesting that.

**Conclusion: do not build tree drafting into this engine.** Decode gains must come from drafter
quality (a stronger assistant model raises the in-top16 rate at deep rows) - a model change, not
an engine change. The diagnostic stays available under GLIMMER_TREE_DIAG=1 for any future drafter
swap: re-run it and the same histogram immediately shows whether the new drafter benefits from
selection changes.

## GREEDY-PATH DISCOVERY (2026-12-29, the big one)

The cond-loop speculative path (verify_tokens_greedy, 93.5% draft acceptance observed) only
runs at temperature 0. Sampled requests (server default temp 1.0) take a different verify mode
where acceptance collapses to ~9% BY DESIGN - sampled tokens reject draft guesses randomly.

Matched greedy benchmark, 30k ctx, 800 tokens, both engines, same prompts/seeds:
- Strata tuned (Q4 drafter): decode **433.4 / 448.7 t/s**, draft 783/837 (93.5% acceptance)
- Ember EXL3:                decode **73.4 / 72.6 t/s**

Strata greedy decode is ~6x Ember. All API benches that omit temperature measure the SAMPLED
path - greedy vs sampled must never be mixed in one comparison. The Q8_0 drafter experiment
(shows better top-16 hit rates and +5-11% on sampled/greedy short-ctx) is unnecessary for the
greedy path: at 93.5% acceptance the drafter is not the bottleneck, and its extra 1.3 GB costs
slightly more bandwidth per round. Keep Q8_0 at ~/nvme/strata-data/models/glimmer/ for sampled-
workload experiments only.

Practical meaning: real clients that send low/zero temperature (coding agents, deterministic
tooling) already get 400+ tok/s decode from Strata. High-temperature creative sampling runs at
~60-75 tok/s on both engines - par with Ember.

## Greedy-by-default PATCH APPLIED to production serve.server (2026-12-29 evening)

`control/0.1.93/serve/server.py` `_run()`: when a request does not name a temperature, the
config-default temperature (1.0 from the pack) is no longer injected - the request forwards
without it and the engine runs its greedy dflash-2 cond-loop path (93.5% acceptance).
Env gate: STRATA_GREEDY_DEFAULT=0 disables. Backup: server.py.0.1.93.orig (also in this tree).
NOTE 1: the merge-point check must read the REQUEST's temperature BEFORE the defaults merge
(v1 bug: checking after the merge always saw the injected 1.0 and never fired).
NOTE 2: injecting temperature 0.0 into the merged dict (v3, final form) reproduces the
explicit-greedy forwarded state exactly; stripping all sampling keys does NOT (the engine
then runs dflash sampled at ~14% acceptance - the GEN-keys presence seems to steer the
verify mode). Verified: omitted temperature -> 476.0/477.2 t/s decode @30k (93.5% acc),
prefill 2,035-2,042 t/s. Prompt-dependent: a code-reasoning prompt showed 14% acceptance
(drafter struggles) - acceptance varies by task, not by the patch.
CAVEAT: a control component update (0.1.94+) overwrites this file - re-apply the patch
(10 lines, in this tree's history and FINDINGS.md).

## kv_swa=q8_0 APPLIED to the 512k launcher (2026-12-29 night)

Launcher now passes `--set kv_swa=q8_0` (strata launch advanced setting; verified in the engine
ready line). Motivation: park-cache thrash above ~230k-token conversations (see "reused 0"
analysis) - SWA fp16 KV is the bulk of parked bytes.

Matched A/B (30k ctx, 800 tok, temp 0): decode 466.7/468.1 t/s (fp16: 476.0/477.2 - within
noise), acceptance 93.4% vs 93.5% (identical), prefill 2,006-2,009 t/s (slightly better).
q8_0 SWA is effectively transparent on these metrics; park bytes for a 450k conversation drop
from ~5.3 GiB to ~3.3 GiB, inside the park budget. Short-ctx technical prompts still show
14-18% acceptance - prompt difficulty, unchanged by the quant.

## Cross-turn cache restore: the real story (2026-12-30, ~01:00)

Controlled two-turn experiment on a synthetic ~101k-token conversation, identical on both KV
precisions (matched A/B):

- kv_swa=q8_0: turn 2 reused 0 -> full 64s re-prefill
- kv_swa=fp16: turn 2 reused 0 -> full 64s re-prefill (same 101k corpus, 14s apart)

CONCLUSION: large-conversation cache restore fails INDEPENDENT of KV precision. It is not a
q8_0 regression. kv_swa=q8_0 remains performance-neutral (decode within noise, acceptance
identical, prefill slightly better) - keeping or reverting it is quality-preference only;
launcher currently REVERTED to fp16 SWA pending a decision.

Data points bracketing the mechanism:
- Small restores work (restored 141, 558, 30805-token conversations in the ledger).
- One LARGE restore worked yesterday: 229,845 tokens reused (fp16 era, request A of the
  230k conversation) - then follow-ups B/C/D stopped restoring (reused 0).
- The engine ledger distinguishes: "restored N tokens", "skipped N tokens (its rings no longer
  reach this prompt)" (a recurring ~12k task hits this every run - ring depth ~10,240), and
  silence (no attempt) for tonight's 101k/236k conversation turns.
- The dflash drafter conditions on target taps each round, so a failed restore ALSO degrades
  draft acceptance: 63% (with restore) vs 15-23% (without), and decode 190.9 vs 68-93 t/s on
  the same 230k conversation.

NEXT SESSION: map the park/restore decision in the engine source (park tree, grep
"conversation cache" / "rings no longer reach" in glimmer_engine.cu) to find why restores
decline for ~100k+ conversations and what state yesterday's successful 230k restore had that
tonight's runs lack. That is the decode lever for long agentic conversations: restore working
= 190+ t/s + 63% acceptance; restore broken = 70-100 t/s + 15-23%.

## Cache restore root cause: the four gates (source-level, glimmer_engine.cu ~6200-6560)

Restore happens only if ALL pass:
1. EXACT TOKEN-PREFIX CONTINUATION: choose() continues a conversation (live solo KV or parked
   slot) only if the new prompt's tokens extend it with zero divergence. Any divergence ->
   keep_live=false, no parked match -> SILENT early return -> full re-read (no log line).
2. SWA ring reach: max(0, cached+1-target_sw_win) >= swa_oldest, else "rings no longer reach".
3. DRAFT ring reach: n_prompt+block_size-draft_sw_win >= max(draft_oldest, draft_valid_from).
4. !kv_corrupted (a failed put-back invalidates the solo KV entirely).

Log signature map: "skipped ... rings no longer reach" = gate 2/3; "parked/skipped (budget/
slot/copy)" = park attempts; SILENCE = gate 1 failed (tonight's 236k turns).

Likely real-world breaker for agentic conversations: tool-call turns. The generated token
stream (raw tool-call emission) differs from how the chat template re-renders tool_calls when
the client replays them next request -> every tool round trip can break exact continuation ->
whole 236k prefix worthless -> full re-prefill + acceptance collapse (63% -> 15-23%, 191 ->
68-93 t/s). My synthetic two-turn test failed for the same class of reason (replayed content
only, dropped 200 reasoning tokens). Fork/PR opportunity: prefix-truncated cache reuse - reuse
the KV up to the divergence point instead of demanding exact full-prefix continuation.

## DEPLOYED to production (2026-12-30 ~01:45)

The patched build is registered as shape-engine 0.1.98-linux-x86_64-cuda-cuda13-local
(components/shapes/glimmer/engine/) and selected via the shape-root pin file
(shapes/glimmer/engine/.updates/state.json -> {"engine": {"pinned": ...}}). The launcher is
unchanged: `strata launch` rewrites the run config each start and resolves
"component:strata-glimmer" -> pinned newest.

Component-store mechanics learned the hard way:
- resolve() NEVER picks local builds by itself (only via the pin; candidates exclude local).
- verify(full=True) at start hashes every manifest-listed file AND checks recorded byte sizes
  (files entries carry "bytes"; a hand-edited manifest must update both sha256 and bytes).
- Signed release folders (0.1.94/0.1.97) carry detached signatures over their manifests -
  editing a manifest breaks the signature -> folder skipped. Release folders must not be
  hand-edited; register local builds as their own versioned folder + pin.
- `--engine-path` on `strata launch` is hy4-flash-launcher-only.

Rollback: the upstream binaries are backed up in the dev tree
(strata-glimmer.bak-0.1.92.1-baseline, .bak-0.1.94-upstream, .bak-0.1.97-upstream);
rollback = clear the pin file + `strata components use newest`.

Production validation: quality gate 8/8 byte-identical vs baseline fork build; 30k bench
2,032 prefill / 475.6 decode / 93.4% acceptance; cache test turn2 101,400 reused (1.1 s),
turn3 near-end divergence 101,412 reused (1.3 s, was 0/81 s).

GitHub: fork published at github.com/eiselems/Strata (default branch
feat/glimmer-parked-conversations, commit 405e0dd5f README + 3ef3692ca engine patch).

## UPGRADED to v0.2.46 official (2026-12-30 ~08:40) — local build retired

Origin (niko1221/strata, the ACTIVE upstream) released v0.2.45/v0.2.46 (engine 0.1.97/0.1.98,
control 0.1.98) with 646 commits since our Dec 24 base. Pivotal discoveries:

- #11615 (Dec 25, in 0.1.97): 2-slot zero-VRAM host-RAM SWA tail checkpoints - rollbacks past
  the SWA ring restore the exact window instead of wiping the cache. OUR EXACT BUG, fixed
  upstream independently, with a better mechanism than our draft-watermark bypass.
- #11186: draft KV ring eviction clamps draft attention instead of wiping the prefix cache -
  our bypass, implemented upstream at the attention level.
- Divergence-position logging now exists natively in 0.1.97 ("prompt diverges at token N ...
  SWA ring reaches only to token M"). Our logging contribution: superseded.
- Control 0.1.98 serve layer documents greedy-by-default officially ("an absent temperature
  keeps the engine's default, which is greedy"). Our serve patch: superseded.
- Draft ring grew 2,080 -> 4,096 in 0.1.97.

Deployment: updater repaired our damaged 0.1.97 folder automatically and installed clean;
production = control 0.1.98 + engine 0.1.97 signed. Local 0.1.98 build + 0.1.92.1/0.1.98 pins
removed; upstream binaries backed up in the dev tree.

Production validation on v0.2.46: cache test turn2 101,400 reused (1.0 s), turn3 near-end
divergence 101,412 reused (0.8 s - better than our patched build's 1.3 s); bench 2,053.7
prefill / 474.7 decode / 93.5% acceptance; VRAM 22,954 MiB; vision reader works (zero
warnings - the earlier 0.1.97 vision failure was our damaged folder, not the release).

Fork status: eiselems/Strata remains as the historical record of the local patch lineage;
superseded upstream-side. Tundra (alesha's successor repo, active) is the future migration
target if/when needed.
