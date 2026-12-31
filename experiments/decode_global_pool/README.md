# Decode expert pool experiment

This is a research checkpoint for one Ascend 950PR worker running the
40-layer, 384-expert DeepSeek-V4.1-Flash MXFP4 setup. No files under
`vllm_ascend` change on checkout. Apply the overlay only in a disposable
integration checkout. The target runner must already support the model,
Engram staging and the graph hooks described below.

## Variants

| Mode | Lookup layers | Cached slots | Weight transfer |
| --- | ---: | ---: | --- |
| baseline | 39 | 2,288 | Finish all four fields before GMM1 |
| p0 | 40 | 2,672 | Finish all four fields before GMM1 |
| p0p2 | 40 | 2,672 | Fence W13 before GMM1 and W2 before GMM2 |

All modes use 48 resident rows per layer. Slots 0–15 are scratch,
16–383 borrow from the first prefill buffer and 384–2303 hold resident
weights. P0 also borrows 2304–2687 from the second buffer. The later VMM
addresses in the lookup tables are aliases for the legacy graph path.
They add no physical capacity. Before prefill the policy drops both
borrowed ranges and the loader invalidates stale whole-buffer owners.
Each layer pins its hits until the planner has assigned every miss.

P2 submits the down projection on the load stream after the first pair
of fields is ready. The graph runs GMM1 and activation before a second
host callback waits for the matching W2 transfer. An unmatched fence
terminates this experimental worker. The next layer cannot reuse a slot
while the previous layer has a pending fence. A hit-only layer still
executes its captured fence. P1 (C++ submission) is outside this snapshot.

## Files and checks

- [Pool](pool_live.py) and [reference](reference_pool.py) contain the
  policies. [VMM overlay](vmm_graph.py) and [graph hooks](live_ops.py)
  implement routing, slot ownership, capture and replay.
- [Operator](both.asc) and [header generator](addr_patch.py) specialize
  the installed Blaze prologue in the local build directory. Both GMMs
  use the same logical IDs and physical map. The user supplies CANN.
- [Manager overlay](manager.patch) and [pinned storage](p3_pin.py)
  preserve the host chunking, callback entry and counters used by the
  integration. The host registration is specific to this lab setup.

From this directory, run the tests on a CPU with Python and NumPy.

```bash
python -B test_pool.py
python -B test_split.py
```

The second suite stubs NPU dependencies to check the actual Python
submission and fence callbacks. It does not exercise device scheduling.

## Lab integration

Use a dedicated checkout of this branch, a trusted writable experiment
directory and a single client. The original lab used CANN 9.3.0.P253,
28 cube cores, 384 logical groups, hidden size 5120, intermediate size
2304 and no more than 144 routes per layer. This custom kernel accepts
only the stated layout. Do not reuse it with other tensor layouts.

From the checkout root, after sourcing the CANN environment, run

```bash
export EXP_ROOT="$PWD/experiments/decode_global_pool"
git apply --check "$EXP_ROOT/manager.patch"
git apply "$EXP_ROOT/manager.patch"
cp "$EXP_ROOT/vmm_graph.py" vllm_ascend/distributed/expert_transfer/
bash "$EXP_ROOT/build.sh"
touch "$EXP_ROOT/module.ready"
cp "$EXP_ROOT/policy1.json" "$EXP_ROOT/policy.json"
: > "$EXP_ROOT/case"
```

Use the compatible V2 model runner with full decode graphs, DSpark 5,
48 experts per layer, no resident substitution, no prefix caching and
synchronous scheduling. The runner must provide per-graph Engram events
via `_get_engram_external_events`. The original model loader, staged
Engram integration, weights, prompts and machine launchers are external
dependencies. This directory alone does not launch the model server.

For each run, select policy1.json or policy4.json for C1 or C4, then
set `share_last` and `split` in variant.json to false/false, true/false
or true/true in table order. Keep `skip` and `once` true and `keep` false.
Use unique alphanumeric tags and change files only while idle.

1. Write a fresh tag such as `CWtrial1` to `case` and send a warmup with
   prefill to reset the resident weights and pool.
2. After it completes, write `CCtrial1` and run the measured batch on
   the same instance without altering the policy or variant.
3. Save the corresponding JSONL counters. Start each new arm with a
   fresh CW tag. Add `verify` to a warmup tag for sampled payload
   readback. Keep readback out of timed runs.

Only use trusted tag files and keep portable results outside this
directory. Reset the worker before serving any other workload.

## Measurements

Single round per arm, four matched requests per arm, 4096 input and
2048 generated tokens each, temperature zero and EOS ignored. Both
concurrencies used the same device in separate service launches.
All 24 requests succeeded. The deployments used different NUMA page
placements. The original NPU runs preceded packaging, formatting and
the CPU callback test added here.

| Concurrency | Mode | TPOT ms | TTFT ms | Output tok/s | Draft acceptance | H2D experts/step |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | baseline | 26.309 | 5099 | 34.74 | 67.17% | 192.01 |
| 1 | p0 | 23.787 | 5118 | 38.06 | 68.72% | 168.81 |
| 1 | p0p2 | 23.492 | 5177 | 38.45 | 69.45% | 174.13 |
| 4 | baseline | 104.135 | 22604 | 34.23 | 69.76% | 734.45 |
| 4 | p0 | 104.076 | 22318 | 34.58 | 68.48% | 682.88 |
| 4 | p0p2 | 99.654 | 22422 | 35.76 | 69.93% | 681.41 |

TPOT includes all requests. H2D counts cover the 6-row or 24-row
decode graph only. [Aggregates](results.csv) include total decode loads
and peak device memory. The combined arm reduced mean TPOT by 10.71%
at C1 and 4.30% at C4. One C1 request accounted for 56% of its total
reduction. Acceptance and expert routing varied. Output hashes differed
across arms. No end-to-end accuracy or repeatability claim follows.

In separate short checks the combined arm paired 1,560 fences and
verified 3,091 sampled expert payloads against host data, including 215
from the second buffer. Ordinary counters are emitted before the last
GMM2 fence. Use verification-mode fence logs for completed pairs.

## Next experiment

The fixed four-field MXFP4 directory is the boundary for VQ2 support.
Mixed-precision banks need projection-specific byte offsets, table and
row-scale data, and precision metadata tied to the same slot generation.
Validate a fixed-precision slot layout and a cold-load/hit/replacement
cycle against a fully resident reference before sharing buffers. A fused
FFN requires an explicit internal readiness point before P2 can be used.
This branch contains no VQ2 implementation.
