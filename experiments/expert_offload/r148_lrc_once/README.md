# r148 expert-offload integration snapshot

The first commit on this branch preserves the control used in the r148 A/B. The next commit contains the tested scheduling changes. The upstream source revisions are [LRC #23804 at 0a7b5a3](https://github.com/vllm-project/vllm-ascend/pull/23804/changes/0a7b5a3716f952c9f92e52f8c598a59d2ea4be99) and [decode offload #23481 at 2e2ed57](https://github.com/vllm-project/vllm-ascend/pull/23481/changes/2e2ed575ff10a54b23da9b2f1a0a946052845916). The Git parent is the LRC revision. The running experiment used the r148 port of these components.

## Source layout

- The r148 worker loads the five expert-transfer package modules in `overlay/` under `vllm_ascend.distributed.expert_transfer`. The remaining two files, `group_planning.py` and `moe_conditional_runtime.py`, are top-level imports on its Python path.
- `audit/` contains the original worker instrumentation and measurement entry point. Running the NPU benchmark additionally requires the r148 DSpark runner, the model and the original workload fixtures and benchmark helpers. The integration snapshot preserves the source that changed independently of those deployment inputs.

## Porting the candidate after LRC review

Inspect the second commit by itself with `git show HEAD` on this backup. The functional delta is in three modules. The manager observes the real token prefix once for each decode layer/batch, including asynchronous graph replay. The group planner protects the current group, evicts in farthest-next-use order, and consults LRC scores only for ties. The MoE method consumes the transfer lists during execution.

When updating the implementation, start a working branch from the revised LRC commit and apply these changes at its observation and eviction hooks. The r148 port keeps one policy per binding and calls `observe(routes, top_k)`. Upstream #23804 at the pinned revision stores multiple layers in one policy and accepts per-layer routes and router scores. Preserve the reviewed policy API, score inputs, and real-row boundaries when adapting the snapshot.

From this directory run `python check_planner.py` for the CPU transfer oracle (600 cases, one to five groups). The r148 NPU A/B used 84 slots, C4 and 16 requests with 4,096 input and 2,048 output tokens each. Its outputs matched token for token. The worker audit checked 43 layers over 2,013 pure decode steps, including graph replay, with one ordered observation in all 86,559 layer calls.
