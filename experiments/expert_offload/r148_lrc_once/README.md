# r148 expert-offload integration snapshot

The first commit on this branch preserves the control used in the r148 A/B. The next commit contains the tested scheduling changes. The upstream source revisions are [LRC #23804 at 0a7b5a3](https://github.com/vllm-project/vllm-ascend/pull/23804/changes/0a7b5a3716f952c9f92e52f8c598a59d2ea4be99) and [decode offload #23481 at 2e2ed57](https://github.com/vllm-project/vllm-ascend/pull/23481/changes/2e2ed575ff10a54b23da9b2f1a0a946052845916). The Git parent is the LRC revision. The running experiment used the r148 port of these components.

## Source layout

- The r148 worker loads the five expert-transfer package modules in `overlay/` under `vllm_ascend.distributed.expert_transfer`. The remaining two files, `group_planning.py` and `moe_conditional_runtime.py`, are top-level imports on its Python path.
- `audit/` contains the original worker instrumentation and measurement entry point. Running the NPU benchmark additionally requires the r148 DSpark runner, the model and the original workload fixtures and benchmark helpers. The integration snapshot preserves the source that changed independently of those deployment inputs.
