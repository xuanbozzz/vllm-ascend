"""Compare existing decode scheduling with combined eager and graph prefetch."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

from vllm import LLM

from lrc_bench import audit, audit_delta, generate, metric_delta, metrics, write


def worker(llm, action, *args):
    return llm.collective_rpc(action, args=args)[0]


def read(path):
    return json.loads(path.read_text())


def check_and_probe(llm, out, mode, config, report):
    graphs = report["graphs"]
    k = 6  # Validated by the worker for each of the 43 bindings.
    slots = config["additional_config"]["expert_offload_config"]["num_device_experts"]
    sizes = config["compilation_config"]["cudagraph_capture_sizes"]
    n = sum(graphs.get(f"replays_{t}", 0) for t in sizes if t * k > slots)
    assert graphs["layers_fit"] + graphs["layers_overflow"] == 43 * n, graphs
    assert graphs["layers_overflow"] == graphs["conditional_second_group_calls"] > 0
    assert graphs["layers_fit"] and report["metrics"]["num_preemptions"] == 0
    assert report["output_tokens"] == report["metrics"]["generation_tokens"] == 32768
    assert report["lrc"]["history_rows"] > 0
    if mode == "prefetch":
        assert graphs.get("eager_segments", 0) and graphs.get("early_bytes", 0), graphs
    worker(llm, "install_directed_probe")
    generate(llm, tuple(range(2000, 2004)), 96)
    probe = worker(llm, "directed_probe_result")
    write(out / f"probe-{mode}.json", probe)
    assert probe.get("passed"), probe
    if mode == "prefetch":
        assert probe["counters"].get("eager_groups_3", 0) >= 1, probe
        assert probe["counters"].get("eager_full_pool_hits", 0) >= 1, probe


def main():
    (mode,) = sys.argv[1:]
    assert mode in ("serial", "prefetch")
    out = Path("/bench")
    prior = Path("/lrc/decode-dedup-graph-20261126")
    config = read(prior / "config-grouped.json")
    config["additional_config"]["expert_offload_config"]["num_device_experts"] = 84
    config["compilation_config"]["cudagraph_capture_sizes"] = [8, 16, 24]
    write(out / f"config-{mode}.json", config)
    llm = LLM(**config)
    assert audit(llm, "install")["lrc_pending"]
    assert worker(llm, "split_perf", "install") == 43
    worker(llm, "split_perf", "reset")
    if os.environ.get("COMBINED_RECHECK") == "1":
        generate(llm, tuple(range(900, 904)), 128)
        worker(llm, "split_perf", "start", True)
        check_and_probe(llm, out, mode, config, read(out / f"result-{mode}.json"))
        return
    print(f"{mode} warming", flush=True)
    generate(llm, tuple(range(900, 904)), 128)
    warmup_graphs = worker(llm, "graph_dedup_stats", True)
    print(f"{mode} warmup graph counters", warmup_graphs, flush=True)
    assert warmup_graphs.get("layers_fit", 0) > 0, warmup_graphs
    before_audit, before_metrics = audit(llm, "snapshot"), metrics(llm)
    worker(llm, "split_perf", "start", True)

    worker(llm, "split_perf", "observe_begin")
    cases = tuple(range(1000, 1016))
    output_length = 2048
    print(f"{mode} timed start C4 N16", flush=True)
    batch = generate(llm, cases, output_length, save_ids=True)
    observation = worker(llm, "split_perf", "observe_end")
    write(out / "observe.json", observation)
    counters = metric_delta(before_metrics, metrics(llm), len(cases))
    graphs = worker(llm, "graph_dedup_stats")
    paths = worker(llm, "split_perf", "snapshot")
    lrc = audit_delta(before_audit, audit(llm, "snapshot"))
    token_hashes = {
        row["case"]: hashlib.sha256(json.dumps(row["token_ids"], separators=(",", ":")).encode("ascii")).hexdigest()
        for row in batch["requests"]
    }
    reference = read(prior / "result-grouped.json")["request_token_sha256"]
    with gzip.open(out / f"token-ids-{mode}.json.gz", "wt", encoding="utf-8") as stream:
        json.dump({row["case"]: row["token_ids"] for row in batch["requests"]}, stream, separators=(",", ":"))
    output_tokens = sum(row["output_tokens"] for row in batch["requests"])
    report = dict(
        mode=mode,
        requests=len(cases),
        input_tokens_per_request=4096,
        output_tokens_per_request=output_length,
        output_tokens=output_tokens,
        elapsed_seconds=batch["seconds"],
        output_tok_s=output_tokens / batch["seconds"],
        metrics=counters,
        graphs=graphs,
        paths=paths,
        lrc=lrc["totals"],
        expert_h2d_bytes=paths["resident_h2d_bytes"] + graphs.get("early_bytes", 0) + graphs.get("eager_early_bytes", 0) + sum(
            paths.get(key, 0) for key in ("decode_pool_h2d_bytes", "prefill_or_mixed_pool_h2d_bytes")
        ),
        expert_d2d_bytes=sum(
            paths.get(key, 0) for key in ("decode_pool_d2d_bytes", "prefill_or_mixed_pool_d2d_bytes")
        ),
        request_token_sha256=token_hashes,
        warmup_graphs=warmup_graphs,
        matches_previous_grouped=sum(hash_value == reference.get(str(case)) for case, hash_value in token_hashes.items()),
    )
    write(out / f"result-{mode}.json", report)
    print(f"{mode} timed complete", {k: v for k, v in report.items() if k != "request_token_sha256"}, flush=True)
    assert output_tokens == len(cases) * output_length == counters["generation_tokens"]
    assert counters["num_preemptions"] == 0 and lrc["active"]
    assert 0 < counters["spec_decode_num_accepted_tokens"] <= counters["spec_decode_num_draft_tokens"]
    assert graphs.get("replays_24", 0) > 0 and graphs.get("layers_fit", 0) > 0, graphs
    assert graphs.get("layers_overflow", 0) > 0, graphs
    assert report["requests"] == 16


if __name__ == "__main__":
    main()
