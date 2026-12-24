#!/usr/bin/env python3
"""Backtest the serve gate against runs we already paid for.

The skill is only real if it reproduces decisions we know were correct and
catches the failures we actually hit. Each case is a fixture triple
(host, ckpt, expected plan properties) plus assertions.

Cases:
  nvfp4_sm120     74B-A9B NVFP4 on RTX-PRO-6000 (sm_120)
                  known good: Marlin weight-only FP4, single GPU, ~51 GiB
  nvfp4_b12x_trap same checkpoint, card claims b12x
                  must be REJECTED with an explicit reason
  spark_sm121     synthetic sm_121 host
                  must ACCEPT b12x
  ignore_unfused  NVFP4 ignore list using HF unfused names
                  must BLOCK on name-form
  vrAM_over       checkpoint far larger than one GPU
                  must BLOCK on VRAM

Usage:
  python3 backtest.py [--json] [--fixtures DIR]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
RESOLVE = SCRIPTS / "resolve_plan.py"
CKPT_PROBE = SCRIPTS / "ckpt_probe.py"
HOST_PROBE = SCRIPTS / "host_probe.py"


def nvfp4_74b_config() -> dict:
    """Representative 74B-A9B NVFP4 hybrid MoE config shape."""
    return {
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "num_hidden_layers": 40,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "moe_intermediate_size": 1024,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 131072,
        "max_position_embeddings": 262144,
        "num_experts": 128,
        "num_experts_per_tok": 6,
        "n_shared_experts": 1,
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "modelopt_fp4",
            "group_size": 16,
            "ignore": ["lm_head", "mlp.gate"],
        },
    }


def host_fixture(cap: str = "12.0", vram: float = 96.0, gpus: int = 1) -> dict:
    return {
        "schema": "ablagent-serve-host/1.0",
        "platform": "Linux",
        "gpus": [
            {
                "index": i,
                "uuid": f"GPU-{i}",
                "name": "NVIDIA RTX PRO 6000 Blackwell",
                "compute_cap": cap,
                "compute_cap_tuple": [int(cap.split(".")[0]), int(cap.split(".")[1])],
                "vram_total_gib": vram,
                "vram_used_gib": 0.5,
                "driver_version": "580.178.04",
            }
            for i in range(gpus)
        ],
        "nccl_env": {"VLLM_NCCL_SO_PATH": {"present": False, "value": ""}},
        "runtimes": {"docker": "27.0.0", "vllm": "0.11.0"},
    }


def write_fixture(tmp: Path, name: str, payload: dict) -> Path:
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def case_dir(tmp: Path, name: str) -> Path:
    path = tmp / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_ckpt_dir(tmp: Path, config: dict, shards: int = 3, shard_gib: float = 17.0) -> Path:
    """Create a fake checkpoint directory with real config + shard sizes."""
    model_dir = tmp / "model"
    model_dir.mkdir(exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    weight_map = {
        f"model.layers.{i}.mlp.experts.weight": f"model-{i % shards:05d}.safetensors"
        for i in range(400)
    }
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": int(shard_gib * shards * 1024**3)},
                "weight_map": weight_map,
            }
        ),
        encoding="utf-8",
    )
    for i in range(shards):
        shard = model_dir / f"model-{i:05d}.safetensors"
        with shard.open("wb") as handle:
            handle.truncate(int(shard_gib * 1024**3))
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
        encoding="utf-8",
    )
    return model_dir


def run_resolve(
    host: dict, model_dir: Path, tmp: Path, extra: list[str] | None = None
) -> tuple[int, dict]:
    host_path = write_fixture(tmp, "host", host)
    ckpt_out = tmp / "ckpt.json"
    subprocess.run(
        [sys.executable, str(CKPT_PROBE), "--model-dir", str(model_dir), "--out", str(ckpt_out)],
        capture_output=True,
        text=True,
        check=True,
    )
    plan_out = tmp / "plan.json"
    cmd = [
        sys.executable,
        str(RESOLVE),
        "--host",
        str(host_path),
        "--ckpt",
        str(ckpt_out),
        "--out",
        str(plan_out),
    ]
    cmd.extend(extra or [])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    plan = json.loads(plan_out.read_text(encoding="utf-8")) if plan_out.exists() else {}
    return proc.returncode, plan


class Case:
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.checks: list[tuple[str, bool, str]] = []

    def check(self, label: str, condition: bool, detail: str = "") -> None:
        self.checks.append((label, bool(condition), detail))

    @property
    def passed(self) -> bool:
        return all(ok for _, ok, _ in self.checks)


def rule_ids(plan: dict) -> set[str]:
    return {f.get("rule") for f in plan.get("findings") or []}


def main() -> int:
    parser = argparse.ArgumentParser(description="Backtest the serve gate.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    cases: list[Case] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # --- Case 1: 74B NVFP4 on sm_120 must resolve to Marlin weight-only ---
        case = Case("nvfp4_sm120", "74B NVFP4 on RTX-PRO-6000 sm_120")
        model_dir = make_ckpt_dir(case_dir(tmp, "c1"), nvfp4_74b_config())
        code, plan = run_resolve(host_fixture("12.0"), model_dir, case_dir(tmp, "c1"))
        backend = ((plan.get("flags") or {}).get("--moe-backend") or {}).get("value")
        case.check("resolves to marlin", backend == "marlin", f"got {backend!r}")
        case.check(
            "b12x explicitly rejected",
            any(
                r.get("backend") == "b12x"
                for r in (
                    ((plan.get("flags") or {}).get("--moe-backend") or {}).get("rejected") or []
                )
            ),
            "rejected list must name b12x",
        )
        case.check("b12x rejection recorded as finding", "PLAN_B12X_REJECTED" in rule_ids(plan))
        case.check(
            "plan is not blocked", plan.get("disposition") != "block", str(plan.get("disposition"))
        )
        case.check(
            "tp is 1",
            ((plan.get("flags") or {}).get("--tensor-parallel-size") or {}).get("value") == 1,
        )
        case.check(
            "every flag has a reason",
            all(
                (isinstance(v, dict) and v.get("reason"))
                for k, v in (plan.get("flags") or {}).items()
                if k.startswith("--")
            ),
            "no unexplained flags",
        )
        cases.append(case)

        # --- Case 2: card claims b12x on sm_120 -> divergence recorded ---
        case = Case("nvfp4_b12x_trap", "card recommends b12x but host is sm_120")
        claims = write_fixture(case_dir(tmp, "c2"), "claims", {"moe_backend": "b12x"})
        code, plan = run_resolve(
            host_fixture("12.0"), model_dir, case_dir(tmp, "c2"), ["--card-claims", str(claims)]
        )
        case.check("divergence recorded", "PLAN_CARD_DIVERGENCE" in rule_ids(plan))
        case.check(
            "deviation names the claim",
            any(d.get("card_claim") == "b12x" for d in plan.get("deviations") or []),
            str(plan.get("deviations")),
        )
        case.check(
            "does NOT silently use b12x",
            ((plan.get("flags") or {}).get("--moe-backend") or {}).get("value") == "marlin",
        )
        cases.append(case)

        # --- Case 3: sm_121 Spark -> b12x accepted ---
        case = Case("spark_sm121", "Spark sm_121 should accept b12x")
        code, plan = run_resolve(host_fixture("12.1"), model_dir, case_dir(tmp, "c3"))
        backend = ((plan.get("flags") or {}).get("--moe-backend") or {}).get("value")
        case.check("resolves to b12x", backend == "b12x", f"got {backend!r}")
        case.check("no b12x rejection finding", "PLAN_B12X_REJECTED" not in rule_ids(plan))
        cases.append(case)

        # --- Case 4: unfused ignore names must block ---
        case = Case("ignore_unfused", "HF unfused names in vLLM ignore list")
        bad = nvfp4_74b_config()
        bad["quantization_config"]["ignore"] = [
            "lm_head",
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.up_proj",
        ]
        bad_dir = make_ckpt_dir(case_dir(tmp, "c4"), bad)
        code, plan = run_resolve(host_fixture("12.0"), bad_dir, case_dir(tmp, "c4"))
        case.check(
            "blocks on name form", "CKPT_IGNORE_NAME_FORM" in rule_ids(plan), str(rule_ids(plan))
        )
        case.check("exit code is block", code == 1, f"exit {code}")
        case.check("disposition blocked", plan.get("disposition") == "block")
        cases.append(case)

        # --- Case 5: oversized checkpoint must block on VRAM ---
        case = Case("vram_over", "checkpoint far larger than one GPU")
        huge = nvfp4_74b_config()
        huge["num_hidden_layers"] = 200
        huge["hidden_size"] = 16384
        huge["intermediate_size"] = 65536
        huge.pop("quantization_config", None)
        huge_dir = make_ckpt_dir(case_dir(tmp, "c5"), huge, shards=2, shard_gib=1.0)
        code, plan = run_resolve(host_fixture("12.0", vram=24.0), huge_dir, case_dir(tmp, "c5"))
        case.check("blocks on vram", "PLAN_VRAM_OVER" in rule_ids(plan), str(rule_ids(plan)))
        cases.append(case)

        # --- Case 6: NCCL poisoning must block under TP ---
        case = Case("nccl_poison", "baked-empty NCCL env vars")
        poisoned = host_fixture("12.0", gpus=2)
        poisoned["nccl_env"] = {"VLLM_NCCL_SO_PATH": {"present": True, "value": ""}}
        tiny = nvfp4_74b_config()
        tiny["num_hidden_layers"] = 4
        tiny_dir = make_ckpt_dir(case_dir(tmp, "c6"), tiny, shards=1, shard_gib=0.01)
        code, plan = run_resolve(poisoned, tiny_dir, case_dir(tmp, "c6"))
        case.check(
            "detects NCCL poisoning", "PLAN_NCCL_POISONED" in rule_ids(plan), str(rule_ids(plan))
        )
        cases.append(case)

        # --- Case 7: gpt-oss MoE has no moe_intermediate_size ---
        # Regression for a real 80x under-estimate: the expert FFN falls back to
        # intermediate_size, and a dense-path estimate would report ~1.4 GiB
        # for a 120B model.
        case = Case("moe_shared_intermediate", "gpt-oss style MoE without moe_intermediate_size")
        gptoss = {
            "architectures": ["GptOssForCausalLM"],
            "model_type": "gpt_oss",
            "num_hidden_layers": 36,
            "hidden_size": 2880,
            "intermediate_size": 2880,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "vocab_size": 201088,
            "max_position_embeddings": 131072,
            "num_local_experts": 128,
            "num_experts_per_tok": 4,
            "torch_dtype": "bfloat16",
            "quantization_config": {"quant_method": "mxfp4", "group_size": 32},
        }
        oss_dir = make_ckpt_dir(case_dir(tmp, "c7"), gptoss, shards=2, shard_gib=1.0)
        code, plan = run_resolve(host_fixture("12.0"), oss_dir, case_dir(tmp, "c7"))
        weights = (plan.get("envelope") or {}).get("weights_gib") or 0
        case.check(
            "moe detected",
            (plan.get("flags", {}).get("--moe-backend") or {}).get("value") == "marlin",
        )
        case.check(
            "weight estimate is not dense-path",
            weights > 20,
            f"estimated {weights} GiB; a dense-path estimate would be ~1.4 GiB",
        )
        case.check(
            "quant method preserved verbatim",
            (plan.get("flags", {}).get("--quantization") or {}).get("value") == "mxfp4",
            str((plan.get("flags", {}).get("--quantization") or {}).get("value")),
        )
        case.check("no moe_intermediate_size key still estimates", weights > 0)
        cases.append(case)

        # --- Case 8: marlin must not be described as a native path ---
        case = Case("marlin_reason_accuracy", "Marlin reason must not claim 'native'")
        code, plan = run_resolve(host_fixture("12.0"), model_dir, case_dir(tmp, "c8"))
        reason = ((plan.get("flags") or {}).get("--moe-backend") or {}).get("reason", "")
        case.check("reason says weight-only", "weight-only" in reason.lower(), reason)
        case.check("reason does not say native", "native kernel path exists" not in reason, reason)
        cases.append(case)

        # --- Case 9: custom modelling code must be surfaced ---
        case = Case("remote_code", "checkpoint ships Python that runs at load time")
        rc_dir = make_ckpt_dir(case_dir(tmp, "c9"), nvfp4_74b_config())
        (rc_dir / "configuration_custom.py").write_text("# custom modelling code\n")
        (rc_dir / "modeling_custom.py").write_text("# custom modelling code\n")
        cfg = json.loads((rc_dir / "config.json").read_text())
        cfg["auto_map"] = {
            "AutoConfig": "configuration_custom.CustomConfig",
            "AutoModelForCausalLM": "modeling_custom.CustomModel",
        }
        (rc_dir / "config.json").write_text(json.dumps(cfg))
        code, plan = run_resolve(host_fixture("12.0"), rc_dir, case_dir(tmp, "c9"))
        case.check("remote code flagged", "CKPT_REMOTE_CODE" in rule_ids(plan), str(rule_ids(plan)))
        cases.append(case)

        # --- Case 10: decision model must not be graded as a chat model ---
        case = Case("decision_model", "classifier checkpoint is not a chat model")
        dec = {
            "architectures": ["SystemOneForSequenceClassification"],
            "model_type": "system_one",
            "num_hidden_layers": 24,
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "vocab_size": 128000,
            "max_position_embeddings": 32768,
            "torch_dtype": "bfloat16",
        }
        dec_dir = make_ckpt_dir(case_dir(tmp, "c10"), dec, shards=1, shard_gib=0.5)
        code, plan = run_resolve(host_fixture("12.0"), dec_dir, case_dir(tmp, "c10"))
        ckpt_doc = json.loads((case_dir(tmp, "c10") / "ckpt.json").read_text())
        case.check(
            "decision model detected",
            (ckpt_doc.get("serving_class") or {}).get("is_decision_model") is True,
            str(ckpt_doc.get("serving_class")),
        )
        case.check(
            "non-generative recorded", "CKPT_NON_GENERATIVE" in rule_ids(plan), str(rule_ids(plan))
        )
        cases.append(case)

    # --- Report ---
    total_checks = sum(len(c.checks) for c in cases)
    passed_checks = sum(1 for c in cases for _, ok, _ in c.checks if ok)

    if args.json:
        print(
            json.dumps(
                {
                    "cases": [
                        {
                            "name": c.name,
                            "passed": c.passed,
                            "checks": [
                                {"label": lbl, "passed": o, "detail": d} for lbl, o, d in c.checks
                            ],
                        }
                        for c in cases
                    ],
                    "total_checks": total_checks,
                    "passed_checks": passed_checks,
                },
                indent=2,
            )
        )
    else:
        for case in cases:
            status = "PASS" if case.passed else "FAIL"
            print(f"[{status}] {case.name}: {case.description}")
            for label, ok, detail in case.checks:
                mark = "ok  " if ok else "FAIL"
                suffix = f"  ({detail})" if detail and not ok else ""
                print(f"        {mark} {label}{suffix}")
        print(f"\n{passed_checks}/{total_checks} checks passed across {len(cases)} cases")

    return 0 if passed_checks == total_checks else 1


if __name__ == "__main__":
    raise SystemExit(main())
