# Threat model and security boundaries (`v0.2.0`)

## Assets

Artifact integrity, tensor and codec identity, protected-subspace invariants,
research data licensing, public-repo OPSEC hygiene, host filesystem, and
truthful evidence/claims.

## Trust boundaries

| Input | Boundary | Control |
|---|---|---|
| Planner / intervention request | Untrusted structured input | Strict Pydantic v2 schemas (`DWMIP v0` frozen + `DWMIP v1` additive), bounded `alpha` (`[0, 1]` v0; `[0, 16]` v1), no approval fields |
| Graph / curvature / codec metadata | Untrusted JSON | Size limits, duplicate/non-finite rejection, `max_leak < 1e-12`, `shrunk_blocks == 0`, `nonfinite_count == 0`, `alpha0_bit_exact == true` |
| Tensor file | Untrusted binary | `safetensors` header/size limits, dtype/finite checks; `Conv1D` fails closed |
| Bank manifest | Untrusted data & license claim | Role, pair, digest, redistribution, and zero-eval-overlap provenance checks |
| Evidence & benchmark receipts | Untrusted claim | Independent recomputation, full SHA-256 binding, duplicate `(row_id, evaluator.id)` rejection, `release_eligible: false` |
| Optional advisor (`skills/serve-gate/scripts/decision_advisor.py`) | External advisory call | Disabled by default (opt-in key), redacts identifying strings, cannot alter `disposition` or `severity` |
| Public repository hygiene | Commit/PR boundary | `scripts/check_public_hygiene.py` (stdlib-only dynamic regexes + optional `ABLAGENT_HYGIENE_EXTRA_TERMS`) |
| Model code | Arbitrary upstream code | No `trust_remote_code` execution in CLI; `skills/serve-gate/` flags `CKPT_REMOTE_CODE` before serving |
| Network | External side effects | Zero network in offline/mock/curvature-self-test/tests; remote reads only in explicit `inspect` and `--executor real` |

## What Ablagent does not provide

- Confidentiality, encryption, or sandboxing of untrusted native dependencies.
- Authenticated release signatures or automated publishing approval.
- Protection against a malicious Python caller modifying local code.
- Legal clearance of third-party model weights, datasets, or outputs.

Run inside a dedicated environment and operator-owned run directory. Never
commit credentials, internal paths, private overlay subnets, or unpublished
weights. Report vulnerabilities privately per [`SECURITY.md`](../SECURITY.md).
