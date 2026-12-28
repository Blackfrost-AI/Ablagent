# Contributing

## Contributor License Agreement (CLA) & Consent (Required)

Every pull request and contribution to **Blackfrost-AI/Ablagent** requires
explicit consent to the [**Blackfrost AI Contributor License Agreement (`CLA.md`)**](CLA.md)
and the [**Blackfrost Open-Weight Community License v1.0 (`LICENSE`)**](LICENSE).

- Check all required CLA & OWCL-1.0 consent checkboxes in
  [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md).
- Contributions grant Blackfrost AI a perpetual, irrevocable copyright and
  patent license to use, redistribute, relicense, and commercialize the
  contribution alongside Ablagent while keeping Ablagent free for the
  open-weight community and excluding commercial closed-source AI labs.
- Contributors with commits merged prior to `2026-12-28` can record retroactive
  relicensing consent as described in [`CLA.md`](CLA.md#prior-contributors-relicensing-consent-for-pre-owcl-commits).
- Do not submit contributions created on behalf of, or containing proprietary
  material from, an Excluded Entity without written authorization.

## Project boundary

Contribute reusable protocol semantics, architecture adapters, codecs, tests, evidence validation, and clean licensed banks. Do not contribute prior model weights, captured directions, model-specific parameters, model generations, run results, private prompts, credentials, operational endpoints, or partner material.

## Development

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/pytest
.venv/bin/ruff check src tests scripts benchmarks skills
.venv/bin/pip-audit
```

Run tests before proposing changes. Add positive and negative tests for each new contract. Do not replace a failing safety/identity assertion with a permissive fallback merely to make a test pass.

## Adapter requirements

An architecture adapter must define explicit graph, site, writer, space, capture, and codec contracts. It must distinguish representation from execution and declare real-checkpoint support separately. Include exact environment provenance, supported operations, unsupported cases, and independent verification.

Unknown semantics must fail closed. Never infer model support from a filename, matching tensor dimensions, suffix match, or a sibling model's recipe. New codec and serving claims require separate qualification.

## Data and licenses

Do not bundle third-party prompt/annotation corpora without a documented redistribution decision. Code licensing does not license datasets. New original synthetic fixtures need an explicit content license and provenance. Private release banks stay outside the repository.

Vendored research material (see `examples/inkling-2-mini-derisked/` and `recipes/`) must be byte-identical to a pinned public source revision, carry a hash-bound provenance manifest (`PROVENANCE.json` or `snapshots.lock.json`) and license scope (`NOTICE`/`NOTICE.md`), and stay excluded from lint/format so provenance is preserved. Never edit an imported snapshot in place — publish corrections as new versioned recipe directories (see `recipes/README.md`). Large assets are fetch-only through explicit, digest-verified helpers — never implicit downloads.

## Security

No arbitrary remote model code, telemetry, implicit downloads, credential handling, or self-approval paths. Treat planner outputs and external artifacts as untrusted. See `SECURITY.md` and `docs/threat-model.md`.
