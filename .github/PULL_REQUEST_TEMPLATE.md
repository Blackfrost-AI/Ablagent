## Summary

<!-- Describe what this pull request changes and why. -->

## Verification

- [ ] `pytest -q` passes
- [ ] `ruff check src tests scripts benchmarks skills` and `ruff format --check src tests scripts benchmarks skills` pass
- [ ] `python scripts/check_public_hygiene.py` passes (no credentials, local paths, or private operational data)
- [ ] `recipes/` hash-locked snapshots were not edited in place (new packs use new directories)

## Required Contributor License Agreement (CLA) & OWCL-1.0 Consent

**Pull requests cannot be merged without checking all boxes below.**

- [ ] I have read and agree to the [**Blackfrost AI Contributor License Agreement (`CLA.md`)**](../CLA.md) and grant Blackfrost AI a perpetual, irrevocable copyright and patent license to use, modify, redistribute, relicense, and commercialize my contribution.
- [ ] I consent to distributing my contribution under the [**Blackfrost Open-Weight Community License v1.0 (`LICENSE`)**](../LICENSE) (`LicenseRef-Blackfrost-OWCL-1.0`).
- [ ] I confirm this contribution is my original work (or has compatible documented third-party provenance) and does not contain proprietary material from any Excluded Entity without authorization.
