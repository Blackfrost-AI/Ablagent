---
description: Run the offline synthetic derisk pipeline and curvature self-test (no network, no torch)
---

Run the fully offline synthetic checks and pipeline, then summarize the evidence:

```bash
ablagent curvature-self-test
ablagent run --pack derisk
```

Then run `ablagent status <run_dir>` on the printed run directory. Report
curvature/codec self-test status, completed stages, and the release state
(`not_eligible`). This path never touches the network.
