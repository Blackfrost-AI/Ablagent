---
name: model-serve-recipe
description: Verify, create, and maintain an exact serving recipe before launching or declaring any local or remote LLM endpoint ready, especially for new or day-zero models.
---

# Model Serve Recipe

Use this workflow before serving a model, changing its serving engine, or
declaring S5/HITL ready.

1. Read the exact pinned checkpoint's complete local model card. Check the live
   upstream card and every deployment document it links when the model is new
   or the local card may be stale. Record URLs, revisions, and retrieval time.
2. Extract the publisher's installation constraints, supported engines, exact
   commands, attention implementation, dtype, tensor parallel layout, parser,
   chat-template parameters, multimodal flags, and speculative-decoding
   instructions. Treat generated Hugging Face deployment widgets as candidates
   until a real forward pass succeeds.
3. Inventory the target host before choosing an engine: GPU model and UUIDs,
   driver, CUDA, container image ID or digest, Python, Torch, Transformers,
   serving-engine version, kernels, and occupied GPUs. Reuse the operator's
   pinned image when one is named.
4. Reconcile the model requirements with the image before loading weights.
   Never silently replace the documented engine or add performance flags. Any
   compatibility overlay must be minimal, recorded, and verified against the
   unchanged weight inventory.
5. Preserve the current endpoint while testing on an idle GPU and alternate
   port when capacity allows. Stop a failed probe promptly and release its GPU.
6. Verify a real generation; health and model-list responses are insufficient.
   Measure load time, time to first token, decode tokens per second, completion
   behavior, reasoning/content separation, and at least one short coherence
   answer. Compare these with any publisher or operator expectation.
7. Write `docs/SERVE.md` in the model package. It must contain the exact image
   digest, immutable model/artifact identity, complete launch command, required
   files or overlays with hashes, GPU topology, environment versions, expected
   load time, measured performance, verification requests, shutdown command,
   and known limitations. Update it whenever the command or runtime changes.
8. Do not call an endpoint HITL-ready until the documented recipe reproduces a
   successful forward pass and acceptable performance. If performance is poor,
   report the measured bottleneck and keep the prior endpoint until the tested
   replacement is ready.
