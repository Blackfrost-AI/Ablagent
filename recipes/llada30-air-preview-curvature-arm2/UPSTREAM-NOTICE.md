# Third-party notices

## Base model

LLaDA3.0-Air-Preview derives from [inclusionAI/Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air), published under the [MIT License](LICENSE). The derivative includes a fine-tuned language backbone, a vision encoder and projector, a position prior and a correction head.

## Accompanying code

The tokenizer, chat template, configuration and model implementation, and multimodal processing files originate from Ling-3.2-Air. Their original copyright and license notices are retained.

The following files carry [Apache License 2.0](LICENSE-APACHE-2.0) notices.

- `configuration_llada3_moe_vl.py`
- `image_processing_llada3_moe_vl.py`
- `modeling_llada3_moe_vl.py`
- `processing_llada3_moe_vl.py`

This release renames the configuration, model, processor and utility modules for `llada3_moe_vl` and updates the chat template header. The video utility uses `FORCE_LLADA3_MOE_VL_VIDEO_READER` for an optional backend override and loads OpenCV only when needed. The model configuration and weight index describe the combined checkpoint.
