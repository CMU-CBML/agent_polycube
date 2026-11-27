# config

A config describes one route: the model and its sampling, the stages in order, and for each stage the task text,
the files filled into it, the tools offered, their options and the limits.

- `cad.json`: the mechanical-part route (`load_part → partitioner → detect_holes → bridge → gridder → verify`).
- `organic.json`: the organic-shape route (`load_part → orient_up → upright → parts → gridder → verify`).
- `models/`: model settings that replace a route config's model at run time.

The limits are those of the paper's experimental settings: context length, output per response, agent turns
(`max_steps`), and the number of calls of each tool (`per_tool`, and `shared` for tools that share a limit).
Images are sent at most 1,344 px on the longer side (`image_max`).

## Model settings (`models/`)

`python run.py PART.obj --config config/cad.json --model config/models/X.json` uses the file's model instead of
the route config's.

- `local_sglang.json`: Qwen3.8-Flash-Next, as in the route configs.
- `local_sglang_27b.json`: Qwen3.8-27B.
- `hosted_api.json`: a template for a hosted OpenAI-compatible API.

| key | meaning |
|---|---|
| `base_url`, `name` | the endpoint (without `/chat/completions`) and the model name |
| `api_key_env` | optional: the environment variable holding the API key |
| `sampling` | sent as written; `top_k`, `min_p` and `chat_template_kwargs` are SGLang settings |
| `max_tokens_field` | `"max_tokens"` (default) or `"max_completion_tokens"` |
| `send_reasoning` | `true` (default): earlier reasoning stays in the conversation, as in the paper |
| `timeout` | seconds for one call (default 3600) |
| `limits.context_length`, `limits.max_tokens` | the model's own limits; each stage uses the smaller of its own and these |
| `limits.image_token_policy` | how images count against the context: `{"kind": "qwen_vl", ...}` as in the route configs; `{"kind": "pixels", "pixels_per_token": P, "per_image": K}`, i.e. ceil(w·h/P) + K tokens, from the provider's documentation; or `null`, a fixed 16,384 per image |
