# agents

- `base.py`: the tool-calling loop every agent runs. Each turn is one model response, which may request several
  tool calls; the loop runs them, returns their results and images, and enforces the limits on agent turns,
  context length, output length and tool calls.
- `role.py`: a role assembles its task text from recorded files, runs the loop and records the answer.
- `partitioner.py`, `gridder.py`: the two roles that use tools.
- `orienter.py`: `Tilter` (up direction) and `Orienter` (rotation about the vertical axis), one response each.
- `token_budget.py`: the input estimate that sets each response's output limit.

## Output limit per response

Each response may use `min(max_tokens, context_length - occupied)` tokens. `occupied` is the server's count of
the previous prompt and response plus an estimate of what was added since (tool results and images). Images are
counted by the stage's `image_token_policy`: `qwen_vl` follows the Qwen-VL processor's patch grid for each image
as sent, `pixels` uses ceil(w·h / pixels_per_token) + per_image, and without a policy each image reserves 16,384
tokens. When no room is left, the attempt ends as `context_full`.
