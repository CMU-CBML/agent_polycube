# models

- `openai_compatible.py`: calls an OpenAI-compatible endpoint. `build_request` and `parse_response` hold
  everything that depends on the provider.
- `settings.py`: applies a model settings file (`config/models/*.json`) to a route config.
- `check.py`: `python run.py --check-model`, two small requests to test an endpoint.
- `scripted.py`: a scripted stand-in model for the tests.
