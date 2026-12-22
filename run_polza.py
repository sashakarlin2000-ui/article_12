import os
import run_real_experiment as experiment
from llm_predictor import OpenAIChatProvider

class PolzaProvider(OpenAIChatProvider):
    def __init__(self, model_name):
        super().__init__(
            model_name=model_name,
            api_key_env="POLZA_API_KEY",
            base_url="https://polza.ai/api/v1",
            max_tokens=2048
        )

    def name(self):
        return f"polza:{self.model_name}"

original_build = experiment.build_provider

def build_provider(name, token_budget=None):
    if name.startswith("polza:"):
        return PolzaProvider(name.split(":", 1)[1])
    return original_build(name, token_budget=token_budget)

experiment.build_provider = build_provider

if __name__ == "__main__":
    if not os.getenv("POLZA_API_KEY"):
        raise SystemExit("POLZA_API_KEY not found in .env")
    experiment.main()
