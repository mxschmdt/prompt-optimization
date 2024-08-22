import json
from pathlib import Path


class BasePromptsFromJsonMixin:
    @staticmethod
    def _load_json_file(path: str):
        with Path(path).open() as json_file:
            return json.load(json_file)

    @property
    def base_prompts(self):
        if not hasattr(self, "base_prompts_files"):
            raise Exception(
                f"Class {self.__class__} does not exhibit attribute `base_prompts_files` which is needed for `BasePromptsFromJsonMixin`."
            )
        base_prompts = []
        for prompt_file in self.base_prompts_files:
            base_prompts += self._load_json_file(prompt_file)
        return base_prompts


class BasePromptsFromGeneration:
    pass
