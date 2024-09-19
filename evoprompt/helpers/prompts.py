import json
from pathlib import Path
import re

from datasets import Dataset

from evoprompt.models import LLMModel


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
    def __init__(self, *args, **kwargs) -> None:
        self.evolution_model: LLMModel = kwargs.get("evolution_model")
        super().__init__(*args, **kwargs)

    # this implements the initial population generation from Zhou et al., 2023: Large Language Models are Human-Level Prompt Engineers
    def generate_prompt(
        self, num_prompts: int, patience: int = 10, allow_duplicates: bool = False
    ) -> str:
        self.validation_dataset: Dataset
        samples = self.validation_dataset._select_contiguous(0, 5)
        prompt = "I gave a friend an instruction and five inputs. The friend read the instruction and wrote an output for every one of the inputs. Here are the input-output pairs:\n"
        for sample in samples:
            prompt += f"\n\n{self._get_prompt_text_for_datum(sample)}\n{self._get_generation_prefix()}{self._get_gold_label_generation_for_datum(sample)}\n"
        prompt += "\nThe instruction was "

        generated_prompts = []
        while len(generated_prompts) < num_prompts:
            response, _, _, _ = self.evolution_model.create_completion(
                system_message=f"You are a helpful assistant. Please provide the instruction wrapped within tags <instruction> and </instruction> that belongs to the given input-output pairs.",
                prompt=prompt,
            )
            matches = re.findall(
                # regex that extracts anything within tags <instruction> and optional </instruction>
                rf"<instruction>(.+?)(?:(?=</instruction>)|$)",
                response,
                flags=re.IGNORECASE,
            )
            if matches:
                prompt = matches[-1].strip()
                if allow_duplicates or prompt not in generated_prompts:
                    generated_prompts.append(matches[-1].strip())
            else:
                if patience == 0:
                    break
                if patience > 0:
                    patience -= 1
        return generated_prompts

    @property
    def base_prompts(self):
        num_prompts = getattr(self, "num_generated_base_prompts", 0)

        return self.generate_prompt(num_prompts)
