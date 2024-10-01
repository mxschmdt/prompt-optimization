import json
from pathlib import Path
import re

from datasets import Dataset

from evoprompt.models import LLMModel
from evoprompt.utils import get_rng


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
        samples = self.validation_dataset.shuffle(42).select(
            get_rng().choice(len(self.validation_dataset), 5, replace=False)
        )
        prompt = "I gave a friend an instruction and five inputs. The friend read the instruction and wrote an output for every one of the inputs. Here are the input-output pairs:\n"
        raise NotImplementedError(
            "The prompt needs to be adapted for the model taking into account the correct format."
        )
        prompt = self.build_demonstration_prompt(samples, prompt=prompt)
        prompt += "\nThe instruction was "
        system_message = "You are a helpful assistant. Please provide the instruction wrapped within tags <instruction> and </instruction> that belongs to the given input-output pairs."
        input(prompt)

        generated_prompts = []
        while len(generated_prompts) < num_prompts:
            response, _, _, _ = self.evolution_model.create_completion(
                system_message=system_message,
                prompt=prompt,
            )
            input(response)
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
