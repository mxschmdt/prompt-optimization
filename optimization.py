import json
from itertools import zip_longest
from pathlib import Path
from typing import Any

from models import Llama2, LLMModel, OpenAI
from opt_types import ModelUsage, OptTypeEncoder, Prompt
from task import Task
from utils import log_calls

PARAPHRASE_PROMPT = """You are given an instruction that describes a task. Write a response that paraphrases the instruction. Only output the paraphrased instruction bracketed in <prompt> and </prompt>."""


@log_calls("Paraphrasing prompts")
def paraphrase_prompts(
    model: LLMModel,
    prompt: str,
    n: int,
    unique_prompts: bool = False,
    num_tries: int = 10,
    return_only_unique_prompts: bool = False,
):
    # TODO implement unique paraphrases
    total_usage = ModelUsage()
    paraphrases = []
    for _ in range(n):
        paraphrase, usage = model(
            system_message=PARAPHRASE_PROMPT,
            prompt=prompt,
            prompt_prefix=' Instruction: "',
            prompt_suffix='"',
        )
        total_usage += usage
        if "<prompt>" in paraphrase:
            paraphrase = paraphrase.split("<prompt>")[1].split("</prompt>")[0]
        paraphrases.append(paraphrase)
    if return_only_unique_prompts:
        paraphrases = list(set(paraphrases))
    return paraphrases, usage


class PromptOptimization:
    def __init__(
        self, *, task: Task, evolution_model: LLMModel, evaluation_model: LLMModel
    ) -> None:
        self.task = task
        self.evolution_model = evolution_model
        self.evaluation_model = evaluation_model
        self._init()

    def _init(self):
        # use caching for evaluation
        self.family_tree: dict[str, tuple[str, ...] | None] = {}
        # all_prompts contains a list of Prompt objects that took part in the optimization
        # converting prompts to Prompt object
        self.all_prompts: dict[str, Prompt] = {}

    def reset(self):
        self._init

    def evaluate_prompt(self, prompt: str, parents: tuple[Prompt] | None = None):
        parent_histories = (
            [parent.evaluation_history for parent in parents]
            if parents is not None
            else None
        )
        return self.task.evaluate_validation(prompt, parent_histories)

    def add_prompt(
        self,
        prompt: str,
        parents: tuple[Prompt] | None = None,
        meta: dict | None = None,
    ) -> Prompt:
        score, usage, history = self.evaluate_prompt(prompt, parents)
        prompt_object = Prompt(
            content=prompt,
            score=score,
            meta=meta if meta is not None else {},
            usage=usage,
            evaluation_history=history,
        )

        # keep track of prompt
        self.all_prompts[prompt_object.id] = prompt_object
        self.family_tree[prompt_object.id] = (
            tuple(p.id for p in parents) if parents is not None else None
        )

        return prompt_object

    def add_prompts(
        self,
        prompts: list[str],
        parents: list[tuple[Prompt]] = iter(()),
        metas: list[dict] = iter(()),
    ):
        return [
            self.add_prompt(prompt, _parents, meta)
            for prompt, _parents, meta in zip_longest(prompts, parents, metas)
        ]

    def get_prompt(self, prompt_id: str):
        return self.all_prompts[prompt_id]

    def get_prompts(self, prompt_ids: list[str]):
        return [self.get_prompt(p_id) for p_id in prompt_ids]

    def init_run(
        self, num_initial_prompts: int
    ) -> tuple[list[Prompt], ModelUsage, ModelUsage]:
        # - Initial prompts P0 = {p1, p2, . . . , pN }
        paraphrases, paraphrase_usage = paraphrase_prompts(
            self.evolution_model, self.task.base_prompt, n=num_initial_prompts - 1
        )

        # the initial prompts
        initial_prompts = [self.task.base_prompt] + paraphrases
        initial_prompts = self.add_prompts(
            initial_prompts, metas=[{"gen": 0} for _ in initial_prompts]
        )

        # accumulate usage
        evaluation_usage = ModelUsage()
        for prompt in initial_prompts:
            evaluation_usage += prompt.usage

        return initial_prompts, paraphrase_usage, evaluation_usage


# TODO turn snapshots methods into instance methods of optimizer
def save_snapshot(
    run_directory: Path,
    all_prompts: list[Prompt],
    family_tree: dict[str, tuple[str, str] | None],
    P: list[list[str]],
    T: int,
    N: int,
    task,
    model: Llama2 | OpenAI,
    evaluation_usage: ModelUsage,
    evolution_usage: ModelUsage,
    run_options: dict[str, Any],
):

    with open(run_directory / "snapshot.json", "w") as f:
        json.dump(
            {
                "all_prompts": all_prompts,
                "family_tree": family_tree,
                "P": P,
                "T": T,
                "N": N,
                "task": {
                    "name": task.__class__.__name__,
                    "validation_dataset": task.validation_dataset.info.dataset_name,
                    "test_dataset": task.test_dataset.info.dataset_name,
                    "metric": task.metric_name,
                    "use_grammar": task.use_grammar,
                },
                "model": {"name": model.__class__.__name__},
                "evaluation_usage": evaluation_usage,
                "evolution_usage": evolution_usage,
                "run_options": run_options,
            },
            f,
            indent=4,
            cls=OptTypeEncoder,
        )


def load_snapshot(path: Path):
    import json

    with path.open("r") as f:
        snapshot = json.load(f)
    return (
        snapshot["family_tree"],
        snapshot["P"],
        snapshot["S"],
        snapshot["T"],
        snapshot["N"],
    )
