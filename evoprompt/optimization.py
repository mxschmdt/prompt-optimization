import json
import logging
import re
import sys
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from difflib import Differ
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from rich.panel import Panel
from rich.rule import Rule
from tabulate import tabulate
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import ScrollableContainer
from textual.widgets import Collapsible, Footer, Label, Static, TextArea
from tqdm import tqdm, trange

import wandb
from evoprompt.cli import argument_parser
from evoprompt.models import ChatMessages, LLMModel
from evoprompt.opt_types import (
    Judgement,
    JudgeResolution,
    ModelUsage,
    OptTypeEncoder,
    Prompt,
    PromptSource,
)
from evoprompt.task import Task
from evoprompt.utils import initialize_run_directory, log_calls

logger = logging.getLogger(__name__)


PARAPHRASE_PROMPT = """You are given an instruction that describes a task. Write a response that paraphrases the instruction. Only output the paraphrased instruction bracketed in <prompt> and </prompt>."""


class ResponseEditor(App):
    BINDINGS = [
        Binding(
            key="ctrl+s",
            action="quit",
            description="Finish Editing & Save Prompt",
        ),
        Binding(key="ctrl+n", action="skip", description="Skip Prompt"),
    ]

    def __init__(
        self,
        *,
        instruction: str,
        recent_turn: ChatMessages,
        response: str,
        history: ChatMessages,
        judge_response: str,
    ):
        self.instruction = instruction
        self.response = response
        self.recent_turn = recent_turn
        self.history = history
        self.judge_response = judge_response
        self.skip = False  # used to mark the prompt as skipped
        super().__init__()

    def compose(self) -> ComposeResult:
        # the layout is as follows:
        # 50% history + input
        # 50% response + judge response
        # 20% judge response if present

        self.text_area = TextArea.code_editor(self.response, soft_wrap=True)

        input_messages = ()
        if self.instruction is not None:
            input_messages += (
                Collapsible(
                    Static(self.instruction),
                    title="Instruction",
                    collapsed=False,
                ),
            )
        if self.history is not None:
            input_messages += tuple(
                Collapsible(
                    Static(message["content"]),
                    title=message["role"],
                    collapsed=True,
                )
                for message in self.history
            )
        if self.recent_turn is not None:
            input_messages += tuple(
                Collapsible(
                    Static(message["content"]),
                    title=message["role"],
                    collapsed=False,
                )
                for message in self.recent_turn
            )
        yield ScrollableContainer(*input_messages)

        if self.judge_response is not None:
            judge_response_container = ScrollableContainer(
                Label(Panel(self.judge_response, title="Judge response")),
            )
            judge_response_container.styles.height = "20vh"
            yield judge_response_container

        response_container = ScrollableContainer(
            Label(Rule(title="Response to edit"), expand=True),
            self.text_area,
        )
        response_container.styles.height = (
            "30vh" if self.judge_response is not None else "50vh"
        )
        yield response_container

        yield Footer()

    async def action_skip(self):
        self.skip = True
        await self.action_quit()

    @property
    def modified_response(self):
        return self.text_area.text


@log_calls("Paraphrasing prompt")
def paraphrase_prompt(
    model: LLMModel,
    prompt: str,
    n: int,
    unique_paraphrases: bool = False,
    consider_for_unique_paraphrases: list[str] = [],
    max_tries: int = 10,
    return_only_unique_paraphrases: bool = False,
) -> tuple[list[str], ModelUsage]:
    """
    Paraphrase the given prompt using an LLM.

    Args:
        model (LLMModel): The language model to use for paraphrasing.
        prompt (str): The prompt to paraphrase.
        n (int): The number of paraphrases to generate.
        unique_paraphrases (bool, optional): Whether to ensure the paraphrases are unique. Defaults to False.
        consider_for_unique_paraphrases (list[str], optional): List of paraphrases to consider for uniqueness. Defaults to [].
        max_tries (int, optional): Maximum number of tries to generate the paraphrases. Defaults to 10.
        return_only_unique_paraphrases (bool, optional): Whether to return only unique paraphrases. Defaults to False.

    Returns:
        tuple[list[str], ModelUsage]: A tuple containing the list of paraphrases and the model usage.
    """
    total_usage = ModelUsage()
    paraphrases = []
    num_tries = 0
    while len(paraphrases) < n:
        if num_tries >= max_tries:
            break
        num_tries += 1
        paraphrase, _, _, usage = model.create_completion(
            system_message=PARAPHRASE_PROMPT,
            prompt=prompt,
            use_randomness=True,
        )
        total_usage += usage
        if "<prompt>" in paraphrase:
            paraphrase = paraphrase.split("<prompt>")[1].split("</prompt>")[0]
        if (
            not unique_paraphrases
            or paraphrase not in (paraphrases + consider_for_unique_paraphrases)
            or max_tries - num_tries == n - len(paraphrases)
        ):
            # add paraphrase only if unique_paraphrases==True and (if not already present or if the attempts run out)
            paraphrases.append(paraphrase)

    assert (
        len(paraphrases) == n
    ), "Requested %d paraphrases, but %d were generated." % (
        n,
        len(paraphrases),
    )

    if return_only_unique_paraphrases:
        paraphrases = list(set(paraphrases))
    return paraphrases, total_usage


@dataclass
class AnnotatedSample:
    input: str
    label: str
    incorrect_label: str


class AnnotationHandler:
    strategy: Literal[None, "simple"]
    max_annotations: int
    # keeps track of the generation of the annotated samples so that we can enforce the chosen strategy
    annotated_samples: dict[int, list[AnnotatedSample]]

    def __init__(
        self,
        *,
        strategy: str,
        max_annotations: int = 5,
    ):
        self.strategy = strategy
        self.max_annotations = max_annotations
        self.annotated_samples = defaultdict(list)

    def __len__(self) -> int:
        return sum(len(samples) for samples in self.annotated_samples.values())

    def check_do_annotation(self, identifier: tuple[int, ...]) -> bool:
        if self.strategy is None:
            # disable annotation
            return False
        if len(self) < self.max_annotations:
            if self.strategy == "simple":
                # for the simple strategy, we do annotations until we reach the limit
                return True
        return False

    def add_annotation(
        self,
        *,
        generation: int,
        prompt: str,
        label: str,
        incorrect_label: str,
    ):
        self.annotated_samples[generation].append(
            AnnotatedSample(prompt, label, incorrect_label)
        )

    def get_annotations(self) -> list[AnnotatedSample]:
        if self.strategy == "simple":
            return [
                sample
                for samples in self.annotated_samples.values()
                for sample in samples
            ]
        raise NotImplementedError(
            f"Annotation strategy {self.strategy} not implemented."
        )


class PromptOptimization:
    total_evaluation_usage: ModelUsage | None = None
    total_evolution_usage: ModelUsage | None = None
    run_directory: Path | None = None
    # P contains the list of prompts at each generation
    P: list[list[Prompt]] | None = None
    # family_tree contains the relation of prompts to its parents
    family_tree: dict[str, tuple[str, ...] | None] | None = None
    # all_prompts contains a list of Prompt objects that took part in the optimization
    all_prompts: dict[str, Prompt] | None = None
    iterations_pbar: Optional[trange] = None

    def __init__(
        self,
        *,
        task: Task,
        evolution_model: LLMModel,
        judge_model: LLMModel | None,
        run_options: dict[str, Any] = {},
    ) -> None:
        self.task = task
        self.evolution_model = evolution_model
        self.judge_model = judge_model
        self.run_options = run_options

        self.judge_action = "none"
        self.use_human_feedback = run_options["use_human_feedback"]

    def evaluate_prompt(
        self, prompt: str, parents: tuple[Prompt] | None = None
    ):
        parent_histories = (
            [parent.evaluation_history for parent in parents]
            if parents is not None
            else None
        )
        return self.task.evaluate_validation(prompt, parent_histories)

    def get_initial_prompts(
        self, num_initial_prompts: int, debug: bool = False
    ):
        # this implements the para_topk algorithm from https://github.com/beeevita/EvoPrompt
        base_prompts, base_prompts_sources = self.task.base_prompts
        if debug:
            base_prompts = base_prompts[:2]

        # evaluate all base prompts
        logger.info("Evaluating base prompts.")
        evaluation_results = [
            self.evaluate_prompt(prompt, None)
            for prompt in tqdm(base_prompts, desc="base prompts", disable=None)
        ]

        # take at most half of the best prompts
        sorted_results = sorted(
            zip(evaluation_results, base_prompts, base_prompts_sources),
            key=lambda x: x[0][0][
                self.task.metric_name_optimize_for
            ],  # sort by score
            reverse=True,  # best first
        )
        sorted_results = sorted_results[: num_initial_prompts // 2]
        _, top_prompts, prompt_sources = zip(*sorted_results)
        initial_population = list(top_prompts)
        prompt_sources = list(prompt_sources)

        # fill up the rest with paraphrases of the top prompts
        promptindex_to_paraphrase = 0
        while len(initial_population) < num_initial_prompts:
            paraphrases, paraphrase_usage = paraphrase_prompt(
                self.evolution_model,
                top_prompts[promptindex_to_paraphrase],
                n=1,
                unique_paraphrases=True,
                consider_for_unique_paraphrases=initial_population,
            )
            self.total_evolution_usage += paraphrase_usage
            initial_population += paraphrases
            prompt_sources.append("paraphrase")
            logger.info(
                "Paraphrased prompt '%s': %s.",
                top_prompts[promptindex_to_paraphrase]
                .replace("\r", "\\r")
                .replace("\n", "\\n"),
                paraphrases,
            )
            promptindex_to_paraphrase += 1
            promptindex_to_paraphrase %= len(top_prompts)

        return initial_population, prompt_sources

    def log_prompt(
        self,
        prompt: Prompt,
        **kwargs,
    ):
        if wandb.run is not None:
            dict_to_log = {
                "prompts": wandb.Html(
                    tabulate(
                        (
                            (
                                prompt.content,
                                prompt.scores,
                                prompt.source,
                                prompt.generation,
                            )
                            for prompt in self.all_prompts.values()
                        ),
                        tablefmt="html",
                        headers=["Prompt", "Score", "Source", "Gen"],
                        showindex=True,
                    )
                ),
                # having different metrics makes it difficult to plot the data, so we just log the score under the metric name and under a generic name
                "validation/score": prompt.scores[
                    self.task.metric_name_optimize_for
                ],
            }
            for metric, score in prompt.scores.items():
                dict_to_log[f"validation/{metric}"] = score

            dict_to_log.update(kwargs)
            wandb.log(dict_to_log)

    def add_prompt(
        self,
        prompt: str,
        parents: tuple[Prompt] | None,
        generation: int,
        update_step: int,
        source: PromptSource,
        judgements: list[Judgement] | None,
    ) -> Prompt:
        scores, usage, history = self.evaluate_prompt(prompt, parents)
        prompt_object = Prompt(
            content=prompt,
            scores=scores,
            generation=generation,
            update_step=update_step,
            source=source,
            judgements=judgements,
            usage=usage,
            evaluation_history=history,
        )
        logger.info(
            "Prompt '%s' scores %s (Metric to optimize for is %s).",
            prompt,
            " - ".join(
                f"{metric}: {score:.2f}" for metric, score in scores.items()
            ),
            self.task.metric_name_optimize_for,
        )

        # keep track of prompt
        self.all_prompts[prompt_object.id] = prompt_object
        self.family_tree[prompt_object.id] = (
            tuple(p.id for p in parents) if parents is not None else None
        )
        self.save_snapshot()

        return prompt_object

    def get_prompt(self, prompt_id: str):
        return self.all_prompts[prompt_id]

    def get_prompts(self, prompt_ids: list[str]):
        return [self.get_prompt(p_id) for p_id in prompt_ids]

    def init_run(
        self, num_initial_prompts: int, num_iterations: int, debug: bool = False
    ):
        # family_tree contains the relation of prompts to its parents
        self.family_tree: dict[str, tuple[str, ...] | None] = {}
        # all_prompts contains a list of Prompt objects that took part in the optimization
        self.all_prompts: dict[str, Prompt] = OrderedDict()
        self.P = []
        self.total_evaluation_usage = ModelUsage()
        self.total_evolution_usage = ModelUsage()
        self.iterations_pbar = trange(
            1, num_iterations + 1, desc="iterations", leave=True, disable=None
        )

        self.run_directory, self.run_name = initialize_run_directory(
            self.evolution_model
        )
        if wandb.run is not None:
            wandb.run.name = self.run_name
        self.save_snapshot()

        # the initial prompts
        initial_prompts, prompt_sources = self.get_initial_prompts(
            num_initial_prompts, debug=debug
        )
        self.P.append([])
        for idx, (prompt, prompt_source) in enumerate(
            zip(initial_prompts, prompt_sources)
        ):
            prompt = self.add_prompt(
                prompt,
                parents=None,
                generation=0,
                update_step=idx,
                source=prompt_source,
                judgements=None,
            )
            self.total_evaluation_usage += prompt.usage
            # - Initial prompts P0 = {p1, p2, . . . , pN }
            self.P[0].append(prompt)

        # log initial population
        for i, prompt in enumerate(self.P[0]):
            self.log_prompt(
                prompt,
                generation=0,
                update_step=i,
                population_size=len(self.P[0]),
            )

        self.save_snapshot()

    def save_snapshot(self):
        with open(self.run_directory / "snapshot.json", "w") as f:
            json.dump(
                {
                    "all_prompts": self.all_prompts,
                    "family_tree": self.family_tree,
                    "P": [
                        [prompt.id for prompt in population]
                        for population in self.P
                    ],
                    "T": self.family_tree,
                    "N": self.iterations_pbar.n,
                    "task": {
                        "name": self.task.__class__.__name__,
                        # "validation_dataset": self.task.validation_dataset.info.dataset_name,
                        # "test_dataset": self.task.test_dataset.info.dataset_name,
                        "metric_optimize_for": self.task.metric_name_optimize_for,
                        "use_grammar": self.task.use_grammar,
                    },
                    "model": {"name": self.evolution_model.__class__.__name__},
                    "evaluation_usage": self.total_evaluation_usage,
                    "evolution_usage": self.total_evolution_usage,
                    "run_options": self.run_options,
                },
                f,
                indent=4,
                cls=OptTypeEncoder,
            )

    def judge_response(
        self,
        instruction: str,
        response: str,
        history: ChatMessages | None,
    ) -> tuple[str | None, Judgement]:
        # TODO potentially move to separate class wrapping the judge model and related functionality
        if self.judge_model is None:
            return None, Judgement.NONE

        # judge the actual response

        # concatenate all user and assistant messages to provide context
        # if there is no history, only show instruction and response
        if history:
            history_str = "\n".join(
                message["content"]
                for message in history
                if message["role"] in ["user", "assistant"]
            )
            prompt = f"Context:\n{history_str}\n\nInstruction:\n{instruction}\n\nResponse:\n{response}"
            system_message = (
                "You are acting as a judge. Please read the context, the instruction and the response "
                "and decide if the response follows the instruction. "
                "If it does, answer 'good'. If it does not, answer 'bad'. "
                "Wrap the answer with tags <judgement> and </judgement>. "
                "Please also add an explanation for your judgement."
            )
        else:
            prompt = f"Instruction:\n{instruction}\n\nResponse:\n{response}"
            system_message = (
                "You are acting as a judge. Please read the instruction and the response "
                "and decide if the response follows the instruction. "
                "If it does, answer 'good'. If it does not, answer 'bad'. "
                "Wrap the answer with tags <judgement> and </judgement>. "
                "Please also add an explanation for your judgement."
            )

        judge_response, _, _, usage = self.judge_model.create_completion(
            system_message=system_message,
            prompt=prompt,
        )
        matches = re.findall(
            # regex that matches `good` and `bad` between <judgement> and </judgement> where additional characters can be present, e.g., whitespace
            r"<judgement>.*(good|bad).*</judgement>",
            judge_response,
            flags=(re.IGNORECASE),
        )

        # parse the judgement response
        judgement = Judgement(matches[0].lower()) if matches else Judgement.FAIL
        logger.info(
            f"{self.judge_model.__class__.__name__} judged the response as {judgement.value}"
        )

        return judge_response, judgement

    def resolve_bad_response(
        self,
        *,
        instruction: str,
        response: str,
        history: ChatMessages | None,
        recent_turn: ChatMessages,
        judge_response: str,
        fn_check_for_annotation: Callable[[], bool],
    ) -> JudgeResolution:
        # TODO add statistics
        action = self.judge_action
        if action == "correct" and not self.use_human_feedback:
            # Requested human feedback for judge action but human feedback is not used
            action = "none"
            logger.info(
                "Requested human feedback for judge action but human feedback is not used. Falling back to 'none'."
            )
        match action:
            case "none":
                # do nothing, e.g., to register bad responses for later analysis
                return JudgeResolution(
                    response=response,
                    original_response=response,
                    corrected=False,
                    skip=False,
                )
            case "skip":
                # skip samples judged as bad
                logger.info(f"Prompt judged as bad, skipping.")
                return JudgeResolution(
                    response=None,
                    original_response=response,
                    corrected=False,
                    skip=True,
                )
            case "correct":
                assert (
                    fn_check_for_annotation is not None
                ), "Annotation Check Function required."
                if not fn_check_for_annotation():
                    logger.info(
                        f"Asked for correction, but annotation limit reached. Will not ask for correction."
                    )
                    return JudgeResolution(
                        response=response,
                        original_response=response,
                        corrected=False,
                        skip=False,
                    )
                # let user skip or correct the response in an interactive way
                logger.info(f"Prompt judged as bad, letting user take action.")
                user_response, skip = self.ask_user_correct_response(
                    instruction=instruction,
                    response=response,
                    history=history,
                    recent_turn=recent_turn,
                    judge_response=judge_response,
                )

                return JudgeResolution(
                    original_response=response,
                    response=user_response if not skip else None,
                    corrected=not skip,
                    skip=skip,
                )
            case _:
                raise ValueError(f"Invalid judge action: {self.judge_action}")

    def ask_user_correct_response(
        self, *, instruction, response, history, recent_turn, judge_response
    ) -> tuple[str, bool]:
        editor = ResponseEditor(
            instruction=instruction,
            response=response,
            recent_turn=recent_turn,
            history=history if history is not None else None,
            judge_response=judge_response,
        )
        editor.run()

        if editor.skip:
            logger.info("User skipped prompt.")
        else:
            delta = Differ().compare(
                response.splitlines(),
                editor.modified_response.splitlines(),
            )
            delta = [
                line
                for line in delta
                if line.startswith("+") or line.startswith("-")
            ]
            logger.info(
                "User corrected prompt (delta):%s",
                ("\n" + "\n".join(delta)) if delta else " No changes",
                # "User corrected prompt:\n'%s'\n -> \n'%s'",
                # response,
                # user_response,
            )

        return editor.modified_response, editor.skip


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


argument_group = argument_parser.add_argument_group("Optimization arguments")
argument_group.add_argument(
    "--evaluation-engine",
    type=str,
    choices=LLMModel.registered_models.keys(),
    required=False,
)
argument_group.add_argument(
    "--evolution-engine",
    type=str,
    choices=LLMModel.registered_models.keys(),
    default="llama",
)
argument_group.add_argument(
    "--judge-engine",
    type=str,
    default="none",
    choices=["none"] + list(LLMModel.registered_models.keys()),
)
argument_parser.add_argument(
    "--judge-action",
    type=str,
    choices=["skip", "correct", "none"],
    default="none",
    help="The action to take when a prompt is judged as bad (correct implies --use-human-feedback).",
)
argument_parser.add_argument(
    "--use-human-feedback",
    action="store_true",
    help="Whether to use human feedback for the evolution.",
)
argument_parser.add_argument(
    "--annotation-strategy",
    type=str,
    choices=["simple"],
    default="simple",
    help="The strategy to use for annotations.",
)
argument_parser.add_argument(
    "--max-annotations",
    type=int,
    default=5,
    help="The maximum number of annotations to collect.",
)
