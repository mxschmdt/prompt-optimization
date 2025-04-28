import logging
import random
import re
import sys
from abc import ABCMeta, abstractmethod
from collections import defaultdict, namedtuple
from collections.abc import Iterable
from functools import partial
from typing import Any, Callable

import weave
from tqdm import trange

import wandb
from evoprompt.evolution.template_de import (
    DE_DEMONSTRATION_DATA_CLS,
    DE_DEMONSTRATION_DATA_SIM,
    DE_PROMPT,
)
from evoprompt.evolution.template_de_cot import (
    DE_COT_DEMONSTRATION_DATA_CLS,
    DE_COT_HF1_DEMONSTRATION_DATA_CLS,
    DE_COT_HF2_DEMONSTRATION_DATA_CLS,
    DE_COT_DEMONSTRATION_DATA_SIM,
    DE_COT_HF1_DEMONSTRATION_DATA_SIM,
    DE_COT_HF2_DEMONSTRATION_DATA_SIM,
    DE_COT_PROMPTS,
    DE_COT_HF1_PROMPTS,
    DE_COT_HF2_PROMPTS,
)
from evoprompt.evolution.template_ga import (
    GA_DEMONSTRATION_DATA_CLS,
    GA_DEMONSTRATION_DATA_SIM,
    GA_PROMPT,
)
from evoprompt.evolution.template_ga_cot import (
    GA_COT_DEMONSTRATION_DATA_CLS,
    GA_COT_HF1_DEMONSTRATION_DATA_CLS,
    GA_COT_DEMONSTRATION_DATA_SIM,
    GA_COT_HF1_DEMONSTRATION_DATA_SIM,
    GA_COT_PROMPTS,
    GA_COT_HF1_PROMPTS,
)
from evoprompt.models import ChatMessages, LLMModel
from evoprompt.opt_types import JudgeResolution, ModelUsage, Prompt
from evoprompt.optimization import (
    AnnotationHandler,
    Judgement,
    PromptOptimization,
)
from evoprompt.task import Task
from evoprompt.task.question_answering import (
    BinaryQuestionAnswering,
    ExtractiveQuestionAnswering,
)
from evoprompt.task.simplification import Simplification
from evoprompt.task.summarization import Summarization
from evoprompt.task.text_classification import TextClassification
from evoprompt.utils import get_rng, log_calls

logger = logging.getLogger(__name__)


SYSTEM_MESSAGE = "Please carefully follow the instruction step-by-step."


class EvolutionAnnotationHandler:
    def __init__(
        self,
        *,
        strategy: str,
        max_annotations: int = 5,
        max_annotations_per_generation: int = None,
    ):
        # TODO: we could also distribute the max_annotations over the different evolution steps
        # We have one annotation handler per evolution step
        self.annotation_handlers: dict[int, AnnotationHandler] = defaultdict(
            partial(
                AnnotationHandler,
                strategy=strategy,
                max_annotations=max_annotations,
            )
        )
        self.strategy = strategy
        self.max_annotations = max_annotations
        self.max_annotations_per_generation = max_annotations_per_generation

    def __len__(self):
        return sum(len(handler) for handler in self.annotation_handlers.values())

    def check_annotations_possible(self):
        return len(self) < self.max_annotations

    def check_do_annotation(
        self, generation: int  # , update_step: int, evolution_step: int
    ):
        if self.strategy is None:
            # disable annotation
            return False
        if self.strategy == "simple":
            # for the simple strategy, we do annotations until we reach the limit, and optionally limit the number of annotations per evolution
            if self.check_annotations_possible():
                if self.max_annotations_per_generation is None or (
                    len(self.get_annotations_for_generation(generation))
                    < self.max_annotations_per_generation
                ):
                    return True
        return False

    def add_annotation(
        self,
        generation: int,
        update_step: int,
        evolution_step: int,
        prompt: str,
        label: str,
        incorrect_label: str,
    ):
        self.annotation_handlers[evolution_step].add_annotation(
            generation=generation,
            prompt=prompt,
            label=label,
            incorrect_label=incorrect_label,
        )
        logger.info(
            "Annotated sample (%d remaining): '%s' -> '%s' (incorrect: '%s')",
            self.max_annotations - len(self),
            prompt,
            label,
            incorrect_label,
        )

    def get_annotations(self, evolution_step: int):
        if self.strategy == "simple":
            return self.annotation_handlers[evolution_step].get_annotations()
        raise NotImplementedError(f"Strategy '{self.strategy}' is not implemented.")

    def get_annotations_for_generation(self, generation: int):
        return [
            sample
            for handler in self.annotation_handlers.values()
            for sample in handler.annotated_samples[generation]
        ]


EvolutionStepData = namedtuple(
    "EvolutionStepData",
    ["instruction", "prompt", "demonstration_data", "recent_turn", "response"],
)


class EvolutionAlgorithm(PromptOptimization, metaclass=ABCMeta):
    shorthand: str

    """The super class for all evolution algorithms containing shared parameters."""

    def __init__(
        self,
        population_size: int,
        *,
        task: Task,
        evolution_model: LLMModel,
        judge_model: LLMModel | None,
        run_options: dict[str, Any] = {},
    ) -> None:
        super().__init__(
            task=task,
            evolution_model=evolution_model,
            judge_model=judge_model,
            run_options=run_options,
        )
        self.evolution_demo_source = run_options["evolution_demo_source"]
        self.max_generation_tries = run_options["max_generation_tries"]
        self.population_size = population_size
        self.annotation_handler = EvolutionAnnotationHandler(
            strategy=run_options["annotation_strategy"],
            max_annotations=run_options["max_annotations"],
            max_annotations_per_generation=run_options[
                "max_annotations_per_generation"
            ],
        )
        self.steps_skip_judge: set[int] = {}  # set of evolution steps to skip judging

        # Week keep track of evolution step (indexed by generation, update step and evolution step) inputs and outputs
        self.evolution_step_data: dict[int, dict[int, list[EvolutionStepData]]] = (
            defaultdict(dict)
        )

    @log_calls("Performing selection")
    def select(self, prompts: list[Prompt]):
        # In GA, two parent solutions are normally selected based on the roulette wheel
        # selection method according to the fitness value (Lipowski & Lipowska, 2012).
        # Similar to this, we utilize the roulette wheel selection method to select
        # two parent prompts in the current population according to the scores evaluated
        # on development sets. Specifically, let si denote the performance score on the
        # development set of the i-th prompt in the population, which contains a total
        # of N prompts. The probability of selecting the i-th prompt as a parent can be expressed as
        # pi = si / Σj=1->N sj.
        # add small value to avoid zero chance of selection for some prompts
        scores = [
            prompt.scores[self.task.metric_name_optimize_for] + 1e-6
            for prompt in prompts
        ]
        selection_probabilities = [score / sum(scores) for score in scores]
        return get_rng().choice(
            prompts, size=2, replace=False, p=selection_probabilities
        )

    def evolve(
        self,
        prompt_1: str,
        prompt_2: str,
        *,
        prompts_current_evolution: list[Prompt],
        current_iteration: int,
        current_generation: int,
    ) -> tuple[str, list[Judgement], int, ModelUsage]:
        return self._evolve(
            prompt_1=prompt_1,
            prompt_2=prompt_2,
            update_step=current_iteration,
            generation=current_generation,
        )

    def _evolve(self, generation: int, update_step: int, **prompt_format_kwargs):
        # list of evolution steps
        evolutions_steps = []
        # list (turns) of list (demonstrations)
        template_demo = []
        judgements: list[Judgement] = []
        usage: ModelUsage = ModelUsage()
        evolution_judgements = []
        num_user_interactions = 0
        prompt_templates = list(self._prompt_template)
        # Initialize data for evolution steps; this will also clear the data from previous runs
        self.evolution_step_data[generation][update_step] = []
        for idx, (prompt, demo_messages) in enumerate(prompt_templates, start=1):
            if demo_messages is not None:
                template_demo.extend(demo_messages)

            messages_demos = []
            if "static" in self.evolution_demo_source:
                messages_demos += self.condense_messages(template_demo)
            if "interactive" in self.evolution_demo_source:
                messages_demos += self.evolution_model.build_demonstration_data(
                    [
                        (annotated_sample.input, annotated_sample.label)
                        for annotated_sample in self.annotation_handler.get_annotations(
                            evolution_step=idx
                        )
                    ]
                )

            filled_prompt = prompt.format(**prompt_format_kwargs)
            evolutions_steps.append(
                self.evolution_model._get_user_message(filled_prompt)
            )
            # TODO Shall we still use only a single turn containing all messages if we do not use demonstrations for evolution?
            prompt = self.condense_messages(evolutions_steps, return_str=True)
            (
                resolution,
                judgement,
                recent_turn,
                all_judgements,
                num_step_user_interactions,
                usage,
            ) = self._evolve_step(
                prompt,
                messages_demos,
                generation,
                update_step,
                idx,
                judge_history=evolutions_steps[:-1],
            )
            response = resolution.response

            # Store model inputs and outputs for logging and user interaction
            self.evolution_step_data[generation][update_step].append(
                EvolutionStepData(
                    instruction=SYSTEM_MESSAGE,
                    prompt=prompt,
                    demonstration_data=messages_demos,
                    recent_turn=recent_turn,
                    response=response,
                )
            )

            logger.debug(
                "Performed evolution step %d:\n\tInputs: %s\n\tResponse: %s\n\tJudgeResolution: %s",
                idx,
                messages_demos + recent_turn,
                response,
                resolution,
            )

            num_user_interactions += num_step_user_interactions
            evolution_judgements += all_judgements

            judgements.append(judgement)
            if resolution.skip:
                assert response is None, "Response should be None if skipped."
                break

            evolutions_steps.append(
                self.evolution_model._get_assistant_message(response)
            )

        self.log_evolution(
            generation=generation,
            update_step=update_step,
            total_update_step=generation * self.population_size + update_step,
            num_bad_judgements=evolution_judgements.count(Judgement.BAD),
            num_failed_judgements=evolution_judgements.count(Judgement.FAIL),
            num_good_judgements=evolution_judgements.count(Judgement.GOOD),
            final_evolution_step=idx,
            num_model_calls=len(evolution_judgements),
            num_user_interactions=num_user_interactions,
        )

        evolved_prompt = self.parse_response(response)

        if evolved_prompt is None:
            logger.info(f"Could not extract prompt from response '{response}'.")

        return evolved_prompt, judgements, num_user_interactions, usage

    @property
    @abstractmethod
    def _prompt_template(self):
        pass

    def condense_messages(
        self, messages: list[ChatMessages], return_str: bool = False
    ) -> list[dict] | str:
        if not messages:
            if return_str:
                return ""
            return []

        if messages[-1]["role"] == "assistant":
            assistant_turn = messages[-1]
            messages = messages[:-1]
        else:
            assistant_turn = None

        user_turn = "\n\n".join(message["content"] for message in messages)
        if return_str:
            assert (
                assistant_turn is None
            ), "Cannot return string if most recent turn is from assistant."
            return user_turn

        messages = [self.evolution_model._get_user_message(user_turn)]
        if assistant_turn is not None:
            messages.append(assistant_turn)
        return messages

    def _evolve_step(
        self,
        prompt: str,
        demo_messages: list[ChatMessages],
        generation: int,
        update_step: int,
        evolution_step: int,
        judge_history=None,
    ):
        # TODO allow to decide on randomness depending on evolution step
        resolution, judgement, recent_turn, usage, all_judgements = (
            self._get_model_response(
                prompt,
                demo_messages,
                judge_history=judge_history,
                fn_check_for_annotation=partial(
                    self.annotation_handler.check_do_annotation,
                    generation=generation,
                ),
                disable_judge=evolution_step in self.steps_skip_judge,
            )
        )

        # If the response was modified, we add an annotation using the corrected response as the label
        # TODO move to resolve_bad_response in _get_model_response (using callback)?
        if resolution.corrected:
            assert (
                resolution.response is not None
            ), "Response should not be None if corrected."
            self.annotation_handler.add_annotation(
                generation=generation,
                update_step=update_step,
                evolution_step=evolution_step,
                prompt=prompt,
                label=resolution.response,
                incorrect_label=resolution.original_response,
            )
            user_interaction = True
        else:
            user_interaction = False

        self.log_evolution_step(
            generation=generation,
            evolution_step=evolution_step,
            did_succeed=judgement in (Judgement.GOOD, Judgement.NONE),
            num_bad_judgements=all_judgements.count(Judgement.BAD),
            num_failed_judgements=all_judgements.count(Judgement.FAIL),
            num_model_calls=len(all_judgements),
            num_user_interactions=int(user_interaction),
        )

        return (
            resolution,
            judgement,
            recent_turn,
            all_judgements,
            int(user_interaction),
            usage,
        )

    def build_demonstration_prompt(
        self,
        demonstration_samples: Iterable[tuple[str, str]],
        instruction: str = None,
    ) -> ChatMessages:
        return self.evolution_model.build_demonstration_data(
            demonstration_samples,
            instruction=instruction,
        )

    def parse_response(
        self,
        response: str | None,
        start_token: str = "<prompt>",
        end_token: str = "</prompt>",
        allow_missing_end_token: bool = True,
    ):
        if response is None:
            return None

        # TODO another option would be to select the first match that is not equal to " and " (which is part of the instruction and usually repeated in the response)
        matches = re.findall(
            # regex that matches any characters between last pair of `start_token` and `end_token`, and optionally allow missing `end_token`
            rf"{start_token}(?!.*{start_token})(?:(.*){end_token}{'|(.*)' if allow_missing_end_token else ''})",
            response,
            flags=(re.IGNORECASE | re.DOTALL),
        )
        if matches and any(matches[0]):
            # there is always only a single match, and one group should be non-empty
            if matches[0][0]:
                evolved_prompt = matches[0][0]
            else:
                assert matches[0][1]
                evolved_prompt = matches[0][1]

        else:
            # could not extract prompt -> no new prompt
            evolved_prompt = None
        return evolved_prompt

    @abstractmethod
    def update(self, *args, **kwargs):
        pass

    def log_iteration(
        self,
        iteration: int,
        *,
        prompts: list[Prompt],
        num_failed_automatic_evolutions: int,
        iteration_try_for_generation: int,
        num_user_interactions: int,
    ):
        if wandb.run is not None:
            # Log best and average prompt scores using metric_name_optimize_for
            scores = [p.scores[self.task.metric_name_optimize_for] for p in prompts]
            best_prompt = max(scores)
            prompt_score_avg = sum(scores) / len(prompts)
            wandb.log(
                {
                    "validation/best_prompt": best_prompt,
                    "validation/avg_prompt": prompt_score_avg,
                    "iteration": iteration,
                    "generation": iteration,
                    "num_failed_automatic_evolutions": num_failed_automatic_evolutions,
                    "iteration_try_for_generation": iteration_try_for_generation,
                    "num_user_interactions": num_user_interactions,
                },
            )

    def log_test_performance(self, test_performance: dict):
        if wandb.run is not None:
            dict_to_log = {
                f"test/{metric}": value for metric, value in test_performance.items()
            }
            dict_to_log["test/score"] = test_performance[
                self.task.metric_name_optimize_for
            ]
            wandb.log(dict_to_log)

    def log_model_usage(
        self, *, evaluation_usage: ModelUsage, evolution_usage: ModelUsage
    ):
        if wandb.run is not None:
            wandb.log(
                {
                    "usage/evaluation/prompt_tokens": evaluation_usage.prompt_tokens,
                    "usage/evaluation/completion_tokens": evaluation_usage.completion_tokens,
                    "usage/evaluation/total_tokens": evaluation_usage.total_tokens,
                    "usage/evolution/prompt_tokens": evolution_usage.prompt_tokens,
                    "usage/evolution/completion_tokens": evolution_usage.completion_tokens,
                    "usage/evolution/total_tokens": evolution_usage.total_tokens,
                    "usage/total": evaluation_usage.total_tokens
                    + evolution_usage.total_tokens,
                }
            )

    def log_evolution(
        self,
        *,
        generation: int,
        update_step: int,
        total_update_step: int,
        num_bad_judgements: int,
        num_failed_judgements: int,
        num_good_judgements: int,
        final_evolution_step: int,
        num_model_calls: int,
        num_user_interactions: int,
    ):
        if wandb.run is not None:
            wandb.log(
                {
                    "generation": generation,
                    "update_step": update_step,
                    "total_update_step": total_update_step,
                    "final_evolution_step": final_evolution_step,
                    "num_model_calls": num_model_calls,
                    "num_bad_judgements": num_bad_judgements,
                    "num_failed_judgements": num_failed_judgements,
                    "num_good_judgements": num_good_judgements,
                    "num_user_interactions": num_user_interactions,
                }
            )

    def log_evolution_step(
        self,
        *,
        generation: int,
        evolution_step: int,
        did_succeed: bool,
        num_bad_judgements: int,
        num_failed_judgements: int,
        num_model_calls: int,
        num_user_interactions: int,
    ):
        if wandb.run is not None:
            wandb.log(
                {
                    "generation": generation,
                    "evolution_step": evolution_step,
                    "evolution_step_did_succeed": did_succeed,
                    "evolution_step_num_bad_judgements": num_bad_judgements,
                    "evolution_step_num_failed_judgements": num_failed_judgements,
                    "evolution_step_num_model_calls": num_model_calls,
                    "evolution_step_num_user_interactions": num_user_interactions,
                }
            )

    # also logs generation, update_step and total_update_step for a prompt
    def log_prompt(
        self,
        prompt: Prompt,
        *,
        generation: int,
        update_step: int,
        population_size: int,
    ):
        super().log_prompt(
            prompt,
            generation=generation,
            update_step=update_step,
            total_update_step=generation * population_size + update_step,
        )

    @weave.op()
    def run(self, num_iterations: int, debug: bool = False) -> None:
        # debug mode for quick run
        if debug:
            self.population_size = 3
            num_iterations = 2

        self.init_run(self.population_size, num_iterations, debug=debug)
        # log metrics to wandb
        self.log_iteration(
            0,
            prompts=self.P[0],
            num_failed_automatic_evolutions=0,
            iteration_try_for_generation=0,
            num_user_interactions=0,
        )

        # TODO allow setting this parameter via run_options & command line
        patience_human_feedback = 2
        # save whether we use human feedback for the whole run
        use_human_feedback = self.use_human_feedback

        with weave.attributes({"run_name": self.run_name}):

            # Algorithm 1 Discrete prompt optimization: EVOPROMPT
            # Line 2:
            for t in self.iterations_pbar:
                # Line 3: Selection: select a certain number of prompts from current population as parent prompts
                # pr1,...,prk ∼ Pt−1
                # if the iteration does not improve over the previous generation, we rerun the iteration with human feedback
                # TODO: what to do if the iteration does not improve over the previous generation even with human feedback?
                # this design allows us to introduce a `max_human_feedback_iterations` parameter if needed

                # Disable human feedback at the beginning of an iteration
                self.use_human_feedback = False
                iteration_try_for_generation = 0
                iteration_num_user_interactions = 0
                while (
                    use_human_feedback
                    and self.annotation_handler.check_do_annotation(generation=t)
                    and iteration_try_for_generation < patience_human_feedback + 1
                ) or iteration_try_for_generation == 0:
                    logger.info(
                        "Starting generation %d (try %d).",
                        t,
                        iteration_try_for_generation,
                    )
                    # Use human feedback only for the last iteration
                    if use_human_feedback and (
                        patience_human_feedback == iteration_try_for_generation
                    ):
                        self.use_human_feedback = True

                        # If judge is not used, then we ask the human immediately to correct the worst n prompts
                        if self.judge_model is None:
                            if self.annotation_handler.check_do_annotation(
                                generation=t
                            ):
                                # Ask the user to correct the worst prompts
                                logger.info(
                                    "Getting human feedback on worst prompts for generation %d (try %d).",
                                    t,
                                    iteration_try_for_generation,
                                )
                                new_population, num_user_interactions = (
                                    # Use recent evolutions from the current generation
                                    self._evolve_with_human_feedback(
                                        evolutions=new_evolutions
                                    )
                                )
                                # Log metrics to wandb
                                self.log_iteration(
                                    t,
                                    prompts=new_population,
                                    num_failed_automatic_evolutions=num_failed_automatic_evolutions,
                                    iteration_try_for_generation=iteration_try_for_generation,
                                    num_user_interactions=iteration_num_user_interactions
                                    + num_user_interactions,
                                )

                                # End current generation after asking the user to correct the worst prompts
                                break
                        else:
                            logger.info(
                                "Re-running generation %d (try %d) with human feedback.",
                                t,
                                iteration_try_for_generation,
                            )

                    prompts_current_evolution = self.P[t - 1]

                    new_evolutions = []
                    num_failed_automatic_evolutions = 0
                    for i in trange(
                        self.population_size,
                        desc="updates",
                        leave=False,
                        disable=None,
                    ):
                        # for both GA and DE we start with two parent prompts
                        pr1, pr2 = self.select(self.P[t - 1])

                        # Line 4: Evolution: generate a new prompt based on the selected parent prompts by leveraging LLM to perform evolutionary operation
                        # p′i ←Evo(pr1,...,prk)
                        (
                            evolved_prompt,
                            judgements,
                            num_user_interactions,
                            evolution_usage,
                        ) = self.evolve(
                            pr1,
                            pr2,
                            prompts_current_evolution=prompts_current_evolution,
                            current_iteration=i,
                            current_generation=t,
                        )
                        self.total_evolution_usage += evolution_usage
                        iteration_num_user_interactions += num_user_interactions

                        automatic_prompt_evolution_failed = bool(
                            {Judgement.BAD, Judgement.FAIL} & set(judgements)
                        )
                        if automatic_prompt_evolution_failed:
                            num_failed_automatic_evolutions += 1
                        # If a prompt is None, it means that the prompt was skipped
                        if evolved_prompt is not None:
                            prompt_source = (
                                "corrected"  # could also mean that user skipped the prompt
                                if automatic_prompt_evolution_failed
                                else "evolution"
                            )

                            evolved_prompt = self.add_prompt(
                                evolved_prompt,
                                parents=(pr1, pr2),
                                generation=t,
                                update_step=i,
                                source=prompt_source,
                                judgements=judgements,
                            )
                            self.total_evaluation_usage += evolved_prompt.usage
                            self.log_prompt(
                                evolved_prompt,
                                generation=t,
                                update_step=i,
                                population_size=self.population_size,
                            )

                            new_evolutions.append(evolved_prompt)
                        else:
                            new_evolutions.append(None)
                        self.save_snapshot()
                    # Line 6: Update based on the evaluation scores
                    # Pt ← {Pt−1, p′i} and St ← {St−1, s′i}
                    new_population = self.update(
                        new_evolutions=new_evolutions,
                        prompts_current_evolution=prompts_current_evolution,
                    )

                    best_score_fn = lambda population: max(
                        prompt.scores[self.task.metric_name_optimize_for]
                        for prompt in population
                    )
                    best_score = best_score_fn(new_population)
                    iteration_has_improved = best_score > best_score_fn(
                        prompts_current_evolution
                    )
                    if iteration_has_improved:
                        logger.info(
                            "Generation %d improved over previous generation after %d tries.",
                            t,
                            iteration_try_for_generation + 1,
                        )
                        break

                    # log metrics to wandb
                    self.log_iteration(
                        t,
                        prompts=new_population,
                        num_failed_automatic_evolutions=num_failed_automatic_evolutions,
                        iteration_try_for_generation=iteration_try_for_generation,
                        num_user_interactions=iteration_num_user_interactions,
                    )
                    iteration_try_for_generation += 1

                    logger.info(
                        "Generation %d did not improve over previous generation for %d consecutive %s.",
                        t,
                        iteration_try_for_generation,
                        "try" if iteration_try_for_generation == 1 else "tries",
                    )

                # store new generation
                self.P.append(new_population)
                self.save_snapshot()

            self.save_snapshot()
            # Line 8: Return the best prompt, p∗, among the final population PT:
            # p∗ ← argmaxp∈PT f(p, D)
            p = max(
                self.P[-1],
                key=lambda prompt: self.all_prompts[prompt.id].scores[
                    self.task.metric_name_optimize_for
                ],
            )
            logger.info(
                "Best prompt with score %s: %s (Optimized for metric: %s - Source: %s - Gen: %d)",
                " - ".join(
                    f"{metric}: {value:.4f}" for metric, value in p.scores.items()
                ),
                p,
                self.task.metric_name_optimize_for,
                p.source,
                p.generation,
            )

            # We pick the prompt with the highest score on the development set and report its score on the testset.
            test_performance, _, _ = self.task.evaluate_test(p.content)

            self.log_test_performance(test_performance)
            self.log_model_usage(
                evaluation_usage=self.total_evaluation_usage,
                evolution_usage=self.total_evolution_usage,
            )

            logger.info(
                "Best prompt on test set: %s (Optimized for %s)",
                " - ".join(
                    [
                        f"{metric}: {value:.4f}"
                        for metric, value in test_performance.items()
                    ]
                ),
                self.task.metric_name_optimize_for,
            )
            logger.info(
                "Usage (evolution model / evaluation model / total): %s / %s / %s",
                self.total_evolution_usage,
                self.total_evaluation_usage,
                self.total_evolution_usage + self.total_evaluation_usage,
            )

        return self.total_evolution_usage, self.total_evaluation_usage

    def _evolve_with_human_feedback(
        self,
        *,
        evolutions: list[Prompt],
    ):
        # NOTE hardcoded values for now
        percentil_worst_prompts = 0.15  # float or None to disable
        num_worst_prompts = (
            3  # int for absolute number or float in (0,1] for percentage
        )
        if isinstance(num_worst_prompts, float) and 0 < num_worst_prompts <= 1:
            num_worst_prompts = int(num_worst_prompts * self.population_size)

        # We can only ask the user to correct evolved prompts
        # and we do not consider base prompts since we want to immprove the evolution
        # We also keep track of the indices so that we can replace the worst prompts
        prompts_for_human_feedback: list[tuple[Prompt, int]] = [
            (prompt, idx)
            for idx, prompt in enumerate(evolutions)
            if prompt.source == "evolution"
        ]

        prompts_for_human_feedback = sorted(
            prompts_for_human_feedback,
            key=lambda prompt_idx_tuple: prompt_idx_tuple[0].scores[
                self.task.metric_name_optimize_for
            ],
        )
        if percentil_worst_prompts is not None:
            # Take the worst prompts that are within the percentil_worst_prompts
            worst_score = prompts_for_human_feedback[0][0].scores[
                self.task.metric_name_optimize_for
            ]
            best_score = prompts_for_human_feedback[-1][0].scores[
                self.task.metric_name_optimize_for
            ]
            if worst_score == best_score:
                # If all prompts have the same score, we consider all prompts to be the worst
                num_worst_prompts = len(prompts_for_human_feedback)
            else:
                # At this point, best_score > worst_score
                # Calculate the number of prompts that are within the percentil_worst_prompts
                num_worst_prompts_percentil = len(
                    [
                        (prompt, idx)
                        for prompt, idx in prompts_for_human_feedback
                        if (
                            prompt.scores[self.task.metric_name_optimize_for]
                            - worst_score
                        )
                        / (best_score - worst_score)
                        <= percentil_worst_prompts
                    ]
                )
            # Take the worst num_worst_prompts prompts
            # TODO min or max?
            num_worst_prompts = min(num_worst_prompts, num_worst_prompts_percentil)
        worst_prompts = prompts_for_human_feedback[:num_worst_prompts]

        logger.info(
            "Asking user to correct the worst %d prompts: %s\nAll prompts: %s",
            num_worst_prompts,
            worst_prompts,
            evolutions,
        )

        for prompt_to_correct, update_step in worst_prompts:
            if not self.annotation_handler.check_do_annotation(
                generation=prompt_to_correct.generation
            ):
                # Respect the annotation limit
                continue
            assert prompt_to_correct.update_step == update_step, "Update step mismatch."

            evolution_steps_data = self.evolution_step_data[
                prompt_to_correct.generation
            ][prompt_to_correct.update_step]
            # NOTE We need to keep track of the evolution steps where the user corrected the prompt
            # In the following, this is a bit hacky, but it works for now
            evolution_steps_with_human_feedback = ""
            num_user_interactions = 0
            # We have to show each evolution step to the user since we will use the result as demonstration data
            # TODO Shall we perform the evolution steps using the evolution model again?
            for evolution_step_idx, evolution_step_data in enumerate(
                evolution_steps_data, start=1
            ):
                assert (
                    len(evolution_step_data.recent_turn) == 1
                ), "Single turn expected."

                instruction = evolution_step_data.instruction
                prompt = evolution_step_data.prompt
                demonstration_data = evolution_step_data.demonstration_data
                # Add the last user input to the current input
                if evolution_steps_with_human_feedback != "":
                    evolution_steps_with_human_feedback += (
                        "\n\n"
                        + evolution_step_data.recent_turn[0]["content"].split("\n\n")[
                            -1
                        ]
                    )
                else:
                    evolution_steps_with_human_feedback = (
                        evolution_step_data.recent_turn[0]["content"]
                    )
                original_response = evolution_step_data.response
                response_from_human, skip = self.ask_user_correct_response(
                    instruction=instruction,
                    response=original_response,
                    history=demonstration_data,
                    recent_turn=[
                        self.evolution_model._get_user_message(
                            evolution_steps_with_human_feedback
                        )
                    ],
                    judge_response=None,
                )
                if not skip:
                    # Use human feedback for demonstration data
                    self.annotation_handler.add_annotation(
                        generation=prompt_to_correct.generation,
                        update_step=prompt_to_correct.update_step,
                        evolution_step=evolution_step_idx,
                        prompt=prompt,
                        label=response_from_human,
                        incorrect_label=original_response,
                    )
                    num_user_interactions += 1
                    evolution_steps_with_human_feedback += "\n\n" + response_from_human

                else:
                    # Skip the evolution step
                    evolution_steps_with_human_feedback += "\n\n" + original_response

            # Extract the corrected prompt from the response after the last evolution step
            corrected_prompt = self.parse_response(response_from_human)
            # Add the corrected prompts to the population
            if corrected_prompt is not None:
                # Add the corrected prompt to the population
                parent_ids = self.family_tree[prompt_to_correct.id]
                assert (
                    parent_ids is not None
                ), "Parent IDs should not be None for evolved prompts."
                parents = (
                    self.all_prompts[parent_ids[0]],
                    self.all_prompts[parent_ids[1]],
                )
                corrected_prompt = self.add_prompt(
                    corrected_prompt,
                    parents=parents,
                    generation=prompt_to_correct.generation,
                    update_step=prompt_to_correct.update_step,
                    source="corrected",
                    judgements=None,
                )
                self.total_evaluation_usage += corrected_prompt.usage
                self.log_prompt(
                    corrected_prompt,
                    generation=prompt_to_correct.generation,
                    update_step=prompt_to_correct.update_step,
                    population_size=self.population_size,
                )

                # Replace the evolved prompts with the corresponding corrected prompt
                evolutions[update_step] = corrected_prompt
            else:
                logger.info(
                    "Could not extract prompt from response '%s'.",
                    response_from_human,
                )

        return evolutions, num_user_interactions

    def _get_model_response(
        self,
        prompt,
        demo_messages,
        max_tries: int = None,
        disable_judge: bool = False,
        judge_history=None,
        fn_check_for_annotation: Callable[[], bool] = None,
    ) -> tuple[
        JudgeResolution, Judgement, list[ChatMessages], ModelUsage, list[Judgement]
    ]:
        num_tries = 0
        max_tries = max_tries if max_tries is not None else self.max_generation_tries
        responses = []
        while num_tries < max_tries:
            num_tries += 1
            # TODO allow using temperature scheduling
            response, _, recent_turn, usage = self.evolution_model.create_completion(
                system_message=SYSTEM_MESSAGE,
                prompt=prompt,
                history=demo_messages,
                stop=None,
                use_randomness=True,
                # temperature=
            )

            if disable_judge:
                # return first response without judging
                return (
                    JudgeResolution(response=response, original_response=response),
                    Judgement.NONE,
                    recent_turn,
                    usage,
                )

            judge_response, judgement = self.judge_response(
                prompt, response, history=judge_history
            )
            responses.append((response, judge_response, judgement))

            if judgement in (Judgement.GOOD, Judgement.NONE):
                return (
                    JudgeResolution(response=response, original_response=response),
                    judgement,
                    recent_turn,
                    usage,
                    [judgement for _, _, judgement in responses],
                )

        # judgement is BAD or FAIL, take action
        # NOTE: for now we just use a random response
        response, judge_response, judgement = random.choice(responses)
        resolution = self.resolve_bad_response(
            instruction=SYSTEM_MESSAGE,
            response=response,
            history=demo_messages,
            recent_turn=recent_turn,
            judge_response=judge_response,
            fn_check_for_annotation=fn_check_for_annotation,
        )

        return (
            resolution,
            judgement,
            recent_turn,
            usage,
            [judgement for _, _, judgement in responses],
        )


class GeneticAlgorithm(EvolutionAlgorithm):
    """The genetic algorithm (GA) implemented using LLMs."""

    shorthand = "ga"

    @weave.op()
    @log_calls("Performing prompt evolution using GA")
    def evolve(
        self,
        prompt_1: str,
        prompt_2: str,
        *,
        prompts_current_evolution: list[Prompt],
        current_iteration: int,
        current_generation: int,
    ):
        # Following the evolutionary operators in GA, a new candidate prompt is generated through
        # a two-step process based on the selected two parents:
        # 1) The parent prompts undergo crossover, resulting in a new prompt that
        #   selectively combines components from both parents;
        # 2) The newly generated prompt from the first step undergoes mutation,
        #   in which random alterations are made to some of its content.
        # Based on this two-step process, we design instructions, guiding LLMs to
        # generate a new prompt based on these steps to perform Evo(·) in Algorithm 1.

        prompt_format_kwargs = {
            "prompt1": prompt_1,
            "prompt2": prompt_2,
        }

        evolved_prompt, judgements, num_user_interactions, usage = self._evolve(
            **prompt_format_kwargs,
            generation=current_generation,
            update_step=current_iteration,
        )

        if evolved_prompt is not None:
            logger.info(
                "GA-evolved prompts '%s' and '%s' into '%s'",
                prompt_1,
                prompt_2,
                evolved_prompt,
            )

        return evolved_prompt, judgements, num_user_interactions, usage

    @log_calls("Performing update for GA")
    def update(
        self,
        *,
        prompts_current_evolution: list[Prompt],
        new_evolutions: list[Prompt],
    ):
        # EVOPROMPT iteratively generates new candidate prompts and assesses each prompt
        # using a development set, denoted as D, to obtain a score that quantifies the
        # quality of the prompt. We consider a straightforward selection strategy.
        # Specifically, at each iteration, EVOPROMPT based on GA produces N new prompts,
        # which are combined with the current population of N prompts.
        # The updated population is then selected by retaining the N prompts with the highest scores.
        prompts = [
            prompt
            for prompt in (prompts_current_evolution + new_evolutions)
            if prompt is not None
        ]
        retain_prompts = sorted(
            prompts,
            key=lambda p: p.scores[self.task.metric_name_optimize_for],
            reverse=True,
        )[: self.population_size]
        return retain_prompts

    @property
    def _prompt_template(self):
        if isinstance(
            self.task,
            (
                TextClassification,
                Summarization,
                ExtractiveQuestionAnswering,
                BinaryQuestionAnswering,
            ),
        ):
            demonstration_data = GA_DEMONSTRATION_DATA_SIM
        elif isinstance(self.task, Simplification):
            demonstration_data = GA_DEMONSTRATION_DATA_CLS
        else:
            demonstration_data = None

        if demonstration_data is not None:
            prompt_with_demonstration_data = self.build_demonstration_prompt(
                [
                    (
                        GA_PROMPT.format(**demonstration_data),
                        demonstration_data["response"],
                    )
                ]
            )
            return ((GA_PROMPT, prompt_with_demonstration_data),)
        return ((GA_PROMPT, None),)


class GeneticAlgorithmWithCot(GeneticAlgorithm):
    """The genetic algorithm using Chain-of-Thought (GA-CoT) implemented using LLMs."""

    shorthand = "ga-cot"

    @property
    def _prompt_template(self):
        if isinstance(
            self.task,
            (
                TextClassification,
                Summarization,
                ExtractiveQuestionAnswering,
                BinaryQuestionAnswering,
            ),
        ):
            demonstration_data = GA_COT_DEMONSTRATION_DATA_SIM
        elif isinstance(self.task, Simplification):
            demonstration_data = GA_COT_DEMONSTRATION_DATA_CLS
        else:
            demonstration_data = None

        if demonstration_data is not None:
            for prompt_template, demonstration_data_item in zip(
                GA_COT_PROMPTS, demonstration_data
            ):
                prompt_with_demonstration_data = self.build_demonstration_prompt(
                    [
                        (
                            prompt_template.format(**demonstration_data_item),
                            demonstration_data_item["response"],
                        )
                    ]
                )
                yield prompt_template, prompt_with_demonstration_data
        else:
            return ((prompt, None) for prompt in GA_COT_PROMPTS)


class GeneticAlgorithmWithCot1(GeneticAlgorithm):
    """The genetic algorithm using Chain-of-Thought (GA-CoT) implemented using LLMs and improved with human feedback."""

    shorthand = "ga-cot-hf1"

    @property
    def _prompt_template(self):
        if isinstance(
            self.task,
            (
                TextClassification,
                Summarization,
                ExtractiveQuestionAnswering,
                BinaryQuestionAnswering,
            ),
        ):
            demonstration_data = GA_COT_HF1_DEMONSTRATION_DATA_SIM
        elif isinstance(self.task, Simplification):
            demonstration_data = GA_COT_HF1_DEMONSTRATION_DATA_CLS
        else:
            demonstration_data = None

        if demonstration_data is not None:
            for prompt_template, demonstration_data_item in zip(
                GA_COT_HF1_PROMPTS, demonstration_data
            ):
                prompt_with_demonstration_data = self.build_demonstration_prompt(
                    [
                        (
                            prompt_template.format(**demonstration_data_item),
                            demonstration_data_item["response"],
                        )
                    ]
                )
                yield prompt_template, prompt_with_demonstration_data
        else:
            return ((prompt, None) for prompt in GA_COT_HF1_PROMPTS)


class DifferentialEvolution(EvolutionAlgorithm):
    """The differential evolution (DE) implemented using LLMs."""

    shorthand = "de"

    @weave.op()
    @log_calls("Performing prompt evolution using DE")
    def evolve(
        self,
        prompt_1: str,
        prompt_2: str,
        *,
        prompts_current_evolution: list[Prompt],
        current_iteration: int,
        current_generation: int,
    ):
        # TODO add description from paper

        # DE needs best prompt for evolution
        best_prompt_current_evolution = max(
            prompts_current_evolution,
            key=lambda prompt: prompt.scores[self.task.metric_name_optimize_for],
        )
        basic_prompt = prompts_current_evolution[current_iteration]

        prompt_format_kwargs = {
            "prompt1": prompt_1,
            "prompt2": prompt_2,
            "prompt3": best_prompt_current_evolution.content,
            "basic_prompt": basic_prompt.content,
        }

        evolved_prompt, judgements, num_user_interactions, usage = self._evolve(
            **prompt_format_kwargs,
            generation=current_generation,
            update_step=current_iteration,
        )

        if evolved_prompt is not None:
            logger.info(
                "Evolved (using '%s') prompts '%s', '%s' and '%s' with basic prompt '%s' into '%s'",
                self.__class__.shorthand,
                prompt_1,
                prompt_2,
                best_prompt_current_evolution,
                basic_prompt,
                evolved_prompt,
            )

        return evolved_prompt, judgements, num_user_interactions, usage

    @log_calls("Performing update for DE")
    def update(
        self,
        *,
        prompts_current_evolution: list[Prompt],
        new_evolutions: list[Prompt],
    ):
        # for DE we keep the evolved prompt if it is better than the basic prompt, and use the basic prompt otherwise
        assert len(prompts_current_evolution) == len(new_evolutions)
        population = [
            (
                new_prompt
                if new_prompt is not None
                and new_prompt.scores[self.task.metric_name_optimize_for]
                > current_prompt.scores[self.task.metric_name_optimize_for]
                else current_prompt
            )
            for current_prompt, new_prompt in zip(
                prompts_current_evolution, new_evolutions
            )
        ]
        return population

    @property
    def _prompt_template(self):
        if isinstance(
            self.task,
            (
                TextClassification,
                Summarization,
                ExtractiveQuestionAnswering,
                BinaryQuestionAnswering,
            ),
        ):
            demonstration_data = DE_DEMONSTRATION_DATA_SIM
        elif isinstance(self.task, Simplification):
            demonstration_data = DE_DEMONSTRATION_DATA_CLS
        else:
            demonstration_data = None

        if demonstration_data is not None:
            prompt_with_demonstration_data = self.build_demonstration_prompt(
                [
                    (
                        DE_PROMPT.format(**demonstration_data),
                        demonstration_data["response"],
                    )
                ]
            )
            return ((DE_PROMPT, prompt_with_demonstration_data),)
        return ((DE_PROMPT, None),)


class DifferentialEvolutionWithCot(DifferentialEvolution):
    """The differential evolution using Chain-of-Thought (DE-CoT) implemented using LLMs."""

    shorthand = "de-cot"

    @property
    def _prompt_template(self):
        if isinstance(
            self.task,
            (
                TextClassification,
                Summarization,
                ExtractiveQuestionAnswering,
                BinaryQuestionAnswering,
            ),
        ):
            demonstration_data = DE_COT_DEMONSTRATION_DATA_SIM
        elif isinstance(self.task, Simplification):
            demonstration_data = DE_COT_DEMONSTRATION_DATA_CLS
        else:
            demonstration_data = None

        if demonstration_data is not None:
            for prompt_template, demonstration_data_item in zip(
                DE_COT_PROMPTS, demonstration_data
            ):
                prompt_with_demonstration_data = self.build_demonstration_prompt(
                    [
                        (
                            prompt_template.format(**demonstration_data_item),
                            demonstration_data_item["response"],
                        )
                    ]
                )
                yield prompt_template, prompt_with_demonstration_data
        else:
            return ((prompt, None) for prompt in DE_COT_PROMPTS)


class DifferentialEvolutionWithCotAndHumanFeedback1(DifferentialEvolution):
    """The differential evolution using Chain-of-Thought (DE-CoT) implemented using LLMs and improved with human feedback."""

    shorthand = "de-cot-hf1"

    @property
    def _prompt_template(self):
        if isinstance(
            self.task,
            (
                TextClassification,
                Summarization,
                ExtractiveQuestionAnswering,
                BinaryQuestionAnswering,
            ),
        ):
            demonstration_data = DE_COT_HF1_DEMONSTRATION_DATA_SIM
        elif isinstance(self.task, Simplification):
            demonstration_data = DE_COT_HF1_DEMONSTRATION_DATA_CLS
        else:
            demonstration_data = None

        if demonstration_data is not None:
            for prompt_template, demonstration_data_item in zip(
                DE_COT_HF1_PROMPTS, demonstration_data
            ):
                prompt_with_demonstration_data = self.build_demonstration_prompt(
                    [
                        (
                            prompt_template.format(**demonstration_data_item),
                            demonstration_data_item["response"],
                        )
                    ]
                )
                yield prompt_template, prompt_with_demonstration_data
        else:
            return ((prompt, None) for prompt in DE_COT_HF1_PROMPTS)


class DifferentialEvolutionWithCotAndHumanFeedback2(DifferentialEvolution):
    """The differential evolution using Chain-of-Thought (DE-CoT) implemented using LLMs and improved with human feedback."""

    shorthand = "de-cot-hf2"

    @property
    def _prompt_template(self):
        if isinstance(
            self.task,
            (
                TextClassification,
                Summarization,
                ExtractiveQuestionAnswering,
                BinaryQuestionAnswering,
            ),
        ):
            demonstration_data = DE_COT_HF2_DEMONSTRATION_DATA_SIM
        elif isinstance(self.task, Simplification):
            demonstration_data = DE_COT_HF2_DEMONSTRATION_DATA_CLS
        else:
            demonstration_data = None

        if demonstration_data is not None:
            for prompt_template, demonstration_data_item in zip(
                DE_COT_HF2_PROMPTS, demonstration_data
            ):
                prompt_with_demonstration_data = self.build_demonstration_prompt(
                    [
                        (
                            prompt_template.format(**demonstration_data_item),
                            demonstration_data_item["response"],
                        )
                    ]
                )
                yield prompt_template, prompt_with_demonstration_data
        else:
            return ((prompt, None) for prompt in DE_COT_HF2_PROMPTS)
