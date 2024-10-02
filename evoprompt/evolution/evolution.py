import logging
import re
from abc import ABCMeta, abstractmethod
from typing import Any

from tqdm import trange
import wandb
import weave

from evoprompt.evolution.template import get_demonstration_prompt_template
from evoprompt.evolution.template_de import (
    DE_DEMONSTRATION_DATA_CLS,
    DE_DEMONSTRATION_DATA_SIM,
    DE_PROMPT,
)
from evoprompt.evolution.template_de_cot import (
    DE_COT_DEMONSTRATION_DATA_CLS,
    DE_COT_DEMONSTRATION_DATA_SIM,
    DE_COT_PROMPTS,
)
from evoprompt.evolution.template_ga import (
    GA_DEMONSTRATION_DATA_CLS,
    GA_DEMONSTRATION_DATA_SIM,
    GA_PROMPT,
)
from evoprompt.models import LLMModel
from evoprompt.opt_types import ModelUsage, Prompt
from evoprompt.optimization import Judgement, PromptOptimization
from evoprompt.task import Task
from evoprompt.task.question_answering import QuestionAnswering
from evoprompt.task.simplification import Simplification
from evoprompt.task.summarization import Summarization
from evoprompt.task.text_classification import TextClassification
from evoprompt.utils import get_rng, log_calls

logger = logging.getLogger(__name__)


SYSTEM_MESSAGE = "Please carefully follow the instruction step-by-step."


class EvolutionAlgorithm(PromptOptimization, metaclass=ABCMeta):
    shorthand: str

    """The super class for all evolution algorithms containing shared parameters."""

    def __init__(
        self,
        population_size: int,
        *,
        task: Task,
        evolution_model: LLMModel,
        evaluation_model: LLMModel,
        judge_model: LLMModel | None,
        run_options: dict[str, Any] = {},
    ) -> None:
        super().__init__(
            task=task,
            evolution_model=evolution_model,
            evaluation_model=evaluation_model,
            judge_model=judge_model,
            run_options=run_options,
        )
        self.use_evolution_demo = run_options.get("use_evolution_demo", False)

        self.population_size = population_size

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
        scores = [prompt.score + 1e-6 for prompt in prompts]
        selection_probabilities = [score / sum(scores) for score in scores]
        return get_rng().choice(
            prompts, size=2, replace=False, p=selection_probabilities
        )

    @abstractmethod
    def evolve(
        self,
        prompt_1: str,
        prompt_2: str,
        *,
        prompts_current_evolution: list[Prompt],
        current_iteration: int,
    ) -> tuple[str, list[Judgement], ModelUsage]:
        pass

    @abstractmethod
    def update(self, *args, **kwargs):
        pass

    def log_iteration(self, t: int, prompts: list[Prompt]):
        if wandb.run is not None:
            best_prompt = max(prompts, key=lambda prompt: prompt.score)
            prompt_score_avg = sum(p.score for p in prompts) / len(prompts)
            wandb.log(
                {
                    "validation/best_prompt": best_prompt.score,
                    "validation/avg_prompt": prompt_score_avg,
                    "iteration": t,
                },
            )

    def log_test_performance(self, test_performance: float):
        if wandb.run is not None:
            wandb.log(
                {
                    f"test/{self.task.metric_name}": test_performance,
                    "test/score": test_performance,
                }
            )

    @weave.op()
    def run(self, num_iterations: int, debug: bool = False) -> None:
        # debug mode for quick run
        if debug:
            self.population_size = 3
            num_iterations = 2

        self.init_run(self.population_size, num_iterations, debug=debug)
        # log metrics to wandb
        self.log_iteration(0, self.P[0])

        with weave.attributes({"run_name": self.run_name}):

            # Algorithm 1 Discrete prompt optimization: EVOPROMPT

            # Line 2:
            for t in self.iterations_pbar:
                # Line 3: Selection: select a certain number of prompts from current population as parent prompts
                # pr1,...,prk ∼ Pt−1
                prompts_current_evolution = self.P[t - 1]

                new_evolutions = []

                for i in trange(self.population_size, desc="updates", leave=False):
                    # for both GA and DE we start with two parent prompts
                    pr1, pr2 = self.select(self.P[t - 1])

                    # Line 4: Evolution: generate a new prompt based on the selected parent prompts by leveraging LLM to perform evolutionary operators
                    # p′i ←Evo(pr1,...,prk)
                    (
                        p_i,
                        judgements,
                        evolution_usage,
                    ) = self.evolve(
                        pr1,
                        pr2,
                        prompts_current_evolution=prompts_current_evolution,
                        current_iteration=i,
                    )
                    self.total_evolution_usage += evolution_usage

                    # If a prompt is None, it means that the prompt was skipped
                    if p_i is not None:
                        prompt_source = (
                            "corrected"  # could also mean that user skipped the prompt
                            if not all(j.happy for j in judgements)
                            else "generated"
                        )
                        evolved_prompt = self.add_prompt(
                            p_i,
                            parents=(pr1, pr2),
                            meta={
                                "gen": t,
                                "source": prompt_source,
                                "judgements": judgements,
                            },
                        )
                        self.total_evaluation_usage += evolved_prompt.usage
                        self.log_prompt(evolved_prompt, t, i)

                        new_evolutions.append(evolved_prompt)
                        self.save_snapshot()
                # Line 6: Update based on the evaluation scores
                # Pt ← {Pt−1, p′i} and St ← {St−1, s′i}
                new_population = self.update(new_evolutions, prompts_current_evolution)

                # log metrics to wandb
                self.log_iteration(t, new_population)

                # store new generation
                self.P.append(new_population)
                self.save_snapshot()

            self.save_snapshot()
            # Line 8: Return the best prompt, p∗, among the final population PT :
            # p∗ ← argmaxp∈PT f(p, D)
            p = max(self.P[-1], key=lambda prompt: self.all_prompts[prompt.id].score)
            logger.info("Best prompt with score %.2f: %s", p.score, p)

            # We pick the prompt with the highest score on the development set and report its score on the testset.
            test_performance, _, _ = self.task.evaluate_test(p.content)

            self.log_test_performance(test_performance)

            logger.info(
                "Best prompt on test set: %s %s",
                test_performance,
                self.task.metric_name,
            )
            logger.info(
                "Usage (evolution model / evaluation model / total): %s / %s / %s",
                self.total_evolution_usage,
                self.total_evaluation_usage,
                self.total_evolution_usage + self.total_evaluation_usage,
            )

        return self.total_evolution_usage, self.total_evaluation_usage


class GeneticAlgorithm(EvolutionAlgorithm):
    """The genetic algorithm (GA) implemented using LLMs."""

    shorthand = "ga"

    # kwargs is just there for convenience, as evolve function of other optimizers might have different inputs
    # @register_action(ignore_args=["kwargs"])
    @weave.op()
    @log_calls("Performing prompt evolution using GA")
    def evolve(
        self,
        prompt_1: str,
        prompt_2: str,
        **kwargs,
    ):
        # Following the evolutionary operators in GA, a new candidate prompt is generated through
        # a two-step process based on the selected two parents:
        # 1) The parent prompts undergo crossover, resulting in a new prompt that
        #   selectively combines components from both parents;
        # 2) The newly generated prompt from the first step undergoes mutation,
        #   in which random alterations are made to some of its content.
        # Based on this two-step process, we design instructions, guiding LLMs to
        # generate a new prompt based on these steps to perform Evo(·) in Algorithm 1.

        filled_prompt = self.get_prompt_template().format(
            prompt1=prompt_1,
            prompt2=prompt_2,
        )
        evolved_prompt, history, recent_turn, usage = (
            self.evolution_model.create_completion(
                system_message=SYSTEM_MESSAGE,
                prompt=filled_prompt,
                use_randomness=True,
            )
        )

        judgement = self.judge_and_correct_step(
            filled_prompt, evolved_prompt, history, recent_turn
        )

        if judgement.skip:
            # skip this prompt, for GA this is ok since during the update step we consider all prompts keeping the population size constant
            return (
                None,
                [judgement],
                usage,
            )

        evolved_prompt = judgement.corrected_response

        if "<prompt>" in evolved_prompt:
            evolved_prompt = evolved_prompt.split("<prompt>")[1].split("</prompt>")[0]

        logger.info(
            "GA-evolved prompts '%s' and '%s' into '%s'",
            prompt_1,
            prompt_2,
            evolved_prompt,
        )

        return evolved_prompt, [judgement], usage

    @log_calls("Performing update for GA")
    def update(
        self, prompts_current_evolution: list[Prompt], new_evolutions: list[Prompt]
    ):
        # EVOPROMPT iteratively generates new candidate prompts and assesses each prompt
        # using a development set, denoted as D, to obtain a score that quantifies the
        # quality of the prompt. We consider a straightforward selection strategy.
        # Specifically, at each iteration, EVOPROMPT based on GA produces N new prompts,
        # which are combined with the current population of N prompts.
        # The updated population is then selected by retaining the N prompts with the highest scores.
        retained_prompts: list[Prompt] = []
        min_retained_score = 0
        for prompt in prompts_current_evolution + new_evolutions:
            if len(retained_prompts) < self.population_size:
                retained_prompts.append(prompt)
                min_retained_score = min(min_retained_score, prompt.score)
            elif prompt.score > min_retained_score:
                retained_prompts.sort(key=lambda p: p.score)
                retained_prompts[0] = prompt

        return retained_prompts

    def get_prompt_template(self):
        if self.use_evolution_demo:
            if isinstance(
                self.task, (TextClassification, Summarization, QuestionAnswering)
            ):
                return get_demonstration_prompt_template(
                    GA_PROMPT, GA_DEMONSTRATION_DATA_SIM
                )
            elif isinstance(self.task, Simplification):
                return get_demonstration_prompt_template(
                    GA_PROMPT, GA_DEMONSTRATION_DATA_CLS
                )
            else:
                raise NotImplementedError(
                    f"Prompt with demonstration data is not implemented for task of type {type(self.task)}."
                )
        return GA_PROMPT


class DifferentialEvolution(EvolutionAlgorithm):
    """The differential algorithm (DE) implemented using LLMs."""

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
    ):
        # TODO add description from paper

        # DE needs best prompt for evolution
        best_prompt_current_evolution = max(
            prompts_current_evolution, key=lambda prompt: prompt.score
        )

        filled_prompt = self.get_prompt_template().format(
            prompt1=prompt_1,
            prompt2=prompt_2,
            prompt3=best_prompt_current_evolution,
            basic_prompt=prompts_current_evolution[current_iteration],
        )
        evolved_prompt, history, recent_turn, usage = (
            self.evolution_model.create_completion(
                system_message=SYSTEM_MESSAGE,
                prompt=filled_prompt,
                use_randomness=True,
            )
        )

        judgement = self.judge_and_correct_step(
            filled_prompt, evolved_prompt, history, recent_turn
        )

        if judgement.skip:
            # skip this prompt, for DE this means using the basic prompt
            return (
                prompts_current_evolution[current_iteration].content,
                [judgement],
                usage,
            )

        evolved_prompt = judgement.corrected_response

        matches = re.findall(
            # regex that matches any characters between last pair of <prompt></prompt>, also if </prompt> is missing
            r"<prompt>(?!.*<prompt>)(?:(.*)</prompt>|(.*))",
            evolved_prompt,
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
            # TODO what to do in this case? Discard generated prompt directly?
            pass

        logger.info(
            "DE-evolved prompts '%s', '%s' and '%s' with basic prompt '%s' into '%s'",
            prompt_1,
            prompt_2,
            best_prompt_current_evolution,
            prompts_current_evolution[current_iteration],
            evolved_prompt,
        )

        return evolved_prompt, [judgement], usage

    @log_calls("Performing update for DE")
    def update(
        self, prompts_current_evolution: list[Prompt], new_evolutions: list[Prompt]
    ):
        # for DE we keep the evolved prompt if it is better than the basic prompt, and use the basic prompt otherwise
        assert len(prompts_current_evolution) == len(new_evolutions)
        population = [
            (new_prompt if new_prompt.score > current_prompt.score else current_prompt)
            for current_prompt, new_prompt in zip(
                prompts_current_evolution, new_evolutions
            )
        ]
        return population

    def get_prompt_template(self):
        if self.use_evolution_demo:
            if isinstance(
                self.task, (TextClassification, Summarization, QuestionAnswering)
            ):
                return get_demonstration_prompt_template(
                    DE_PROMPT, DE_DEMONSTRATION_DATA_SIM
                )
            elif isinstance(self.task, Simplification):
                return get_demonstration_prompt_template(
                    DE_PROMPT, DE_DEMONSTRATION_DATA_CLS
                )
            else:
                raise NotImplementedError(
                    f"Prompt with demonstration data is not implemented for task of type {type(self.task)}."
                )
        return DE_PROMPT


class DifferentialEvolutionWithCot(DifferentialEvolution):
    """The differential algorithm using Chain-of-Thought (DE-CoT) implemented using LLMs."""

    shorthand = "de-cot"

    def __init__(
        self,
        population_size: int,
        *,
        task: Task,
        evolution_model: LLMModel,
        evaluation_model: LLMModel,
        judge_model: LLMModel | None,
        run_options: dict[str, Any] = {},
    ) -> None:
        super().__init__(
            population_size,
            task=task,
            evolution_model=evolution_model,
            evaluation_model=evaluation_model,
            judge_model=judge_model,
            run_options=run_options,
        )

        # let us control the randomness depending on the evolution step
        self.steps_using_randomness = (1,)

    @weave.op()
    @log_calls("Performing prompt evolution using DE-CoT")
    def evolve(
        self,
        prompt_1: str,
        prompt_2: str,
        *,
        prompts_current_evolution: list[Prompt],
        current_iteration: int,
    ):
        # TODO add description

        # DE needs best prompt for evolution
        best_prompt_current_evolution = max(
            prompts_current_evolution, key=lambda prompt: prompt.score
        )

        history = None
        response: str = ""
        judgements: list[Judgement] = []
        usage: ModelUsage = ModelUsage()
        for idx, prompt in enumerate(self.get_prompt_template()):
            filled_prompt = prompt.format(
                prompt1=prompt_1,
                prompt2=prompt_2,
                prompt3=best_prompt_current_evolution,
                basic_prompt=prompts_current_evolution[current_iteration],
            )
            response, history, recent_turn, usage = (
                self.evolution_model.create_completion(
                    system_message=SYSTEM_MESSAGE,
                    prompt=filled_prompt,
                    history=history,
                    # the models often repeat the instuction which could also contain </prompt> therefore we should not stop early
                    stop=None, # "</prompt>" if idx == len(DE_COT_PROMPTS) - 1 else None,
                    use_randomness=idx in self.steps_using_randomness,
                )
            )
            logger.debug(
                "Performed evolution (step %d) using DE-CoT:\n\tInputs: %s\n\tResponse: %s",
                idx,
                history + recent_turn,
                response,
            )
            judgement = self.judge_and_correct_step(
                filled_prompt, response, history=history, recent_turn=recent_turn
            )
            judgements.append(judgement)

            if judgement.skip:
                # skip this prompt, for DE this means using the basic prompt
                return (
                    prompts_current_evolution[current_iteration].content,
                    judgements,
                    usage,
                )

            # replace last message with corrected response
            recent_turn[-1]["content"] = judgement.corrected_response
            response = judgement.corrected_response

            # update history with recent turn
            history += recent_turn

        # at this point we should get a new prompt
        if "<prompt>" in response:
            response = response.split("<prompt>")[1].split("</prompt>")[0]

        logger.info(
            "DE-CoT-evolved prompts '%s', '%s' and '%s' with basic prompt '%s' into '%s'",
            prompt_1,
            prompt_2,
            best_prompt_current_evolution,
            prompts_current_evolution[current_iteration],
            response,
        )

        return response, judgements, usage

    def get_prompt_template(self):
        if self.use_evolution_demo:
            if isinstance(
                self.task, (TextClassification, Summarization, QuestionAnswering)
            ):
                demonstration_data = DE_COT_DEMONSTRATION_DATA_SIM
            elif isinstance(self.task, Simplification):
                demonstration_data = DE_COT_DEMONSTRATION_DATA_CLS
            else:
                raise NotImplementedError(
                    f"Prompt with demonstration data is not implemented for task of type {type(self.task)}."
                )

            for prompt, demonstration_data_item in zip(
                DE_COT_PROMPTS, demonstration_data
            ):
                yield get_demonstration_prompt_template(prompt, demonstration_data_item)
        else:
            yield from DE_COT_PROMPTS
