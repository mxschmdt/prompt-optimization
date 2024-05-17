from abc import abstractmethod

from numpy.random import choice
from tqdm import trange

from cli import argument_parser
from models import LLMModel
from opt_types import ModelUsage, Prompt
from optimization import PromptOptimization, save_snapshot
from task import Task
from utils import initialize_run_directory, log_calls, logger

SYSTEM_MESSAGE = (
    "Please follow the instruction step-by-step to generate a better prompt."
)

GA_PROMPT = """
1. Cross over the following prompts and generate a new prompt:
Prompt 1: {prompt1}
Prompt 2: {prompt2}
2. Mutate the prompt generated in Step 1 and generate a final prompt bracketed with <prompt> and </prompt>.
"""


DE_PROMPT = """
1. Identify the different parts between the Prompt 1 and Prompt 2:
Prompt 1: {prompt1}
Prompt 2: {prompt2}
2. Randomly mutate the different parts
3. Combine the different parts with Prompt 3, selectively replace it with the different parts in Step 2 and generate a new prompt.
Prompt 3: {prompt3}
4. Cross over the prompt in the Step 3 with the following basic prompt and generate a final prompt bracketed with <prompt> and </prompt>:
Basic Prompt: {basic_prompt}
"""


class EvolutionAlgorithm(PromptOptimization):
    shorthand: str

    """The super class for all evolution algorithms containing shared parameters."""

    def __init__(
        self,
        population_size: int,
        *,
        task: Task,
        evolution_model: LLMModel,
        evaluation_model: LLMModel,
    ) -> None:
        super().__init__(
            task=task,
            evolution_model=evolution_model,
            evaluation_model=evaluation_model,
        )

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
        scores = [prompt.score for prompt in prompts]
        if sum(scores) == 0:
            # sum of scores is 0 ==> each score is 0, draw with equal probability
            selection_probabilities = len(scores) * [1 / len(scores)]
        else:
            selection_probabilities = [score / sum(scores) for score in scores]
        return choice(prompts, size=2, replace=False, p=selection_probabilities)

    @abstractmethod
    def evolve(
        self,
        prompt_1: str,
        prompt_2: str,
        *,
        prompts_current_evolution: list[Prompt],
        current_iteration: int,
    ):
        pass

    @abstractmethod
    def update(self, *args, **kwargs):
        pass

    def run(
        self, num_iterations: int, add_snapshot_dict: dict, debug: bool = False
    ) -> None:
        # debug mode for quick run
        if debug:
            self.population_size = 3
            num_iterations = 2

        # model usage for evaluation of prompts
        total_evaluation_usage = ModelUsage()
        # model usage for evolution of prompts
        total_evolution_usage = ModelUsage()

        run_directory = initialize_run_directory(self.evolution_model)

        initial_prompts, evolution_usage, evaluation_usage = self.init_run(
            self.population_size
        )
        total_evaluation_usage += evaluation_usage
        total_evolution_usage += evolution_usage

        # Algorithm 1 Discrete prompt optimization: EVOPROMPT

        # P keeps track of prompts in each generation
        P = [initial_prompts]

        # Line 2:
        self.iterations_pbar = trange(
            1, num_iterations + 1, desc="iterations", leave=True
        )
        for t in self.iterations_pbar:
            # Line 3: Selection: select a certain number of prompts from current population as parent prompts
            # pr1,...,prk ∼ Pt−1
            prompts_current_evolution = P[t - 1]

            new_evolutions = []

            for i in trange(self.population_size, desc="updates", leave=False):
                # for both GA and DE we start with two parent prompts
                pr1, pr2 = self.select(P[t - 1])

                # Line 4: Evolution: generate a new prompt based on the selected parent prompts by leveraging LLM to perform evolutionary operators
                # p′i ←Evo(pr1,...,prk)
                p_i, evolution_usage = self.evolve(
                    pr1,
                    pr2,
                    prompts_current_evolution=prompts_current_evolution,
                    current_iteration=i,
                )
                total_evolution_usage += evolution_usage

                evolved_prompt = self.add_prompt(p_i, (pr1, pr2), {"gen": t})
                evaluation_usage += evolved_prompt.usage

                new_evolutions.append(evolved_prompt)
            # Line 6: Update based on the evaluation scores
            # Pt ← {Pt−1, p′i} and St ← {St−1, s′i}
            new_population = self.update(new_evolutions, prompts_current_evolution)

            # store new generation
            P.append(new_population)

        # TODO move to super class
        save_snapshot(
            run_directory,
            self.all_prompts,
            self.family_tree,
            [[prompt.id for prompt in population] for population in P],
            num_iterations,
            self.population_size,
            self.task,
            self.evolution_model,
            # model usage for evaluating prompts
            total_evaluation_usage,
            # model usage for evolution of prompts
            total_evolution_usage,
            add_snapshot_dict,
        )
        # Line 8: Return the best prompt, p∗, among the final population PT :
        # p∗ ← argmaxp∈PT f(p, D)
        p = max(P[-1], key=lambda prompt: self.all_prompts[prompt.id].score)
        logger.info(f"Best prompt: {p}")

        # We pick the prompt with the highest score on the development set and report its score on the testset.
        test_performance, _, _ = self.task.evaluate_test(p.content)
        logger.info("Best prompt on test set: %s", test_performance)
        logger.info(
            "Usage (evolution model / evaluation model / total): %s / %s / %s",
            total_evolution_usage,
            total_evaluation_usage,
            total_evolution_usage + total_evaluation_usage,
        )

        return total_evolution_usage, total_evaluation_usage


class GeneticAlgorithm(EvolutionAlgorithm):
    """The genetic algorithm implemented using LLMs."""

    shorthand = "ga"

    # kwargs is just there for convenience, as evolve function of other optimizers might have different inputs
    # @register_action(ignore_args=["kwargs"])
    @log_calls("Performing prompt evolution using GA")
    def evolve(
        self,
        prompt_1: str,
        prompt_2: str,
        **kwargs,
    ) -> tuple[str, ModelUsage]:
        # Following the evolutionary operators in GA, a new candidate prompt is generated through
        # a two-step process based on the selected two parents:
        # 1) The parent prompts undergo crossover, resulting in a new prompt that
        #   selectively combines components from both parents;
        # 2) The newly generated prompt from the first step undergoes mutation,
        #   in which random alterations are made to some of its content.
        # Based on this two-step process, we design instructions, guiding LLMs to
        # generate a new prompt based on these steps to perform Evo(·) in Algorithm 1.

        evolved_prompt, usage = self.evolution_model(
            system_message=SYSTEM_MESSAGE,
            prompt=GA_PROMPT.format(prompt1=prompt_1, prompt2=prompt_2),
        )
        if "<prompt>" in evolved_prompt:
            evolved_prompt = evolved_prompt.split("<prompt>")[1].split("</prompt>")[0]
        return evolved_prompt, usage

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


class DifferentialEvolution(EvolutionAlgorithm):
    """The genetic algorithm implemented using LLMs."""

    shorthand = "de"

    @log_calls("Performing prompt evolution using GA")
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

        evolved_prompt, usage = self.evolution_model(
            system_message=SYSTEM_MESSAGE,
            prompt=DE_PROMPT.format(
                prompt1=prompt_1,
                prompt2=prompt_2,
                prompt3=best_prompt_current_evolution,
                basic_prompt=prompts_current_evolution[current_iteration],
            ),
        )
        if "<prompt>" in evolved_prompt:
            evolved_prompt = evolved_prompt.split("<prompt>")[1].split("</prompt>")[0]
        return evolved_prompt, usage

    @log_calls("Performing update for GA")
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


optimizers = {
    algorithm.shorthand: algorithm for algorithm in EvolutionAlgorithm.__subclasses__()
}


def get_optimizer_class(name: str):
    if name not in optimizers:
        raise ValueError("Optimization Algorithm %s does not exist", name)
    return optimizers[name]


argument_parser.add_argument(
    "--evolution-algorithm", "-a", type=str, choices=optimizers.keys(), default="ga"
)
