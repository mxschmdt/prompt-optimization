import logging
import re
from abc import abstractmethod
from argparse import Namespace
from dataclasses import KW_ONLY, dataclass
from functools import lru_cache
from statistics import mean
from typing import Iterable, Literal, Union

from datasets import Dataset, load_dataset
from evaluate import load as load_metric
from llama_cpp import LlamaGrammar, deque
from tqdm import tqdm

from evoprompt.cli import argument_parser
from evoprompt.models import LLMModel
from evoprompt.opt_types import ModelUsage
from evoprompt.utils import log_calls

logger = logging.getLogger(__name__)


SYSTEM_MESSAGE = """
You are given an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.
"""

DatasetDatum = dict

ParentHistories = list[list[float]]


class EarlyStoppingMonitor:

    @abstractmethod
    def update(self, score: float) -> bool:
        raise NotImplementedError


@dataclass
class MomentBasedStopping(EarlyStoppingMonitor):
    """
    Watch the first derivative (moment) of the metric to determine when to stop.
    """

    _: KW_ONLY
    patience: int = 10
    start_after: int = 20
    min_moment_magnitude: float = 0.001

    def __post_init__(self):
        self.moment_magnitudes = deque(maxlen=self.patience)
        self.last_score = 0.0
        self.num_calls = 0

    def update(self, score: float) -> bool:
        # caclulate the current moment (dx/dt)
        self.num_calls += 1
        if self.num_calls < self.start_after:
            return False

        self.moment_magnitudes.append(abs(score - self.last_score))
        self.last_score = score
        if len(self.moment_magnitudes) < self.patience:
            return False

        if mean(self.moment_magnitudes) < self.min_moment_magnitude:
            return True

        return False


@dataclass
class ForcedImprovementBasedStopping(EarlyStoppingMonitor):
    """
    let the model run for a fixed number of steps and then stop if the model
    has not improved by a certain amount.
    """

    _: KW_ONLY
    patience: int = 10
    minimum_score_improvement: float = 0.001

    def __post_init__(self):
        self.scores = []

    def update(self, score: float) -> bool:
        self.scores.append(score)

        if len(self.scores) >= self.patience:
            return mean(self.scores) < self.minimum_score_improvement

        return False


@dataclass
class ParentBaselineBasedStopping(EarlyStoppingMonitor):

    parent_histories: ParentHistories
    _: KW_ONLY
    patience: int = 10
    start_after: int = 20
    min_improvement: float = 0.001

    def __post_init__(self):
        self.num_calls = 0
        self.improvement_memory = deque(maxlen=self.patience)

    def update(self, score: float) -> bool:
        self.num_calls += 1
        if self.num_calls < self.start_after:
            return False

        parent_values = [  # get the metric value of the parents at the current step
            (
                parent_history[self.num_calls - 1]
                if len(parent_history) >= self.num_calls
                else parent_history[-1]  # extend with last value
            )
            for parent_history in self.parent_histories
        ]
        self.improvement_memory.append(
            score - max(parent_values)  # compare with the best parent
        )

        if len(self.improvement_memory) < self.patience:
            return False

        if max(self.improvement_memory) < self.min_improvement:
            # if the highest improvement is less than the minimum improvement, we stop
            return True

        return False


EvaluationStrategyKeys = Literal[
    "simple", "early-stopping", "shortest-first", "hardest-first"
]


def get_evaluation_strategy(evaluation_strategy_key: EvaluationStrategyKeys):
    match evaluation_strategy_key:
        case "simple":
            return SimpleStrategy
        case "early-stopping":
            return EarlyStoppingStrategy
        case "shortest-first":
            return ShortestFirstStrategy
        case "hardest-first":
            return HardestFirstStrategy


class EvaluationStrategy:
    def __init__(self, task):
        self.task = task

    @abstractmethod
    def get_dataset_iterator(
        self, dataset: Dataset, parent_histories: ParentHistories | None
    ) -> Iterable[DatasetDatum]:
        raise NotImplementedError

    @abstractmethod
    def should_stop(self, score: float) -> bool:
        raise NotImplementedError


class SimpleStrategy(EvaluationStrategy):

    def get_dataset_iterator(
        self, dataset: Dataset, parent_histories: ParentHistories | None
    ):
        return tqdm(dataset, desc="evaluating prompt", leave=False)

    def should_stop(self, score: float) -> bool:
        return False


class EarlyStoppingStrategy(SimpleStrategy):
    def get_dataset_iterator(self, dataset, parent_histories):
        early_stopping_params = {
            "patience": max(len(dataset) // 20, 5),
            "start_after": max(len(dataset) // 5, 5),
        }
        if parent_histories is not None:
            self.early_stopping = ParentBaselineBasedStopping(
                parent_histories, **early_stopping_params
            )
        else:
            self.early_stopping = MomentBasedStopping(**early_stopping_params)

        return super().get_dataset_iterator(dataset, parent_histories)

    def should_stop(self, score: float):
        return self.early_stopping.update(score)


class ShortestFirstStrategy(EarlyStoppingStrategy):
    def get_dataset_iterator(
        self, dataset: Dataset, parent_histories: ParentHistories | None
    ):
        sorted_dataset = sorted(
            dataset, key=lambda x: len(self.task.get_text_for_datum(x))
        )
        return super().get_dataset_iterator(sorted_dataset, parent_histories)


class HardestFirstStrategy(ShortestFirstStrategy):
    def get_dataset_iterator(
        self, dataset: Dataset, parent_histories: ParentHistories | None
    ):
        if parent_histories is None:
            # if we don't have parent histories, we can't sort by difficulty
            # so we fall back to the shortest first strategy
            return super().get_dataset_iterator(dataset, parent_histories)

        # get the metric changes for each parent, a positive change means
        # improvement and therefore a correct prediction
        metric_changes = [
            [0] + [p1 - p0 for p0, p1 in zip(history[0:], history[1:])]
            for history in parent_histories
        ]

        # calculate the average metric change for each sample
        average_metric_changes = [
            mean(parent_scores) for parent_scores in zip(*metric_changes)
        ]

        # we use a forced improvement based stopping criterion to stop the
        # evaluation when the model does just as bad as the parents on the hardest samples
        num_hard_samples = len(list(filter(lambda x: x <= 0, average_metric_changes)))
        self.early_stopping = ForcedImprovementBasedStopping(
            patience=num_hard_samples, minimum_score_improvement=0.001
        )

        # sort the dataset by the average metric change so that the hardest
        # (most negative change) samples come first
        sorted_dataset = [
            datum
            for datum, _change in sorted(
                zip(dataset, average_metric_changes),
                key=lambda x: x[1],
            )
        ]

        # pass the EarlyStoppingStrategy in the MRO to not override the early_stopping attribute
        return super(EarlyStoppingStrategy, self).get_dataset_iterator(
            sorted_dataset, parent_histories
        )

    def should_stop(self, score: float):
        return self.early_stopping.update(score)


class Task:
    shorthand: str
    validation_dataset: Dataset
    test_dataset: Dataset

    def __init__(
        self,
        model: Union[LLMModel],
        validation_dataset: str,
        test_dataset: str,
        *,
        use_grammar: bool,
        evaluation_strategy_cls: type[EvaluationStrategy],
        validation_split: str | None = None,
        test_split: str | None = None,
    ) -> None:
        self.model = model

        # whether we use the grammar to constrain the model output or not
        self.use_grammar = use_grammar
        self.evaluation_strategy = evaluation_strategy_cls(self)
        self.validation_dataset = load_dataset(
            validation_dataset, split=validation_split
        )
        self.test_dataset = load_dataset(test_dataset, split=test_split)

    @abstractmethod
    def predict(self, prompt: str, *args, **kwargs) -> tuple[str, ModelUsage]:
        pass

    @abstractmethod
    def _evaluate_sample(
        self, prompt: str, datum: DatasetDatum
    ) -> tuple[str, ModelUsage]:
        pass

    @abstractmethod
    def get_text_for_datum(self, datum: DatasetDatum) -> str:
        pass

    @abstractmethod
    def _aggregate_result(self, results: list) -> float:
        pass

    def evaluate(
        self,
        prompt: str,
        dataset: Dataset,
        parent_histories: list[list[float]] | None = None,
        no_early_stopping: bool = False,
    ) -> tuple[float, ModelUsage, list[float]]:
        dataset_iterator = self.evaluation_strategy.get_dataset_iterator(
            dataset, parent_histories
        )

        logger.info(
            f"using evaluation strategy: {self.evaluation_strategy.__class__.__name__}"
        )
        if hasattr(self.evaluation_strategy, "early_stopping"):
            logger.info(
                f"using early stopping: {self.evaluation_strategy.early_stopping}",
            )
        results: list = []
        evaluation_usage = ModelUsage()
        evaluation_history = []

        for datum in dataset_iterator:
            result, usage = self._evaluate_sample(prompt, datum)
            results.append(result)
            current_metric = self._aggregate_result(results)
            dataset_iterator.set_postfix(
                {self.metric_name: f"{current_metric*100:.1f}%"}
            )
            evaluation_usage += usage
            evaluation_history.append(current_metric)
            if not no_early_stopping and self.evaluation_strategy.should_stop(
                current_metric
            ):
                logger.info(
                    f"Early stopping after {len(results)} samples with {self.metric_name} of {current_metric*100:.1f}%"
                )
                break
        # input(f'F1 score: {current_metric:.2f}')

        return self._aggregate_result(results), evaluation_usage, evaluation_history

    @log_calls("Evaluating validation dataset")
    def evaluate_validation(
        self, prompt: str, parent_histories: list[list[float]] | None = None
    ):
        return self.evaluate(prompt, self.validation_dataset, parent_histories)

    @log_calls("Evaluating test dataset")
    def evaluate_test(self, prompt: str):
        return self.evaluate(prompt, self.test_dataset, no_early_stopping=True)

    @property
    @abstractmethod
    def metric_name(self) -> str:
        pass

    @property
    @abstractmethod
    def base_prompt(self) -> str:
        pass


# a simple grammar in GBNF notation which allows either positive or negative
# NOTE: for some reason the program crashes if the grammar is an instance attribute of the task class
SA_OUTPUTS = set(("positive", "negative"))


@lru_cache
def sa_grammar_fn(verbose: bool = False):
    return LlamaGrammar.from_string(
        "root ::= ({})".format("|".join(('"' + cons + '"') for cons in SA_OUTPUTS)),
        verbose=verbose,
    )


class SentimentAnalysis(Task):
    shorthand = "sa"

    def __init__(self, model, options: Namespace):
        super().__init__(
            model,
            validation_dataset="SetFit/sst2",
            test_dataset="SetFit/sst2",
            use_grammar=options.use_grammar,
            evaluation_strategy_cls=get_evaluation_strategy(
                options.evaluation_strategy
            ),
            validation_split=f"validation[:{5 if options.debug else 200}]",
            test_split="test[:20]" if options.debug else "test",
        )

    def predict(self, prompt: str, text: str):
        # run model for inference using grammar to constrain output
        # TODO grammar also depends on prompt and vice-versa -> what are good labels?
        response, usage = self.model(
            system_message=SYSTEM_MESSAGE,
            prompt=prompt,
            prompt_appendix="\nInput: " + '"' + text + '"',
            grammar=sa_grammar_fn() if self.use_grammar else None,
        )

        if not self.use_grammar:
            # we postprocess the model output to return as answer
            response = response.strip()
        # input(f"*** PREDICTION***\n\tText: {text}\n\tSentiment: {response}")

        return response, usage

    def get_text_for_datum(self, datum: DatasetDatum) -> str:
        return datum["text"]

    def _evaluate_sample(self, prompt: str, datum: DatasetDatum):
        sst2_labels = {"negative": 0, "positive": 1}

        response, usage = self.predict(
            prompt=prompt, text=self.get_text_for_datum(datum)
        )
        response = response.lower()
        if self.use_grammar:
            # model output is from label space
            answer_label = sst2_labels[response]
        else:
            answer_label = None
            for label in sst2_labels.keys():
                if label in response:
                    answer_label = sst2_labels[label]
                    break
            else:
                logger.warning(f"Invalid answer: {response}")
                return "failed", usage

        classification_result = (
            "incorrect" if answer_label != datum["label"] else "correct"
        )
        return classification_result, usage

    def _aggregate_result(self, results: list[str]) -> float:
        num_correct_results = sum(1 for result in results if result == "correct")
        accuracy = num_correct_results / len(results)
        return accuracy

    @property
    def metric_name(self):
        return "accuracy"

    @property
    def base_prompt(self):
        #  from the paper: RLPROMPT: Optimizing Discrete Text Prompts with Reinforcement Learning
        return """In this task, you are given sentences from movie reviews. The task is to classify a sentence as 'positive' if the sentiment of the sentence is positive or as 'negative' if the sentiment of the sentence is negative. Return label only without any other text."""


def grammar_continuous_with_arbitrary_end(sequence: list[str], quote: str = '"'):
    if len(sequence) == 0:
        return ""

    if quote is None:
        quote = ""

    escape_item = lambda text: text.replace('"', '\\"')

    grammar = quote + escape_item(sequence[0]) + quote
    for idx, item in enumerate(sequence[1:]):
        new_item = "(" + quote + escape_item(item) + quote + ")?"
        if idx == 0:
            grammar += new_item
        else:
            grammar = grammar[: -2 * idx] + new_item + grammar[-2 * idx :]
    return grammar


# a grammar in GBNF notation which takes the context into account
# NOTE: for some reason the program crashes if the grammar is an instance attribute of the task class
@lru_cache
def extractive_qa_grammar_fn(context: str, verbose: bool = False):
    grammar_str = "(\n"
    tokens = re.split(r"(\W+)", context.strip())[:-1]

    for i in range(len(tokens)):
        if i > 0:
            grammar_str += "\n|\n"
        grammar_str += "(" + grammar_continuous_with_arbitrary_end(tokens[i:]) + ")"
    grammar_str += "\n)"
    return LlamaGrammar.from_string(f"root ::= {grammar_str}", verbose=verbose)


class QuestionAnswering(Task):
    shorthand = "qa"

    def __init__(self, model, options: Namespace):

        self.metric = load_metric("squad")

        super().__init__(
            model,
            "squad",
            "squad",
            use_grammar=options.use_grammar,
            evaluation_strategy_cls=get_evaluation_strategy(
                options.evaluation_strategy
            ),
            validation_split=f"train[:{5 if options.debug else 200}]",
            test_split="validation[:20]" if options.debug else "validation",
        )

    def predict(self, prompt: str, datum: DatasetDatum):
        # run model for inference
        grammar = None
        if self.use_grammar:
            # context-sensitive grammar
            context = datum["context"]
            try:
                grammar = extractive_qa_grammar_fn(context)
            except Exception as e:
                logger.exception(
                    "Could not create grammar for context (potentially maximum recursion depth exceeded), therefore we do not use a grammar for this sample.\nContext (with length %d): %s",
                    len(context),
                    context,
                    exc_info=e,
                )

        response, usage = self.model(
            system_message=SYSTEM_MESSAGE,
            prompt=prompt,
            prompt_appendix=self.get_text_for_datum(datum),
            grammar=grammar,
        )

        if not self.use_grammar:
            # we postprocess the model output to return as answer
            response = response.strip()

        return response, usage

    def get_text_for_datum(self, datum: DatasetDatum) -> str:
        return (
            "\nContext: "
            + '"'
            + datum["context"]
            + '"'
            + "\nQuestion: "
            + '"'
            + datum["question"]
            + '"'
        )

    def _evaluate_sample(self, prompt: str, datum: DatasetDatum):
        answer, usage = self.predict(prompt, datum)
        # input(f'*** PREDICTION ***\n\tContext: {datum["context"]}\n\tQuestion: {datum["question"]}\n\tAnswer: {answer}\n\tGold answer: {datum["answers"]["text"][0]}')
        # TODO check if answer is lower-cased in metric computation

        result = self.metric.compute(
            predictions=[{"prediction_text": answer, "id": datum["id"]}],
            references=[{"answers": datum["answers"], "id": datum["id"]}],
        )

        return result["f1"] / 100, usage

    def _aggregate_result(self, results: list[float]) -> float:
        return sum(results) / len(results)

    def evaluate(
        self,
        prompt: str,
        dataset: Dataset,
        parent_histories: list[list[float]] | None = None,
    ):
        def replace_symbol_for_grammar(sample: DatasetDatum):
            symbol_replacement_mapping = {
                "\u2013": "-",
                "\u2014": "-",
            }
            symbol_replacement_mapping = dict(
                (re.escape(k), v) for k, v in symbol_replacement_mapping.items()
            )
            symbol_replacement_pattern = re.compile(
                "|".join(symbol_replacement_mapping.keys())
            )
            replace_fn = lambda text: symbol_replacement_pattern.sub(
                lambda m: symbol_replacement_mapping[re.escape(m.group(0))], text
            )
            sample["context"] = replace_fn(sample["context"])
            sample["answers"]["text"] = [
                replace_fn(text) for text in sample["answers"]["text"]
            ]
            return sample

        if self.use_grammar:
            # NOTE: the LlamaGrammar has issues with symbol '–' therefore we replace all occurences with '-' (hyphen)
            dataset = dataset.map(replace_symbol_for_grammar, desc="Replacing symbols")
        return super().evaluate(prompt, dataset, parent_histories=parent_histories)

    @property
    def metric_name(self):
        return "f1"

    @property
    def base_prompt(self):
        # TODO find good prompt
        return """In this task, you are given a context and a question. The task is to answer the question given the context. Return only the answer without any other text. Make sure that the answer is taken directly from the context."""


tasks = {task.shorthand: task for task in Task.__subclasses__()}


def get_task(name: str, evaluation_model: LLMModel, options: Namespace):
    if name not in tasks:
        raise ValueError("Model %s does not exist", name)
    return tasks[name](evaluation_model, options)


argument_parser.add_argument("--debug", "-d", action="store_true", default=None)
argument_group = argument_parser.add_argument_group("Task arguments")
argument_group.add_argument("--use-grammar", "-g", action="store_true")
argument_group.add_argument(
    "--evaluation-strategy",
    choices=EvaluationStrategyKeys.__args__,
    default="simple",
)
argument_group.add_argument(
    "--task", "-t", type=str, required=True, choices=tasks.keys()
)
