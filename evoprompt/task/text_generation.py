import logging
from abc import abstractmethod
from typing import Iterable

from datasets import Dataset
from llama_cpp import LlamaGrammar

from evoprompt.task import Task
from evoprompt.task.task import DatasetDatum
from evoprompt.utils import get_rng

logger = logging.getLogger(__name__)


class TextGeneration(Task):
    def _evaluate_sample(self, prompt: str, datum: DatasetDatum):
        response, usage = self.predict(prompt=prompt, datum=datum)
        response = response.lower()
        return self.compute_metric(datum, response), usage

    def _get_grammar(self, datum: DatasetDatum) -> LlamaGrammar:
        # there is no grammar for open text generation
        return None

    def _get_demonstration_sample_ids(
        self, dataset: Dataset, n_evaluation_demo: int
    ) -> Iterable[int]:
        # select demonstration samples uniformly at random
        return get_rng().choice(len(dataset), n_evaluation_demo, replace=False)

    def _get_prompt_text_for_datum(self, datum: DatasetDatum) -> str:
        # TODO do we need quotes?
        return "\nInput: " + '"' + self._get_text_for_datum(datum) + '"'

    def _get_gold_label_generation_for_datum(self, datum: DatasetDatum) -> str:
        return self._get_gold_label_for_datum(datum)

    @abstractmethod
    def _get_text_for_datum(self, datum: DatasetDatum) -> str:
        pass

    def _aggregate_result(self, results: list[str]) -> float:
        return sum(results) / len(results)
