from abc import abstractmethod
import logging
import re
from typing import Any, Mapping

from datasets import Dataset
from llama_cpp import LlamaGrammar
from evoprompt.task import Task
from evoprompt.task.task import DatasetDatum


logger = logging.getLogger(__name__)


class TextClassification(Task):
    def _evaluate_sample(self, prompt: str, datum: DatasetDatum):
        gold_label = self._get_gold_label_for_datum(datum)
        class_mapping = self._get_label_mapping()
        response, usage = self.predict(prompt=prompt, datum=datum)
        if self.use_grammar:
            # model output is from label space
            answer_label = class_mapping[response]
        else:
            matches = re.findall(
                # regex that matches "negative" or "positive" after "Response: "
                rf"Response: ({'|'.join(class_mapping.keys())})",
                response,
                flags=re.IGNORECASE,
            )
            if matches:
                answer_label = class_mapping[matches[-1]]
            else:
                # TODO in this case we could try other stuff, like checking if a class label is somewhere in the response?
                logger.warning(f"Invalid answer: {response}")
                return "failed", usage

        classification_result = "incorrect" if answer_label != gold_label else "correct"
        return classification_result, usage

    def _get_demonstration_sample_ids(
        self, dataset: Dataset, n_evaluation_demo: int
    ) -> list[Any]:
        # we need to return row indices hence we add them first as a new column to keep track of them
        dataset_with_row_indices = dataset.map(
            lambda _, idx: {"idx": idx}, with_indices=True
        ).shuffle(42)
        sample_ids = []
        for label in self._get_label_mapping().values():
            sample_ids_for_label = dataset_with_row_indices.filter(
                lambda sample: self._get_gold_label_for_datum(sample) == label
            )[:n_evaluation_demo]["idx"]
            sample_ids += sample_ids_for_label
        return sample_ids

    # NOTE cannot be cached since grammar is not picklable
    def _get_grammar(self, datum: DatasetDatum, verbose: bool = False):
        return LlamaGrammar.from_string(
            "root ::= ({})".format(
                "|".join(('"' + cons + '"') for cons in self._get_label_mapping())
            ),
            verbose=verbose,
        )

    def _get_prompt_text_for_datum(self, datum: DatasetDatum) -> str:
        # TODO do we need quotes?
        return "\nInput: " + '"' + self._get_text_for_datum(datum) + '"'

    @abstractmethod
    def _get_label_mapping(self) -> Mapping:
        pass

    @abstractmethod
    def _get_text_for_datum(self, datum: DatasetDatum) -> str:
        pass

    @abstractmethod
    def _get_gold_label_for_datum(self, datum: DatasetDatum) -> str:
        pass

    def _get_prompt_output_for_datum(self, datum: DatasetDatum) -> str:
        id_to_label = {v: k for k, v in self._get_label_mapping().items()}
        return id_to_label[self._get_gold_label_for_datum(datum)]

    def _aggregate_result(self, results: list[str]) -> float:
        num_correct_results = sum(1 for result in results if result == "correct")
        accuracy = num_correct_results / len(results)
        return accuracy

    @property
    def metric_name(self):
        return "accuracy"
