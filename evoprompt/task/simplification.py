from abc import abstractmethod
import logging

from evaluate import load as load_metric

from evoprompt.task.base_prompts import BasePromptsFromJsonMixin
from evoprompt.task import TextGeneration
from evoprompt.task.task import DatasetDatum

logger = logging.getLogger(__name__)


class Simplification(TextGeneration):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.metric = load_metric("evaluate-metric/sari")

    def compute_metric(self, datum: DatasetDatum, prediction: str) -> float:
        gold_labels = self._get_gold_label_generations_for_datum(datum)
        return self.metric.compute(
            sources=[self._get_text_for_datum(datum)],
            predictions=[prediction],
            references=[gold_labels],
        )

    @staticmethod
    def _get_prediction_prefix():
        return "Simplification: "

    @property
    def metric_name_optimize_for(self):
        return "sari"

    @abstractmethod
    # This method is needed for metric computation which needs several gold labels
    def _get_gold_label_generations_for_datum(
        self, datum: DatasetDatum
    ) -> list[str]: ...


class ASSET(BasePromptsFromJsonMixin, Simplification):
    shorthand = "asset"
    base_prompts_files = [
        "evoprompt/initial_prompts/asset/prompts.json",
        "evoprompt/initial_prompts/asset/prompts_auto.json",
    ]

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(
            *args,
            validation_dataset="facebook/asset",
            test_dataset="facebook/asset",
            validation_split="validation",
            test_split="test",
            **kwargs
        )

    @staticmethod
    def _get_text_for_datum(datum: DatasetDatum) -> str:
        return datum["original"]

    @staticmethod
    def _get_gold_label_generation_for_datum(datum: DatasetDatum) -> str:
        # ASSET has multiple simplifications for each datum
        # we take the first one as the gold label
        return datum["simplifications"][0]

    @staticmethod
    def _get_gold_label_generations_for_datum(datum: DatasetDatum) -> list[str]:
        return datum["simplifications"]


class ASSETAll(ASSET):
    shorthand = "asset-all"

    @staticmethod
    def _get_gold_label_generation_for_datum(datum: DatasetDatum) -> str:
        # ASSET has multiple simplifications for each datum
        # Using all simplifications as gold label might improve performance
        return str(datum["simplifications"])
