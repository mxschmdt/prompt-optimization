from argparse import Namespace
import argparse
import logging
from evoprompt.models import LLMModel
from evoprompt.task import get_task, tasks

from evoprompt.utils import setup_console_logger

logger = logging.getLogger(__name__)


def evaluate_prompt(prompt: str, **kwargs):
    logger.info(f'Evaluating prompt "{prompt}"')

    evaluation_model = LLMModel.get_model(name="llamachat", options=options)

    task = get_task(
        "sst5",
        evaluation_model,
        **kwargs,
    )

    eval_score, eval_usage, _ = task.evaluate_validation(prompt)
    logger.info(f"Score on evaluation set: {eval_score}")
    test_score, test_usage, _ = task.evaluate_test(prompt)
    logger.info(f"Score on test set: {test_score}")


if __name__ == "__main__":
    setup_console_logger()

    argparser = argparse.ArgumentParser()
    argparser.add_argument("-p", "--prompt", type=str, required=True)
    argparser.add_argument(
        "-t", "--task", type=str, choices=sorted(tasks.keys()), required=True
    )
    args = argparser.parse_args()

    options = Namespace(
        llama_path=None,
        llama_model="QuantFactory/Meta-Llama-3.1-8B-Instruct-GGUF",
        llama_model_file="Meta-Llama-3.1-8B-Instruct.Q8_0.gguf",
        chat_format=None,
        chat_handler=None,
        verbose=False,
        llama_verbose=False,
        disable_cache=False,
        use_grammar=False,
        evaluation_strategy="simple",
        max_tokens=None,
    )

    evaluate_prompt(**vars(args), **vars(options))
