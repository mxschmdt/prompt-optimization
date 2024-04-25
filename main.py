import os
from typing import Any

from dotenv import load_dotenv

from cli import argument_parser
from evolution import DifferentialEvolution, GeneticAlgorithm, get_optimizer_class
from models import Llama2, LLMModel, OpenAI, get_model
from task import QuestionAnswering, SentimentAnalysis, get_task
from utils import logger

load_dotenv()


def conv2bool(_str: Any):
    if isinstance(_str, bool):
        return _str
    if str(_str).lower() in ["1", "true"]:
        return True
    if str(_str).lower() in ["0", "false"]:
        return False
    return None


if __name__ == "__main__":
    options = argument_parser.parse_args()

    # set up evolution model
    evolution_model = get_model(options.evolution_engine, options)

    match options.evolution_engine:
        case "llama2":
            logger.info("Using Llama2 as the evolution engine")
        case "openai":
            logger.info(f"Using {options.openai_model} as the evolution engine")

    # set up evaluation model
    # NOTE currenty we always stick to Llama2 as evaluation engine
    # TODO allow to set separate engine and model for evaluation?
    logger.info("Using Llama2 as the evaluation engine")
    evaluation_model: LLMModel
    match options.evolution_engine:
        case "llama2":
            evaluation_model = evolution_model
        case "openai":
            evaluation_model = Llama2(options)

    # log cli arguments
    logger.info(
        "CLI arguments:\n\tPositional:%s\n\tKeyword:\n\t\t%s",
        ", ".join(options._get_args()),
        "\n\t\t".join((f"{param}={value}" for param, value in options._get_kwargs())),
    )

    # debug mode will allow for a quick run
    debug = options.debug
    if debug is None:
        debug = conv2bool(os.getenv("EP_DEBUG", False))
        if debug is None:
            raise ValueError(
                f"'{os.getenv('EP_DEBUG')}' is not allowed for env variable EP_DEBUG."
            )

    task = get_task(options.task, evaluation_model, options)
    logger.info(
        f"Running with task {task.__class__.__name__} on dataset {task.validation_dataset.info.dataset_name}"
    )

    logger.info("Using evolutionary algorithm '%s'", options.evolution_algorithm)

    optimizer_class = get_optimizer_class(options.evolution_algorithm)
    optimizer = optimizer_class(
        population_size=10,
        task=task,
        evolution_model=evolution_model,
        evaluation_model=evaluation_model,
    )
    optimizer.run(10, debug=debug, add_snapshot_dict=options.__dict__)
