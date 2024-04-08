import os
from typing import Any

from cli import argument_parser
from dotenv import load_dotenv
from evolution import DifferentialEvolution, GeneticAlgorithm
from models import Llama2, OpenAI
from task import QuestionAnswering, SentimentAnalysis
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
    match options.evolution_engine:
        case "llama2":
            logger.info("Using Llama2 client as the evolution engine")
            evolution_model = Llama2(
                model_path=options.model_path,
                chat=options.chat,
            )

        case "openai":
            logger.info("Using OpenAI client as the evolution engine")
            evolution_model = OpenAI("gpt-3.5-turbo", chat=options.chat)

    # set up evaluation model
    # NOTE currenty we always stick to Llama2 as evaluation model
    match options.evolution_engine:
        case "llama2":
            evaluation_model = evolution_model
        case "openai":
            evaluation_model = Llama2(
                model_path=options.model_path,
                chat=options.chat,
            )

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

    match options.task:
        case "sa":
            logger.info("Running with task sentiment analysis on dataset SetFit/sst2")
            task = SentimentAnalysis(
                evaluation_model,
                "SetFit/sst2",
                "SetFit/sst2",
                use_grammar=options.use_grammar,
                validation_split=f"validation[:{5 if debug else 200}]",
                test_split="test[:20]" if debug else "test",
            )
        case "qa":
            logger.info("Running with task question answering on dataset squad")
            task = QuestionAnswering(
                evaluation_model,
                "squad",
                "squad",
                use_grammar=options.use_grammar,
                validation_split=f"train[:{5 if debug else 200}]",
                test_split="validation[:20]" if debug else "validation",
            )
        case _:
            raise ValueError(
                f"Task {options.task} does not exist. Choose from 'sa', 'qa'."
            )

    logger.info("Using evolutionary algorithm '%s'", options.evolution_algorithm)

    # TODO allow to register algorithms and map to classes
    if options.evolution_algorithm == "ga":
        optimizer_class = GeneticAlgorithm
    else:
        optimizer_class = DifferentialEvolution

    optimizer = optimizer_class(
        population_size=10,
        task=task,
        evolution_model=evolution_model,
        evaluation_model=evaluation_model,
    )
    optimizer.run(10, debug=debug, add_snapshot_dict=options.__dict__)
