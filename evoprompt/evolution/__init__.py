from evoprompt.cli import argument_parser
from evoprompt.evolution.evolution import (
    DifferentialEvolution,
    DifferentialEvolutionWithCot,
    EvolutionAlgorithm,
    GeneticAlgorithm,
)
from evoprompt.utils import get_all_subclasses

optimizers = {
    algorithm.shorthand: algorithm
    for algorithm in get_all_subclasses(EvolutionAlgorithm)
}


def get_optimizer_class(name: str) -> type[EvolutionAlgorithm]:
    if name not in optimizers:
        raise ValueError("Optimization Algorithm %s does not exist", name)
    return optimizers[name]


argument_parser.add_argument(
    "--evolution-algorithm",
    "-a",
    type=str,
    choices=optimizers.keys(),
    default="ga",
)
argument_parser.add_argument(
    "--evolution-demo-source",
    type=str,
    nargs="+",
    choices=["static", "interactive", "none"],
    default=["static"],
    help="Whether to use static or interactive demos for the evolution.",
)
argument_parser.add_argument(
    "--max-generation-tries",
    type=int,
    default=1,
    help="The number of generations to try if judged as bad",
)
argument_parser.add_argument(
    "--max-annotations-per-generation",
    type=int,
    help="The maximum number of annotations to collect per evolution step.",
)
