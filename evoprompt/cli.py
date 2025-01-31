from argparse import ArgumentParser

argument_parser = ArgumentParser(conflict_handler="resolve")

argument_parser.add_argument(
    "--num-generations",
    type=int,
    default=10,
    help="Number of generations to run the evolution for.",
)
argument_parser.add_argument(
    "--population-size",
    type=int,
    default=10,
    help="Population size for the evolution.",
)
