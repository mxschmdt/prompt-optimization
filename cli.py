from argparse import ArgumentParser

argument_parser = ArgumentParser()

argument_parser.add_argument(
    "--evolution-engine", "-e", type=str, choices=["openai", "llama2"], default="llama2"
)
argument_parser.add_argument(
    "--evolution-algorithm", "-a", type=str, choices=["ga", "de"], default="ga"
)
