# %%
import logging
from datetime import datetime
from functools import wraps
from inspect import getfullargspec
from pathlib import Path
from pprint import pformat
from textwrap import dedent, fill, indent
from typing import Any, Callable

run_directory = Path("runs/run-" + datetime.now().strftime("%Y-%m-%d %H-%M-%S"))
run_directory.mkdir(parents=True, exist_ok=False)
logger = logging.getLogger("test-classifier")
logger.setLevel(level=logging.DEBUG)
file_handler = logging.FileHandler(run_directory / "output.log")
file_handler.setLevel(logging.DEBUG)
formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
logger.addHandler(file_handler)


class log_calls:
    description: str

    template = dedent(
        """
    ----------------------------------------
    {description}
    {func_name}:
        \tArguments:
        {arguments}
        \tResult:
        {result}
    ----------------------------------------
    """
    )

    def __init__(self, description: str, level: int = logging.DEBUG):
        self.description = description
        self.level = level

    def __call__(self, func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            arguments = self._get_named_arguments(func, *args, **kwargs)
            result = func(*args, **kwargs)
            logger.log(
                self.level,
                self.template.format(
                    description=self.description,
                    func_name=func.__name__,
                    arguments=indent(pformat(arguments), "\t"),
                    result=indent(pformat(result), "\t"),
                ),
            )
            return result

        return wrapper

    def _get_named_arguments(self, func: Callable[..., Any], *args, **kwargs):
        arg_spec = getfullargspec(func)
        arguments = {}
        for argument_name in arg_spec.args:
            argument_index = arg_spec.args.index(argument_name)
            try:
                value = args[argument_index]
            except IndexError:
                value = kwargs[argument_name]
            arguments[argument_name] = value
        return arguments


@log_calls("Saving genealogy")
def save_genealogy(family_tree, P, S, T):
    from graphviz import Digraph

    dot = Digraph(comment="Genealogy")
    for t in range(T + 1):
        with dot.subgraph(name=f"cluster_{t}") as cluster:
            cluster.attr(
                label=f"Generation {t}",
                color="lightgrey",
            )
            for n in range(len(P[t])):
                cluster.node(f"{t},{n}", label=f"{fill(P[t][n])}\nAccuracy: {S[t][n]}")
                if parents := family_tree.get(P[t][n]):
                    if parents[0] in P[t]:
                        parent1_index = P[t].index(parents[0])
                    else:
                        parent1_index = P[t - 1].index(parents[0])

                    if parents[1] in P[t]:
                        parent2_index = P[t].index(parents[1])
                    else:
                        parent2_index = P[t - 1].index(parents[1])

                    dot.edge(f"{t},{parent1_index}", f"{t},{n}")
                    dot.edge(f"{t},{parent2_index}", f"{t},{n}")
                if t > 0 and P[t][n] in P[t - 1]:
                    parent = P[t - 1].index(P[t][n])
                    dot.edge(f"{t - 1},{parent}", f"{t},{n}", color="lightgrey")

    dot.render(run_directory / "genealogy", view=True, engine="dot")


def save_snapshot(family_tree, P, S, T, N):
    import json

    with open(run_directory / "snapshot.json", "w") as f:
        json.dump(
            {
                "family_tree": family_tree,
                "P": P,
                "S": S,
                "T": T,
                "N": N,
            },
            f,
            indent=4,
        )


def load_snapshot(path: Path):
    import json

    with path.open("r") as f:
        snapshot = json.load(f)
    return (
        snapshot["family_tree"],
        snapshot["P"],
        snapshot["S"],
        snapshot["T"],
        snapshot["N"],
    )


if __name__ == "__main__":
    args = {
        "P": [
            [
                "In this task, you are given sentences from movie reviews. The task is "
                'to classify a sentence as "’positive’" if the sentiment of the '
                'sentence is positive or as "’negative’" if the sentiment of the '
                "sentence is negative. Return label only without any other text.",
                "Your task is to identify and classify each given sentence based on "
                "its sentiment, with positive sentences labeled as such and negative "
                "sentences labeled as such. Please provide only the label for each "
                "sentence without any additional text.",
                "In this task, you are given sentences from movie reviews. The task is "
                "to identify and classify each given sentence based on its sentiment, "
                'with positive sentences labeled as "positive" and negative sentences '
                'labeled as "negative". Please provide only the label for each '
                "sentence without any additional text.\n",
                "Your task is to identify and classify each given sentence based on "
                'its sentiment, with positive sentences labeled as "positive" and '
                'negative sentences labeled as "negative". Please provide only the '
                "label for each sentence without any additional text. The given "
                "sentences are from movie reviews.\n",
            ],
            [
                "In this task, you are given sentences from movie reviews. The task is "
                'to classify a sentence as "’positive’" if the sentiment of the '
                'sentence is positive or as "’negative’" if the sentiment of the '
                "sentence is negative. Return label only without any other text.",
                "Your task is to identify and classify each given sentence based on "
                'its sentiment, with positive sentences labeled as "positive" and '
                'negative sentences labeled as "negative". Please provide only the '
                "label for each sentence without any additional text. The given "
                "sentences are from movie reviews.\n",
                "Your task is to identify and classify each given sentence based on "
                'its sentiment, with positive sentences labeled as "positive" and '
                'negative sentences labeled as "negative". Please provide only the '
                "label for each sentence without any additional text. The given "
                "sentences are from movie reviews.\n",
                "Your task is to identify and classify each given sentence based on "
                'its sentiment, with positive sentences labeled as "positive" and '
                'negative sentences labeled as "negative". Please provide only the '
                "label for each sentence without any additional text. The given "
                "sentences are from movie reviews.\n",
            ],
            [
                "In this task, you are given sentences from movie reviews. The task is "
                'to classify a sentence as "’positive’" if the sentiment of the '
                'sentence is positive or as "’negative’" if the sentiment of the '
                "sentence is negative. Return label only without any other text.",
                "Your task is to identify and classify each given sentence based on "
                'its sentiment, with positive sentences labeled as "positive" and '
                'negative sentences labeled as "negative". Please provide only the '
                "label for each sentence without any additional text. The given "
                "sentences are from movie reviews.\n",
            ],
        ],
        "S": [[0.94, 0.85, 0.86, 0.87], [0.94, 0.87, 0.9, 0.87], [0.94, 0.9]],
        "T": 2,
        "N": 2,
        "family_tree": {
            'In this task, you are given sentences from movie reviews. The task is to identify and classify each given sentence based on its sentiment, with positive sentences labeled as "positive" and negative sentences labeled as "negative". Please provide only the label for each sentence without any additional text.\n': (
                'In this task, you are given sentences from movie reviews. The task is to classify a sentence as "’positive’" if the sentiment of the sentence is positive or as "’negative’" if the sentiment of the sentence is negative. Return label only without any other text.',
                "Your task is to identify and classify each given sentence based on its sentiment, with positive sentences labeled as such and negative sentences labeled as such. Please provide only the label for each sentence without any additional text.",
            ),
            'Your task is to identify and classify each given sentence based on its sentiment, with positive sentences labeled as "positive" and negative sentences labeled as "negative". Please provide only the label for each sentence without any additional text. The given sentences are from movie reviews.\n': (
                'Your task is to identify and classify each given sentence based on its sentiment, with positive sentences labeled as "positive" and negative sentences labeled as "negative". Please provide only the label for each sentence without any additional text. The given sentences are from movie reviews.\n',
                'In this task, you are given sentences from movie reviews. The task is to classify a sentence as "’positive’" if the sentiment of the sentence is positive or as "’negative’" if the sentiment of the sentence is negative. Return label only without any other text.',
            ),
        },
    }

    save_snapshot(**args)
    print(load_snapshot(run_directory / "snapshot.json"))

# %%
