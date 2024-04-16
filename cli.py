from argparse import ArgumentParser

from models import MODELS

# from typing import Literal

# import pydantic

# class Arguments(pydantic.BaseModel):
#     # Required Args
#     evolution_engine: Literal['llama2', 'openai'] = pydantic.Field("llama2", description="the evolution engine")
#     evolution_algorithm: Literal['ga', 'de'] = pydantic.Field(description="the evolution algorithm")
#     # model_path: str = pydantic.Field(description="the model path")
#     task: Literal['sa', 'qa'] = pydantic.Field(description="the model path")
#     use_grammar: bool = pydantic.Field(False, description="use grammar")
#     debug: bool = pydantic.Field(None, description="use grammar")
#     chat: bool = pydantic.Field(False, description="use chat mode")


argument_parser = ArgumentParser()

argument_parser.add_argument(
    "--evolution-engine", "-e", type=str, choices=MODELS.keys(), default="llama2"
)
argument_parser.add_argument(
    "--evolution-algorithm", "-a", type=str, choices=["ga", "de"], default="ga"
)
argument_parser.add_argument("--model", "-m", type=str)
argument_parser.add_argument(
    "--task", "-t", type=str, required=True, choices=["sa", "qa"]
)
argument_parser.add_argument("--use-grammar", "-g", action="store_true")
argument_parser.add_argument("--debug", "-d", action="store_true", default=None)
argument_parser.add_argument("--chat", "-c", action="store_true")
