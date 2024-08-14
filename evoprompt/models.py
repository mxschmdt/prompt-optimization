import inspect
import logging
from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, ClassVar

import joblib
import llama_cpp
import openai

from evoprompt.cli import argument_parser
from evoprompt.opt_types import ModelUsage
from evoprompt.utils import get_seed

logger = logging.getLogger(__name__)


current_directory = Path(__file__).resolve().parent

mem = joblib.Memory(location=".cache_dir", verbose=0)


@mem.cache
def get_model_completion(model, chat, *args, **kwargs):
    if chat:
        return model.create_chat_completion(*args, **kwargs)
    else:
        return model.create_completion(*args, **kwargs)


class LLMModel(ABC):
    models: ClassVar[dict[str, type["LLMModel"]]] = {}
    chat: bool

    def __init_subclass__(cls) -> None:
        if inspect.isabstract(cls):
            return
        cls.models[cls.__name__.lower()] = cls
        cls.register_arguments(argument_parser)

    @classmethod
    def get_model(cls, name: str, options: Namespace):
        if name not in cls.models:
            raise ValueError("Model %s does not exist", name)
        return cls.models[name](options)

    def __init__(self, options: Namespace):
        self.usage = ModelUsage()
        self.chat = options.chat

    def create_completion(
        self,
        system_message: str | None,
        prompt: str,
        *,
        prompt_appendix: str = "",
        prompt_prefix: str = "",
        prompt_suffix: str = "",
        chat: bool | None = None,
        stop: str = None,
        max_tokens: int = None,
        history: dict = None,
        **kwargs: Any,
    ) -> tuple[str, ModelUsage]:
        return self._create_completion(
            system_message=system_message,
            prompt=prompt,
            prompt_appendix=prompt_appendix,
            prompt_prefix=prompt_prefix,
            prompt_suffix=prompt_suffix,
            chat=chat,
            stop=stop,
            max_tokens=max_tokens,
            history=history,
            **kwargs,
        )

    @abstractmethod
    def _create_completion(
        self,
        system_message: str | None,
        prompt: str,
        *,
        prompt_appendix: str = "",
        prompt_prefix: str = "",
        prompt_suffix: str = "",
        chat: bool | None = None,
        stop: str = None,
        max_tokens: int = None,
        history: dict = None,
        **kwargs: Any,
    ) -> tuple[str, ModelUsage]:
        pass

    def __call__(
        self,
        *args,
        **kwargs,
    ) -> tuple[str, ModelUsage]:
        return self.create_completion(*args, **kwargs)

    @classmethod
    @abstractmethod
    def register_arguments(cls, parser: ArgumentParser):
        pass


class Llama(LLMModel):

    def __init__(
        self,
        options: Namespace,
        n_gpu_layers: int = 60,
        n_threads: int = 8,
        n_ctx: int = 4096,
        **kwargs,
    ) -> None:

        super().__init__(options)

        # initialize model
        seed = get_seed()
        if seed is not None:
            kwargs["seed"] = seed
        if options.llama_path is not None:
            # use local file
            self.model = llama_cpp.Llama(
                str(options.llama_path),
                chat_format=options.chat_format,
                chat_handler=options.chat_handler,
                verbose=options.verbose > 1 or options.llama_verbose,
                n_gpu_layers=n_gpu_layers,
                n_threads=n_threads,
                n_ctx=n_ctx,
                **kwargs,
            )
        else:
            # use pre-trained model from HF hub
            self.model = llama_cpp.Llama.from_pretrained(
                repo_id=options.llama_model,
                filename=options.llama_model_file,
                chat_format=options.chat_format,
                chat_handler=options.chat_handler,
                verbose=options.verbose > 1 or options.llama_verbose,
                n_gpu_layers=n_gpu_layers,
                n_threads=n_threads,
                n_ctx=n_ctx,
                # max_tokens=2,
                **kwargs,
            )

    def _create_completion(
        self,
        system_message: str | None,
        prompt: str,
        *,
        prompt_appendix: str = "",
        prompt_prefix: str = "",
        prompt_suffix: str = "",
        chat: bool | None = None,
        stop: str = None,
        max_tokens: int = None,
        history: dict = None,
        **kwargs: Any,
    ) -> tuple[str, ModelUsage]:
        if chat is None:
            chat = self.chat

        if chat:
            messages = [
                {
                    "role": "user",
                    "content": prompt_prefix + prompt + prompt_suffix + prompt_appendix,
                }
            ]
            # a history is prepended to the messages, and we assume that it also includes a system message, i.e., we never add a system message in this case
            # TODO is it better to check for a system message?
            if history is not None:
                messages = history + messages
            elif system_message:
                messages.insert(
                    0,
                    {
                        "role": "system",
                        "content": system_message,
                    },
                )
            if "grammar" in kwargs and kwargs["grammar"] is not None:
                # grammer cannot be pickled therefore we cannot use caching when a grammar is provided
                # logger.warnning
                model_fn = get_model_completion.func
            else:
                # use cached function
                model_fn = get_model_completion

            response = model_fn(
                self.model,
                chat,
                messages=messages,
                stop=stop,
                max_tokens=max_tokens,
                **kwargs,
            )
            response_text = response["choices"][0]["message"]["content"]
        else:
            prompt = (
                (system_message if system_message else "")
                + prompt_prefix
                + prompt
                + prompt_suffix
                + prompt_appendix
            )
            response = self.model.create_completion(
                prompt=prompt,
                stop=stop,
                max_tokens=max_tokens,
                **kwargs,
            )
            response_text = response["choices"][0]["text"]
            messages = [
                {
                    "role": "user",
                    "content": prompt,
                }
            ]
        messages.append(
            {
                "role": "assistant",
                "content": response_text,
            }
        )
        # input(f"Response: {response_text}")
        usage = ModelUsage(**response["usage"])
        return response_text, messages, usage

    @classmethod
    def register_arguments(cls, parser: ArgumentParser):
        group = parser.add_argument_group(f"{cls.__name__} model arguments")
        group.add_argument(
            "--llama-path",
            type=Path,
            help="Specify path to local Llama model, takes precedence over --llama-model",
        ),
        group.add_argument(
            "--llama-model",
            type=str,
            default="TheBloke/Llama-2-13B-chat-GGUF",
            help="A pre-trained model from HF hub",
        ),
        group.add_argument(
            "--llama-model-file",
            type=str,
            # TODO provide some help for selecting model files, and point user to set this argument if needed
            default="llama-2-13b-chat.Q5_K_M.gguf",
            help="Specify the model file in case of a pre-trained model from HF hub, e.g., a specific quantized version",
        ),
        group.add_argument(
            "--chat-format",
            type=str,
            help="Override chat format (--chat-handler takes precedence if specified)",
        )
        group.add_argument(
            "--chat-handler",
            type=str,
            help="Override chat handler (takes precedence over --chat-format)",
        )
        group.add_argument(
            "--llama-verbose",
            "-v",
            action="store_true",
            help="Increase verbosity of Llama model",
        )


class OpenAI(LLMModel):
    """Queries an OpenAI model using its API."""

    def __init__(
        self,
        options: Namespace,
        verbose: bool = False,
        **kwargs,
    ) -> None:
        self.model_name = options.openai_model
        super().__init__(options)

        # initialize client for API calls
        self.openai_client = openai.OpenAI(**kwargs)

    def __call__(
        self,
        system_message: str | None,
        prompt: str,
        *,
        prompt_appendix: str = "",
        prompt_prefix: str = "",
        prompt_suffix: str = "",
        chat: bool | None = None,
        stop: str = "</prompt>",
        max_tokens: int = None,
        **kwargs: Any,
    ) -> tuple[str, ModelUsage]:
        if chat is None:
            chat = self.chat

        if chat:
            messages = [
                {
                    "role": "user",
                    "content": prompt_prefix + prompt + prompt_suffix + prompt_appendix,
                }
            ]
            if system_message:
                messages.insert(
                    0,
                    {
                        "role": "system",
                        "content": system_message,
                    },
                )
            response = self.openai_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                stop=stop,
                max_tokens=max_tokens,
                **kwargs,
            )
            usage = ModelUsage(**response.usage.__dict__)
            return response.choices[0].message.content, usage
        else:
            response = self.openai_client.completions.create(
                model=self.model,
                prompt=(system_message if system_message else "")
                + prompt_prefix
                + prompt
                + prompt_suffix
                + prompt_appendix,
                stop=stop,
                max_tokens=max_tokens,
                **kwargs,
            )
            usage = ModelUsage(**response.usage.__dict__)
            return response.choices[0].text, usage

    @classmethod
    def register_arguments(cls, parser: ArgumentParser):
        group = parser.add_argument_group("OpenAI model arguments")
        group.add_argument("--openai-model", "-m", type=str, default="gpt-3.5-turbo")


argument_group = argument_parser.add_argument_group("Model arguments")
argument_group.add_argument(
    "--evolution-engine",
    "-e",
    type=str,
    choices=LLMModel.models.keys(),
    default="llama",
)
argument_group.add_argument("--chat", "-c", action="store_true")
