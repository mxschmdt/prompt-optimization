import hashlib
import inspect
import json
import logging
import warnings
from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Callable, ClassVar

import llama_cpp
import openai
from diskcache import Cache

from evoprompt.cli import argument_parser
from evoprompt.opt_types import ModelUsage
from evoprompt.utils import get_seed

logger = logging.getLogger(__name__)
logging.captureWarnings(True)
warnings.simplefilter("once")


class LLMModel(ABC):
    models: ClassVar[dict[str, type["LLMModel"]]] = {}

    def __init_subclass__(cls) -> None:
        if inspect.isabstract(cls):
            return
        cls.models[cls.__name__.lower()] = cls
        cls.register_arguments(argument_parser)

    @classmethod
    def get_model(cls, name: str, options: Namespace, **kwargs):
        if name not in cls.models:
            raise ValueError("Model %s does not exist", name)
        return cls.models[name](options=options, **kwargs)

    def __init__(self, options: Namespace, **kwargs):
        self.usage = ModelUsage()

        # store kwargs for caching
        self.options = options
        self.kwargs = kwargs

        # set up caching for model calls
        self._call_model_cached = None
        if not options.disable_cache:
            cache = Cache(Path(".cache_dir", self.model_cache_key))

            @cache.memoize(typed=True, ignore=["func"])
            def _call_function(func, *args, **kwargs):
                return func(*args, **kwargs)

            self._call_model_cached = _call_function

    @abstractmethod
    def build_model_input(
        self,
        prompt: str,
        system_message: str | None,
        messages: list[dict[str, str]],
        history: list[dict[str, str]] | None = None,
    ):
        pass

    def create_completion(
        self,
        system_message: str | None,
        prompt: str,
        *,
        use_cache: bool = False,
        prompt_appendix: str = "",
        prompt_prefix: str = "",
        prompt_suffix: str = "",
        stop: str = None,
        history: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> tuple[str, ModelUsage]:
        # create prompt
        prompt = prompt_prefix + prompt + prompt_suffix + prompt_appendix
        messages = [self._get_user_message(prompt)]
        model_input, messages = self.build_model_input(
            prompt, system_message, messages, history
        )

        reponse, usage = self._create_completion(
            **model_input,
            stop=stop,
            use_cache=use_cache,
            **kwargs,
        )

        messages.append(self._get_assistant_message(reponse))
        return reponse, messages, usage

    def _get_user_message(self, content: str):
        return {
            "role": "user",
            "content": content,
        }

    def _get_system_message(self, content: str):
        return {
            "role": "system",
            "content": content,
        }

    def _get_assistant_message(self, content: str):
        return {
            "role": "assistant",
            "content": content,
        }

    def _call_model(
        self, model_completion_fn: Callable, use_cache: bool = False, **kwargs
    ):
        if "grammar" in kwargs and kwargs["grammar"] is not None:
            # grammar cannot be pickled therefore we cannot use caching when a grammar is provided
            warnings.warn("Caching is disabled when a grammar is provided.")
            use_cache = False

        if use_cache and self._call_model_cached is not None:
            return self._call_model_cached(model_completion_fn, **kwargs)
        else:
            return model_completion_fn(**kwargs)

    @property
    def model_cache_key(self):
        unique_options_key = json.dumps(
            vars(self.options),
            sort_keys=True,
        ) + json.dumps(
            self.kwargs,
            sort_keys=True,
        )
        cache_key = (
            str(self.model_name).replace("/", "_")
            + "/"
            + hashlib.sha1(unique_options_key.encode()).hexdigest()
        )
        return cache_key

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
        # initialize model
        add_kwargs = {}
        seed = get_seed()
        if seed is not None:
            add_kwargs["seed"] = seed

        if options.llama_path is not None:
            # use local file
            self.model = llama_cpp.Llama(
                model_path=options.llama_path,
                chat_format=options.chat_format,
                chat_handler=options.chat_handler,
                verbose=options.verbose > 1 or options.llama_verbose,
                n_gpu_layers=n_gpu_layers,
                n_threads=n_threads,
                n_ctx=n_ctx,
                **add_kwargs,
                **kwargs,
            )
            self.model_name = Path(options.llama_path).stem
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
                **add_kwargs,
                **kwargs,
            )
            self.model_name = Path(
                options.llama_model, options.llama_model_file
            ).with_suffix("")

        # pass all arguments to super constructor which should be taken into account for caching
        # needs to be called after model is initialized
        super().__init__(options=options, n_ctx=n_ctx, **kwargs)

    def build_model_input(
        self,
        prompt: str,
        system_message: str | None,
        messages: list[dict[str, str]],
        history: list[dict[str, str]] | None = None,
    ):
        if system_message is not None:
            prompt = system_message + prompt
        return {"prompt": prompt}, messages

    def _create_completion(
        self,
        use_cache: bool = False,
        **kwargs,
    ):
        response = self._call_model(
            self.model.create_completion,
            use_cache=use_cache,
            **kwargs,
        )
        response_text = response["choices"][0]["text"]

        usage = ModelUsage(**response["usage"])
        return response_text, usage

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
            default="QuantFactory/Meta-Llama-3-8B-Instruct-GGUF",
            help="A pre-trained model from HF hub",
        ),
        group.add_argument(
            "--llama-model-file",
            type=str,
            # TODO provide some help for selecting model files, and point user to set this argument if needed
            default="Meta-Llama-3-8B-Instruct.Q5_K_M.gguf",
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


class LlamaChat(Llama):

    def _create_completion(
        self,
        use_cache: bool = False,
        **kwargs,
    ):
        response = self._call_model(
            self.model.create_chat_completion,
            use_cache=use_cache,
            **kwargs,
        )
        response_text = response["choices"][0]["message"]["content"]

        usage = ModelUsage(**response["usage"])
        return response_text, usage

    def build_model_input(
        self,
        prompt: str,
        system_message: str | None,
        messages: list[dict[str, str]],
        history: list[dict[str, str]] | None = None,
    ):

        # a history is prepended to the messages, and we assume that it also includes a system message, i.e., we never add a system message in this case
        # TODO is it better to check for a system message in the history?
        if history is not None:
            messages = history + messages
            [messages.insert(index, entry) for index, entry in enumerate(history)]
        elif system_message:
            messages = [self._get_system_message(system_message)] + messages

        return {"messages": messages}, messages


class OpenAI(LLMModel):
    """Queries an OpenAI model using its API."""

    def __init__(
        self,
        options: Namespace,
        **kwargs,
    ) -> None:
        # initialize client for API calls
        self.openai_client = openai.OpenAI(**kwargs)
        self.model_name = options.openai_model

        super().__init__(options, **kwargs)

    def _create_completion(
        self,
        use_cache: bool = False,
        **kwargs,
    ):
        response = self._call_model(
            self.openai_client.completions.create,
            model=self.model,
            use_cache=use_cache,
            **kwargs,
        )
        response_text = response.choices[0].text

        usage = ModelUsage(**response.usage.__dict__)
        return response_text, usage

    def build_model_input(
        self,
        prompt: str,
        system_message: str | None,
        messages: list[dict[str, str]],
        history: list[dict[str, str]] | None = None,
    ):
        if system_message is not None:
            prompt = system_message + prompt
        return {"prompt": prompt}, messages

    @classmethod
    def register_arguments(cls, parser: ArgumentParser):
        group = parser.add_argument_group("OpenAI model arguments")
        group.add_argument("--openai-model", "-m", type=str, default="gpt-3.5-turbo")


class OpenAiChat(OpenAI):

    def _create_completion(
        self,
        use_cache: bool = False,
        **kwargs,
    ):
        response = self._call_model(
            self.openai_client.chat.completions.create,
            model=self.model_name,
            use_cache=use_cache,
            **kwargs,
        )
        response_text = response.choices[0].message.content
        usage = ModelUsage(**response.usage.__dict__)
        return response_text, usage

    def build_model_input(
        self,
        prompt: str,
        system_message: str | None,
        messages: list[dict[str, str]],
        history: list[dict[str, str]] | None = None,
    ):

        # a history is prepended to the messages, and we assume that it also includes a system message, i.e., we never add a system message in this case
        # TODO is it better to check for a system message in the history?
        if history is not None:
            messages = history + messages
            [messages.insert(index, entry) for index, entry in enumerate(history)]
        elif system_message:
            messages = [self._get_system_message(system_message)] + messages

        return {"messages": messages}, messages


argument_group = argument_parser.add_argument_group("Model arguments")
argument_group.add_argument(
    "--evolution-engine",
    "-e",
    type=str,
    choices=LLMModel.models.keys(),
    default="llama",
)
argument_group.add_argument(
    "--disable-cache",
    action="store_true",
)
argument_group.add_argument(
    "--max-tokens",
    type=int,
    help="Maximum number of tokens being generated from LLM. ",
)
