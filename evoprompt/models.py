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
import weave
from diskcache import Cache

from evoprompt.cli import argument_parser
from evoprompt.opt_types import ModelUsage
from evoprompt.utils import get_seed

logger = logging.getLogger(__name__)
logging.captureWarnings(True)
warnings.simplefilter("once")

ChatMessages = list[dict[str, str]]


class LLMModel(ABC):
    registered_models: ClassVar[dict[str, type["LLMModel"]]] = {}
    # keeps track of loaded models so that we can reuse them instead of reloading them
    loaded_models: ClassVar[dict[type["LLMModel"], ("LLMModel", str)]] = {}

    def __init_subclass__(cls) -> None:
        if inspect.isabstract(cls):
            return
        LLMModel.registered_models[cls.__name__.lower()] = cls
        cls.register_arguments(argument_parser)

    @classmethod
    def get_model(cls, name: str, options: Namespace, **kwargs):
        if name not in LLMModel.registered_models:
            raise ValueError("Model %s does not exist", name)

        key = cls.get_options_kwargs_hash(options, kwargs)
        # check if model is already loaded
        if cls in LLMModel.loaded_models:
            model, model_key = LLMModel.loaded_models[cls]
            if model_key != key:
                raise ValueError(
                    f"Model {model} is already loaded with different arguments"
                )
        else:
            model = LLMModel.registered_models[name](options=options, **kwargs)
            LLMModel.loaded_models[cls] = (model, key)
        return model

    def __init__(self, options: Namespace, **kwargs):
        self.usage = ModelUsage()

        # store kwargs for caching
        self.options = options
        self.kwargs = kwargs

        # set up caching for model calls
        self._call_model_cached = None
        if not options.disable_cache:
            cache = Cache(Path(".cache_dir", self.model_cache_key))

            @cache.memoize(typed=True, ignore=[0, "func"])
            def _call_function(func, *args, **kwargs):
                return func(*args, **kwargs)

            self._call_model_cached = _call_function

    @abstractmethod
    def create_completion(
        self,
        system_message: str | None,
        prompt: str,
        *,
        use_cache: bool = False,
        stop: str | None = None,
        history: ChatMessages | None = None,
        **kwargs: Any,
    ) -> tuple[str, ChatMessages | None, ChatMessages, ModelUsage]:
        pass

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

    @staticmethod
    def get_options_kwargs_hash(options: Namespace, kwargs):
        # sometimes we want to ignore certain kwargs from the hash, e.g., when they are not relevant for the model or if they are not serializable
        kwargs = kwargs.copy()

        def iter_dict(d: dict, prefix: str = ""):
            for k, v in d.items():
                k = f"{prefix}{k}"
                if isinstance(v, dict):
                    yield from iter_dict(v, prefix=f"{k}.")
                else:
                    yield k, v

        ignore_cache_kwargs: list[str] | None = kwargs.pop("ignore_cache_kwargs", None)
        if ignore_cache_kwargs is not None:
            options = Namespace(
                **{
                    k: v
                    for k, v in iter_dict(vars(options))
                    if k not in ignore_cache_kwargs
                }
            )
            kwargs = {
                k: v for k, v in iter_dict(kwargs) if k not in ignore_cache_kwargs
            }

        unique_options_key = json.dumps(
            (vars(options), kwargs),
            sort_keys=True,
        )
        return hashlib.sha1(unique_options_key.encode()).hexdigest()

    @property
    def model_cache_key(self):
        return (
            str(self.model_name).replace("/", "_")
            + "/"
            + self.get_options_kwargs_hash(self.options, self.kwargs)
        )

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
        n_ctx: int = 8192,
        **kwargs,
    ) -> None:
        # initialize model
        add_kwargs = {}
        seed = get_seed()
        if seed is not None:
            add_kwargs["seed"] = seed

        # TODO some options could be optional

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

    def create_completion(
        self,
        system_message: str | None,
        prompt: str,
        *,
        use_cache: bool = False,
        stop: str | None = None,
        history: ChatMessages | None = None,
        **kwargs: Any,
    ) -> tuple[str, ChatMessages | None, ChatMessages, ModelUsage]:
        messages = [self._get_user_message(prompt)]
        if system_message is not None:
            prompt = system_message + prompt

        reponse, usage = self._create_completion(
            prompt=prompt,
            stop=stop,
            use_cache=use_cache,
            max_tokens=self.options.max_tokens,
            **kwargs,
        )

        messages.append(self._get_assistant_message(reponse))
        return reponse, None, messages, usage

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
            default="QuantFactory/Meta-Llama-3.1-8B-Instruct-GGUF",
            help="A pre-trained model from HF hub",
        ),
        group.add_argument(
            "--llama-model-file",
            type=str,
            # TODO provide some help for selecting model files, and point user to set this argument if needed
            default="Meta-Llama-3.1-8B-Instruct.Q8_0.gguf",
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


class ChatModel:

    @weave.op()
    def create_completion(
        self,
        system_message: str | None,
        prompt: str,
        *,
        use_cache: bool = False,
        stop: str | None = None,
        history: ChatMessages | None = None,
        **kwargs: Any,
    ) -> tuple[str, ChatMessages | None, ChatMessages, ModelUsage]:
        # a history is prepended to the messages, and we assume that it also includes a system message, i.e., we never add a system message in this case
        # TODO is it better to check for a system message in the history?
        messages = [self._get_user_message(prompt)]

        if history is None:
            if system_message:
                history = [self._get_system_message(system_message)]
            else:
                history = []

        reponse, usage = self._create_completion(
            messages=history + messages,
            stop=stop,
            use_cache=use_cache,
            max_tokens=self.options.max_tokens,
            **kwargs,
        )

        messages.append(self._get_assistant_message(reponse))
        return reponse, history, messages, usage


class LlamaChat(ChatModel, Llama):

    @weave.op()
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


class HfLlamaChat(ChatModel, Llama):

    def __init__(
        self,
        options: Namespace,
        model="meta-llama/Meta-Llama-3.1-8B-Instruct",
        **kwargs,
    ) -> None:
        import torch
        import transformers

        super().__init__(options, **kwargs)

        # set some default values
        model_kwargs = kwargs.pop("model_kwargs", {})
        if "torch_dtype" not in model_kwargs:
            model_kwargs["torch_dtype"] = torch.bfloat16
        if "device_map" not in model_kwargs:
            model_kwargs["device_map"] = "auto"

        # initialize model
        self.pipeline = transformers.pipeline(
            "text-generation",
            model=model,
            model_kwargs=model_kwargs,
            **kwargs,
        )
        # Setting the pad token to the eos token to avoid stdout prints
        self.pipeline.model.generation_config.pad_token_id = (
            self.pipeline.model.generation_config.eos_token_id
        )

    def _create_completion(
        self,
        messages: ChatMessages,
        use_cache: bool = False,
        max_tokens: int = None,
        **kwargs,
    ):
        response = self._call_model(
            self.pipeline,
            text_inputs=messages,
            use_cache=use_cache,
            max_length=max_tokens if max_tokens is not None else 1024,
            **kwargs,
        )
        response_text = response[0]["generated_text"][-1]["content"]
        # TODO no usage supported by HF pipeline; manually compute usage?
        usage = ModelUsage()
        return response_text, usage


class OpenAiChat(ChatModel, LLMModel):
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
            self.openai_client.chat.completions.create,
            model=self.model_name,
            use_cache=use_cache,
            **kwargs,
        )
        response_text = response.choices[0].message.content
        usage = ModelUsage(**response.usage.__dict__)
        return response_text, usage

    @classmethod
    def register_arguments(cls, parser: ArgumentParser):
        group = parser.add_argument_group("OpenAI model arguments")
        group.add_argument("--openai-model", "-m", type=str, default="gpt-3.5-turbo")


argument_group = argument_parser.add_argument_group("Model arguments")
argument_group.add_argument(
    "--disable-cache",
    action="store_true",
)
argument_group.add_argument(
    "--max-tokens",
    type=int,
    help="Maximum number of tokens being generated from LLM. ",
)
