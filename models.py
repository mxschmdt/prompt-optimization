from abc import abstractmethod
from pathlib import Path
from typing import Any, Callable

import openai
from llama_cpp import Llama
from opt_types import ModelUsage

current_directory = Path(__file__).resolve().parent


MODELS = {}


def register_model(name: str):
    def wrapper(f: Callable):
        global MODELS
        if name in MODELS:
            raise ValueError("Cannot register model class %s: already exists", name)
        MODELS[name] = f

        return f

    return wrapper


def get_models():
    return MODELS


def get_model_init(name: str):
    if name not in MODELS:
        raise ValueError("Model %s does not exist", name)
    return MODELS[name]


class LLMModel:
    chat: bool
    model: Any

    def __init__(self, chat: bool, model: Any):
        self.usage = ModelUsage()
        self.chat = chat
        self.model = model

    @abstractmethod
    def __call__(
        self,
        system_message: str | None,
        prompt: str,
        *,
        prompt_appendix: str,
        prompt_prefix: str,
        prompt_suffix: str,
        chat: bool | None,
        stop: str,
        max_tokens: int,
        **kwargs: Any,
    ) -> Any:
        pass


@register_model("llama2")
class Llama2(LLMModel):
    """Loads and queries a Llama2 model."""

    def __init__(
        self,
        model_path: str,
        chat: bool = False,
        n_gpu_layers: int = 60,
        n_threads: int = 8,
        n_ctx: int = 4096,
        verbose: bool = False,
        **kwargs,
    ) -> None:

        # initialize model
        model = Llama(
            model_path,
            chat_format="llama-2",
            verbose=verbose,
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads,
            n_ctx=n_ctx,
            **kwargs,
        )
        super().__init__(chat, model)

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
        max_tokens: int = 200,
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
            response = self.model.create_chat_completion(
                messages=messages,
                stop=stop,
                max_tokens=max_tokens,
                **kwargs,
            )
            response_text = response["choices"][0]["message"]["content"]
        else:
            response = self.model.create_completion(
                prompt=(system_message if system_message else "")
                + prompt_prefix
                + prompt
                + prompt_suffix
                + prompt_appendix,
                stop=stop,
                max_tokens=max_tokens,
                **kwargs,
            )
            response_text = response["choices"][0]["text"]
        # input(f"Response: {response_text}")
        usage = ModelUsage(**response["usage"])
        self.usage += usage
        return response_text, usage


@register_model("openai")
class OpenAI(LLMModel):
    """Queries an OpenAI model using its API."""

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        chat: bool = False,
        verbose: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(chat, model)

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
        max_tokens: int = 200,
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
                model=self.model,
                messages=messages,
                stop=stop,
                max_tokens=max_tokens,
                **kwargs,
            )
            usage = ModelUsage(**response.usage.__dict__)
            self.usage += usage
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
            self.usage += usage
            return response.choices[0].text, usage
