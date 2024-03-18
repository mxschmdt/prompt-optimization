from pathlib import Path
from typing import Any

import openai
from llama_cpp import Llama

from evo_types import ModelUsage

current_directory = Path(__file__).resolve().parent


class LLMModel:
    chat: bool
    model: Any

    def __init__(self, chat: bool, model: Any):
        self.usage = ModelUsage()
        self.chat = chat
        self.model = model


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
        **kwargs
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
        system_message: str,
        prompt: str,
        prompt_appendix: str = "",
        prompt_prefix: str = "",
        prompt_suffix: str = "",
        chat: bool | None = None,
        stop: str = "</prompt>",
        max_tokens: int = 200,
        **kwargs: Any
    ) -> tuple[str, ModelUsage]:
        if chat is None:
            chat = self.chat

        if chat:
            response = self.model.create_chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": system_message,
                    },
                    {
                        "role": "user",
                        "content": prompt + prompt_appendix,
                    }
                ],
                stop=stop,
                max_tokens=max_tokens,
                **kwargs,
            )
            usage = ModelUsage(**response["usage"])
            self.usage += usage
            return response["choices"][0]["message"]["content"], usage
        else:
            response = self.model.create_completion(
                prompt=system_message + prompt_prefix + prompt + prompt_suffix + prompt_appendix, stop=stop, max_tokens=max_tokens, **kwargs
            )
            usage = ModelUsage(**response["usage"])
            self.usage += usage
            return response["choices"][0]["text"], usage


class OpenAI(LLMModel):
    """Queries an OpenAI model using its API."""

    def __init__(
        self, model: str, chat: bool = False, verbose: bool = False, **kwargs
    ) -> None:
        super().__init__(chat, model)

        # initialize model
        self.openai_client = openai.OpenAI(**kwargs)

    def __call__(
        self,
        prompt: str,
        chat: bool = None,
        stop: str = "</prompt>",
        max_tokens: int = 200,
        **kwargs: Any
    ) -> tuple[str, ModelUsage]:
        if chat is None:
            chat = self.chat

        if chat:
            response = self.openai_client.chat.completions.create(
                    model=self.model,
                    messages=[
                        # TODO consider system message
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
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
                prompt=prompt,
                stop=stop,
                max_tokens=max_tokens,
                **kwargs,
            )
            usage = ModelUsage(**response.usage.__dict__)
            self.usage += usage
            return response.choices[0].text, usage
