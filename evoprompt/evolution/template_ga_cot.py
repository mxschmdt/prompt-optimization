# adopted from https://github.com/beeevita/EvoPrompt/blob/bf43b0dcc63fb79b7c0007d4693b2c0721e9a1a7/data/template_ga.py

GA_COT_PROMPTS = [
    "Step 1: Cross over the following prompts and generate a new prompt:\nPrompt 1: {prompt1}\nPrompt 2: {prompt2}",
    "Step 2: Mutate the prompt generated in Step 1 and generate a final prompt bracketed with <prompt> and </prompt>.",
]

GA_COT_HF1_PROMPTS = [
    "Step 1: Crossover the following prompts and generate a new prompt:\nPrompt 1: {prompt1}\nPrompt 2: {prompt2}\nThe new prompt should only contain phrases that are present in the input prompts, and make use of both of them. If the prompts are the same, the new prompt should be the same as well.",
    "Step 2: Mutate the prompt generated in Step 1 by randomly replacing words or phrases and generate a final prompt bracketed with <prompt> and </prompt>.",
]

# NOTE that the phrase "Please follow ..." was removed since this is already part of our system message although model inputs will look slightly different though.
GA_COT_DEMONSTRATION_DATA_SIM = [
    {
        "prompt1": "Rewrite the input text into simpler text.",
        "prompt2": "Rewrite my complex sentence in simpler terms, but keep the meaning.",
        "generation_prefix": "1. ",
        "response": "1. Crossover Prompt: Rewrite the complex text into simpler text while keeping its meaning.\n",
    },
    {
        "generation_prefix": "2. ",
        "response": "2. <prompt>Transform the provided text into simpler language, maintaining its essence.</prompt>",
    },
]

GA_COT_HF1_DEMONSTRATION_DATA_SIM = [
    {
        "prompt1": "Rewrite the input text into simpler text.",
        "prompt2": "Rewrite my complex sentence in simpler terms, but keep the meaning.",
        "generation_prefix": "1. ",
        "response": (
            "1. Crossover the following prompts and generate a new prompt.\n"
            "Prompt 1: Rewrite the input text into simpler text.\n"
            "Prompt 2: Rewrite my complex sentence in simpler terms, but keep the meaning.\n"
            "The new prompt should only contain phrases that are present in the input prompts, and make use of both of them. If the prompts are the same, the new prompt should be the same as well:\n"
            "New Prompt: Rewrite the complex text into simpler text while keeping its meaning.\n"
        ),
    },
    {
        "generation_prefix": "2. ",
        "response": (
            "2. Mutate the prompt generated in Step 1 by randomly replacing words or phrases and generate a final prompt bracketed with <prompt> and </prompt>:"
            "Final Prompt: <prompt>Transform the provided text into simpler language, maintaining its essence.</prompt>"
        ),
    },
]

GA_COT_DEMONSTRATION_DATA_CLS = [
    {
        "prompt1": "Your task is to classify the comment as one of the following categories: terrible, bad, okay, good, great.",
        "prompt2": "In this task, you are given sentences from movie reviews. The task is to classify a sentence as one of the following categories: terrible, bad, okay, good, great.",
        "generation_prefix": "1. ",
        "response": "1. Crossover Prompt: In this task, you are given comments from movie reviews. Your task is to classify each comment as one of the following categories: terrible, bad, okay, good, great.",
    },
    {
        "generation_prefix": "2. ",
        "response": "2. <prompt>Given a sentence from a movie review, classify it into one of the following categories: terrible, bad, okay, good, or great.</prompt>",
    },
]

GA_COT_HF1_DEMONSTRATION_DATA_CLS = [
    {
        "prompt1": "Your task is to classify the comment as one of the following categories: terrible, bad, okay, good, great.",
        "prompt2": "In this task, you are given sentences from movie reviews. The task is to classify a sentence as one of the following categories: terrible, bad, okay, good, great.",
        "generation_prefix": "1. ",
        "response": (
            "1. Crossover the following prompts and generate a new prompt.\n"
            "Prompt 1: Your task is to classify the comment as one of the following categories: terrible, bad, okay, good, great.\n"
            "Prompt 2: In this task, you are given sentences from movie reviews. The task is to classify a sentence as one of the following categories: terrible, bad, okay, good, great.\n"
            "The new prompt should only contain phrases that are present in the input prompts, and make use of both of them. If the prompts are the same, the new prompt should be the same as well:\n"
            "New Prompt: In this task, you are given comments from movie reviews. Your task is to classify each comment as one of the following categories: terrible, bad, okay, good, great.\n"
        ),
    },
    {
        "generation_prefix": "2. ",
        "response": (
            "2. Mutate the prompt generated in Step 1 by randomly replacing words or phrases and generate a final prompt bracketed with <prompt> and </prompt>:"
            "Final Prompt: <prompt>Given a sentence from a movie review, classify it into one of the following categories: terrible, bad, okay, good, or great.</prompt>"
        ),
    },
]
