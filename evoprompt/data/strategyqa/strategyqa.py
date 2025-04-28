# Copyright 2020 The HuggingFace Datasets Authors and the current dataset script contributor.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
This script is used to load the StrategyQA dataset, which is a question answering benchmark.
"""


import csv
import json
import os

import datasets

# Find for instance the citation on arxiv or on the dataset repo/website
_CITATION = """\
@article{geva2021strategyqa,
  title = {{Did Aristotle Use a Laptop? A Question Answering Benchmark with Implicit Reasoning Strategies}},
  author = {Geva, Mor and Khashabi, Daniel and Segal, Elad and Khot, Tushar and Roth, Dan and Berant, Jonathan},
  journal = {Transactions of the Association for Computational Linguistics (TACL)},
  year = {2021},
}
"""

_DESCRIPTION = """\
StrategyQA is a question answering (QA) benchmark where the required reasoning steps are implicit in the question, and should be inferred using a strategy.
"""

_HOMEPAGE = "https://github.com/eladsegal/strategyqa"

_LICENSE = "MIT License"

_URLS = {
    "train": "https://github.com/eladsegal/strategyqa/raw/1ba1e97452e189569357876f2854b01357ffbe37/data/strategyqa/train.json",
    "validation": "https://github.com/eladsegal/strategyqa/raw/1ba1e97452e189569357876f2854b01357ffbe37/data/strategyqa/dev.json",
}


# TODO: Name of the dataset usually matches the script name with CamelCase instead of snake_case
class StrategyQA(datasets.GeneratorBasedBuilder):

    VERSION = datasets.Version("1.0.0")

    BUILDER_CONFIGS = [
        datasets.BuilderConfig(
            version=VERSION, description="This part of my dataset covers a first domain"
        ),
    ]

    def _info(self):
        features = datasets.Features(
            {
                "qid": datasets.Value("string"),
                "question": datasets.Value("string"),
                "answer": datasets.Value("bool"),
                # These are the features of your dataset like images, labels ...
            }
        )
        return datasets.DatasetInfo(
            # This is the description that will appear on the datasets page.
            description=_DESCRIPTION,
            # This defines the different columns of the dataset and their types
            features=features,
            # Homepage of the dataset for documentation
            homepage=_HOMEPAGE,
            # License for the dataset
            license=_LICENSE,
            # Citation for the dataset
            citation=_CITATION,
        )

    def _split_generators(self, dl_manager):
        data_dir = dl_manager.download_and_extract(_URLS)
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                # These kwargs will be passed to _generate_examples
                gen_kwargs={
                    "filepath": data_dir["train"],
                },
            ),
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION,
                # These kwargs will be passed to _generate_examples
                gen_kwargs={
                    "filepath": data_dir["validation"],
                },
            ),
        ]

    # method parameters are unpacked from `gen_kwargs` as given in `_split_generators`
    def _generate_examples(self, filepath):
        with open(filepath) as f:
            data = json.load(f)

        for sample in data:
            qid = sample["qid"]
            # Yields examples as (key, example) tuples
            yield qid, {
                "qid": qid,
                "question": sample["question"],
                "answer": sample["answer"],
            }
