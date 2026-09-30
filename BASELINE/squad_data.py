"""Read raw SQuAD 1.1 and tokenize windows only when the loader requests them."""

import json
from pathlib import Path

import torch
from torch.utils.data import IterableDataset


def read_squad(path, max_examples=None):
    with Path(path).open(encoding="utf-8") as handle:
        document = json.load(handle)
    if document.get("version") != "1.1":
        raise ValueError("Expected the official SQuAD 1.1 JSON file")
    examples = []
    for article in document["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                answer = qa["answers"][0]
                start = answer["answer_start"]
                if not answer["text"] or context[start:start + len(answer["text"])] != answer["text"]:
                    raise ValueError("Invalid answer character span for " + qa["id"])
                examples.append({"id": qa["id"], "question": qa["question"],
                                 "context": context, "answer": answer})
                if max_examples is not None and len(examples) >= max_examples:
                    return examples
    if not examples:
        raise ValueError("SQuAD file contains no training examples")
    return examples


def answer_positions(offsets, sequence_ids, input_ids, answer, cls_token_id):
    """Map an exclusive character end to inclusive start/end token indices.

    Windows without the COMPLETE answer use CLS for both targets.
    """
    cls_index = input_ids.index(cls_token_id)
    context_tokens = [i for i, sequence_id in enumerate(sequence_ids) if sequence_id == 1]
    if not context_tokens:
        return cls_index, cls_index
    first, last = context_tokens[0], context_tokens[-1]
    start_char = answer["answer_start"]
    end_char = start_char + len(answer["text"])
    if offsets[first][0] > start_char or offsets[last][1] < end_char:
        return cls_index, cls_index
    start_token = first
    while start_token <= last and offsets[start_token][0] <= start_char:
        start_token += 1
    end_token = last
    while end_token >= first and offsets[end_token][1] >= end_char:
        end_token -= 1
    return start_token - 1, end_token + 1


def tokenize_example(example, tokenizer, max_length, stride):
    question = example["question"].strip()
    question_length = len(tokenizer.encode(question, add_special_tokens=False))
    context_capacity = max_length - question_length - tokenizer.num_special_tokens_to_add(pair=True)
    if context_capacity <= stride:
        raise ValueError("Question {} leaves only {} context tokens: increase max-length or reduce stride".format(
            example["id"], context_capacity))
    encoded = tokenizer(
        question, example["context"],
        truncation="only_second", max_length=max_length, stride=stride,
        padding="max_length", return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )
    for window_index, input_ids in enumerate(encoded["input_ids"]):
        start, end = answer_positions(
            encoded["offset_mapping"][window_index], encoded.sequence_ids(window_index),
            input_ids, example["answer"], tokenizer.cls_token_id,
        )
        feature = {name: torch.tensor(encoded[name][window_index], dtype=torch.long)
                   for name in tokenizer.model_input_names if name in encoded}
        feature["start_positions"] = torch.tensor(start, dtype=torch.long)
        feature["end_positions"] = torch.tensor(end, dtype=torch.long)
        feature["_question_start"] = torch.tensor(window_index == 0, dtype=torch.long)
        yield feature


class SquadWindows(IterableDataset):
    """Shuffle raw questions each epoch, then lazily yield their context windows.

    Flattening windows BEFORE DataLoader batching keeps GPU batch size bounded.
    Tokenized windows are recreated each epoch; only one question's tokenized
    windows are retained by this iterator at a time.
    """

    def __init__(self, examples, tokenizer, max_length, stride, seed):
        super().__init__()
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        self.seed = seed
        # Persistent DataLoader workers keep their dataset copies between epochs.
        self._epoch = torch.tensor(1, dtype=torch.long).share_memory_()

    @property
    def epoch(self):
        return int(self._epoch.item())

    @epoch.setter
    def epoch(self, value):
        self._epoch.fill_(value)

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        generator = torch.Generator().manual_seed(self.seed + self.epoch - 1)
        indices = torch.randperm(len(self.examples), generator=generator).tolist()
        if worker is not None:
            indices = indices[worker.id::worker.num_workers]
        for index in indices:
            yield from tokenize_example(self.examples[index], self.tokenizer,
                                        self.max_length, self.stride)
