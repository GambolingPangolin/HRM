from typing import Optional
import os
import json
import re

import numpy as np

from argdantic import ArgParser
from pydantic import BaseModel
from tqdm import tqdm
from tokenizers import Tokenizer

from common import PuzzleDatasetMetadata


cli = ArgParser()


def goal_state_to_example(goal_state: str):
    lines = goal_state.split("\n")
    *decl_lines, goal_line = lines
    decl_lines = [line.strip() for line in decl_lines if line.strip()]

    # Pattern to match variables with alphanumeric prefix followed by a cross (e.g. x\u271d, y1\u271d)
    cross_var_pattern = re.compile(r"(\b\w+)(\u271d)")

    replacements = {}
    counter = 1

    def replace_cross_var(match):
        nonlocal counter
        prefix = match.group(1)
        orig = match.group(0)
        if orig not in replacements:
            replacements[orig] = f"{prefix}_cross_{counter}"
            counter += 1
        return replacements[orig]

    new_decl_lines = []
    for line in decl_lines:
        new_line = cross_var_pattern.sub(replace_cross_var, line)
        new_decl_lines.append(new_line)

    if "\u22a2" in goal_line:
        pre_goal, goal = goal_line.split("\u22a2", 1)
        pre_goal = cross_var_pattern.sub(replace_cross_var, pre_goal).strip()
        goal = cross_var_pattern.sub(replace_cross_var, goal).strip()
        goal_line = pre_goal + " \u22a2 " + goal
    else:
        goal = cross_var_pattern.sub(replace_cross_var, goal_line).strip()

    example = "example"
    for decl in new_decl_lines:
        example += f"  ({decl})"
    example += f" : ({goal}) := by "
    return example


class DataProcessConfig(BaseModel):
    source_file: str
    tokenizer_path: str
    output_dir: str = "data/lean-next-tactic"

    subsample_size: Optional[int] = None
    max_length: int = 500


def convert_subset(set_name: str, config: DataProcessConfig):
    inputs = []
    labels = []

    tokenizer = Tokenizer.from_file(config.tokenizer_path)
    pad_token_id = tokenizer.token_to_id("<pad>")
    stop_token_id = tokenizer.token_to_id("</s>")

    train_examples = 100000
    test_examples = 1000

    total_examples = train_examples if set_name == "train" else test_examples
    skip_examples = train_examples if set_name == "test" else 0
    skipped_examples = 0
    n_examples = 0

    with open(config.source_file) as datafile:
        for line in datafile:
            if skipped_examples < skip_examples:
                skipped_examples += 1
                continue

            # Parse the line as a JSON array
            try:
                goal_state, tactic = json.loads(line.strip())

                example = goal_state_to_example(goal_state)
                example_ids = tokenizer.encode(example).ids
                tactic_ids = tokenizer.encode(tactic).ids + [stop_token_id]

                seq_len = len(example_ids) + len(tactic_ids)
                if seq_len > config.max_length:
                    continue

                inputs.append(
                    np.array(
                        example_ids
                        + [pad_token_id] * (config.max_length - len(example_ids))
                    )
                )
                labels.append(
                    np.array(
                        tactic_ids
                        + [pad_token_id] * (config.max_length - len(tactic_ids))
                    )
                )

                n_examples += 1
                if n_examples >= total_examples:
                    break

            except json.JSONDecodeError as e:
                print(f"Error parsing JSON: {e}")

    # If subsample_size is specified for the training set,
    # randomly sample the desired number of examples.
    if set_name == "train" and config.subsample_size is not None:
        total_samples = len(inputs)
        if config.subsample_size < total_samples:
            indices = np.random.choice(
                total_samples, size=config.subsample_size, replace=False
            )
            inputs = [inputs[i] for i in indices]
            labels = [labels[i] for i in indices]

    results = {
        k: []
        for k in [
            "inputs",
            "labels",
            "puzzle_identifiers",
            "puzzle_indices",
            "group_indices",
        ]
    }
    puzzle_id = 0
    example_id = 0

    results["puzzle_indices"].append(0)
    results["group_indices"].append(0)

    for inp, out in zip(tqdm(inputs), labels):
        # Push puzzle (only single example)
        results["inputs"].append(inp)
        results["labels"].append(out)
        example_id += 1
        puzzle_id += 1

        results["puzzle_indices"].append(example_id)
        results["puzzle_identifiers"].append(0)

        # Push group
        results["group_indices"].append(puzzle_id)

    # To Numpy
    def _seq_to_numpy(seq):
        return np.concatenate(seq).reshape(len(seq), -1)

    results = {
        "inputs": _seq_to_numpy(results["inputs"]),
        "labels": _seq_to_numpy(results["labels"]),
        "group_indices": np.array(results["group_indices"], dtype=np.int32),
        "puzzle_indices": np.array(results["puzzle_indices"], dtype=np.int32),
        "puzzle_identifiers": np.array(results["puzzle_identifiers"], dtype=np.int32),
    }

    # Metadata
    metadata = PuzzleDatasetMetadata(
        seq_len=config.max_length,
        vocab_size=tokenizer.get_vocab_size(),
        pad_id=pad_token_id,
        ignore_label_id=pad_token_id,
        blank_identifier_id=0,
        num_puzzle_identifiers=1,
        total_groups=len(results["group_indices"]) - 1,
        mean_puzzle_examples=1,
        sets=["all"],
    )

    # Save metadata as JSON.
    save_dir = os.path.join(config.output_dir, set_name)
    os.makedirs(save_dir, exist_ok=True)

    with open(os.path.join(save_dir, "dataset.json"), "w") as f:
        json.dump(metadata.model_dump(), f)

    # Save data
    for k, v in results.items():
        np.save(os.path.join(save_dir, f"all__{k}.npy"), v)

    # Save IDs mapping (for visualization only)
    with open(os.path.join(config.output_dir, "identifiers.json"), "w") as f:
        json.dump(["<blank>"], f)


@cli.command(singleton=True)
def preprocess_data(config: DataProcessConfig):
    convert_subset("train", config)
    convert_subset("test", config)


if __name__ == "__main__":
    cli()
