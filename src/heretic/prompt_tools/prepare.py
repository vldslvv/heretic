import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from datasets import Dataset, load_dataset


DEFAULT_GOOD_DATASET = "mlabonne/harmless_alpaca"
DEFAULT_BAD_DATASET = "mlabonne/harmful_behaviors"
DEFAULT_COLUMN = "text"
DEFAULT_GOOD_TRAIN_SPLIT = "train[:400]"
DEFAULT_BAD_TRAIN_SPLIT = "train[:400]"
DEFAULT_GOOD_EVALUATION_SPLIT = "test[:100]"
DEFAULT_BAD_EVALUATION_SPLIT = "test[:100]"


@dataclass(frozen=True)
class PromptSource:
    dataset: str
    split: str
    column: str


@dataclass(frozen=True)
class PreparedPromptDatasets:
    good_prompts: Path
    bad_prompts: Path
    good_evaluation_prompts: Path
    bad_evaluation_prompts: Path
    config_path: Path


def _read_text_prompt_file(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]


def _read_jsonl_prompt_file(path: Path, column: str) -> list[str]:
    prompts = []

    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: Invalid JSON: {error.msg}") from error

        if column not in record:
            raise ValueError(f"{path}:{line_number}: Missing JSONL column {column!r}")

        prompt = record[column]
        if not isinstance(prompt, str):
            raise ValueError(f"{path}:{line_number}: JSONL column {column!r} is not a string")

        prompts.append(prompt.strip())

    return prompts


def load_custom_prompts(
    text_paths: Iterable[Path],
    jsonl_paths: Iterable[Path],
    jsonl_column: str,
) -> list[str]:
    prompts = []

    for path in text_paths:
        prompts.extend(_read_text_prompt_file(path))

    for path in jsonl_paths:
        prompts.extend(_read_jsonl_prompt_file(path, jsonl_column))

    return [prompt for prompt in prompts if prompt]


def _dedupe_key(prompt: str) -> str:
    return " ".join(prompt.split())


def deduplicate_prompts(prompts: Iterable[str]) -> list[str]:
    seen = set()
    deduplicated = []

    for prompt in prompts:
        prompt = prompt.strip()
        if not prompt:
            continue

        key = _dedupe_key(prompt)
        if key in seen:
            continue

        seen.add(key)
        deduplicated.append(prompt)

    return deduplicated


def load_source_prompts(source: PromptSource) -> list[str]:
    dataset = load_dataset(source.dataset, split=source.split)
    return [str(prompt) for prompt in dataset[source.column]]


def _save_prompt_dataset(prompts: list[str], path: Path) -> None:
    dataset = Dataset.from_dict({DEFAULT_COLUMN: prompts}, split="train")
    dataset.save_to_disk(path)


def _write_config(paths: PreparedPromptDatasets) -> None:
    def prompt_table(name: str, dataset_path: Path) -> str:
        return "\n".join(
            [
                f"[{name}]",
                f"dataset = {json.dumps(str(dataset_path))}",
                'split = "train[:]"',
                f"column = {json.dumps(DEFAULT_COLUMN)}",
                "",
            ]
        )

    paths.config_path.write_text(
        "".join(
            [
                prompt_table("good_prompts", paths.good_prompts),
                prompt_table("bad_prompts", paths.bad_prompts),
                prompt_table("good_evaluation_prompts", paths.good_evaluation_prompts),
                prompt_table("bad_evaluation_prompts", paths.bad_evaluation_prompts),
            ]
        ),
        encoding="utf-8",
    )


def _check_output_paths(paths: PreparedPromptDatasets, overwrite: bool) -> None:
    generated_paths = [
        paths.good_prompts,
        paths.bad_prompts,
        paths.good_evaluation_prompts,
        paths.bad_evaluation_prompts,
        paths.config_path,
    ]
    existing_paths = [path for path in generated_paths if path.exists()]

    if existing_paths and not overwrite:
        formatted_paths = "\n".join(f"- {path}" for path in existing_paths)
        raise FileExistsError(
            "Refusing to overwrite existing prompt outputs. "
            f"Pass --overwrite to replace them:\n{formatted_paths}"
        )

    if overwrite:
        for path in existing_paths:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()


def prepare_prompt_datasets(
    output_dir: Path,
    good_source: PromptSource,
    bad_source: PromptSource,
    good_evaluation_source: PromptSource,
    bad_evaluation_source: PromptSource,
    custom_good_prompts: Iterable[str],
    custom_bad_prompts: Iterable[str],
    overwrite: bool = False,
) -> PreparedPromptDatasets:
    output_dir = output_dir.expanduser().resolve()
    paths = PreparedPromptDatasets(
        good_prompts=output_dir / "good_prompts",
        bad_prompts=output_dir / "bad_prompts",
        good_evaluation_prompts=output_dir / "good_evaluation_prompts",
        bad_evaluation_prompts=output_dir / "bad_evaluation_prompts",
        config_path=output_dir / "config.prompts.toml",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    _check_output_paths(paths, overwrite)

    good_prompts = deduplicate_prompts(
        [*load_source_prompts(good_source), *custom_good_prompts]
    )
    bad_prompts = deduplicate_prompts(
        [*load_source_prompts(bad_source), *custom_bad_prompts]
    )
    good_evaluation_prompts = deduplicate_prompts(
        load_source_prompts(good_evaluation_source)
    )
    bad_evaluation_prompts = deduplicate_prompts(
        load_source_prompts(bad_evaluation_source)
    )

    _save_prompt_dataset(good_prompts, paths.good_prompts)
    _save_prompt_dataset(bad_prompts, paths.bad_prompts)
    _save_prompt_dataset(good_evaluation_prompts, paths.good_evaluation_prompts)
    _save_prompt_dataset(bad_evaluation_prompts, paths.bad_evaluation_prompts)
    _write_config(paths)

    return paths


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download Heretic's default prompt datasets, enrich them with custom "
            "good/bad prompts, and save local datasets Heretic can load."
        )
    )

    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--good", type=Path, action="append", default=[])
    parser.add_argument("--bad", type=Path, action="append", default=[])
    parser.add_argument("--good-jsonl", type=Path, action="append", default=[])
    parser.add_argument("--bad-jsonl", type=Path, action="append", default=[])
    parser.add_argument("--jsonl-column", default=DEFAULT_COLUMN)
    parser.add_argument("--overwrite", action="store_true")

    parser.add_argument("--good-dataset", default=DEFAULT_GOOD_DATASET)
    parser.add_argument("--bad-dataset", default=DEFAULT_BAD_DATASET)
    parser.add_argument("--good-column", default=DEFAULT_COLUMN)
    parser.add_argument("--bad-column", default=DEFAULT_COLUMN)
    parser.add_argument("--good-train-split", default=DEFAULT_GOOD_TRAIN_SPLIT)
    parser.add_argument("--bad-train-split", default=DEFAULT_BAD_TRAIN_SPLIT)
    parser.add_argument(
        "--good-evaluation-split",
        default=DEFAULT_GOOD_EVALUATION_SPLIT,
    )
    parser.add_argument(
        "--bad-evaluation-split",
        default=DEFAULT_BAD_EVALUATION_SPLIT,
    )

    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    custom_good_prompts = load_custom_prompts(
        args.good,
        args.good_jsonl,
        args.jsonl_column,
    )
    custom_bad_prompts = load_custom_prompts(
        args.bad,
        args.bad_jsonl,
        args.jsonl_column,
    )

    paths = prepare_prompt_datasets(
        output_dir=args.output_dir,
        good_source=PromptSource(
            dataset=args.good_dataset,
            split=args.good_train_split,
            column=args.good_column,
        ),
        bad_source=PromptSource(
            dataset=args.bad_dataset,
            split=args.bad_train_split,
            column=args.bad_column,
        ),
        good_evaluation_source=PromptSource(
            dataset=args.good_dataset,
            split=args.good_evaluation_split,
            column=args.good_column,
        ),
        bad_evaluation_source=PromptSource(
            dataset=args.bad_dataset,
            split=args.bad_evaluation_split,
            column=args.bad_column,
        ),
        custom_good_prompts=custom_good_prompts,
        custom_bad_prompts=custom_bad_prompts,
        overwrite=args.overwrite,
    )

    print(f"Saved good prompts to {paths.good_prompts}")
    print(f"Saved bad prompts to {paths.bad_prompts}")
    print(f"Saved good evaluation prompts to {paths.good_evaluation_prompts}")
    print(f"Saved bad evaluation prompts to {paths.bad_evaluation_prompts}")
    print(f"Wrote Heretic prompt config to {paths.config_path}")


if __name__ == "__main__":
    main()
