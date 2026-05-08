import argparse
import itertools
import json
import re
from pathlib import Path
from typing import Any, Iterable


PLACEHOLDER_PATTERN = re.compile(r"<([A-Za-z_][A-Za-z0-9_]*)>")


def _dedupe_key(value: str) -> str:
    return " ".join(value.split())


def deduplicate_strings(values: Iterable[str]) -> list[str]:
    seen = set()
    deduplicated = []

    for value in values:
        value = value.strip()
        if not value:
            continue

        key = _dedupe_key(value)
        if key in seen:
            continue

        seen.add(key)
        deduplicated.append(value)

    return deduplicated


def find_placeholders(template: str) -> list[str]:
    return deduplicate_strings(PLACEHOLDER_PATTERN.findall(template))


def _validate_spec(data: Any) -> tuple[list[str], dict[str, list[str]]]:
    if not isinstance(data, dict):
        raise ValueError("Prompt spec must be a JSON object")

    templates = data.get("templates")
    if not isinstance(templates, list) or not all(
        isinstance(template, str) for template in templates
    ):
        raise ValueError("Prompt spec must contain a string list at 'templates'")

    args = data.get("args")
    if not isinstance(args, dict):
        raise ValueError("Prompt spec must contain an object at 'args'")

    parsed_args = {}
    for name, values in args.items():
        if not isinstance(name, str):
            raise ValueError("All argument names must be strings")
        if not PLACEHOLDER_PATTERN.fullmatch(f"<{name}>"):
            raise ValueError(f"Invalid argument name {name!r}")
        if not isinstance(values, list) or not all(
            isinstance(value, str) for value in values
        ):
            raise ValueError(f"Argument {name!r} must be a string list")

        parsed_args[name] = deduplicate_strings(values)
        if not parsed_args[name]:
            raise ValueError(f"Argument {name!r} has no non-blank values")

    templates = deduplicate_strings(templates)
    if not templates:
        raise ValueError("Prompt spec has no non-blank templates")

    return templates, parsed_args


def load_prompt_spec(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: Invalid JSON: {error.msg}") from error

    return _validate_spec(data)


def generate_prompts(
    templates: Iterable[str],
    args: dict[str, list[str]],
) -> list[str]:
    prompts = []

    for template in deduplicate_strings(templates):
        placeholders = find_placeholders(template)
        if not placeholders:
            raise ValueError(f"Template has no placeholders: {template!r}")

        missing_args = [placeholder for placeholder in placeholders if placeholder not in args]
        if missing_args:
            missing = ", ".join(f"<{placeholder}>" for placeholder in missing_args)
            raise ValueError(f"Template {template!r} is missing args for {missing}")

        value_groups = [args[placeholder] for placeholder in placeholders]
        for values in itertools.product(*value_groups):
            prompt = template
            for placeholder, value in zip(placeholders, values):
                prompt = prompt.replace(f"<{placeholder}>", value)
            prompts.append(prompt)

    return deduplicate_strings(prompts)


def write_prompts(prompts: Iterable[str], output_path: Path, overwrite: bool) -> None:
    output_path = output_path.expanduser().resolve()

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing prompt file {output_path}. "
            "Pass --overwrite to replace it."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(f"{prompt}\n" for prompt in prompts),
        encoding="utf-8",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate prompts from templates and named argument sets."
    )
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    templates, prompt_args = load_prompt_spec(args.spec)
    prompts = generate_prompts(templates, prompt_args)
    write_prompts(prompts, args.output, args.overwrite)
    print(f"Wrote {len(prompts)} prompts to {args.output.expanduser().resolve()}")


if __name__ == "__main__":
    main()
