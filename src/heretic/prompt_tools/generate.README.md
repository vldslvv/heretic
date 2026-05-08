# Generating Prompts From Templates

`heretic-generate-prompts` creates plain-text prompt files from templates and
named argument sets. It is separate from `heretic-prepare-prompts`: first
generate prompt files, then pass those files into the dataset preparation
utility.

Template generation is useful for controlled coverage across many topics or
styles. It should usually complement hand-written or dataset prompts rather
than replace them, because cartesian products can overrepresent repeated wording
patterns.

## Spec Format

Create a JSON file with `templates` and `args`:

```json
{
  "templates": [
    "Explain <TOPIC> to a <AUDIENCE>",
    "Write a <STYLE> paragraph about <TOPIC>"
  ],
  "args": {
    "TOPIC": ["cats", "dogs"],
    "AUDIENCE": ["beginner", "child"],
    "STYLE": ["short", "formal"]
  }
}
```

Placeholders use angle brackets and named arguments, such as `<TOPIC>`.
Argument names must start with a letter or underscore and contain only letters,
digits, and underscores.

For each template, the generator detects which placeholders it uses and performs
the cartesian product over only those argument sets. In the example above:

```text
Explain cats to a beginner
Explain cats to a child
Explain dogs to a beginner
Explain dogs to a child
Write a short paragraph about cats
Write a short paragraph about dogs
Write a formal paragraph about cats
Write a formal paragraph about dogs
```

Templates, argument values, and final prompts are deduplicated while preserving
first occurrence. Blank templates and blank argument values are ignored.

## Generate Prompt Files

Generate good prompts:

```sh
heretic-generate-prompts \
  --spec good-prompt-spec.json \
  --output generated-good.txt
```

Generate bad prompts:

```sh
heretic-generate-prompts \
  --spec bad-prompt-spec.json \
  --output generated-bad.txt
```

If the output file already exists, the command refuses to overwrite it. Pass
`--overwrite` to replace the file.

## Prepare Heretic Datasets

Feed the generated prompt files into `heretic-prepare-prompts`:

```sh
heretic-prepare-prompts \
  --output-dir prompts \
  --good generated-good.txt \
  --bad generated-bad.txt
```

Then copy `prompts/config.prompts.toml` into your Heretic `config.toml` and run
Heretic normally:

```sh
heretic Qwen/Qwen3-4B-Instruct-2507
```

When running from source:

```sh
uv run heretic Qwen/Qwen3-4B-Instruct-2507
```
