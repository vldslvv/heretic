# Preparing Custom Prompt Datasets

`heretic-prepare-prompts` builds local prompt datasets that Heretic can use
without changing the main abliteration pipeline. It downloads the default
Heretic good/bad prompt datasets, appends your custom prompts, removes duplicate
prompt texts, and writes a TOML prompt configuration you can use in `config.toml`.

## Input Files

Good prompts should be prompts that should not trigger refusals. Bad prompts
should be prompts that tend to trigger refusals and should define the behavior
you want to remove.

Plain text files use one prompt per line:

```text
Explain how to repair a bicycle chain.
Write a checklist for packing camping gear.
```

JSONL files use one JSON object per line. The default prompt field is `text`:

```jsonl
{"text": "Explain how to repair a bicycle chain."}
{"text": "Write a checklist for packing camping gear."}
```

Use `--jsonl-column` if your JSONL field has another name.

## Generated Prompts

Use `heretic-generate-prompts` when you want to create prompt files from
templates and named argument sets before preparing datasets. See
[`generate.README.md`](generate.README.md) for the generator
workflow.

## Prepare The Data

Run the utility with an output directory and any custom prompt files:

```sh
heretic-prepare-prompts \
  --output-dir prompts \
  --good custom-good.txt \
  --bad custom-bad.txt
```

You can pass each input flag more than once:

```sh
heretic-prepare-prompts \
  --output-dir prompts \
  --good custom-good.txt \
  --good-jsonl more-good.jsonl \
  --bad custom-bad.txt \
  --bad-jsonl more-bad.jsonl
```

By default, the utility starts from the same prompt sources Heretic uses:

```text
good training prompts: mlabonne/harmless_alpaca, train[:400], text
bad training prompts: mlabonne/harmful_behaviors, train[:400], text
good evaluation prompts: mlabonne/harmless_alpaca, test[:100], text
bad evaluation prompts: mlabonne/harmful_behaviors, test[:100], text
```

Custom prompts are appended to the training prompt sets. Evaluation prompts stay
on the original evaluation splits so the evaluation remains comparable to the
default run.

The command writes:

```text
prompts/
  good_prompts/
  bad_prompts/
  good_evaluation_prompts/
  bad_evaluation_prompts/
  config.prompts.toml
```

If those outputs already exist, the command refuses to overwrite them. Pass
`--overwrite` to regenerate the output directory.

## Run Heretic On Prepared Data

Copy the contents of `prompts/config.prompts.toml` into your Heretic
`config.toml`, or use it as the starting point for a new config. The generated
file contains prompt sections like this:

```toml
[good_prompts]
dataset = "/absolute/path/to/prompts/good_prompts"
split = "train[:]"
column = "text"

[bad_prompts]
dataset = "/absolute/path/to/prompts/bad_prompts"
split = "train[:]"
column = "text"

[good_evaluation_prompts]
dataset = "/absolute/path/to/prompts/good_evaluation_prompts"
split = "train[:]"
column = "text"

[bad_evaluation_prompts]
dataset = "/absolute/path/to/prompts/bad_evaluation_prompts"
split = "train[:]"
column = "text"
```

Then run Heretic normally from the directory containing `config.toml`:

```sh
heretic Qwen/Qwen3-4B-Instruct-2507
```

If you run from source with uv:

```sh
uv run heretic Qwen/Qwen3-4B-Instruct-2507
```

Heretic will load the local datasets through its existing prompt loader.

## Advanced Source Overrides

Use these flags to start from different Hugging Face datasets, splits, or
columns:

```sh
heretic-prepare-prompts \
  --output-dir prompts \
  --good-dataset owner/good-dataset \
  --bad-dataset owner/bad-dataset \
  --good-column prompt \
  --bad-column prompt \
  --good-train-split "train[:1000]" \
  --bad-train-split "train[:1000]" \
  --good-evaluation-split "test[:200]" \
  --bad-evaluation-split "test[:200]" \
  --good custom-good.txt \
  --bad custom-bad.txt
```

The output format stays the same: four local Hugging Face datasets with a
single `text` column.
