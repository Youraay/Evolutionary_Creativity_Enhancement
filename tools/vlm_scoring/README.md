# VLM image scoring

The study benchmark used this scorer to rate images with Gemma 4, LLaVA-OneVision
and Qwen2.5-VL. The [configuration](../../data/results/gemma/methods/study_question_configuration.yaml)
contains the six questions and decoding settings. The [original responses](../../data/results/gemma/benchmark/latest_responses.csv)
record the rendered questions, model outputs and model revisions for the 36 study images.

## Score an image

From the paper repository root, install the scorer in a separate Python 3.12
environment with a compatible CUDA build of PyTorch and torchvision. For the
benchmark hardware, software versions and exact model revisions, see the
[methods](../../docs/gemma.md).

```bash
python -m pip install -e "./tools/vlm_scoring[hf]"
mkdir -p vlm-run/configs vlm-run/data
cp data/results/gemma/methods/study_question_configuration.yaml vlm-run/configs/study.yaml
```

For a small example, put the following two lines in `vlm-run/data/manifest.csv`.
This uses one of the published evolution images as a new input.

```csv
image_id,image_path,generation_prompt
cat-example,../../data/results/gemma/examples/creativity/cat/seed-2026-g30.JPEG,Katze
```

To score your own images, give each image a unique ID and a path relative to the
manifest. The suitability question reads the `generation_prompt` column. The
study configuration maps `Katze`, `Stuhl` and `Langeweile` to the English
prompt text. For other image prompts, adapt this mapping in your configuration.
To use the benchmark model weights, set each model's `backend_options.revision`
in your copy of the YAML to its resolved revision in the methods table.

```bash
python -m creativity_eval validate --config vlm-run/configs/study.yaml --verify-images
python -m creativity_eval evaluate --config vlm-run/configs/study.yaml --model gemma4-26b-a4b --prompt study-creativity
python -m creativity_eval status --config vlm-run/configs/study.yaml
```

Validation checks the manifest, images and rendered questions on CPU. Evaluation
loads the selected model and requires access to its weights. Omit the model and
prompt options to run all three models and six questions. Predictions are written
under `vlm-run/runs/stimuli-study-questions-en-v1/predictions/`.

## Source provenance

The [evaluator source](src/creativity_eval/) matches the 18 Python files used
for benchmark inference at revision `7a7d7a283ab181d669ae32b013e322f4e2648968`.
The [source inventory](../../data/results/gemma/methods/source_inventory.json)
records their combined SHA-256 digest under `producing_evaluator.source_sha256`.
