# Contributing

Thanks for your interest in this project. Bug reports, questions and pull requests are all welcome.

## Reporting a problem

Open an issue and include:

- what you ran (the exact command)
- what you expected and what happened, with the error message or traceback
- your operating system and Python version

If the problem concerns a specific image, give its image ID. Please don't attach dataset images.

## Setting up

1. Use Python 3.11.
2. Follow [Setup](README.md#setup) in the README to create the environment and install the pinned packages.
3. To run the pipeline or the full test suite, download the dataset as described in [Get the dataset](README.md#get-the-dataset).
4. Build the splits, caches, models and release with the [pipeline commands](README.md#pipeline-commands).

The dataset, processed splits and frozen release are git-ignored. Never commit them, or the extracted crops.

## Running the tests

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
```

GitHub Actions runs the tests on every push and pull request to `main`. A fresh checkout has no data, so tests that need the dataset, splits or release skip there. A green CI run therefore doesn't cover everything: if you change the pipeline, the scorer or the app, also run the full suite locally after building the data.

Add or update tests for any behaviour you change.

## Project rules

These keep the results trustworthy. Please follow them in every change.

- **Don't score the test set again.** Release r1 was evaluated once on the test split, and that split is now spent. Choose and tune any new model or threshold on validation data only. `src/final_eval.py` reuses the saved predictions and refuses to rescore.
- **Releases are immutable.** Never edit or overwrite anything in `artifacts/release/<id>`. Freeze a new release with a new `--release-id`.
- **Don't overwrite earlier results.** Write revised splits, models and reports to new versioned paths, such as `split_v4/` or `baseline_v4/`, so old and new results can be compared.
- **Keep the CLI and the app in step.** Both must score through `src.predict.load_bundle` and `score_sources`. After changing either, run `scripts/verify_app.py`.
- **README commands must work.** Only add commands you have run yourself, exactly as written.
- **Don't edit hashed outputs by hand.** Some generated files are checked by SHA-256, including the `reports/v3/final_test/` predictions and cohorts. `.gitattributes` keeps them byte-for-byte, so let the scripts regenerate them.

## Code style

- Follow the style of the surrounding code: type hints on public functions, short docstrings, and `pathlib` for paths.
- Keep each change focused, and avoid unrelated reformatting.
- Line endings are handled by `.gitattributes`; there's no need to configure your editor for them.

## Commits and pull requests

1. Create a branch from `main`.
2. Write short commit messages in the present tense that say what changed, for example `fix wrong_size message for landscape crops`.
3. Open a pull request against `main`. Describe what changed, why, and how you tested it. If the change affects any metrics, include the before and after numbers.
4. Make sure the tests pass locally and in CI.

## License

By contributing, you agree that your contributions are licensed under the project's [MIT License](LICENSE).
