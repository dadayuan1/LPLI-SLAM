# Contributing

Run `python -m unittest discover -s tests -v` from the mapping package directory (the one containing `pyproject.toml`). A complete release check also builds a source distribution and wheel, inspects their contents and runs the installed CLI in a temporary directory.

```bash
python -m pip install --require-hashes --only-binary=:all: -r requirements/build.txt -r requirements/linux-cp310.txt
python scripts/check_release.py
```

Use a fresh CPython 3.10 environment on Linux x86-64 with glibc 2.28 or newer for this check. The commands need no GPU, ROS, model weights or private sequences. Dependency installation needs access to the wheel files. After installation the check runs offline.

- Add data-free tests for new behavior. Preserve numeric mask IDs, exposure units, array precision and per-frame one-to-one writes.
- Keep raw captures, generated maps, feature arrays, annotations, credentials and machine-specific paths outside the checkout.
- Include the provenance and applicable notices of any new dependency or borrowed material. Only contribute work you have the right to submit under the [project license](LICENSE).
- Review the explicit file inventory in `scripts/check_release.py` when adding, moving or removing files. Test the Git index in a clean checkout before publishing. The automated checks assist review and cannot determine copyright ownership.
