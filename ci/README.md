# Offline regression checks

Run from the repository root with Python 3.11 or newer:

```bash
python3 -m unittest -v test_results
python3 check_results.py
```

These checks use only the standard library. To enable GitHub Actions, copy `ci/evidence.yml` to `.github/workflows/evidence.yml` in the repository with a workflow-authorized account. No secrets, datasets or GPU runners are needed. The template is inactive in `ci/`.
