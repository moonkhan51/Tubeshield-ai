## Summary
<!-- Briefly describe what changed and why. -->

## Type of Change
- [ ] New feature / analyzer
- [ ] Bug fix / false-positive reduction
- [ ] UI / UX improvement
- [ ] Tests / benchmarks / CI
- [ ] Documentation

## Verification
- [ ] `python -m pytest -q` passes locally
- [ ] `python -m pip check` reports no broken dependencies
- [ ] `git diff --check` is clean
- [ ] Confirmed no secrets (`.env`), runtime databases (`data/tubeshield.db`), or cached thumbnails are staged

## Advisory & Safety Checklist
- [ ] Outputs remain advisory (no definitive YouTube violation/enforcement claims)
- [ ] Missing inputs are labeled `NOT ASSESSED` rather than fabricated
