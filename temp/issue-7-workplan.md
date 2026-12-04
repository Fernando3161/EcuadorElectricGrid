# Workplan: Issue #7 — Cross-platform first-run reproducibility

Issue: <https://github.com/Fernando3161/EcuadorElectricGrid/issues/7>
Branch: `issue/7-cross-platform-reproducibility`
Prepared: 2026-12-04

## Objective

Make the supported notebook workflow reproducible from a clean checkout on Windows and Linux. Resolve the environment, external-input hydration, and generated-CSV validation differences without accepting a new reference checksum until the underlying data are shown to be equivalent or the difference is explained.

## Guardrails

- Treat the values reported in the email as observations, not approved reference values.
- Do not update `renewable_availability_2022` bytes or SHA-256 until the first differing values and their cause are identified.
- Preserve checksum validation; normalize only an understood serialization difference.
- Prefer deterministic output generation over weakening validation.
- Keep scientific values, column order, index order, timestamps, and units unchanged unless a separately reviewed scientific defect is found.
- Retain evidence from both operating systems for every acceptance decision.
- Preserve Mateo's implementation and authorship wherever the change is already isolated and correct; create new code only for uncovered gaps or verified corrections.
- Keep any intentional difference from Mateo's branch explicit and minimal. Initially, the only planned difference is retaining the existing renewable byte count and SHA-256 until the 20-byte discrepancy is explained.

## Current repository baseline

- `config/environment_ec.yaml` does not directly constrain `typing_extensions`.
- The checked-in Windows explicit lock already resolves `typing_extensions 4.16.0` with `anyio 4.15.1`; confirm whether the reported failure came from an older solve or a different installation route before editing the environment specification.
- Notebooks 04, 05, and 08 explicitly use `offline=True` in their preflight calls.
- The GADM 4.1 Ecuador GeoPackage is an external artifact required by stage `04_topology`, with a configured URL, byte count, and SHA-256.
- `demand_profiles_2022_mw`, `hydro_availability_2022`, and `renewable_availability_2022` are validated as raw bytes and hashes without newline normalization.
- `.gitattributes` enforces LF for checked-out CSV files, but that does not necessarily control newline bytes written by pandas into ignored/generated CSV files.
- Stage 03 writes the renewable CSV twice. Both writes currently rely on pandas' default CSV serialization.
- Mateo's `setup/first-run` branch is based directly on current `main` commit `5031c048dc6c06c1e649622a42466b49b0680c32`; it is two commits ahead and zero behind.
- Mateo commit [`019b17f`](https://github.com/Mateo27007/EcuadorElectricGrid/commit/019b17f6714211348ca63a3de195cc395c2a2f92) adds LF normalization to all three generated CSV validations, but also replaces the renewable byte count and SHA-256 with the unverified Windows result.
- Mateo commit [`b37bf17`](https://github.com/Mateo27007/EcuadorElectricGrid/commit/b37bf177947dd2a7909156ca8f90364c6efa3810) changes only the notebook 04, 05, and 08 preflight calls from `offline=True` to `offline=False`.
- Mateo's environment workaround was local only and is not represented by a commit on that branch.

## Deliverables

1. Reproduction evidence for clean Windows and Linux runs.
2. A root-cause note for each of the four reported observations.
3. Direct integration of Mateo's verified changes, preserving attribution, plus focused corrections and automated tests.
4. A cross-platform comparison report for the three generated CSV artifacts.
5. Updated setup or execution documentation where behavior changes.
6. Successful notebook execution through at least stage 06 on both platforms.
7. A recorded comparison showing any remaining difference from Mateo's branch and why it is necessary.

## Phase 0 — Integrate Mateo's branch without accepting unverified data

### Establish provenance

- [x] Add Mateo's fork as a read-only comparison remote, or fetch the two known commit SHAs without changing `origin`.
- [x] Verify that the merge base with this repository's `main` is `5031c048dc6c06c1e649622a42466b49b0680c32`.
- [x] Verify that `setup/first-run` contains exactly the two reviewed commits and only the four expected files:
  - `config/artifacts.yaml`
  - `notebooks/04_build_and_validate_2022_topology.ipynb`
  - `notebooks/05_assemble_and_smoke_test_2022_network.ipynb`
  - `notebooks/08_future_masterplan_screening.ipynb`

### Integrate commit `019b17f` selectively

- [x] Apply Mateo's commit without immediately committing it so the mixed verified/unverified changes can be separated.
- [x] Keep `normalize_newlines: lf` for `demand_profiles_2022_mw`.
- [x] Keep `normalize_newlines: lf` for `hydro_availability_2022`.
- [x] Keep `normalize_newlines: lf` for `renewable_availability_2022`; this removes the known CRLF-only variation while allowing the remaining 20-byte difference to continue failing validation.
- [x] Restore the renewable reference values from `main` while Phase 5 remains open:
  - `bytes: 3149381`
  - `sha256: c7b8e9f768f4846f7e13e05a3122663ca6336b1eb32aa183246c55820904b14a`
- [x] Commit the adjusted tree using Mateo's original authorship/message metadata and add a short note explaining that only the unverified reference replacement was withheld.
- [x] Confirm the resulting diff from Mateo's commit is exactly the two renewable reference lines above.

### Integrate commit `b37bf17` directly

- [x] Cherry-pick the preflight commit without rewriting its content.
- [x] Confirm the three notebook diffs are limited to `offline=True` becoming `offline=False`.
- [x] Preserve Mateo's commit attribution.

### Immediate checks

- [x] Validate that every edited notebook still parses as valid notebook JSON.
- [x] Validate `config/artifacts.yaml` and its manifest schema.
- [x] Run focused artifact/preflight tests before making any additional implementation change.
- [x] Record the integrated Mateo commit SHAs in `temp/phase-0-integration-report.md`; carry them into the issue update and eventual pull request.

## Phase 1 — Capture an immutable baseline

- [x] Record both the original `main` baseline (`5031c048...`) and the post-integration candidate commit, together with OS version, architecture, Conda version, Python version, locale, timezone, and Git `core.autocrlf` setting on each machine.
- [x] Run acceptance reproductions from a clean checkout of the same post-integration candidate commit on both platforms; use the original `main` commit only when needed to demonstrate the pre-fix failure. Do not reuse an existing Conda environment or generated data.
- [x] Preserve equivalent fresh-environment creation evidence, complete resolved package rows, and explicit package lists for Windows Conda and Linux Micromamba. Windows used an isolated prefix from the canonical YAML because the helper's fixed environment name already existed and was not modified.
- [x] Record `pip check`, `conda list`, and the resolved versions of `anyio`, `typing_extensions`, pandas, NumPy, xarray, geopandas, and PyPSA.
- [x] Record raw and LF-canonicalized byte counts and SHA-256 hashes for:
  - `data/processed/demand/demand_profiles_2022_mw.csv`
  - `data/processed/generation/hydro_availability_2022.csv`
  - `data/processed/generation/renewable_availability_2022.csv`
- [x] Save executed notebooks and logs outside the source notebooks so that notebook outputs do not contaminate the diff.

Baseline commands should use the repository-supported entry points:

```powershell
.\scripts\create_environment.ps1
conda activate pypsa-earth-ec
python -m pip check
python -m src.preflight --stage 00_preflight
python -m unittest discover -s tests -v
```

Run notebooks with `python -m src.notebook_runner`, in the sequence documented in `README.md`, saving executed copies under `results/`.

## Phase 2 — Environment dependency failure

### Investigation

- [ ] Reproduce a fresh solve from `config/environment_ec.yaml` on Windows and Linux.
- [ ] Determine whether the solver now selects `typing_extensions >= 4.16.0` without an explicit constraint.
- [ ] Compare the failing install evidence with the checked-in Windows lock to establish whether the report reflects stale solver metadata, an older lock, or another install path.
- [ ] Check whether all supported platforms can resolve the same compatible constraint without forcing unrelated package upgrades.

### Decision and implementation

- [ ] If a fresh supported solve can still install an incompatible version, add the narrowest justified direct constraint to `config/environment_ec.yaml` and regenerate affected lock/evidence files using the repository process.
- [ ] If the current specification already resolves correctly, document the stale-environment recovery path instead of adding a redundant pin.
- [ ] Ensure the creation script fails with a clear evidence path when `pip check` fails.

### Verification

- [ ] A new environment completes `pip check` on both platforms.
- [ ] Runtime verification and kernel registration complete.
- [ ] Existing scientific dependency versions remain within the documented environment contract.

## Phase 3 — External artifact hydration in notebooks 04, 05, and 08

### Investigation

- [ ] Delete or temporarily relocate only the GADM file in a disposable clean checkout and run stage `04_topology` preflight online and offline.
- [ ] Confirm that online mode downloads to a partial file, validates size/SHA-256, and atomically installs the artifact.
- [ ] Confirm that offline mode fails with a precise missing-artifact message and performs no network request.
- [ ] Trace why notebooks 05 and 08 inherited `offline=True`, since their dependency closure includes stage 04 through `05_assembly` and `06_validation`.
- [ ] Decide the supported contract: direct notebook execution should hydrate missing external artifacts, while explicit offline operation should remain available through the CLI or an intentional notebook parameter.

### Likely implementation

- [ ] Use Mateo commit `b37bf17` as the implementation: set `offline=False` in notebooks 04, 05, and 08 without rewriting unrelated notebook content.
- [ ] Change Mateo's implementation only if testing demonstrates that a centralized runtime option is necessary; document any such divergence explicitly.
- [ ] Avoid duplicating download logic in notebooks; continue using `run_preflight`.
- [ ] Add tests for online download, checksum rejection, offline refusal, and dependency-closure behavior using a fake downloader and temporary directory—never the live 98 MB GADM download in unit tests.
- [ ] Update notebook-running documentation to state when network access is expected and how to run an explicit offline audit.

### Verification

- [ ] Notebook 04 can start from a missing GADM artifact and hydrate it through normal preflight.
- [ ] Notebooks 05 and 08 do not fail solely because a downloadable dependency was absent before the run.
- [ ] Offline mode remains deterministic and network-free.

## Phase 4 — Demand and hydro newline differences

### Investigation

- [ ] Generate both CSVs on Windows and Linux with identical dependency versions.
- [ ] Compare raw hashes, LF-canonicalized hashes, parsed schemas, index/column order, dtypes, shapes, and every parsed value.
- [ ] Confirm that the only raw-byte difference is CRLF versus LF; check for BOMs, terminal newlines, quoting, delimiters, and float formatting as well.
- [ ] Confirm whether pandas `to_csv` is using platform-default line termination in the current environment.

### Decision and implementation

- [ ] Begin with the LF-normalization entries from Mateo commit `019b17f`; do not recreate equivalent manifest edits independently.
- [ ] Prefer making the writers explicit and deterministic (for example, a shared CSV-writing helper with LF line termination and stable encoding/float behavior) if that can be applied safely to all canonical generated artifacts.
- [ ] Use manifest-level `normalize_newlines: lf` only when cross-platform newline variation is intentionally accepted as part of the artifact contract.
- [ ] Add unit tests proving that canonical validation treats CRLF and LF as equivalent only for artifacts configured for newline normalization, while still rejecting changed content.
- [ ] Add a writer-level regression test if serialization is centralized.

### Verification

- [ ] Demand and hydro outputs have identical parsed content across platforms.
- [ ] Their canonical byte count and hash match the approved reference.
- [ ] A one-value change still fails validation.

## Phase 5 — Renewable availability 20-byte discrepancy

This phase is a release gate. The LF-normalization setting from Mateo commit `019b17f` may be integrated, but its reported Windows byte count and checksum must remain withheld until this phase is complete.

### Produce comparable artifacts

- [ ] Run notebook 03 from the same commit, source artifacts, package versions, locale, and clean environment on Windows and Linux.
- [ ] Capture the intermediate renewable table immediately before each of the two Stage 03 CSV writes.
- [ ] Verify the two writes within a single run produce the same logical table and determine why the notebook writes the authoritative file twice.

### Compare in increasing semantic depth

- [ ] Compare raw bytes and newline-canonicalized bytes.
- [ ] Locate the first differing byte and line; count all differing lines.
- [ ] Compare headers, column order, timestamp strings, row count, and terminal newline.
- [ ] Load both CSVs with identical pandas options and verify index/column equality.
- [ ] Compute exact cell inequality counts and maximum absolute/relative numeric differences by column.
- [ ] For differing cells, compare `float.hex()` values to distinguish binary-value differences from decimal formatting differences.
- [ ] Trace the first differing column back to its source path: NetCDF renewable profile, NLR wind CSV, biomass profile, commissioning mask, concatenation/order, or CSV serialization.
- [ ] Check locale-sensitive formatting, pandas/NumPy/xarray version differences, and iteration/column ordering.

### Decision gate

- **Serialization-only difference:** standardize the writer and regenerate the canonical reference from an approved platform-independent rule.
- **Numerically equivalent within a justified tolerance but not bit-identical:** define a separate semantic validation strategy only after documenting why bitwise determinism is not feasible; do not silently replace the checksum.
- **Different inputs or package versions:** align the environment/input provenance and rerun before changing code or the manifest.
- **Scientific-value difference:** stop checksum work, open a focused scientific defect, and review the generating logic separately.
- **Stale existing reference:** replace bytes/SHA-256 only after a clean Linux reproduction and independent review confirm the current deterministic output.

### Verification

- [ ] The cause of all 20 bytes is documented.
- [ ] Repeated runs on one platform are identical.
- [ ] Windows and Linux produce either identical canonical bytes or an explicitly approved semantic equivalent.
- [ ] Shape remains 8,760 rows × 30 data columns, with exact plant coverage, finite values, and values within `[0, 1]`.

## Phase 6 — Regression coverage and full workflow verification

- [ ] Extend artifact tests to cover newline canonicalization and content-change rejection.
- [ ] Extend preflight tests to cover downloadable external dependencies in online/offline modes and transitive stage closure.
- [ ] Add focused tests for any shared deterministic CSV writer.
- [ ] Validate `config/artifacts.yaml` against its schema.
- [ ] Run the complete unit-test suite on Windows and Linux.
- [ ] Run notebooks 00, 01, 02, 03, 04, 05, 06, and 06a in order on both platforms.
- [ ] Run notebook 08 preflight or the complete notebook if its runtime/data requirements are available.
- [ ] Confirm `git diff` contains no executed notebook outputs, generated datasets, environment evidence, or files from `temp/` intended only for local planning.

## Proposed change grouping

Keep implementation reviewable in small, evidence-backed commits:

1. Selective integration of Mateo commit `019b17f`, preserving all three LF-normalization entries while retaining the existing renewable byte count and SHA-256.
2. Direct cherry-pick of Mateo commit `b37bf17` for notebook preflight behavior.
3. Focused tests that reproduce and protect Mateo's integrated preflight and newline-validation behavior.
4. Environment constraint or documentation correction only if fresh-solve evidence requires it; there is no Mateo commit to integrate for this item.
5. Any additional deterministic CSV serialization change demonstrated necessary by the cross-platform comparison.
6. Renewable reference update only if Phase 5 proves it is justified. If Mateo's values are confirmed, adopt them directly and document the verification; otherwise document the verified replacement and the cause of divergence.
7. Final cross-platform verification evidence and documentation.

Commit `temp/` evidence only to the issue branch and exclude it from the eventual merge into `main`. Do not commit personal IDE settings.

## Completion criteria

- [ ] Fresh Windows and Linux environments pass dependency checks.
- [ ] Missing downloadable external artifacts are handled according to the documented online/offline contract.
- [ ] Demand and hydro validation is cross-platform without masking content changes.
- [ ] The renewable discrepancy has a documented root cause and an independently verified reference.
- [ ] Mateo's working changes are integrated with attribution, and every remaining difference from `setup/first-run` is documented and evidence-backed.
- [ ] The supported notebook sequence runs successfully on both platforms.
- [ ] Tests protect the corrected behavior.
- [ ] Issue #7 contains a concise evidence summary and can be closed by the repository owner.
