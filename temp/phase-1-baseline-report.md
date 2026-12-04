# Phase 1 — Immutable cross-platform baseline

Date: 2026-12-04

## Outcome

Phase 1 reproduced the reported cross-platform behavior from clean, isolated environments at the same post-integration candidate commit.

- Original `main` reference: `5031c048dc6c06c1e649622a42466b49b0680c32`
- Candidate exercised on both platforms: `88ec62b39efa2419e930686aa7ec563a31a54956`
- Environment specification SHA-256: `43b5da7af0169e25dde0659a065f1c6e4f1bbb664528d80850d0f9f450937be7`
- Both source checkouts were detached, clean, and configured with `core.autocrlf=false`.
- No implementation fix was made during this phase.

The original `main` commit was retained as the immutable pre-integration reference. It was not rerun because the clean candidate runs reproduced the release-gating Windows failure and provided the required cross-platform comparison.

## Execution environments

| Field | Windows | Linux |
|---|---|---|
| OS | Windows 10 build 26100 | Debian container on WSL2 kernel `6.6.87.2-microsoft-standard-WSL2` |
| Architecture | AMD64 | x86_64 |
| Timezone | Mitteleuropäische Zeit | Etc/UTC |
| Locale | `German_Germany.1252` for `LC_CTYPE`; remaining categories `C` | `C.UTF-8`/`C` |
| Environment manager | Conda 25.5.1 | Micromamba 2.3.0 |
| Python | 3.11.14 | 3.11.14 |
| Environment name | `pypsa-earth-ec` isolated prefix | `pypsa-earth-ec` disposable container environment |
| Resolved package rows | 305 | 368 |
| `pip check` | Pass | Pass |

The direct scientific/runtime versions match on both platforms: `anyio 4.16.0`, `typing_extensions 4.16.0`, `numpy 1.26.4`, `pandas 2.3.3`, `xarray 2025.1.2`, `geopandas 1.1.1`, `pypsa 0.30.3`, `scipy 1.15.2`, `linopy 0.5.8`, and `highspy 1.11.0`.

Windows used a fresh prefix created directly from `config/environment_ec.yaml`, because the repository helper's fixed environment name already existed on the workstation and must not be overwritten. The full resolved Conda package list, SHA-256 explicit list, manager version, specification hash, and `pip check` result are preserved in `temp/phase1/windows/baseline.json`. Linux used a disposable Micromamba environment from the same specification; its transaction log and equivalent resolved/explicit lists are preserved under `temp/phase1/linux/`.

## Standalone checks

| Check | Windows | Linux |
|---|---|---|
| `python -m pip check` | Pass | Pass |
| `python -m src.preflight --stage 00_preflight` | Pass | Pass |
| `python -m unittest discover -s tests -v` | Fail: `pytest` absent | Fail: `pytest` absent |

The test-discovery failure is identical on both platforms. `tests/test_demand_prognosis.py` imports `pytest`, but `config/environment_ec.yaml` does not install it. Three `unittest`-compatible runtime-preflight tests pass before discovery reports the missing dependency. This is baseline evidence for a later environment/test-contract decision, not a Phase 1 change.

## Notebook acceptance sequence

Executed notebooks and generated data were written only in disposable OS-temporary checkouts. Executed notebook copies remain outside the branch; compact status, summary, and log evidence is under `temp/phase1/`.

| Notebook | Windows | Linux |
|---|---|---|
| 00 preflight/inventory | Pass | Pass |
| 01 demand | Pass | Pass |
| 02 generation | Pass | Pass |
| 03 renewable/hydro profiles | Pass | Pass |
| 04 topology | Pass | Pass |
| 05 assembly/smoke test | **Fail** | Pass |
| 06 full-year validation | Not reached | Pass |
| 06a diagnostics | Not reached | Pass |

Windows notebook 05 fails its stage preflight because the generated renewable artifact has LF-canonical size 3,149,401 bytes while the pinned reference is 3,149,381 bytes. Linux produces the pinned bytes/hash and completes notebooks 05, 06, and 06a.

## Artifact comparison

### Demand

| Platform | Raw bytes / SHA-256 | LF-canonical bytes / SHA-256 |
|---|---|---|
| Windows | 40,668,285 / `6d3eb09700b36da53f10c7ff852d4a8e36d89595f23a42250946ba6da37fe431` | 40,659,524 / `9624d1fc4d747d8fe1aeaf0e5b2598db412b25ba300c1c46f400c70839141e07` |
| Linux | 40,659,524 / `9624d1fc4d747d8fe1aeaf0e5b2598db412b25ba300c1c46f400c70839141e07` | Same as raw |

Result: 8,760 rows × 251 data columns, identical headers, index, parsed values, and LF-canonical bytes. The raw difference is CRLF versus LF only.

### Hydro

| Platform | Raw bytes / SHA-256 | LF-canonical bytes / SHA-256 |
|---|---|---|
| Windows | 10,610,211 / `22b6648a2a6d75d608ff5f5ebcacd8195833dffcc8538fb41de7c26ce2922ab7` | 10,601,450 / `50d74806e7d637f7b9c4d84853c5ae54b14b915dcb3c2ca7050361279bfe4d3d` |
| Linux | 10,601,450 / `50d74806e7d637f7b9c4d84853c5ae54b14b915dcb3c2ca7050361279bfe4d3d` | Same as raw |

Result: 8,760 rows × 65 data columns, identical headers, index, parsed values, and LF-canonical bytes. The raw difference is CRLF versus LF only.

### Renewable

| Platform | Raw bytes / SHA-256 | LF-canonical bytes / SHA-256 |
|---|---|---|
| Windows | 3,158,162 / `2f8a200a774eee3a51454d93057675073bf49d4f1edfae69c3e91326233f3b52` | 3,149,401 / `41624a7f748f39fadd9c107cd54c865832943a3deebf479888f6b69af7cb9000` |
| Linux | 3,149,381 / `c7b8e9f768f4846f7e13e05a3122663ca6336b1eb32aa183246c55820904b14a` | Same as raw |

Result: both files have 8,760 rows × 29 data columns (30 CSV columns including the timestamp), the same header/order/index, no missing values, and the same column-name digest. The remaining difference is not newline-only:

- 890 LF-canonical text lines differ, beginning at CSV line 5.
- 903 textual cells differ: 76 in `ec2022_030_Huascachaca` and 827 in `ec2022_074_Villonaco`.
- 778 textual differences parse to exactly the same IEEE-754 value.
- 125 cells have different parsed binary values: 11 Huascachaca and 114 Villonaco.
- Maximum absolute difference: `2.220446049250313e-16`.
- Maximum relative difference: `6.548789942794109e-14`.
- No other renewable column differs.

This localizes the release gate to the two NLR wind-profile paths. Phase 5 must trace whether the one-ULP differences arise during interpolation/resampling or another platform-sensitive operation before any renewable reference update is accepted.

## Evidence index

- `temp/phase1/windows/baseline.json`: Windows platform, Git state, manager version, complete resolved/explicit package lists, `pip check`, and artifact hashes.
- `temp/phase1/linux/baseline.json`: equivalent Linux evidence.
- `temp/phase1/{windows,linux}/notebook_status.csv` and `sequence_summary.json`: acceptance sequence results and timings.
- `temp/phase1/{windows,linux}/notebook_logs/`: compact runner logs; the Windows notebook-05 log contains the precise preflight failure.
- `temp/phase1/{windows,linux}/checks/`: standalone `pip check`, preflight, and unit-test evidence.
- `temp/phase1/comparisons/`: byte/text/parsed-value comparisons for demand, hydro, and renewable artifacts.
- `temp/phase1/linux/environment-create.log`: fresh Linux transaction record.

## Phase 1 decision

The baseline is complete and immutable. Proceed to Phase 2 without changing the three pinned artifact references. Demand and hydro are confirmed newline-only cross-platform differences. Renewable remains a release gate: Linux reproduces the pinned artifact, while Windows produces a scientifically near-equivalent but not bit-identical result in the two NLR wind columns.
