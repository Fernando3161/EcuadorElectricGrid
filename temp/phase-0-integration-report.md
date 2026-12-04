# Issue #7 — Phase 0 integration report

Date: 2026-12-04
Working branch: `issue/7-cross-platform-reproducibility`
Status: **PASS**

## Purpose

Integrate Mateo's working changes before developing independent fixes, while retaining the existing renewable reference until the reported 20-byte difference is explained.

## Provenance check

- Source repository: <https://github.com/Mateo27007/EcuadorElectricGrid>
- Source branch: `setup/first-run`
- Local and source merge base: `5031c048dc6c06c1e649622a42466b49b0680c32`
- Source branch position relative to `main`: two commits ahead, zero behind
- Source branch tip: `b37bf177947dd2a7909156ca8f90364c6efa3810`
- Source changes were limited to `config/artifacts.yaml` and notebooks 04, 05, and 08.

## Integrated commits

### Newline normalization

- Mateo source: `019b17f6714211348ca63a3de195cc395c2a2f92`
- Integrated commit: `f316a70fe9d36757a74b6e87e3a85bcd638ecafc`
- Author retained: Mateo Arteaga
- Integrated unchanged:
  - LF normalization for `demand_profiles_2022_mw`
  - LF normalization for `hydro_availability_2022`
  - LF normalization for `renewable_availability_2022`
- Deliberately withheld pending Phase 5 verification:
  - Mateo's renewable byte count `3149401`
  - Mateo's renewable SHA-256 `41624a7f748f39fadd9c107cd54c865832943a3deebf479888f6b69af7cb9000`
- Retained reference:
  - bytes `3149381`
  - SHA-256 `c7b8e9f768f4846f7e13e05a3122663ca6336b1eb32aa183246c55820904b14a`

The final tree differs from Mateo's normalization commit in exactly those two reference lines.

### Online notebook preflight

- Mateo source: `b37bf177947dd2a7909156ca8f90364c6efa3810`
- Integrated commit: `bfef8edde8fa2468d599a723692ccb70b88a22be`
- Author retained: Mateo Arteaga
- Content integrated unchanged: notebooks 04, 05, and 08 now call `run_preflight(..., offline=False)`.

## Validation results

Environment used: `pypsa-earth-ec`, Python 3.11.14, nbformat 5.10.4, PyYAML 6.0.3, jsonschema 4.25.1.

| Check | Result | Evidence |
|---|---:|---|
| Merge base and branch ancestry | PASS | Two source commits ahead; zero behind |
| Expected changed-file scope | PASS | Four expected files only |
| Mateo authorship retained | PASS | Both integrated commits list Mateo Arteaga as author |
| Difference from Mateo's final tree | PASS | Only two renewable reference lines differ |
| Edited notebook JSON/nbformat parsing | PASS | All three notebooks loaded successfully |
| Artifact manifest/schema loading | PASS | 41 artifacts loaded |
| LF normalization accepts CRLF-equivalent content | PASS | `temp/verify_phase0.py` |
| LF normalization rejects a changed value | PASS | `temp/verify_phase0.py` |
| Existing focused runtime-preflight suite | PASS | 3 tests passed |
| Git whitespace check | PASS | No errors |

Command used for the reusable Phase 0 assertions:

```powershell
conda run -n pypsa-earth-ec python temp/verify_phase0.py
```

Focused repository test command:

```powershell
conda run -n pypsa-earth-ec python -m unittest tests.test_runtime_preflight -v
```

## Notes

- nbformat emitted a pre-existing warning that some notebook cells do not have IDs. The notebooks still parsed successfully, and Phase 0 changed only one source line in each notebook.
- The first launch of the temporary verifier lacked a repository-path bootstrap. The verifier was corrected in `temp/verify_phase0.py` and then passed all checks. This did not affect repository code or the existing test suite.
- No environment dependency change was integrated because Mateo's `typing_extensions` workaround was local only. That item remains in Phase 2.
- No generated data or executed notebook output was added.

## Phase 0 conclusion

Mateo's implementation is integrated with attribution. The branch intentionally diverges only by retaining the existing renewable byte count and checksum until the remaining 20-byte difference is explained. Phase 1 can proceed from the integrated candidate.
