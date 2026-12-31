# Glimmer: preserve the live prefix when archiving the sole slot

A suffix edit can match an eligible live sliding-window checkpoint, yet `Sessions::begin` must archive that source before it can allocate the only slot. Previously, `stow` preserved the original reply and standard checkpoints but discarded the selected live window. Reselection could then fall back to a much older checkpoint.

The fix preserves the matched live window while stowing the source. It completes the pending message-head checkpoint first, retains the original archived reply, and falls back to existing checkpoints if the extra host window cannot fit. No new dependencies or configuration are required.

## Regression test

`glimmer_store_unit --suffix-edit` exercises immediate and delayed copies, a 54,686-token suffix edit, an 8K edit with a pending message head, constrained host memory, no host archive, and an expired live window. The mock verifies visible global and sliding-window K/V hashes.

| Build | Focused test |
|---|---|
| Base with new cases | 4 failed, 6 passed |
| Fixed | 10 passed |

Representative 54K immediate-copy case: base FAILED (probe=54683, reused=146, rows=54544); fixed OK (probe=54683, reused=54683, rows=7). The original reply can still be resumed after the edit. Existing deterministic store cases also passed (`glimmer_store_unit 0`); randomized and full repository CTest suites were not run.

## Real model check

T-Engine base `53e63097d741c648eab6c00e79eda76ab94a3e8a`; Windows native MSVC 19.44 / CUDA 13.0.88; RTX 2080 Ti modified to 22 GiB, driver 610.88, SM75. The operator uses nv-uefi-unlocker; active unlock state was not independently verified, and no performance claim is attributed to it. Tested patched DLL SHA-256: 8947b0aa6da121bc6d955bdd769c45cbd800cf6c389cea5dbf26e3d6fa5172eb. Official Muse Glimmer 1.5 30B INT4 and matching DFlash assistant; one slot, normal host archive, synthetic text-only serial requests.

| Request | Cached tokens | New prefill rows | Wall time |
|---|---:|---:|---:|
| Base: edited suffix | 146 | 54,544 | 47.749 s |
| Fixed: cold | 0 | 54,686 | 47.216 s |
| Fixed: edited suffix | 54,683 | 7 | 1.024 s |
| Fixed: continuation of original archived reply | 54,749 | 19 | 0.606 s |

All retrieval checks passed. The edited reply generated 77 tokens and accepted 61/285 draft proposals on both builds. The prior base result is from the same synthetic fixture in a separate earlier run (not interleaved); the timing is diagnostic rather than a general performance claim.

The earlier two-slot workaround retained the same 54,683-token prefix, but requires an additional GPU slot. The fix enables the expected reuse with a single slot and ordinary host archiving.
