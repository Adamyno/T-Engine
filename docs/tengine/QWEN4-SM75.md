> See the repository [README.md](../../README.md) for the canonical `tools/tengine` build and run commands.

# T-Engine (QEngine `sm_75` / Turing port)

Privát munkarepó a `bpx03/QEngine` (`MIT`, Copyright (c) 2026 Krzysztof Jagus) Turing (`sm_75`, RTX 2080 Ti 22 GB moddolt kártyák, 3× GPU) portjáról és optimalizálásáról.

**Soha ne pushold publikus repóba (`origin` = `https://github.com/bpx03/QEngine`).** Csak a privát `Adamyno/T-Engine` repóba.

## Jelenlegi mérföldkő (2026-12-28): `Qwen4-35B-A3B` (`A-KF`) fut Turingon

- Branch: `sm75-qwen4` (a `dsv4` `sm_75` commitokat is tartalmazza; külön `dsv4` ág: `sm75-dsv4`).
- Tag: `tengine-sm75-qwen4-working`.
- Bináris a szerveren: `/home/user/Code/QEngine/flash_run_q35_tengine_sm75` (kizárólag `.sm_75.cubin` cubinok).
- Checkpoint: `<DATA_DIR>/QEngine-Models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine` + `dflash2/model.safetensors` a checkpoint `dflash2/` mappájában (`RadixArk/Qwen4-35B-A3B-Dflash2`).

### Mért teljesítmény (`ctx=32768`, greedy, CUDA dekódolás-grafikonok BE)

Szükséges környezeti változók a jelenlegi Turing-buildhez:
`FLASH_PFB=0` és `FLASH_DN_CHUNK=0` (részletek lent). DFlash2 spekulatív dekódoláshoz `--k 4`, tiszta non-draft dekódoláshoz `--k 0`.

| Konfiguráció | Promptok | Mért eredmény |
|---|---|---|
| 1 GPU (fizikai GPU1, `k=0`) | 3 prompt | `9,72–9,73 ms` lépés ≈ **`102,8–102,9 t/s`** stabilan; prefill `~1 222–1 290 t/s` |
| 2 GPU NVLink (GPU1+GPU2, `k=0`) | 3 prompt | `7,12–7,13 ms` lépés ≈ **`140,2–140,4 t/s`** stabilan; prefill `~1 824–1 905 t/s` |
| 1 GPU DFlash2 (`k=4`) | 5 prompt (`hu_moe`, `hu_math`, `code_py`, `hu_nothink`, `en_logic`) | medián **`194,5 t/s`** (`104,9` no-think irodalmi / `143,4` MoE / `194,5` logika / `199,9` matek / **`232,1`** kód `t/s`); lépésidő `13,55–14,63 ms` |
| 2 GPU NVLink DFlash2 (`k=4`) | ugyanaz az 5 prompt | medián **`260,2 t/s`** (`124,6` no-think / `235,6` MoE / `260,2` logika / `267,5` matek / **`296,1`** kód `t/s`); lépésidő `10,02–11,04 ms` |

- Elfogadás (`tok/step`): `code_py` `3,49–3,51`, `hu_math` `2,99–3,16`, `en_logic` `2,83–2,98`, `hu_moe` `2,02–2,63`, `hu_nothink` `1,27–1,47`.
- Expert-cache hit rate dekódolásban: **100%** (0 cold-group miss/lépés, 0 NVMe olvasás a mért futásokon).
- Modell betöltés: `~8 s` (`k=0`), `~11 s` (DFlash2-vel). 1 kártyán `21,96 GB` VRAM foglalás (`37 490 / 40 960` expert csoport a VRAM-ban, `3 470` host RAM-ban).

### Futtatási recept (szerveren)

1. Ellenőrizd, hogy az `llama-swap` (`:8090`) nem tart futó modellt a GPU-kon: `curl -s http://127.0.0.1:8090/running` → `{"running":[]}`.
2. 1 kártya (GPU1, DFlash2):
   ```bash
   CUDA_VISIBLE_DEVICES=1 FLASH_PFB=0 FLASH_DN_CHUNK=0    /usr/bin/prlimit --core=0:0 ./flash_run_q35_tengine_sm75      --model <DATA_DIR>/QEngine-Models/Qwen4-35B-A3B-KF4-DenseINT8-QEngine      --dev 0 --ctx 32768 --gen 256 --k 4 --ids @/path/to/ids.txt
   ```
3. 2 kártya NVLinkkel (fizikai GPU1+GPU2 — GPU0 nincs az NVLink bridge-en!):
   - `CUDA_VISIBLE_DEVICES=1,2`, `--dev 0,1` (lásd `<DATA_DIR>/bench_final_sm75.py`).

**Erőforrás- és rendszervédelem:**
- Futtatás mindig `LimitMEMLOCK=infinity`, **`LimitCORE=0:0`** (hard limit is 0 — a soft `LimitCORE=0` NEM állítja meg a pipe-olt `systemd-coredump` dumpolását!) és `/usr/bin/prlimit --core=0:0` alatt, `timeout --signal=TERM --kill-after=15` kerettel.
- Ne használj `pkill -f` / `pgrep -f` parancsokat; csak előre `/proc/<pid>/cmdline`-ból ellenőrzött PID-re küldj jelet.

## Turing (`sm_75`) hardverkorlátok és a port megoldásai

- Opt-in max shared memory blokként: **65 536 B (64 KiB)** (Ampere-n 99–163 KiB). SM-enként is 64 KiB.
- Nincs `m16n8k16` PTX `mma` (még `f16`-nal sem), nincs `bf16` `mma`, `cp.async`, `mbarrier`, `redux.sync`, `wgmma`.
- Natív Turing utasításokkal megvalósítva (`src/common/kernels/qe_sm75_prims.cuh`, `::qe_sm75` namespace, szigorúan `__CUDA_ARCH__ < 800` ágban — az `sm_80+` upstream út változatlan):
  - FP16 `m16n8k8` (`f32.f16.f16.f32` és `f16.f16.f16.f16` akkumulátor; a `gemv_h16` MoE decode ezt használja),
  - BF16 → `bf2_to_h2` + FP16 `m16n8k8` FP32 akkumulátorral,
  - INT8 `m8n8k16` (`s32.s8.s8.s32`) → 4 db-ja `prmt` nélkül pontosan a QEngine `m16n8k32` fragment (`q_mma` W4A8),
  - `cp_async_sync` (`cvta.shared.u64` + pontos `src_bytes` zero-fill), warp-shfl butterfly redukció.
- Shared memory opt-in csupítás: `src/common/qe_sm75_smem_cap.h` (`QE75_CAP_SMEM`, csak az `engine.cu` tetején globális névtérben include-olva — a `qfn` darab-fejlécek `namespace flash` belül include-olódnak!).
- `QE_SM75_PORT=1` host-oldali fordítási flag az `engine.cu` számára (KCHK kiterjesztés `cudaGetLastError()`-ral, QSA KV1 smem-ág).
- NVLink valódi sávszél: SM load/store P2P `~45,78 GB/s` GPU1↔GPU2 között, míg `cudaMemcpy` P2P DMA csak `3,47 GB/s` (GeForce CE limit).

## Ismert korlátok / következő feladatok

1. ~~**`prefill chunk` farokhiba**~~ **JAVÍTVA (2026-12-28 este):** a `2 051` token feletti sparse QSA (`sel_on_`) `k_qsa_pfsel` kernelének `qpf_smem(lbmax)` mérete `88 192 B` (~86 KiB), ami >64 KiB. `QE_SM75_PORT` alatt a `pfsel` ilyenkor kikapcsol, és a `QD_SMEM1` (`34 816 B`) alapú `k_qsa_rowp`/`k_qsa_dec` út fut. Eredmény (`2 554` token prompt, `RC=0`, koherens magyar összefoglaló):
   - 1 GPU: prefill `~2 380 t/s`, non-draft `~99,2 t/s` (`10,08 ms`), DFlash2 `107,8 t/s`.
   - 2 GPU NVLink: prefill `~3 712 t/s`, non-draft `~132,9 t/s` (`7,52 ms`), DFlash2 `137,1 t/s`.
2. **`FLASH_PFB=0` kerülőút**: az alapértelmezett `prefill_batch` (`sequence-parallel HC`) bizonyos promptméreteknél (`80`, `82` token) `prefill_batch_cp.cuh:854` `invalid argument` hibát dobott; `FLASH_PFB=0` + `FLASH_DN_CHUNK=0` mellett 1 és 2 kártyán is hibátlan. A prefill-batch gyökérjavítása még hátra van.
3. **`FLASH_DN_CHUNK=0` kerülőút**: a chunkos DeltaNet prefill scan-kerneljei `72–90 KiB` smem-et kérnek (>64 KiB Turing plafon) → `sm_75` prefillnél szekvenciális DeltaNet út fut. Cél: `<64 KiB` smem-es Turing `dn_chunk` scan.
4. **HTTP szerver (`libqflash_q35.so`)**: még nincs `sm_75`-re linkelve és HTTP-tesztelve (`llama-swap` integrációhoz kelleni fog).
5. **Minőség / referencia-ellenőrzés**: greedy válaszok (matek `24 km`, Python `is_balanced`, `$0.05` logika, magyar próza) jók; hosszú távon `sm_86` referencia-logits összevetés, illetve a Turing-natív előre swizzelt súlyformátum (`m16n8k8` / `m8n8k16` fragmentek).
6. **DeepSeek (`dsv4`)**: fordítás és CPU tesztek (`sm75-dsv4` ág) készek; GPU futtatás a user döntése szerint a Qwen4 munka után következik.

## Core-dump védelem (`nocore.so`) — FONTOS

A Linux kernel **pipe-olt `core_pattern` (`systemd-coredump`) esetén nem tartja tiszteletben a `LimitCORE=0` vagy akár `prlimit --core=0:0` limitet is** (a selftestben hard limit 0 mellett is keletkezett core, és a `/` root SSD többször 2–5 GB szabadra ment le). Az egyetlen megbízható processz-szintű védelem a `PR_SET_DUMPABLE=0`, amit a `tools/tengine/nocore.c` `constructor`-függvénye állít be **az `execve` után**:

```bash
gcc -shared -fPIC -O2 -Wall -o <DATA_DIR>/qe_builds/nocore.so tools/tengine/nocore.c
# Futtatás: LD_PRELOAD=<DATA_DIR>/qe_builds/nocore.so (a tools/tengine/tengine_run.py ezt már automatikusan beállítja)
```

Ellenőrzött: kemény `abort()`-tal végzett `systemd-run` selftestben `before=0 after=0` új core-fájl, és a T-Engine hibás/befejezett futásai után is 0 db `core.flash_run*`.

## HTTP szerver (OpenAI + Anthropic API) Turingon — MŰKÖDIK (2026-12-28 este)

- Könyvtár: `tools/tengine/build_libqflash_sm75.py` építi a `libqflash_q35_tengine_sm75.so`-t (`capi.cpp` + `TOBJ` objektumok, `qe_*` version script, `--no-undefined`, kizárólag `.sm_75.cubin`).
- Python környezet: `<DATA_DIR>/venvs/tengine-server` (QEngine `requirements.txt` pontos verziói torch nélkül — **fontos: `tokenizers==0.22.2`**, az `1.0.1` eltávolította a `get_added_tokens_decoder()` API-t!). Indítóscript: `tools/tengine/start_http_sm75.sh [PORT]`.
- **Kötelező beállítás 2 kártyán:** `FLASH_PAR=tp` (plain TP2). A szerver 2 kártyás alapértelmezése a **D3 (`CP hybrid`)** SM-partícionált prefill worker — az `sm_75`-ön az init végén elakad. Plain TP2-vel stabilan indul és szolgál ki.
- További env: `FLASH_PFB=0`, `FLASH_DN_CHUNK=0`, `LD_PRELOAD=<DATA_DIR>/qe_builds/nocore.so`, `LimitCORE=0:0` systemd property.

### Mért valódi OpenAI HTTP eredmények (`/v1/chat/completions`, `temperature=0`, 2 NVLink GPU1+GPU2, DFlash2 `--mtp-k 4`)

- Indulás (`/health` HTTP 200): **~28 s**.
- `GET /v1/models`: `qwen4-35b-a3b-qengine`, `max_model_len=32768`, `max_num_seqs=16`, `kv_pool_tokens=1231872` (`kv_cache=vram`).

| Kérés | Prompt / Gen token | Prefill (`timings`) | Dekódolás (`predicted_per_second`) | TTFT | Teljes HTTP válaszidő / arány |
|---|---|---|---:|---:|---:|
| Magyar matek (`120 km` kerékpáros) | `93` / `210` | `1 405,1 t/s` (`66 ms`) | **`302,24 t/s`** | **`71 ms`** | `0,774 s` → **`271,2 t/s`** |
| MoE magyarázat magyarul | `48` / `256` | `1 038,4 t/s` (`46 ms`) | **`204,41 t/s`** | `51 ms` | `1,307 s` → `195,9 t/s` |

A matek válasz hibátlan és lépésenkénti magyar (`42 km`, `54 km`, `96 km`, `24 km`). A teszt végén a szerver leállt, GPU-k vissza `1 MiB`, `llama-swap` (`:8090`) végig érintetlen, 0 core-dump.

## Turing-natív W4 GEMV optimalizálás (`gemv_w4` `m = 1..8`, non-GLU) — 2026-12-28 késő este

- Fájlok: `src/common/kernels/gemv_w4.cuh` (`w4_m1_sm75_gemv` FP32 + `w4_mxh2_sm75_gemv` `half2` group-FMA / FP32 csoport- és skála-összegzés), `src/common/kernels/gemv_host.cuh` dispatch.
- Aktiválás: **csak futásidejű `cc_major == 7` (Turing) kártyán** és `w.glu == false`, `1 <= m <= 8` esetén — **`sm_86+` upstream kódút 100% változatlan** (nem is lép be az ágba).
- Kapcsoló: `QE_SM75_W4M1` (alapértelmezés `1`; `=0` azonnal visszaállítja az eredeti `gemv_w4_kernel` utat újrafordítás nélkül).
- Shared memory mindig `<45 KiB` (`K=2048` esetén max `32 KiB`) → **`cudaFuncSetAttribute` nélkül fut, CUDA grafikon-capture biztos**.

### Mikrobenchmark (`K=2048, N=248320` = ~262 MB súly+skála, `1×RTX 2080 Ti`, NaN-feltöltéses teljes-sor lefedettség-ellenőrzéssel)

| `m` (token) | Eredeti `gemv_w4_kernel<1>` | Új Turing GEMV (hideg L2) | Gyorsulás |
|---|---:|---:|---:|
| `1` | `2,15–2,38 ms` (`122 GB/s`) | **`0,478 ms` (~`550 GB/s`, FP32 FMA)** | **~4,5×** |
| `2` | `2,37 ms` | **`0,480 ms` (`529 GB/s`)** | **~4,9×** |
| `4` | `2,26 ms` | **`0,515 ms` (`494 GB/s`)** | **~4,4×** |
| `5` | `2,29 ms` | **`0,539 ms` (`472 GB/s`)** | **~4,1×** |
| `8` | `2,19 ms` | **`1,00 ms`** (`0,91 ms` meleg) | **~2,2×** |

- Pontosság (`FP32` / `half2`-csoporton-beli összegzés): `m=1` `cos=1.0000000` a `double` referenciához (pontosabb, mint az eredeti bf16-ra kerekítő mma út `cos=0.9999989`), `m=2..8` `cos=0.9999987` (gyakorlatilag megegyező az eredeti `0.9999989`-del).

### End-to-end modellek mérése (interleaved A/B: `w0, w1, w0, w1`, `RC=0` mindenhol, minőség ellenőrizve)

**1 GPU (fizikai GPU1, `CPUAffinity` 1 fizikai mag):**
- Non-draft (`k=0`): `9,76 ms` → **`8,20 ms`** (`102,5` → **`122,0 t/s`**, **+19%**).
- DFlash2 `hu_math` (`k=4`): `14,86 ms` → **`12,87 ms`** (`192,2` → **`222,1 t/s`**, **+15,6%**).
- DFlash2 `code_py` (`k=4`): `14,06 ms` → **`12,01 ms`** (`~213` → **`245,8 t/s`**, **+15%**, azonos `3,25` elfogadás).

**2 NVLink GPU (`CPU1,2` / `--dev 0,1`, `CPUAffinity=0-17` fizikai magok):**
- Non-draft (`k=0`): `7,18 ms` → **`6,43–6,44 ms`** (`~139` → **`~155,3 t/s`**, **+11,5%**).
- DFlash2 `hu_math`: `11,08 ms` → **`9,93 ms`** (`246,8` → **`272,9 t/s`**, **+10,5%**, azonos `2,97` elfogadás).
- DFlash2 `code_py`: `10,60 ms` → **`9,40 ms`** (`256,8` → **`275,3 t/s`**, lépésidő **-11%**).
- HTTP szerverrel (`FLASH_PAR=tp`): indulás `28,1 s` → **`16,1 s`**, `moe` dekódolás `204,4` → **`222,5 t/s`**, matek prefill **`1 455 t/s`**, TTFT `56–69 ms`.

### CPU / host-loop tanulságok (`i9-7980XE` Skylake-X)

- A `k=0` non-draft CLI mód **tokenenkénti host-loop** (`main.cpp:1720`) → érzékeny a CPU C6 wakeup (`1200 MHz` C-state visszaesés még `performance` governor mellett is) és a HT testvér-magra ütemezés zajára (`7 ms` alap mellett időnként `13–33 ms` szórás host-timed mérésben, ha a GPU vár a hostra).
- TP2 esetén **SOHA ne kössünk minden szálat 1 magra** (`CPUAffinity=12` két TP worker szálat egymásra kényszerít → pontosan `12,00`/`18,00 ms` OS időszelet-kvantálás!).
- Ajánlott TP2 affinitás: **`CPUAffinity=0-17`** (`taskset -c 0-17`) — a 18 fizikai mag, SMT testvérpárok (`18-35`) kihagyásával. Ez be is van építve a `start_http_sm75.sh` és a `tengine_run.py --cpu-affinity` opcióba.

---

## 2026-12-28 (late night) — Verified Exactness, Reproducible Non-Draft Speed, Prefill-Batch Fix

### `prefill_batch` (`FLASH_PFB=1`) fixed on 2 GPUs (CUDA graphs ON)
- **Root cause (not graph capture):** `src/models/qfn/prefill_batch.cuh` (`trunk_batch_sp` sequence-parallel `agq` router branch) directly launched `k_rows_q` (`k_rows_qt<4>`) with `RQ_SMEM = 101,376 B` dynamic shared memory on side stream `ps`, bypassing `rows8()` (which already had a `QE_SM75_PORT` fallback). On Turing (max 65,536 B/block) the kernel launch failed with `cudaErrorInvalidValue` on `ps`; the kernel never ran and sticky `lastError` surfaced later at `prefill_batch_cp.cuh` `cudaGetLastError()`.
- **Fix:** under `#ifdef QE_SM75_PORT` compute router logits with `rows8(ml->router8, agq_x_, H, agq_rlog_, RROWS, nr, ps)` (Turing `gemv_w8_rows` on `ps`) from the exact bf16 activations `agq_x_`. The `#else` branch (`sm_86+`) is unchanged verbatim.
- **Verified on 2 GPUs (`GPU1+GPU2`), CUDA graphs ON, `FLASH_DN_CHUNK=0`, `w1` W4 GEMV:**
  - `n=82` (`hu_math`): `RC=0`, math answer `42 / 54 / 24 km` correct and **128/128 tokens identical to `FLASH_PFB=0`**, pure DFlash2 (`31` DFlash2, `0` MTP), `4.10 tok/step`, `349.0 t/s` device loop (GPU graph median `10.50 ms`).
  - `n=80` (`hu_nothink`): `RC=0`.
  - `n=2,554` (`long_nonrep`): `RC=0`, coherent Hungarian summary; prefill **`2,554` tokens in `0.575 s` (~`4,440 t/s`)** vs `0.714 s` (~`3,576 t/s`) for `FLASH_PFB=0` (+24% prefill speed on long prompts).
- `FLASH_PFB=0` remains a valid fallback and is unchanged.

### Greedy exactness gates closed
- **Custom W4 GEMV (`w1`, `QE_SM75_W4M1=1`) vs original (`w0`, `=0`)**: 10/10 prompt/cards configs (`k=0`, 5 prompts × 1 GPU and 2 GPUs) = **2,560 / 2,560 tokens exact match**.
- **Speculative DFlash2 (`k=4`) vs non-draft (`k=0`)**: exact-match mode is QEngine batch-invariant MoE down sums **`FLASH_MOE_DN_FX=1`** → **3/3 prompts (`hu_moe`, `hu_math`, `code_py`) 256/256 tokens exact** on 2 GPUs (`k4` step medians `9.36` / `9.94` / `10.20 ms`). Default (`FLASH_MOE_DN_FX=0`) MoE reduction is not batch-invariant (`m=1` vs verify `m` rows) and diverges at tokens 5–175.

### Reproducible non-draft (`k=0`) speed
- Leave **`CPUAffinity` unset** (no taskset/systemd CPU pinning) for CLI non-draft host-loop tests; run with warm OS page cache.
- 2 NVLink GPUs: `6.42 / 6.43 / 6.44 ms` step medians (`p10–p90` `6.38–6.46 ms`) = **`~155.5 t/s`**.
- 1 GPU (`GPU1`): `8.17 / 8.19 ms` (`p10–p90` `8.13–8.23 ms`) = **`~122.2 t/s`**.

### Same-prompt Strata / llama.cpp baselines and HTTP concurrency (2026-12-28 final verified)
All on the same 5 prompts (`hu_moe`, `hu_math`, `code_py`, `hu_nothink`, `en_logic`), `max_tokens=256`, `temperature=0`. On HTTP (`/v1/chat/completions` non-stream) T-Engine and Strata received **identical `usage.prompt_tokens` (`76, 96, 91, 91, 64`)**.

| Engine / setup | Pure decode `t/s` (5-prompt median) | Wall HTTP `t/s` (median) |
|---|---:|---:|
| `llama.cpp` `UD-Q4_K_XL` full GPU (`-ngl 99`, 2 GPUs, non-draft, Q8 KV, `-c 32768`) | `81.5` (`predicted_per_second`) | `78.8` (raw `/v1/completions`) |
| Strata `UD-Q4_K_XL` 1 GPU (`MTP spec=2`) | `101.1` | `88.8` (r1) / `109.6` (r2) |
| Strata `UD-Q4_K_XL` 2 GPU (`MTP spec=2`) | `130.8` | `108.3` (r1) / `129.3` (r2) |
| **T-Engine non-draft `k=0` (`w1`, 2 GPUs, no drafter)** | **`~155.5`** | — (`1.91×` llama.cpp non-draft; `+19%` vs Strata 2-GPU MTP decode) |
| **T-Engine HTTP `PFB=0` (`mtp-k 4`, `w1`, 2 GPUs)** | — | **`223.0`** |
| **T-Engine HTTP `PFB=1` (`mtp-k 4`, `w1`, 2 GPUs)** | — | **`227.6`** (`1.76–2.10×` Strata HTTP wall) |

- T-Engine CLI DFlash2 `k=4` (`w1`, `FLASH_PFB=1`): **5-prompt median `289.0 t/s` on 2 GPUs** (`code_py` **`312.6`**, `hu_math` `297.3`, `en_logic` `289.0`), **1 GPU `223.4 t/s`** (`code_py` `263.6`).
- HTTP concurrency (`FLASH_PAR=tp`, unique per-request prompts, `max_tokens=128`, `FLASH_PFB=1`): aggregate **`N=2: 283.8`, `N=4: 376.5`, `N=8: 610.9 t/s`** (per-request median `106.9 t/s` at `N=8`).
- Raw benchmark JSONs: `docs/tengine/results/`.

---

## Muse Glimmer 1.5 30B (`glimmer` motor) `sm_75` port — MŰKÖDIK, bitpontos és HTTP-n is verifikált (branch `sm75-muse-glimmer`)

> **MODELL-SŰRŰSÉGI FIGYELMEZTETÉS — SOHA NE KEVERD A QWEN4 MOE SZÁMAKKAL:**
> A **Muse Glimmer 1.5 30B DENSE (sűrű) modell, ~29,8B (≈30B) aktív paraméterrel tokenenként** — minden token minden dense MLP-n átmegy.
> Ezzel szemben a fentiekben szereplő **Qwen4-35B-A3B MoE mindössze ~3B aktív paramétert** használ tokenenként. A Muse Glimmer `t/s` értékei (~30B súly olvasása lépésenként) **nem hasonlíthatók össze közvetlenül** a Qwen4-A3B MoE `t/s` számaival. Csak Muse Glimmerrel szembeni másik backenddel (`llama.cpp` Muse `Q4_K`) vagy hardverrel összevetve értelmezhetők.

- **Privát repó:** `https://github.com/Adamyno/T-Engine`, branch **`sm75-muse-glimmer`** (a `sm75-qwen4` `4689827` commitjából ágazik; `origin` publikus repóba soha nem pusholunk).
- **P5 záró ellenőrzésen igazolt kód-HEAD:** `caa626e2f4c66f3ef717700c9ee67259e6ea2620` (P3 HTTP-s javítást is tartalmazza). Ezen futott a teljes **`--clean` újrafordítás** (`125,1 s`, csak `.sm_75.cubin` cubinok, trace/probe stringek 0 db) és a **72 GPU-s futásos záró verifikáció**.
- **Részletes angol műszaki dokumentáció:** [`docs/tengine/MUSE-GLIMMER-SM75.md`](docs/tengine/MUSE-GLIMMER-SM75.md)
- **Magyar reggeli jelentés:** [`docs/tengine/MUSE-MORNING-REPORT-HU.md`](docs/tengine/MUSE-MORNING-REPORT-HU.md)
- **Fázis-riportok:** [`MUSE-CLI-BENCH-P1.md`](docs/tengine/MUSE-CLI-BENCH-P1.md) (P1 történelmi, pre-fix számok), [`MUSE-SM75-P2-EXACTNESS-OPT.md`](docs/tengine/MUSE-SM75-P2-EXACTNESS-OPT.md) (P2 pontossági gyökérjavítás), [`MUSE-SM75-HTTP-P3.md`](docs/tengine/MUSE-SM75-HTTP-P3.md) (P3 HTTP bring-up).
- **Checkpointok (safetensors, NEM GGUF):**
  - Főmodell INT4: `<DATA_DIR>/QEngine-Models/Muse-Glimmer-1.5-30B-INT4` (`meta-models/Muse-Glimmer-1.5-30B-INT4`, rev `a40eef96…`, `16,049 GB`).
  - DFlash-2 drafter: `<DATA_DIR>/QEngine-Models/Muse-Glimmer-1.5-30B-INT4-assistant` (`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`, rev `1966a87a…`, `1,750 GB`).

### Modell- és motorparaméterek (`src/models/glimmer/config.h`)

- `HID = 6656`, `FFN = 19968` (dense gated MLP), `VOCAB = 202048`, `LAYERS = 52`, `HEADS = 32`, `KV_HEADS = 2` (GQA 16:1).
- Rétegstruktúra: `is_global(l) = (l % 4 == 3)` → **39 helyi csúszóablakos réteg** (`WINDOW = 2048` kulcs, RoPE `theta = 500000`) és **13 globális réteg** (összes kulcs, pozíciós kódolás nélkül), azaz **3 helyi : 1 globális** arány.
- Súlyok INT4 csomagolva, aktivációk INT8 dinamikus skálával; minden csoport eredményét `term()` egészre kerekíti és **`int32` összegként** adják össze → upstream tervezés szerint *„a row's bits do not depend on kernel, row count or grid”* és *„The text must not depend on drafts”*.
- DFlash-2 drafter az `{1, 13, 25, 37, 49}` rétegek mögötti reziduális stream-eket olvassa (`MASK_TOKEN = 201818`), lépésenként max `--drafts` (alapértelmezés 63, adaptív; mi `--drafts 15`-öt mérünk a 16 soros blokkmiatt) draftot javasol fával (`--branches` alap 8).

### A port architektúrája (minden módosítás `QE_SM75_PORT` / `__CUDA_ARCH__ < 800` mögött, `#else` upstream 100% verbatim)

Fordításkor **minden** `nvcc` és `g++` TU kapja a **`-DQE_SM75_PORT=1`** flaget (a host `__CUDA_ARCH__` nincs definiálva — csak így egyezik a host launcher és a device kód között az `A_S`, `PfShape::S`, `UN_SMEM` méretezés). Reszletesebb levezetések és parity-bizonyítás: [`MUSE-GLIMMER-SM75.md`](docs/tengine/MUSE-GLIMMER-SM75.md) §2.

| Terület | `sm_75` megoldás (fájl / szimbólum) |
|---|---|
| `m16n8k32` `s8×s8` (`format.cuh` `mma`/`mma0`) | `::qe_sm75::m16k32_s8` — 4 db natív Turing `m8n8k16.row.col.s32.s8.s8.s32` ugyanabban a fragment-layoutban (`mma0` előbb bemásolja az `m` akkumulátor-kezdőértéket). Int32 pontos, bit-azonos. |
| `m16n8k32` `u8×s8` (`attention.cuh` `mma_u8`/`mma_u8_0`) | **`::qe75_m16_u8_s8`** (`kernels/sm75_prims.cuh`) — 4 db natív Turing `m8n8k16.row.col.s32.u8.s8.s32` (Turing támogatja a kevert `u8.s8` `imma`-t; CPU-referenciával bit-azonos, `bad=0`). |
| Vision FP16 `mma` (`vision_kernels.cuh`) | `::qe_sm75::m16_f32_f16` — 2 db `m16n8k8.row.col.f32.f16.f16.f32` FP32 akkumulátorral. |
| `cp16` és `cp_commit`/`cp_wait` | `::qe_sm75::cp_async_sync(s, g, 16, ok ? 16 : 0)` — szinkron 16B másolás, pontos `src_size` zero-fill (`ok=false` → cél 16B nullázás, sosem olvas a határon túl); commit/wait → `__threadfence_block()`. L1 warm prefetch → `::qe75_cp_warm` (`volatile` olvasás az el nem olvasott `junk` helyre). |
| Szinkron `cp16` következmény | A `sm_80+` `cp.async` késleltetése elrejtette az init-race-et; `sm_75`-ön azonnali arrive miatt `k_prefill` `tid==0` `mb_init` ciklusa után kötelező `__syncthreads()` került (`558cc5f`). |
| Shared `mbarrier` emuláció + parity-bizonyítás | 8 bájtos slotban egy 32 bites CAS szó: `bits 0..15 = arr`, `bit 16 = ph` (nyitott fázis paritása, init 0), `bits 17..31 = count`. Release `__threadfence_block()` a CAS előtt, acquire `__threadfence_block()` a sikeres teszt után. A `count`-odik érkezésnél CAS nullázza `arr`-t és `ph ^= 1` flippel. Az `sm_75` tesztek `parity = p & 1`-gyel várják a `p`-edik fázist: a teszt `ph == ((parity ^ 1) & 1)` feltétele pontosan a `p+1`-edik fázis lezárásakor teljesül (kezdetben `ph=0`, `parity=0` → hamis; az első lezáráskor `ph=1` → igaz). Várakozás `nanosleep 128` backoff-fal és `clock64() > 1<<35` (~30 s) `__trap()` biztosítékkal. Stressz-teszt: 8 blokk × 256 szál × 20 000 fázis → `err=0`. |
| **Arrival-számok és CAS-vihar (`2a5af2d`)** | Az eredeti szálonkénti CAS-arrive `O(TH²)` torlódást okozott (`TH=256–512`), a `warmup()` ~110 s-ig tartott → a 35–90 s timeoutok véletlenszerű pontokon ölték meg (ez volt az „1 GPU hang”). Megoldás: warp-aggregált `__syncwarp(); if (lane==0) qe75_mb_arrive_n(at, 32u);` → **32× kevesebb CAS/fence**, warmup **~110 s → ~4,5 s**. Csak ott aggregálunk `+32`-vel, ahol minden warp egyszer fut le és a várható összeg pontosan `TH` (`k_prefill` `full` `mb_init=TH`, `bar_arrive_copies`); ahol `mb_init = P::W` (warp-onként 1 arrive), ott lane-0 `+1`; ahol részhalmaz/special count van (vision `Ring` `full` **`33` = `1` header (`written` lane 0) + `32` lane (`copied`)**), ott szálonkénti `qe75_mb_arrive` marad. |
| **Hiányzó `__syncwarp()` lane-0 arrive előtt (`8bb1bca`)** | Volta/Turing **ITS** alatt lane 0 elengedte a slotot, miközben `lane 1..31` `st.shared` (`t4_store_k/v`) vagy `lds4` olvasásai még folyamatban voltak → izolált pozíciókon (L1–L37 tap 0 diff, L49 hibás + 202 048/202 048 logits eltér) K/V-korrupció, ami később `gen=256` nem-determinizmusként (~200–370. pozíció) és `T=512` / `>2048` `--bits` hibaként jelentkezett. Javítás: `__syncwarp()` **közvetlenül lane-0 `qe75_mb_arrive` elé** az `attention.cuh` (`bar_arrive`, `bar_arrive_flat`), `prefill_products.cuh` (`empty`) és `step_stream.cuh` (`empty` — ott a `__syncwarp` az arrive UTÁN volt, áthelyezve elé). Nulla teljesítményveszteség. |
| `A_S = 2` és `AHEAD = 12` (`attention.cuh`) | `A_S`: `4 → 2` (`A_SMEM<false> = 58 704 B`, `A_SMEM<true> = 64 848 B`, mindkettő `< 65 536`). **`A_S` kötelezően 2 hatványa**, mert slot-indexelés `ci & (A_S - 1)` és paritás `(ci / A_S) & 1` (`attention.cuh` és `attention_window.cuh`). `AHEAD`: `21 → 12` (`12 × 4 224 = 50 688 B` belefér a `rowmax` előtti tartományba, `static_assert(AHEAD*SLOT <= A_SMEM - 1024)`), fold-sorrend változatlan. |
| `PfShape` költségkeret, `S` és igazítás (`prefill_products.cuh`) | `S` keret `101 376 → 63 488` (`S` cap 7, `static_assert(S >= 4)`). A `step.cuh` összes 20 `CHUNK` alakjára: `S` eloszlás **`{4:3, 5:6, 6:3, 7:8}`** (`S ∈ [4,7]`), `SMEM = 38 304 … 63 008 B`. **`S` NEM kell 2 hatványának legyen**, mert `k_prefill` nem bitmaszkol, hanem explicit wraparoundot használ (`if (++ci == S) ci = 0, cs++`), és a paritást a külön `cs`/`is` kör-számlálóból veszi. Igazítás tetszőleges egész `S`-re: `sm` 128B-igazított, `ST` 512B többszöröse, `WB` 512B többszöröse → `cp16`/`lds4` 16B-igazított; `b0` offset 16B többszöröse → mbarrier slotok 8B-igazítottak (`b0 % 8 == 0` mind a 20 alakra ellenőrizve). |
| `k_chunk` (`prefill_chunk.cuh`) | `k_chunk` (~98 KiB smem) kikapcsolva `QE_SM75_PORT` alatt (`chunk_pays = false`, `launch_chunk` a `k<<<>>>`/template-hívásokat az `#else` ágba zárva adja vissza `false`-nal → template-sem példányosodik). Hivatalos fallback: `k_prefill` (`run_chunk`) / `run_tiles`. |
| `round_product` (`step_round.cu`) és `UN_SMEM` (`step_plan.h`) | `round_product` stub `return false` (`go<...>` példányosítások `#else`-ben → `RdShape` túl nagy smem miatt nem fut); fallback `step.cuh` products. `QE75_UN_SMEM_LIMIT = 60 928` (upstream `100 864`): `UnitShape::fits()` `need <= 60 928` és az upstream `A % 3 == 0` stb. ring-oszthatósági szabályok érintetlenek (max `D>=1` fallback `need = 53 184 B`). |
| `k_winzero` (`~99 KiB` smem) kikapcsolásának 3 szintje | `engine.cu` `was.zero = 0` (`7fbe6b5`) **önmagában nem elég**: `drafter.cuh` `Engine::tune` felülírta a `Tune` táblából (`e.now.zero` → `b9254c4` javítás közvetlenül a `set(...)` után), illetve az `att_launch` lokális másolata `b.zero = nullptr` (`attention.cu`). Így a `step.cuh` fused `Rows` device ág (`AttRows.zero`) sem kap WZ-t. Fallback: `k_attention` (`A_S=2`). |
| Vision smem és `TW=1` (`vision_kernels.cuh`) | `m_ring` keret `63 488` B (2–4 stage); **`ShapeOf<W_F16>` = `Shape<2,8,4,1,1>` (`TW=1`)**, mert `TW=2`-vel a 2-stage `W_F16` ring `65 600 B > 65 536` volt, `TW=1`-gyel `49 216 B`; `k_attn` `A_S=2` (`49 184 B`). **Csak lefordítva és statikusan portolva — képi inference élesben NINCS letesztelve** (`--vision 0`). |
| Multi-GPU `libqglimmer.so` (`caa626e`) | `gpus()` (`engine.cu`) `g.arch < 86 \|\| (... cudaMemGetInfo ...)` rövidzár miatt `g.free=0`-t hagyott `sm_75`-ön, `choose_cards()` (`exchange_cards.h`) pedig `arch < 86`-ot szűrt → a HTTP `qe_create` mindig 1 kártyára esett. Javítás `QE_SM75_PORT` alatt: `g.arch >= 75` + valódi `cudaMemGetInfo`, és csak `arch < 75` elutasítva (`#else` verbatim). Upstream `tests/glimmer_cards_unit.cpp` port-makró nélkül 100% OK. |

### Pontos build-parancsok (szerveren)

A build script `tools/tengine/build_glimmer_sm75.py` (azonos másolat: `<DATA_DIR>/build_glimmer_sm75.py`), `-DQE_SM75_PORT=1`, csak `-gencode arch=compute_75,code=sm_75`, minden kimenet és `TMPDIR` a `<DATA_DIR>/qe_builds/glimmer_sm75/` alatt (sosem a `/` root SSD-re).

```bash
cd /home/user/Code/QEngine
git checkout sm75-muse-glimmer

# Teljes tiszta újrafordítás (ajánlott release-hez — ~125 s):
python3 tools/tengine/build_glimmer_sm75.py --clean

# Részleges rebuild (--only kényszerít újrafordítást; a g++ TU-k nevei gl_ előtaggal!):
python3 <DATA_DIR>/build_glimmer_sm75.py --only engine,gl_capi     # engine.cu + capi.cpp
python3 <DATA_DIR>/build_glimmer_sm75.py --only attention          # attention.cu
# Fontos: --only main vagy --only capi NEM talál semmit (a nevek gl_main és gl_capi)!
# --clean és --only nélküli futás a meglévő .o fájlokat header-mtime ellenőrzés nélkül kihagyja!
```

A script a végén ellenőrzi: `cuobjdump -lelf` alapján mindkét bináris (`glimmer_run`, `libqglimmer.so`) kizárólag `.sm_75.cubin` cubinokat tartalmaz, `libqglimmer.so` `ctypes.CDLL`-el betöltődik. (`glimmer_run --help` az upstreamben nem létező flag → `rc=2 unknown argument --help`, ez normális; a flag-lista a `src/models/glimmer/main.cpp` fejlécében van.)

### Pontos CLI futtatási parancsok (`glimmer_run`)

Mindig ellenőrizd előtte: `curl -s http://127.0.0.1:8090/running` → `{"running":[]}` és `nvidia-smi` szerint minden GPU `1 MiB`. Kötelező `LD_PRELOAD=<DATA_DIR>/qe_builds/nocore.so` (a Linux pipe-olt `core_pattern` mellett figyelmen kívül hagyja a `LimitCORE=0`-t!). CPU affinity-t ne köss be, CUDA grafikonok legyenek BE (`GLIMMER_ORDER` ne legyen beállítva).

- 1 GPU (fizikai GPU1): `CUDA_VISIBLE_DEVICES=1`, `--devices 0`.
- 2 NVLink GPU (fizikai GPU1+GPU2): `CUDA_VISIBLE_DEVICES=1,2`, `--devices 0,1`. (A GPU0-nak nincs NVLinkje és P2P=0 a többi felé — ne keverd be.)
- Prompt fájl (`--ids FILE`) formátuma: `<|start|>user<|message|>` + szöveg + `<|eot|>` + `<|start|>assistant`, `tokenizers` `add_special_tokens=False` enkódolással, `decode(ids, skip_special_tokens=False)` round-trippel ellenőrizve (`/home/user/llm-bench/.venv/bin/python`). A 5 szokásos benchmark promptot a `tools/tengine/make_glimmer_prompts.py` generálja (`p1_ids_*.txt`).

```bash
B=<DATA_DIR>/qe_builds/glimmer_sm75
M=<DATA_DIR>/QEngine-Models/Muse-Glimmer-1.5-30B-INT4
D=<DATA_DIR>/QEngine-Models/Muse-Glimmer-1.5-30B-INT4-assistant

# 1 GPU non-draft (--drafts 0), 256 token:
sudo -n systemd-run --unit=tengine-muse-cli-1gpu-d0 --collect \
  --property=User=adam --property=LimitCORE=0:0 --property=LimitMEMLOCK=infinity \
  --property=Environment=LD_PRELOAD=<DATA_DIR>/qe_builds/nocore.so \
  --property=Environment=TMPDIR=<DATA_DIR>/qe_builds/glimmer_sm75/tmp \
  --property=Environment=CUDA_VISIBLE_DEVICES=1 \
  /usr/bin/timeout --signal=TERM --kill-after=10 180 \
  $B/glimmer_run --model $M --drafter $D --devices 0 --ids $B/p1_ids_hu_math.txt --drafts 0 --gen 256

# 2 NVLink GPU DFlash2 (--drafts 15 adaptív): ugyanaz, de:
#   --property=Environment=CUDA_VISIBLE_DEVICES=1,2  és  --devices 0,1  --drafts 15
# Bitpontossági teszt: --bits --tokens 2416 --ref <DATA_DIR>/qe_builds/glimmer_sm75/ref.f32
#   (1 GPU-n létrehozza a referenciát, 2 GPU-n --devices 0,1-gyel bitre összeveti), illetve --nll logit-hash.
```

A CLI summary `tok/s` a tiszta folytatási ciklus (`follow()`) sebessége (`made / r.ms`), prompt-prefill nélkül. `d0` esetén `out.size() = 256` (`made = 255`), `d15`-nál a fa-lépés túllövi a célt (`256–266` token) — ezért pontosságot a közös prefixen illetve a teljes `d0` szeleten (`a == b[:len(a)]`) és `--stops`-pal érdemes mérni.

### Pontos HTTP szerver indítási parancs (`libqglimmer.so`, `server/app.py`)

Venv: `<DATA_DIR>/venvs/tengine-server/bin/python` (`tokenizers==0.22.2` kötelező, `PIL` nincs → `--vision 0`). Futtatás közvetlenül a `server/app.py`-ból, `cwd=/home/user/Code/QEngine` mellett (a `server/run.sh` sem nyúl az `llama-swap`-hez, de a közvetlen `app.py` a tiszta út). Fontos csapdák:
- **`--mtp-k` a Glimmernél ignorált** (a DFlash2 saját mélységet tervez). Non-draft mód: **`GLIMMER_DRAFTER=off`** env.
- **`--parallel` / `--slots` CLI flag nincs** → **`GLIMMER_SLOTS=4`** (vagy `QE_MAX_SEQS=4`) env.
- **Nincs `--api-key` auth** → csak `127.0.0.1`-re bindolj, port `18097` (sosem `8090`). `--metrics-port 0`.
- Root SSD `/` védelme: `--log-file`, `--stats-file`, `HOME`, `TMPDIR` mind `<DATA_DIR>` alatt + `PYTHONDONTWRITEBYTECODE=1`.

```bash
cd /home/user/Code/QEngine
sudo -n systemd-run --unit=tengine-muse-http --collect \
  --property=User=adam --property=LimitCORE=0:0 --property=LimitMEMLOCK=infinity --property=MemoryMax=infinity \
  --property=Environment=LD_PRELOAD=<DATA_DIR>/qe_builds/nocore.so \
  --property=Environment=TMPDIR=<DATA_DIR>/qe_builds/glimmer_sm75/tmp \
  --property=Environment=HOME=<DATA_DIR>/qe_builds/glimmer_sm75/home \
  --property=Environment=PYTHONDONTWRITEBYTECODE=1 \
  --property=Environment=CUDA_VISIBLE_DEVICES=1,2 \
  --property=Environment=GLIMMER_SLOTS=4 \
  --property=Environment=GLIMMER_POOL_GB=2.5 \
  --property=Environment=GLIMMER_HOST_GB=2 \
  --working-directory=/home/user/Code/QEngine \
  /usr/bin/timeout --signal=TERM --kill-after=15 1200 \
  <DATA_DIR>/venvs/tengine-server/bin/python -u /home/user/Code/QEngine/server/app.py \
  --model <DATA_DIR>/QEngine-Models/Muse-Glimmer-1.5-30B-INT4 \
  --engine-lib <DATA_DIR>/qe_builds/glimmer_sm75/libqglimmer.so \
  --vision 0 --host 127.0.0.1 --port 18097 --devices 0,1 --max-ctx 32768 --metrics-port 0 \
  --log-file <DATA_DIR>/qe_builds/glimmer_sm75/http_manual.log \
  --stats-file <DATA_DIR>/qe_builds/glimmer_sm75/http_manual_stats.json
```

1 GPU-hoz: `CUDA_VISIBLE_DEVICES=1`, `--devices 0`, `GLIMMER_POOL_GB=1.2` (DFlash2) vagy `2.0` (`off`). Non-draft (`off`) módhoz add hozzá `--property=Environment=GLIMMER_DRAFTER=off`. Leállítás: `sudo -n systemctl stop tengine-muse-http` → GPU-k `1 MiB`.

### Igazolt greedy pontosság (jelenlegi HEAD, tiszta `--clean` bináris)

| Ellenőrzés | Mért eredmény |
|---|---|
| P5 HEAD (`caa626e2f4c6`, `--clean` rebuild) warm determinizmus (`gen=256`, `r1/r2/r3`) | 60/60 core futás `RC=0`; 3/3 azonos: 1 GPU `d0` **5/5**, 2 GPU `d0` **5/5**, 1 GPU `d15` **5/5**, 2 GPU `d15` **5/5** |
| P5 `drafts 0` vs `drafts 15` token-egyezés | Teljes `d0` szelet (`a == b[:len(a)]`): **10/10**; közös overlap: **10/10** |
| P5 1 GPU vs 2 NVLink GPU token-egyezés (teljes lista + hossz) | `d0`: **5/5**; `d15`: **5/5** |
| P5 hosszú kontextus (`> WINDOW=2048`) | `--bits` `T=2416`: 1 GPU **39/39 OK** (`0` FAILED), 2 GPU vs 1 GPU ref **39/39 OK**; `--nll` hash `long2416` és `hu_math` 1==2 GPU (**True**, **True**); `long2416` `gen 128 --stops` `1gpu d0==2gpu d0` = **True**, `d0==d15` prefix 1 és 2 GPU-n = **True / True** |
| P3 HTTP greedy pontosság (`temperature=0`, `max_tokens=256`) | Mind a 4 módban (`1/2 GPU` × `DFlash2`/`off`) `5/5` pass-2 és back-to-back teljes válasz-egyezés; **40/40** kereszt-összevetés (`DFlash2==off`, `1gpu==2gpu`, default és low effort) bitpontos szöveg; stream == non-stream; **2 999 tokenes** (`>2048`) promptnál prefix-cache újrahasználat (`cached 2998/2999`) és tűkeresés (`330`, `558`) 100% pontos. |
### Mért sebességek — CLI (`--gen 256`, meleg `r1/r2/r3` mediánok, CUDA grafikon BE, CPU affinity nincs)
Muse Glimmer 30B DENSE számok (nem Qwen4 MoE!):
| GPU | Mód | Medián t/s | p10–p90 t/s (5 prompt medián) | Promptonkénti t/s (`hu_math/hu_tech/code_py/hu_nothink/en_logic`) | tok/step med (min–max) | draft ms / verify ms med |
|---|---|---|---|---|---|---|
| 1 GPU (GPU1) | non-draft (`--drafts 0`) | **37.30** | 37.30–37.50 | 37.50 / 37.30 / 37.30 / 37.50 / 37.30 | 1.00 (1.00–1.00) | 0.00 / 26.80 |
| 1 GPU (GPU1) | DFlash2 adaptív (`--drafts 15`) | **119.50** | 71.82–160.94 | 119.50 / 104.70 / 145.70 / 49.90 / 171.10 | 5.73 (2.39–8.23) | 4.69 / 43.32 |
| 2 NVLink GPU (GPU1+GPU2) | non-draft (`--drafts 0`) | **64.50** | 64.44–65.02 | 65.10 / 64.50 / 64.50 / 64.90 / 64.40 | 1.00 (1.00–1.00) | 0.00 / 15.49 |
| 2 NVLink GPU (GPU1+GPU2) | DFlash2 adaptív (`--drafts 15`) | **279.50** | 167.30–375.14 | 279.50 / 242.90 / 339.20 / 116.90 / 399.10 | 5.73 (2.39–8.23) | 2.62 / 17.98 |
- DFlash2 `d15` gyorsítás a `d0`-hoz képest (P5 HEAD): **1 GPU `3.204×`**, **2 NVLink GPU `4.333×`** — és mind az 5 prompton gyorsabb a `d0`-nál (még az alacsony elfogadású `hu_nothink` magyar prózán is).
- Prefill (`--speed` chunk mérés, 2 GPU): **`~2 454 t/s`** (2 048 tokenes chunk a 2 048. pozíciónál) illetve **`~2 371 t/s`** (6 144. pozíciónál); 1 GPU-n `~1 233` / `~1 195 t/s`. HTTP 2,999 tokenes hideg prefill szerveroldali `prompt_per_second` **`~2 268 t/s`** (`2 999` token `1 322 ms` alatt).

### Mért sebességek — OpenAI HTTP (`/v1/chat/completions` non-stream, `temperature=0`, `max_tokens=256`, `GLIMMER_SLOTS=4`)

| HTTP mód | Indulás / csúcs VRAM | Wall `t/s` medián (p10–p90) | Szerver tiszta decode `t/s` (p10–p90) | tok/step med (p10–p90) | Dekód ms/lépés med (p10–p90) | Low effort wall medián |
|---|---|---|---|---|---|---|
| 2 NVLink GPU, DFlash2 | 14.04 s / ≤17,370 MiB | **226.62** (122.80–391.72) | 255.24 (128.65–462.54) | 6.76 (3.04–11.90) | 25.31 ms (23.73–26.42) | 186.83 |
| 2 NVLink GPU, `GLIMMER_DRAFTER=off` | 12.03 s / ≤16,360 MiB | **71.02** (70.28–72.12) | 72.58 (72.50–74.12) | 1.13 (1.13–1.15) | 15.61 ms (15.58–15.62) | 70.07 |
| 1 GPU (GPU1), DFlash2 | 16.04 s / ≤16,874 MiB | **116.67** (58.07–181.81) | 128.53 (60.22–205.42) | 7.42 (3.07–12.09) | 57.38 ms (51.12–59.24) | 92.30 |
| 1 GPU (GPU1), `GLIMMER_DRAFTER=off` | 14.04 s / ≤16,064 MiB | **40.79** (40.41–41.43) | 41.63 (41.61–42.51) | 1.13 (1.13–1.15) | 27.21 ms (27.15–27.22) | 40.38 |
- A HTTP `tok/step` a szerver `[stats]` `Mean acceptance length` mediánja; a `Dekód ms/lépés` az `eval_ms / steps` (draft+verify együtt — HTTP-n a szerver nem bontja külön a draft/verify ms-t; külön draft/verify ms a CLI táblákban van). Szerver tiszta decode `t/s` a szerver `predicted_per_second` (elfogadott tokenenkénti).
- **SSE stream** valóban inkrementális (TTFT: 2 GPU DFlash2 `51,9–63,6 ms`, 2 GPU `off` `71,3–78,8 ms`, 1 GPU DFlash2 `97,3–105,9 ms`, 1 GPU `off` `116,8–124,9 ms`), rendes usage/timings chunk és `[DONE]`.
- **Konkurencia** (`GLIMMER_SLOTS=4`, N=1/2/4 aggregált `t/s` mediánok, 0 HTTP hiba):
  - 2 GPU DFlash2: `204,04 / 385,25 / 361,62` (per-kérés medián N=4-nél `156,74 t/s`).
  - 2 GPU `off`: `71,48 / 136,25 / 257,99` (lineáris skálázódás, N=4-nél `3,61×`).
  - 1 GPU DFlash2: `125,33 / 201,09 / 203,73`.
  - 1 GPU `off`: `41,43 / 78,18 / 149,69`.

### Összevetés az azonos modell `llama.cpp` baseline-jával (mérve volt éjszaka!)

A **`llama.cpp` Muse Glimmer baseline MÉRVE volt** (P1, `f5b9cce`): standalone `/home/user/Code/llama.cpp/build/bin/llama-server` a `18101` porton (`llama-swap` érintetlenül), már a lemezen lévő `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`Q4_K` GGUF — kvant-formátum eltér a QEngine INT4-től, ezért backend-sebesség referencia, nem bit-egyezési referencia), `-ngl 99 -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 --fit off`, non-draft, ugyanazokkal az 5 prompt token-ID listával (`cache_prompt: false` kötelező volt, különben a slot-KV újrahasználat miatt `prompt_n` 5 tokenre esett!).

**Strata baseline Muse Glimmerre nincs mérve / nem alkalmazható** — a `Strata` ezen a szerveren Qwen MoE modelleket szolgál ki, Muse Glimmer profilja nincs.

| Konfiguráció (Muse Glimmer 30B DENSE) | Mért decode / összevetés |
|---|---|
| `llama.cpp` 1 GPU (`GPU1`), non-draft `Q4_K` | **31.27 t/s** tiszta decode (`predicted_per_second` medián) |
| `llama.cpp` 2 GPU layer-split, non-draft `Q4_K` | **32.50 t/s** tiszta decode |
| `llama.cpp` 2 GPU `--split-mode tensor`, non-draft `Q4_K` (legjobb) | **48.94 t/s** tiszta decode |
| **T-Engine 1 GPU `d0` non-draft** (ugyanazok a 5 prompt ID) | **37.30 t/s** → **1.19×** a llama non-draftnak |
| **T-Engine 2 NVLink GPU `d0` non-draft** | **64.50 t/s** → **1.32×** a legjobb llama non-draftnak |
| **T-Engine 1 GPU DFlash2 `d15`** (spekulatív vs non-draft llama!) | **119.50 t/s** → **3.82×** |
| **T-Engine 2 NVLink GPU DFlash2 `d15`** (spekulatív vs non-draft llama!) | **279.50 t/s** → **5.71×** |
### Ismert korlátok, nyitott tételek és operációs szabályok (Muse Glimmer)

1. **Vision tower:** `sm_75`-re lefordítva (`TW=1` stb.), de **éles képi futtatással NINCS verifikálva** (`--vision 0`; a server venv-ben nincs `PIL`).
2. **3 kártyás (`GPU0+GPU1+GPU2`) topológia nincs tesztelve** — GPU0-nak nincs NVLinkje és P2P=0 a peer-ek felé (host pinned RAM staging kellene). A mérések 1 GPU (`GPU1`) és 2 NVLink GPU (`GPU1+GPU2`) konfigurációkra vonatkoznak.
3. **Ampere-meretű kernel-ágak fallbackjei:** `k_chunk` (~98 KiB smem), `round_product` (`RdShape`), `k_winzero` (`~99 KiB` smem) ki vannak kapcsolva `sm_75`-ön; hivatalos `k_prefill` / `run_tiles` / `k_attention` út fut bitpontosan. A non-draft `d0` (`~26,8 ms` 1 GPU, `~15,5 ms` 2 GPU) már közel van a GDDR6 sávszél-plafonhoz (~600 GB/s 1 kártyán, ~1,04 TB/s 2 kártyán összesítve).
4. **HTTP `GLIMMER_DRAFTER=off` nem tiszta 1 token/lépés:** a szerver lookup/copy láncai még `~1,13 tok/step` (`~29` extra token / válasz) hozzáadódnak — ezért az `off` HTTP decode (`72,58` / `41,63 t/s`) magasabb, mint a CLI `d0` (`64,6` / `37,3 t/s`).
5. **`tengine-muse-guard.service` SOHA NE INDÍTSD ÚJRA javítás nélkül:** az `muse_gpu_guard.py` az epoch (`time.time()`) és a boot-monotonikus idő (`ActiveEnterTimestampMonotonic`) különbségéből számol életkort → ~`1,8e9 s` hamis életkor, és 120 mp-enként lelövi az összes `tengine-muse-*build*` és GPU/HTTP unitot. A guard inaktív/not-found állapotban maradt.
6. **Build csapdák:** `--only` g++ nevek `gl_main`, `gl_capi` (nem `main`, `capi`); implicit build header-mtime nélkül kihagyja a létező `.o`-kat (header-változásnál `--clean` kell); `glimmer_run --help` `rc=2` (nincs `--help` flag az upstreamben). Debug célra a `nsys` 0 kernel sort exportált ezen a környezeten, `cuda-gdb` attach timeoutol GPU-terhelésnél, statikus `libcudart.a` miatt a `__cudaLaunchKernel` LD_PRELOAD-interpozíció nem fog — host `gdb -batch -p`, `compute-sanitizer synccheck` és ideiglenes host trace a működő út (diagnosztikához `GLIMMER_ORDER=1`, sosem méréshez).
7. **Rendszer-változtatás nulla:** kernel `7.0.0-44-generic`, NVIDIA driver `580.196.11`, CUDA `13.0` (`13.0.48`), `llama-swap.service` (`active`, `/running` = `{"running":[]}`), Docker `searxng`/`open-webui` mind végig érintetlenek; 0 core-dump a `nocore.so` miatt; a Kanban éjszakai lánc (P0–P5) `kimi-coding` / `k3.2-flash` providert használt, 0 Kilo API kredit-felhasználással.

### Eredmény-JSONok a repóban (`docs/tengine/results/`)

- `muse_sm75_p5_final_verify.json` — P5 végső `--clean` HEAD verifikáció (60 core + 12 long/bits/nll futás, teljes tokenlistákkal).
- `muse_sm75_cli_bench_opt.json` — P2 pontossági és sebesség/tuning mátrix.
- `muse_sm75_http_bench.json` — P3 HTTP teljes mérési nyersanyag.
- `muse_sm75_http_derived_step_stats.json` — HTTP kérésenkénti lépésszám, `tok/step` és `ms/step` származtatott statisztikák.
- `muse_sm75_llama_cpp_baseline.json` — P1 `llama.cpp` `Q4_K` non-draft baseline.
- `muse_sm75_cli_bench.json` — P1 CLI warm benchmark + planner + prefill `--speed` adatok (pre-fix pontosságú történelmi futás).
- `muse_sm75_p0_exactness.json` — P0 rövid-prompt pontossági riport.
