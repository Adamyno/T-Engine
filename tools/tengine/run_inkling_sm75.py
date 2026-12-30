#!/usr/bin/env python3
"""Run Inkling 2 Mini (ink_run CLI) on Turing (sm_75) locally.

Wraps ink_run with prlimit --core=0:0 and LD_PRELOAD=nocore.so (if present) to protect the
root filesystem from pipe core_pattern dumps, sets CUDA_VISIBLE_DEVICES from --gpu (default
'1', i.e. physical GPU1), and applies safe first-smoke defaults for the Turing port:
  INK_BR2TT=2   (phase-B block tokens: k_bresZ4<2> = 36,864 B smem, not k_bresZ4<4> = 73,728 B)
  INK_PFX=0     (grouped expert prefill off -> per-token GEMV path; pfat is also forced false)
  INK_TCX_MIN=0 (hybrid tensor-core expert path off)
  INK_DRAFTER=0 (drafter off in C API env; ink_run also defaults Opts::drafter=false for bench)
Any of these (or any other env) can be overridden with repeatable --env KEY=VAL.

GPU / TP notes (from src/models/inkling/main.cpp and exchange_tp_engine.cuh):
  - ink_run has no --dev / --prompt / --ids flags. Exact flags parsed by main.cpp:
    --gen N, --dump0, --max-ctx N, --model DIR, --ctx a,b,c, --pf a,b, --n N, --sfx N,
    --ab N, --abv N, --fake, --dtf, --dtfr R, --k N, --slots N, --drafter, plus mode and
    positional args (e.g. `tf SET.json OUTDIR` or `bench`).
  - Default mode is `bench`: synthetic token IDs, no tokenizer/JSON needed, drafter off
    (main.cpp forces Opts::drafter=true only for modes dtest, spec, vbench, bspec, or --drafter).
  - For 2 visible cards (`--gpu 1,2`), TP requires P2P (`cudaDeviceCanAccessPeer` and
    `cudaDeviceEnablePeerAccess` in exchange_tp_engine.cuh; NVLink pair GPU1+GPU2 on a 3-card
    box has P2P, cross-socket/non-P2P pairs do not). The script exports QE_DEVICES=0,1
    (ordinals relative to CUDA_VISIBLE_DEVICES) automatically when >1 GPU is visible, unless
    --devices or `--env QE_DEVICES=...` overrides it. With 1 visible GPU, QE_DEVICES is unset
    (one-card engine, no collectives).

Examples:
  # 1-card smoke on physical GPU1:
  python3 tools/tengine/run_inkling_sm75.py --model /path/to/Inkling-2-Mini --gpu 1

  # 2-card TP smoke on NVLink pair GPU1,GPU2:
  python3 tools/tengine/run_inkling_sm75.py --model /path/to/Inkling-2-Mini --gpu 1,2 --ctx 0,256 --pf 128,512

  # Greedy chat continuation from a JSON set via mode tf (SET.json items with name/ids/kind):
  python3 tools/tengine/run_inkling_sm75.py --model /path/to/Inkling-2-Mini --gpu 1 --mode tf --gen 32 -- /path/to/SET.json /tmp/ink_out
"""
import argparse
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Exact mode names handled in src/models/inkling/main.cpp
INK_MODES = ["bench", "tf", "spec", "batch", "bspec", "vbench", "dtest", "samptest", "filttest", "srvtest", "prefix", "tp-plan"]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Inkling 2 Mini on T-Engine sm_75 (local subprocess wrapper)")
    ap.add_argument("--model", default=os.environ.get("TENGINE_INKLING_MODEL", str(REPO / "models" / "Inkling-2-Mini")),
                    help="Inkling-2-Mini model directory (default: env TENGINE_INKLING_MODEL or <repo>/models/Inkling-2-Mini)")
    ap.add_argument("--bin", default=os.environ.get("TENGINE_INKLING_BIN", ""), help="ink_run binary (default: <build-dir>/ink_run)")
    ap.add_argument("--build-dir", default=os.environ.get("TENGINE_INKLING_BUILD", str(REPO / "build" / "inkling_sm75")),
                    help="sm_75 build directory containing ink_run and nocore.so")
    ap.add_argument("--gpu", default="1", help="CUDA_VISIBLE_DEVICES value (default '1' = physical GPU1; use '1,2' for NVLink pair GPU1+GPU2)")
    ap.add_argument("--devices", "--dev", dest="devices", default=None,
                    help="QE_DEVICES ordinals relative to CUDA_VISIBLE_DEVICES (default: unset for 1 GPU, '0,1' for 2 GPUs, etc.)")
    ap.add_argument("--mode", default="bench", choices=INK_MODES, help="ink_run mode (default bench; modes spec/vbench/bspec/dtest enable drafter in main.cpp)")
    ap.add_argument("--max-ctx", type=int, default=16384, help="ink_run --max-ctx (default 16384 for smoke; engine memory fit may lower it)")
    ap.add_argument("--ctx", default="0,256", help="ink_run --ctx list for bench/vbench decode depths (default '0,256')")
    ap.add_argument("--pf", default="128,256", help="ink_run --pf list for bench prefill lengths / prefix depths (default '128,256')")
    ap.add_argument("--n", type=int, default=64, help="ink_run --n decode steps (default 64)")
    ap.add_argument("--gen", type=int, default=32, help="ink_run --gen generated tokens for tf/spec/batch modes (default 32)")
    ap.add_argument("--k", type=int, default=None, help="ink_run --k draft rows for spec mode (main.cpp default 4)")
    ap.add_argument("--slots", type=int, default=None, help="ink_run --slots sequence slots (main.cpp default 1)")
    ap.add_argument("--sfx", type=int, default=None, help="ink_run --sfx suffix rows (main.cpp default 512, used by mode prefix)")
    ap.add_argument("--dtfr", type=int, default=None, help="ink_run --dtfr R teacher-forced row steps (default 0)")
    ap.add_argument("--ab", type=int, default=None, help="ink_run --ab N A/B variant repeat count (default 0)")
    ap.add_argument("--abv", type=int, default=None, help="ink_run --abv N A/B comparison variant")
    ap.add_argument("--dump0", action="store_true", help="pass ink_run --dump0")
    ap.add_argument("--fake", action="store_true", help="pass ink_run --fake (synthetic K/V depth in bench/vbench)")
    ap.add_argument("--dtf", action="store_true", help="pass ink_run --dtf")
    ap.add_argument("--drafter", action="store_true", help="pass ink_run --drafter (off by default)")
    ap.add_argument("--extra-arg", action="append", default=[], help="extra raw ink_run argument appended verbatim (repeatable)")
    ap.add_argument("--env", action="append", default=[], help="environment override KEY=VAL, applied last (repeatable)")
    ap.add_argument("--timeout", type=int, default=1800, help="inner timeout in seconds (0 disables timeout wrapper; default 1800)")
    ap.add_argument("--nocore", default="", help="nocore.so path (default: <build-dir>/nocore.so)")
    ap.add_argument("--log", default=None, help="log file path (default: <build-dir>/run_YYYYmmdd-HHMMSS.log)")
    ap.add_argument("--dry-run", action="store_true", help="print resolved command and env overrides without executing ink_run")
    ap.add_argument("pos", nargs="*", help="positional args for ink_run (e.g. SET.json OUTDIR for mode tf), after --")
    args = ap.parse_args()

    bdir = Path(args.build_dir).resolve()
    bin_path = Path(args.bin).resolve() if args.bin else bdir / "ink_run"
    model_dir = Path(args.model).resolve()
    tmpdir = bdir / "tmp"
    nocore = Path(args.nocore).resolve() if args.nocore else bdir / "nocore.so"

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env["TMPDIR"] = str(tmpdir)

    # Safe first-smoke defaults (all overridable via --env KEY=VAL below)
    smoke_env = {
        "INK_BR2TT": "2",
        "INK_PFX": "0",
        "INK_TCX_MIN": "0",
        "INK_DRAFTER": "0",
    }
    env.update(smoke_env)

    # QE_DEVICES uses ordinals in CUDA_VISIBLE_DEVICES order (see exchange_tp_engine.cuh).
    env.pop("QE_DEVICES", None)
    n_vis = len([x for x in args.gpu.split(",") if x.strip()])
    if args.devices:
        env["QE_DEVICES"] = args.devices
    elif n_vis > 1:
        env["QE_DEVICES"] = ",".join(str(i) for i in range(n_vis))

    # nocore preload (never keep an unrelated host LD_PRELOAD silently)
    env.pop("LD_PRELOAD", None)
    if nocore.exists():
        env["LD_PRELOAD"] = str(nocore)

    # User --env overrides always win
    for kv in args.env:
        if "=" not in kv:
            raise SystemExit(f"Invalid --env (expected KEY=VAL): {kv}")
        k, v = kv.split("=", 1)
        if k:
            env[k] = v

    # Build exact ink_run argv (flags verified against src/models/inkling/main.cpp)
    if args.mode == "tp-plan":
        ink_args = ["tp-plan"] + list(args.pos) + list(args.extra_arg)
        if not args.pos:
            ink_args = ["tp-plan", "2"] + list(args.extra_arg)
    else:
        ink_args = [
            args.mode,
            "--model", str(model_dir),
            "--max-ctx", str(args.max_ctx),
            "--ctx", str(args.ctx),
            "--pf", str(args.pf),
            "--n", str(args.n),
            "--gen", str(args.gen),
        ]
        if args.k is not None:
            ink_args += ["--k", str(args.k)]
        if args.slots is not None:
            ink_args += ["--slots", str(args.slots)]
        if args.sfx is not None:
            ink_args += ["--sfx", str(args.sfx)]
        if args.dtfr is not None:
            ink_args += ["--dtfr", str(args.dtfr)]
        if args.ab is not None:
            ink_args += ["--ab", str(args.ab)]
        if args.abv is not None:
            ink_args += ["--abv", str(args.abv)]
        if args.dump0:
            ink_args.append("--dump0")
        if args.fake:
            ink_args.append("--fake")
        if args.dtf:
            ink_args.append("--dtf")
        if args.drafter:
            ink_args.append("--drafter")
        ink_args += list(args.pos) + list(args.extra_arg)

    timeout_bin = shutil.which("timeout")
    prlimit_bin = "/usr/bin/prlimit" if Path("/usr/bin/prlimit").exists() else shutil.which("prlimit")
    inner = []
    if args.timeout > 0 and timeout_bin:
        inner += [timeout_bin, "--signal=TERM", "--kill-after=10", str(args.timeout)]
    if prlimit_bin:
        inner += [prlimit_bin, "--core=0:0"]
    inner += [str(bin_path)] + ink_args

    shown_env_keys = ["CUDA_VISIBLE_DEVICES", "TMPDIR", "INK_BR2TT", "INK_PFX", "INK_TCX_MIN", "INK_DRAFTER", "QE_DEVICES", "LD_PRELOAD"]
    print("[run_inkling_sm75] effective env overrides:")
    for k in shown_env_keys:
        if k in env:
            print(f"  {k}={env[k]!r}")
    print("[run_inkling_sm75] command: " + " ".join(shlex.quote(x) for x in inner))

    if args.dry_run:
        print("[dry-run] nothing executed")
        return 0

    if not bin_path.exists():
        raise SystemExit(f"Binary not found: {bin_path} — build first with tools/tengine/build_inkling_sm75.py")
    if args.mode != "tp-plan" and not model_dir.is_dir():
        raise SystemExit(f"Model directory not found: {model_dir} — pass --model <model-dir> or set TENGINE_INKLING_MODEL")

    tmpdir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log).resolve() if args.log else bdir / f"run_{time.strftime('%Y%m%d-%H%M%S')}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, "w", encoding="utf-8") as f:
        r = subprocess.run(
            inner, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=args.timeout + 30 if args.timeout > 0 else None,
        )
        f.write(r.stdout or "")
        f.flush()

    txt = r.stdout or ""
    lines = txt.splitlines()
    print(f"[run_inkling_sm75] exit_code={r.returncode} log={log_path}")
    keys = ("[ink", "prefill", "decode", "tok/s", "loaded", "step", "selftest", "error", "Error", "CUDA", "WARNING", "sm_75",
            "identical", "FAIL", "TP ", "MISMATCH", "OK")
    hits = [l for l in lines if any(k in l for k in keys)]
    print("--- key lines (last 40) ---")
    for l in hits[-40:]:
        print(l[:260])
    print("--- tail (last 25 lines) ---")
    for l in lines[-25:]:
        print(l[:260])
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
