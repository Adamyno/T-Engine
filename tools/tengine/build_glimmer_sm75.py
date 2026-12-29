#!/usr/bin/env python3
"""Build Muse Glimmer (glimmer_run CLI and libqglimmer.so) for NVIDIA Turing (sm_75).

Pure out-of-tree build: nothing is written into the source tree.
Only sm_75 cubins are embedded (verified with cuobjdump). The build itself never touches a GPU.

Usage:
  python3 tools/tengine/build_glimmer_sm75.py [--clean] [--only engine,round] [--jobs 4]

Environment overrides:
  TENGINE_GLIMMER_BUILD  build directory (default: <repo>/build/glimmer_sm75)
  CUDA_HOME              CUDA toolkit root (auto-detected from /usr/local/cuda or /usr/local/cuda-13.0)
  NVCC, CXX              compiler binaries (default: <CUDA_HOME>/bin/nvcc and g++)
"""
import argparse
import concurrent.futures
import ctypes
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GL = REPO / "src" / "models" / "glimmer"


def find_cuda_home() -> Path:
    for cand in (os.environ.get("CUDA_HOME"), "/usr/local/cuda", "/usr/local/cuda-13.0"):
        if cand and (Path(cand) / "bin" / "nvcc").exists():
            return Path(cand)
    raise SystemExit("CUDA toolkit not found: set CUDA_HOME to your CUDA 13 install directory")


def main():
    ap = argparse.ArgumentParser(description="Build Muse Glimmer for Turing (sm_75)")
    ap.add_argument("--clean", action="store_true", help="rebuild all objects from scratch")
    ap.add_argument("--only", default=None, help="comma-separated task names to force rebuild (e.g. engine,attention)")
    ap.add_argument("--build-dir", default=os.environ.get("TENGINE_GLIMMER_BUILD", str(REPO / "build" / "glimmer_sm75")))
    ap.add_argument("--jobs", type=int, default=4, help="parallel nvcc jobs (default 4)")
    args = ap.parse_args()

    BDIR = Path(args.build_dir).resolve()
    TMPDIR = BDIR / "tmp"
    LOGDIR = BDIR / "logs"
    for d in (BDIR, TMPDIR, LOGDIR):
        d.mkdir(parents=True, exist_ok=True)

    CUDA_HOME = find_cuda_home()
    NVCC = os.environ.get("NVCC", str(CUDA_HOME / "bin" / "nvcc"))
    CXX = os.environ.get("CXX", "g++")

    CLEAN = args.clean
    ONLY = set(x.strip() for x in args.only.split(",") if x.strip()) if args.only else None

    AR = ["-gencode", "arch=compute_75,code=sm_75"]
    DEF = ["-DQE_SM75_PORT=1"]

    env = dict(os.environ)
    env["TMPDIR"] = str(TMPDIR)
    env["PATH"] = f"{CUDA_HOME / 'bin'}:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = f"{CUDA_HOME / 'lib64'}:" + env.get("LD_LIBRARY_PATH", "")

    all_tasks = []

    def add_gpp(name, src, extra):
        out = BDIR / f"gl_{name}.o"
        cmd = [CXX] + extra + DEF + ["-std=c++20", "-I" + str(REPO / "src"), "-c", str(src), "-o", str(out)]
        all_tasks.append((name, cmd, out, None))

    def add_nvcc(name, src, extra, fallback_extra=None):
        out = BDIR / f"gl_{name}.o"
        cmd = [NVCC, "-O3", "-std=c++20"] + extra + DEF + AR + ["-ccbin", CXX, "-I" + str(REPO / "src")] + ["-w", "-c", str(src), "-o", str(out)]
        fb = None
        if fallback_extra is not None:
            fb = [NVCC, "-O3", "-std=c++20"] + fallback_extra + DEF + AR + ["-ccbin", CXX, "-I" + str(REPO / "src")] + ["-w", "-c", str(src), "-o", str(out)]
        all_tasks.append((name, cmd, out, fb))

    add_nvcc("engine", GL / "engine.cu", ["-use_fast_math", "-Xcompiler", "-O2,-fPIC"])
    add_nvcc("attention", GL / "attention.cu", ["-use_fast_math", "-Xptxas=--register-usage-level=6", "-Xcompiler", "-O2,-fPIC"],
             ["-use_fast_math", "-Xcompiler", "-O2,-fPIC"])
    add_nvcc("vision", GL / "vision.cu", ["--expt-relaxed-constexpr", "-Xcompiler", "-O3,-march=x86-64-v3,-fPIC"])
    add_nvcc("round", GL / "step_round.cu", ["-use_fast_math", "-Xcompiler", "-O2,-fPIC"])
    add_gpp("safetensors", REPO / "src" / "common" / "load_safetensors.cpp", ["-O2", "-fPIC"])
    add_gpp("basis", GL / "drafter_basis.cpp", ["-O2", "-fPIC"])
    add_gpp("main", GL / "main.cpp", ["-O2", "-fopenmp"])
    add_gpp("capi_srv", GL / "capi_srv.cpp", ["-O2", "-fPIC", "-fvisibility=hidden"])
    add_gpp("capi", GL / "capi.cpp", ["-O2", "-fPIC", "-fvisibility=hidden"])

    selected = []
    for name, cmd, outp, fb in all_tasks:
        if ONLY is not None and name not in ONLY:
            continue
        if not CLEAN and ONLY is None and outp.exists() and outp.stat().st_size > 1024:
            print(f"[{name}] skip (existing object)", flush=True)
            continue
        if outp.exists():
            outp.unlink()
        selected.append((name, cmd, outp, fb))

    def run_one(name, cmd, outp):
        t0 = time.time()
        logp = LOGDIR / f"{name}.log"
        r = subprocess.run(cmd, cwd=str(GL), env=env, capture_output=True, text=True, timeout=1800)
        dt = time.time() - t0
        logp.write_text("CMD: " + " ".join(cmd) + "\n\nSTDOUT:\n" + r.stdout + "\nSTDERR:\n" + r.stderr, encoding="utf-8")
        return (name, r.returncode, dt, r.stdout, r.stderr)

    def report_err(out, err):
        lines = (err + "\n" + out).splitlines()
        shown = 0
        for ln in lines:
            if re.search(r"error\s*:|fatal|ptxas", ln) and "Remark:" not in ln and "warning" not in ln.lower():
                print("  ERR " + ln[:260], flush=True)
                shown += 1
                if shown >= 25:
                    break
        if shown == 0:
            for ln in lines[:20]:
                print("  LOG " + ln[:240], flush=True)

    if selected:
        print("Compiling tasks:", [x[0] for x in selected], "->", BDIR, flush=True)
        results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futs = {ex.submit(run_one, n, c, o): (n, c, o, fb) for n, c, o, fb in selected}
            for fut in concurrent.futures.as_completed(futs):
                name, rc, dt, out, err = fut.result()
                _, _, _, fb = futs[fut]
                results[name] = rc
                print(f"[{name}] rc={rc} time={dt:.1f}s", flush=True)
                if rc != 0 and fb is not None:
                    print(f"[{name}] retrying fallback flags", flush=True)
                    _, rc2, dt2, out2, err2 = run_one(name, fb, BDIR / f"gl_{name}.o")
                    results[name] = rc2
                    print(f"[{name} fallback] rc={rc2} time={dt2:.1f}s", flush=True)
                    if rc2 != 0:
                        report_err(out2, err2)
                elif rc != 0:
                    report_err(out, err)
        fails = [k for k, rc in results.items() if rc != 0]
        if fails:
            sys.exit(f"BUILD FAILED in tasks: {fails}")

    required = ["engine", "attention", "round", "vision", "main", "capi_srv", "capi", "safetensors", "basis"]
    missing = [n for n in required if not (BDIR / f"gl_{n}.o").exists()]
    if missing:
        sys.exit(f"Missing objects for link: {missing}")

    common_objs = [str(BDIR / f"gl_{n}.o") for n in ("engine", "attention", "round", "vision")]
    run_objs = common_objs + [str(BDIR / f"gl_{n}.o") for n in ("main", "capi_srv", "safetensors", "basis")]
    so_objs = common_objs + [str(BDIR / f"gl_{n}.o") for n in ("capi_srv", "capi", "safetensors", "basis")]

    lrun = [NVCC] + AR + ["-ccbin", CXX] + run_objs + ["-lgomp", "-lpthread", "-lcuda", "-ldl", "-o", str(BDIR / "glimmer_run")]
    lso = [NVCC] + AR + ["-ccbin", CXX, "-shared"] + so_objs + ["-lpthread", "-lcuda", "-ldl", "-o", str(BDIR / "libqglimmer.so")]

    for label, cmd in (("link glimmer_run", lrun), ("link libqglimmer.so", lso)):
        r = subprocess.run(cmd, cwd=str(GL), env=env, capture_output=True, text=True, timeout=600)
        print(f"[{label}] rc={r.returncode}", flush=True)
        if r.returncode != 0:
            sys.exit(f"Link failed ({label}):\n" + r.stderr[-3000:])

    for b in ("glimmer_run", "libqglimmer.so"):
        p = BDIR / b
        cu = subprocess.run([str(CUDA_HOME / "bin" / "cuobjdump"), "-lelf", str(p)], capture_output=True, text=True).stdout
        archs = sorted(set(re.findall(r"\.sm_\d+\.cubin", cu)))
        print(f"{b}: size={p.stat().st_size} archs={archs}", flush=True)
        assert archs == [".sm_75.cubin"], f"unexpected cubin archs in {b}: {archs}"

    subprocess.run(["python3", "-c", f"import ctypes; ctypes.CDLL({str(BDIR / 'libqglimmer.so')!r}); print('ctypes.CDLL OK')"],
                   check=True, env={**env, "CUDA_VISIBLE_DEVICES": ""})
    subprocess.run([os.environ.get("CC", "cc"), "-shared", "-fPIC", "-O2", "-o", str(BDIR / "nocore.so"),
                    str(REPO / "tools" / "tengine" / "nocore.c")], check=True, timeout=30)
    print("BUILD OK:")
    print(f"  CLI: {BDIR / 'glimmer_run'}")
    print(f"  lib: {BDIR / 'libqglimmer.so'}")
    print(f"  nocore: {BDIR / 'nocore.so'}")


if __name__ == "__main__":
    main()
