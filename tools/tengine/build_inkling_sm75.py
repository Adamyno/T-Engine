#!/usr/bin/env python3
"""Build Inkling 2 Mini (ink_run CLI and libqinkling.so) for NVIDIA Turing (sm_75).

Out-of-tree build: invokes src/models/inkling/build.sh with an absolute OUT=<build_dir> and
ARCH=sm_75 / ARCHS=sm_75 / SM75=1 (which select -arch=sm_75 -DQE_SM75_PORT=1 in build.sh while
leaving default sm_86 builds untouched). Nothing is written into src/models/inkling/.

Also builds nocore.so from tools/tengine/nocore.c, asserts via `cuobjdump -lelf` that every
built binary embeds only .sm_75.cubin ELF images (['.sm_75.cubin']), and runs a load-only
ctypes.CDLL check on libqinkling.so with CUDA_VISIBLE_DEVICES='' (never touches a GPU).

Usage:
  python3 tools/tengine/build_inkling_sm75.py [--build-dir DIR] [--lib 1|0] [--clean] [--dry-run]

Environment overrides:
  TENGINE_INKLING_BUILD   build directory (default: <repo>/build/inkling_sm75)
  CUDA_HOME               CUDA toolkit root (default: /usr/local/cuda or /usr/local/cuda-13.0)
  NVCC                    nvcc binary (its parent directory is put first on PATH for build.sh)
  CXX, CC                 host C++ / C compilers (CXX unset: build.sh's default g++-15 or g++)
  ARCH, ARCHS, SM75       sm_75 by default (ARCHS/SM75 are also exported to build.sh)
  LIB                     1 (default: build libqinkling.so too) or 0 (ink_run only)
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
INK_DIR = REPO / "src" / "models" / "inkling"


def find_cuda_home(dry_run: bool = False) -> Path:
    for cand in (os.environ.get("CUDA_HOME"), "/usr/local/cuda", "/usr/local/cuda-13.0"):
        if cand and ((Path(cand) / "bin" / "nvcc").exists() or (dry_run and Path(cand).exists())):
            return Path(cand)
    if dry_run:
        return Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    raise SystemExit("CUDA toolkit not found: set CUDA_HOME to your CUDA install directory")


def norm_arch_name(arch: str) -> str:
    a = arch.strip()
    if a in ("75", "sm_75"):
        return "sm_75"
    if a in ("86", "sm_86"):
        return "sm_86"
    if a.startswith("sm_"):
        return a
    return "sm_" + a


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Inkling 2 Mini for Turing (sm_75)")
    ap.add_argument("--build-dir", default=os.environ.get("TENGINE_INKLING_BUILD", str(REPO / "build" / "inkling_sm75")),
                    help="out-of-tree build directory (default: <repo>/build/inkling_sm75)")
    ap.add_argument("--arch", default=os.environ.get("ARCH", "sm_75"),
                    help="CUDA arch for the sm_75 build (default sm_75; exported as ARCH and ARCHS)")
    ap.add_argument("--lib", type=int, choices=(0, 1), default=int(os.environ.get("LIB", "1")),
                    help="build libqinkling.so as well (default 1; --lib 0 or LIB=0 builds ink_run only)")
    ap.add_argument("--clean", action="store_true", help="delete the build directory before building")
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"), help="host C compiler for nocore.so (default cc)")
    ap.add_argument("--cxx", default=os.environ.get("CXX", ""), help="host C++ compiler for build.sh CXX (default: build.sh's g++-15 or g++)")
    ap.add_argument("--dry-run", action="store_true", help="print exact commands and env overrides without running any build")
    args = ap.parse_args()

    BDIR = Path(args.build_dir).resolve()
    if BDIR in (Path("/"), REPO, Path.home().resolve()) or str(BDIR).startswith(str((REPO / "src").resolve()) + os.sep):
        raise SystemExit(f"Refusing non-out-of-tree or unsafe build directory: {BDIR}")

    arch = norm_arch_name(args.arch)
    sm_num = arch.split("_", 1)[1]
    expected_cubins = [f".sm_{sm_num}.cubin"]
    is_sm75 = arch == "sm_75"

    CUDA_HOME = find_cuda_home(dry_run=args.dry_run)
    nvcc_env = os.environ.get("NVCC", "")
    nvcc_dir = str(Path(nvcc_env).resolve().parent) if nvcc_env else str(CUDA_HOME / "bin")
    CUOBJDUMP = str(CUDA_HOME / "bin" / "cuobjdump")

    TMPDIR = BDIR / "tmp"
    LOGDIR = BDIR / "logs"
    env = dict(os.environ)
    env["OUT"] = str(BDIR)
    env["ARCH"] = arch
    env["ARCHS"] = arch
    env["SM75"] = "1" if is_sm75 else env.get("SM75", "0")
    env["LIB"] = str(args.lib)
    env["TMPDIR"] = str(TMPDIR)
    env["PATH"] = nvcc_dir + ":" + str(CUDA_HOME / "bin") + ":" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = str(CUDA_HOME / "lib64") + ":" + env.get("LD_LIBRARY_PATH", "")
    if args.cxx:
        env["CXX"] = args.cxx
    env.pop("NVCC", None)  # build.sh resolves plain nvcc from PATH (or cmake/nvcc_repro.sh)

    build_sh = INK_DIR / "build.sh"
    build_cmd = ["bash", str(build_sh)]
    nocore_path = BDIR / "nocore.so"
    nocore_cmd = [args.cc, "-shared", "-fPIC", "-O2", "-o", str(nocore_path), str(REPO / "tools" / "tengine" / "nocore.c")]

    out_bin = BDIR / "ink_run"
    out_so = BDIR / "libqinkling.so"
    artifacts = [out_bin] + ([out_so] if args.lib else [])

    print("[build_inkling_sm75] build dir:", BDIR)
    print(f"[build_inkling_sm75] ARCH={env['ARCH']} ARCHS={env['ARCHS']} SM75={env['SM75']} LIB={env['LIB']} OUT={env['OUT']}")
    print("  env overrides:", {k: env[k] for k in ("ARCH", "ARCHS", "SM75", "LIB", "OUT", "TMPDIR") if k in env}, "CXX=" + (env.get("CXX") or "<build.sh default>"))
    print("  nocore cmd:", " ".join(nocore_cmd))
    print("  build cmd:", " ".join(build_cmd), f"(cwd={REPO})")
    for p in artifacts:
        print(f"  post-check: {CUOBJDUMP} -lelf {p}  (expect archs == {expected_cubins})")
    if out_so in artifacts:
        print(f"  post-check: CUDA_VISIBLE_DEVICES='' ctypes.CDLL({str(out_so)!r})")
    print(f"  post-check: CUDA_VISIBLE_DEVICES='' {out_bin} tp-plan 2  (host-only planner smoke)")

    if args.dry_run:
        print("[dry-run] nothing executed")
        return 0

    if args.clean and BDIR.exists():
        shutil.rmtree(BDIR)
    for d in (BDIR, TMPDIR, LOGDIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. nocore.so (disable process core dumps via PR_SET_DUMPABLE=0 constructor)
    rn = subprocess.run(nocore_cmd, env=env, capture_output=True, text=True, timeout=60)
    if rn.returncode != 0:
        sys.exit(f"nocore.so build failed:\n{rn.stdout}\n{rn.stderr}")
    print(f"[nocore.so] built {nocore_path}", flush=True)

    # 2. Run build.sh with live log tee (writes only under OUT=<BDIR>)
    log_path = LOGDIR / "build_sh.log"
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write("ENV: " + " ".join(f"{k}={env[k]}" for k in ("OUT", "ARCH", "ARCHS", "SM75", "LIB", "TMPDIR") if k in env) + "\n")
        lf.write("CMD: " + " ".join(build_cmd) + "\n\n")
        lf.flush()
        p = subprocess.Popen(build_cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert p.stdout is not None
        for line in p.stdout:
            lf.write(line)
            lf.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = p.wait(timeout=7200)
    print(f"[build.sh] rc={rc} log={log_path}", flush=True)
    if rc != 0:
        sys.exit(f"Inkling build.sh failed (rc={rc}); see {log_path}")

    # 3. Verify embedded cubin architectures (only .sm_75.cubin expected)
    for pth in artifacts:
        if not pth.exists() or pth.stat().st_size == 0:
            sys.exit(f"Expected build artifact missing or empty: {pth}")
        cu = subprocess.run([CUOBJDUMP, "-lelf", str(pth)], capture_output=True, text=True, check=True).stdout
        archs = sorted(set(re.findall(r"\.sm_\d+\.cubin", cu)))
        print(f"{pth.name}: size={pth.stat().st_size} archs={archs}", flush=True)
        assert archs == expected_cubins, f"unexpected cubin archs in {pth}: {archs} (expected {expected_cubins})"

    # 4. Host-only load tests with CUDA_VISIBLE_DEVICES='' (never touches a GPU)
    load_env = {**env, "CUDA_VISIBLE_DEVICES": ""}
    if out_so in artifacts:
        subprocess.run(
            [sys.executable, "-c", f"import ctypes; ctypes.CDLL({str(out_so)!r}); print('ctypes.CDLL OK:', {str(out_so)!r})"],
            check=True, env=load_env, timeout=60,
        )
    tplan = subprocess.run([str(out_bin), "tp-plan", "2"], capture_output=True, text=True, env=load_env, timeout=60)
    if tplan.returncode != 0:
        sys.exit(f"ink_run tp-plan host smoke failed (rc={tplan.returncode}):\n{tplan.stdout}\n{tplan.stderr}")
    print(f"[ink_run tp-plan 2] host-only smoke OK ({len(tplan.stdout)} chars)")

    print("BUILD OK:")
    print(f"  CLI:    {out_bin}")
    if out_so in artifacts:
        print(f"  lib:    {out_so}")
    print(f"  nocore: {nocore_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
