#!/usr/bin/env python3
"""Build T-Engine Qwen4-35B-A3B (flash_run_q35_sm75 CLI and libqflash_q35_sm75.so) for Turing (sm_75).

Self-contained, pure out-of-tree build: uses CMake/Ninja only to extract the project's exact
per-translation-unit compiler flags for sm_75, then compiles the T-Engine object set with
-DQE_SM75_PORT=1 and links the CLI, the OpenAI HTTP shared library (libqflash_q35_sm75.so) and nocore.so.
Only sm_75 cubins are embedded (verified with cuobjdump). The build itself never touches a GPU.

Why a targeted object set instead of `cmake --build` default target?
T-Engine's sm_75 port specializes the Qwen4 engine path (engine.cu + selected qkernels units)
and keeps upstream Ampere+ shared kernels such as the wide prefill attention kernel out of the
sm_75 link set. Guard macros keep upstream sm_86+ code paths unchanged.

Usage:
  python3 tools/tengine/build_qwen4_sm75.py [--clean] [--jobs 4]

Environment overrides:
  TENGINE_QWEN4_BUILD  build directory (default: <repo>/build/qwen4_sm75)
  CUDA_HOME            CUDA toolkit root (auto-detected from /usr/local/cuda or /usr/local/cuda-13.0)
  NVCC, CXX            compiler binaries (default: <CUDA_HOME>/bin/nvcc and g++)
"""
import argparse
import concurrent.futures
import ctypes
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

ENGINE_COMMON_OBJS = [
    "engine.cu.o", "exchange_pp.cpp.o", "kv_seq.cu.o", "load_probe.cu.o",
    "comm.cu.o", "head4r.cu.o", "sample.cu.o", "steer.cu.o", "watchdog.cu.o",
    "load_safetensors.cpp.o", "skinny.cu.o", "gemv_x.cu.o", "dn_chunk.cu.o",
    "gemv.cu.o", "gemm.cu.o", "ops.cu.o",
]


def find_cuda_home() -> Path:
    for cand in (os.environ.get("CUDA_HOME"), "/usr/local/cuda", "/usr/local/cuda-13.0"):
        if cand and (Path(cand) / "bin" / "nvcc").exists():
            return Path(cand)
    raise SystemExit("CUDA toolkit not found: set CUDA_HOME to your CUDA 13 install directory")


def clean_compile_tokens(raw_tokens, src_path: Path, out_obj: Path, extra_flags, is_nvcc: bool):
    src_res = str(src_path.resolve())
    cleaned = []
    i = 0
    while i < len(raw_tokens):
        t = raw_tokens[i]
        if t in ("-MT", "-MF", "-MQ", "-o"):
            i += 2
            continue
        if t in ("-c", "-MD", "-MMD", "-MP"):
            i += 1
            continue
        if not t.startswith("-"):
            cand = Path(t)
            try:
                resolved = str(cand.resolve()) if cand.is_absolute() else str((Path.cwd() / cand).resolve())
            except Exception:
                resolved = ""
            if t.endswith((".cu", ".cpp")) and (resolved == src_res or os.path.realpath(t) == src_res or str(cand) == str(src_path)):
                i += 1
                continue
        cleaned.append(t)
        i += 1

    has_pic = any(("fPIC" in t or "fpic" in t) for t in cleaned)
    extra = list(extra_flags)
    if not has_pic:
        extra += ["-Xcompiler", "-fPIC"] if is_nvcc else ["-fPIC"]
    return cleaned + extra + ["-c", str(src_path), "-o", str(out_obj)]


def main():
    ap = argparse.ArgumentParser(description="Build Qwen4-35B-A3B for Turing (sm_75)")
    ap.add_argument("--clean", action="store_true", help="recompile all objects")
    ap.add_argument("--build-dir", default=os.environ.get("TENGINE_QWEN4_BUILD", str(REPO / "build" / "qwen4_sm75")))
    ap.add_argument("--jobs", type=int, default=4, help="parallel compile jobs (default 4)")
    args = ap.parse_args()

    CUDA_HOME = find_cuda_home()
    NVCC = os.environ.get("NVCC", str(CUDA_HOME / "bin" / "nvcc"))
    CXX = os.environ.get("CXX", "g++")
    CC = os.environ.get("CC", "cc")

    BDIR = Path(args.build_dir).resolve()
    CDIR = BDIR / "cmake"
    ODIR = BDIR / "obj"
    TMPDIR = BDIR / "tmp"
    LOGDIR = BDIR / "logs"
    for d in (BDIR, CDIR, ODIR, TMPDIR, LOGDIR):
        d.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["TMPDIR"] = str(TMPDIR)
    env["PATH"] = f"{CUDA_HOME / 'bin'}:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = f"{CUDA_HOME / 'lib64'}:" + env.get("LD_LIBRARY_PATH", "")

    # 1. CMake configure (flags generation only; Ninja compiles are not run for full targets)
    cmake_cmd = [
        "cmake", "-S", str(REPO), "-B", str(CDIR), "-G", "Ninja",
        f"-DCMAKE_CUDA_COMPILER={NVCC}", f"-DCMAKE_CXX_COMPILER={CXX}",
        "-DCMAKE_CUDA_ARCHITECTURES=75", "-DCMAKE_BUILD_TYPE=Release",
    ]
    print("Running CMake configure...", flush=True)
    r = subprocess.run(cmake_cmd, env=env, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        sys.exit("CMake configure failed:\n" + (r.stdout + r.stderr)[-3000:])

    # Generate build_id headers/files without compiling engine targets
    r = subprocess.run(["ninja", "-C", str(CDIR), "qe_build_id"], env=env, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        print("warning: ninja qe_build_id target step rc=", r.returncode, (r.stdout + r.stderr)[-500:])

    # 2. Index exact compile commands from Ninja (prefer qwen4_obj / qflash_q35 / flash_run_q35 variants)
    ni = subprocess.run(["ninja", "-C", str(CDIR), "-t", "commands"], capture_output=True, text=True, check=True).stdout
    rules = {}  # src_name -> list of (priority, tokens, cwd)
    for ln in ni.splitlines():
        if " -c " not in ln or not ln.strip():
            continue
        try:
            toks = shlex.split(ln)
        except ValueError:
            continue
        srcs = [t for t in toks if t.endswith((".cu", ".cpp"))]
        if not srcs:
            continue
        # Resolve input path relative to CMake build dir
        src_name = os.path.basename(srcs[-1])
        # Skip unrelated test/unit sources that share basename (we match exact expected filenames only)
        cwd = Path(CDIR)
        if ln.startswith("cd ") and " && " in ln:
            first_part = ln.split(" && ", 1)[0]
            cwd_toks = shlex.split(first_part)
            if len(cwd_toks) >= 2 and cwd_toks[0] == "cd":
                cwd = Path(cwd_toks[1])
        # Find compiler position (nvcc / g++ / c++ / clang++)
        comp_idx = None
        is_nv = False
        for i, t in enumerate(toks):
            if t.endswith("nvcc"):
                comp_idx = i
                is_nv = True
                break
            if t.endswith(("g++", "c++", "clang++")) and "nvcc" not in " ".join(toks[:i]):
                comp_idx = i
                break
        if comp_idx is None:
            continue
        body = toks[comp_idx:]
        prio = 10
        if "qwen4_obj.dir" in ln:
            prio = 0
        elif "flash_run_q35.dir" in ln or "qflash_q35.dir" in ln:
            prio = 1
        elif "qkernels.dir" in ln:
            prio = 2
        rules.setdefault(src_name, []).append((prio, body, cwd))

    # Map each needed object file to its source path in the repository
    obj_to_src = {
        "engine.cu.o": REPO / "src/models/qfn/engine.cu",
        "kv_seq.cu.o": REPO / "src/models/qfn/kv_seq.cu",
        "load_probe.cu.o": REPO / "src/models/qfn/load_probe.cu",
        "exchange_pp.cpp.o": REPO / "src/models/qfn/exchange_pp.cpp",
        "main.cpp.o": REPO / "src/models/qfn/main.cpp",
        "capi.cpp.o": REPO / "src/models/qfn/capi.cpp",
        "build_id.cpp.o": REPO / "src/common/build_id.cpp",
        "load_safetensors.cpp.o": REPO / "src/common/load_safetensors.cpp",
    }
    for base in ("skinny", "gemv_x", "dn_chunk", "gemv", "gemm", "ops", "comm", "head4r", "sample", "steer", "watchdog"):
        obj_to_src[f"{base}.cu.o"] = REPO / f"src/common/kernels/{base}.cu"

    needed = sorted(set(ENGINE_COMMON_OBJS + ["main.cpp.o", "capi.cpp.o", "build_id.cpp.o"]))

    jobs = []
    for obj_name in needed:
        src = obj_to_src[obj_name]
        if not src.exists():
            sys.exit(f"Expected source missing: {src}")
        # Match ninja rule whose source token points to the same relative subpath
        rel_sub = str(src.relative_to(REPO))
        candidates = [x for x in rules.get(src.name, []) if rel_sub in " ".join(x[1]) or any(src.name in t and ("models/" + src.parent.name in t or "kernels/" in t or "common/" in t) for t in x[1])]
        if not candidates:
            # Fall back to basename candidates
            candidates = rules.get(src.name, [])
        if not candidates:
            sys.exit(f"No Ninja compile command found for {src.name} (needed by {obj_name})")
        candidates.sort(key=lambda x: x[0])
        prio, body, cwd = candidates[0]
        is_nv = body[0].endswith("nvcc")
        extra = ["-DQE_SM75_PORT=1"]
        if is_nv:
            extra += ["-Xcompiler", "-ffunction-sections,-fdata-sections"]
        else:
            extra += ["-ffunction-sections", "-fdata-sections"]
        if obj_name in ("main.cpp.o", "capi.cpp.o", "build_id.cpp.o") and "-DQE_Q35=1" not in body:
            extra.append("-DQE_Q35=1")
        if src.suffix == ".cu" and "-DQE_Q35=1" not in body and "models/qfn/" in rel_sub:
            extra.append("-DQE_Q35=1")
        cmd = clean_compile_tokens(body, src, ODIR / obj_name, extra, is_nv)
        # Ensure nvcc command has explicit sm_75 target even if template carries compute_75 PTX pair
        jobs.append((obj_name, cmd, cwd))

    def run_job(item):
        obj_name, cmd, cwd = item
        outp = ODIR / obj_name
        if not args.clean and outp.exists() and outp.stat().st_size > 1024:
            return (obj_name, 0, 0.0, True)
        if outp.exists():
            outp.unlink()
        t0 = time.time()
        r = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=900)
        dt = time.time() - t0
        (LOGDIR / f"{obj_name}.log").write_text("CMD: " + " ".join(cmd) + "\n\nSTDOUT:\n" + r.stdout + "\nSTDERR:\n" + r.stderr)
        return (obj_name, r.returncode, dt, False)

    print(f"Compiling {len(jobs)} translation units for sm_75 ({args.jobs} parallel jobs)...", flush=True)
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            name, rc, dt, skipped = fut.result()
            results[name] = rc
            if skipped:
                print(f"  [{name}] skip (cached object)", flush=True)
            else:
                print(f"  [{name}] rc={rc} ({dt:.1f}s)", flush=True)

    fails = [k for k, rc in results.items() if rc != 0]
    if fails:
        for f in fails[:3]:
            log = (LOGDIR / f"{f}.log").read_text(errors="replace")
            print(f"--- {f} log tail ---\n" + log[-2500:], flush=True)
        sys.exit(f"Qwen4 sm_75 compile failed in: {fails}")

    # Link CLI and shared library
    eng_objs = [str(ODIR / n) for n in ENGINE_COMMON_OBJS] + [str(ODIR / "build_id.cpp.o")]
    cli_objs = [str(ODIR / "main.cpp.o")] + eng_objs
    so_objs = eng_objs + [str(ODIR / "capi.cpp.o")]

    out_bin = BDIR / "flash_run_q35_sm75"
    out_so = BDIR / "libqflash_q35_sm75.so"
    link_common = [
        "-L" + str(CUDA_HOME / "lib64"), "-L/usr/lib/x86_64-linux-gnu",
        "-lcudart", "-lcuda", "-lcudart_static", "-lcudadevrt", "-lrt", "-lpthread", "-ldl",
        "-Xlinker", "--gc-sections",
    ]
    lrun = [NVCC, "-arch=sm_75", "-std=c++20", "-O3"] + cli_objs + ["-o", str(out_bin)] + link_common
    r = subprocess.run(lrun, cwd=str(CDIR), env=env, capture_output=True, text=True, timeout=240)
    print(f"[link CLI] rc={r.returncode}", flush=True)
    if r.returncode != 0:
        sys.exit("CLI link failed:\n" + r.stderr[-3000:])

    ver = BDIR / "qflash_q35.map"
    ver.write_text("{\n  global: qe_*;\n  local: *;\n};\n")
    lso = [NVCC, "-arch=sm_75", "-std=c++20", "-O3", "-shared", "-Xcompiler", "-fPIC"] + so_objs + [
        "-o", str(out_so),
    ] + link_common + ["-Xlinker", f"--version-script={ver}", "-Xlinker", "--no-undefined"]
    r = subprocess.run(lso, cwd=str(CDIR), env=env, capture_output=True, text=True, timeout=240)
    print(f"[link .so] rc={r.returncode}", flush=True)
    if r.returncode != 0:
        sys.exit("Shared library link failed:\n" + r.stderr[-3000:])

    nocore = BDIR / "nocore.so"
    subprocess.run([CC, "-shared", "-fPIC", "-O2", "-o", str(nocore), str(REPO / "tools" / "tengine" / "nocore.c")], check=True, timeout=30)

    for p in (out_bin, out_so):
        cu = subprocess.run([str(CUDA_HOME / "bin" / "cuobjdump"), "-lelf", str(p)], capture_output=True, text=True).stdout
        archs = sorted(set(re.findall(r"\.sm_\d+\.cubin", cu)))
        print(f"{p.name}: size={p.stat().st_size} archs={archs}", flush=True)
        assert archs == [".sm_75.cubin"], f"unexpected cubin archs in {p}: {archs}"

    subprocess.run(["python3", "-c", f"import ctypes; ctypes.CDLL({str(out_so)!r}); print('ctypes.CDLL OK')"],
                   check=True, env={**env, "CUDA_VISIBLE_DEVICES": ""})
    print("BUILD OK:")
    print(f"  CLI: {out_bin}")
    print(f"  lib: {out_so}")
    print(f"  nocore: {nocore}")


if __name__ == "__main__":
    main()
