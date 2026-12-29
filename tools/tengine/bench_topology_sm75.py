#!/usr/bin/env python3
"""Topology & cross-implementation benchmark tool for T-Engine on NVIDIA Turing (sm_75).

Measures how GPU interconnect topology (NVLink pair vs PCIe-only pair vs all 3 cards vs hybrid PP/TP) affects
throughput and greedy exactness on Qwen4-35B-A3B (MoE, ~3B active) and/or Muse Glimmer 30B (DENSE, ~30B active).

Designed for Turing multi-GPU rigs such as 3x RTX 2080 Ti 22 GB where NVLink only bridges a pair (e.g. GPU1<->GPU2)
while a third card (GPU0) sits on a separate PCIe root complex without P2P (host-staged exchange).

No sudo or systemd required: runs subprocesses in their own session with core dumps disabled and enforces timeouts.
Results are appended incrementally to a JSON file so partial runs are never lost.

Examples (Qwen4, canonical non-draft + DFlash2 protocol, 5 NVLink/PCIe/hybrid topologies):
  export TENGINE_QWEN4_MODEL=/path/to/Qwen4-35B-A3B-KF4-DenseINT8-QEngine
  export TENGINE_QWEN4_BIN=/path/to/flash_run_q35_sm75
  python3 tools/tengine/bench_topology_sm75.py --suite qwen4 --out ./topo_out

Muse topologies (NVLink pair, PCIe-only pair, all 3 cards, and QE_P2P=0 host-staging on the NVLink cards):
  export TENGINE_MUSE_MODEL=/path/to/Muse-Glimmer-1.5-30B-INT4
  export TENGINE_MUSE_DRAFTER=/path/to/Muse-Glimmer-1.5-30B-INT4-assistant
  export TENGINE_MUSE_BIN=/path/to/glimmer_run
  python3 tools/tengine/bench_topology_sm75.py --suite muse --out ./topo_out

Inspect planned commands without running anything:
  python3 tools/tengine/bench_topology_sm75.py --suite all --dry-run
"""
import argparse
import json
import os
import re
import resource
import signal
import statistics
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

QWEN_PROMPTS = [['hu_moe', 'Magyarázd el magyarul, két rövid bekezdésben, érthetően, mi az a Mixture-of-Experts (MoE) modellarchitektúra és miért hatékonyabb akkor, ha tokenenként csak néhány expert aktív.', True], ['hu_math', 'Egy kerékpáros 120 km-t tesz meg három nap alatt. Az első napon megtette az út 35%-át, a második napon 12 km-rel többet, mint az elsőn. Hány kilométert tett meg a harmadik napon? Kérlek, vezess le minden lépést.', True], ['code_py', 'Írj egy Python függvényt `is_balanced(s: str) -> bool` néven, amely ellenőrzi egy stringben a `()`, `[]` és `{}` zárójelek helyes párosítását és egymásba ágyazását, és adj mellé 3 pytest tesztesetet.', True], ['hu_nothink', 'Írj egy hangulatos, irodalmi stílusú magyar rövidkezdő szakaszt (kb. 150-200 szó) egy régi dunai kikötő város reggeléről, amelyben a kávéházi illat és a Duna ködje keveredik.', False], ['en_logic', 'A bat and ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Then explain why most people get this wrong.', True]]

QWEN_TOPOLOGIES = [
    {"key": "NVLINK_1,2", "vis": "1,2", "dev": "0,1", "env": {"FLASH_PAR": "tp"},
     "desc": "NVLink pair GPU1+GPU2 (TP)"},
    {"key": "PCIE_0,1", "vis": "0,1", "dev": "0,1", "env": {"FLASH_PAR": "tp"},
     "desc": "NVLink-less PCIe-only pair GPU0+GPU1 (host-staged TP)"},
    {"key": "ALL3_TP_0,1,2", "vis": "0,1,2", "dev": "0,1,2", "env": {"FLASH_PAR": "tp"},
     "desc": "All 3 cards 0,1,2 plain TP (GPU0 via PCIe, GPU1<->GPU2 NVLink)"},
    {"key": "HYBRID_PP_PF_NVPAIR", "vis": "1,2,0", "dev": "0,1,2",
     "env": {"FLASH_PAR": "pp_prefill", "FLASH_PP_TP": "2"},
     "desc": "CUDA_VISIBLE_DEVICES=1,2,0 + pp_prefill FLASH_PP_TP=2: decode TP on physical GPU1+GPU2 (NVLink), prefill pipeline across all 3"},
    {"key": "HYBRID_PPTP_MAP", "vis": "1,2,0", "dev": "0,1,2",
     "env": {"FLASH_PAR": "pptp", "FLASH_PP_MAP": "0,1|2"},
     "desc": "CUDA_VISIBLE_DEVICES=1,2,0 + pptp MAP=0,1|2: stage0 NVLink TP group (GPU1,GPU2), stage1 PCIe card (GPU0)"},
]

MUSE_TOPOLOGIES = [
    {"key": "NVLINK_1,2", "vis": "1,2", "dev": "0,1", "env": {},
     "desc": "2 NVLink cards GPU1+GPU2, P2P on"},
    {"key": "PCIE_0,1", "vis": "0,1", "dev": "0,1", "env": {},
     "desc": "2 PCIe-only cards GPU0+GPU1 (host pinned exchange)"},
    {"key": "ALL3_0,1,2", "vis": "0,1,2", "dev": "0,1,2", "env": {},
     "desc": "All 3 cards 0,1,2 (not all-pairs P2P -> 3-card host-staged exchange)"},
    {"key": "NVLINK_1,2_P2POFF", "vis": "1,2", "dev": "0,1", "env": {"QE_P2P": "0"},
     "desc": "Same 2 NVLink cards with QE_P2P=0 (forces host-staged exchange on identical GPUs)"},
]

READY_RE = re.compile(r"ready after ([0-9.]+) s, (\d+) tokens")
SUMMARY_RE = re.compile(
    r"(\d+) tokens in (\d+) steps, ([0-9.]+) per step of ([0-9.]+) rows; "
    r"([0-9.]+) tok/s; drafting ([0-9.]+) ms, verifying ([0-9.]+) ms per step"
)


def disable_core_and_setsid():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.setsid()


def gpu_mem_mib():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.split()
        return [int(x) for x in out if x.strip().lstrip("-").isdigit()]
    except Exception:
        return []


def wait_gpu_idle(check_swap_url=None, max_wait_s=1800):
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        mem = gpu_mem_mib()
        ok = (not mem) or max(mem) <= 50
        if check_swap_url:
            try:
                import urllib.request
                with urllib.request.urlopen(check_swap_url.rstrip("/") + "/running", timeout=5) as r:
                    body = r.read().decode().strip()
                ok = ok and (body == '{"running":[]}')
            except Exception:
                pass
        if ok:
            return True
        time.sleep(5)
    return False


def run_proc(argv, env, log_path, tmo):
    env = dict(env)
    nocore = env.pop("NOCORE_SO", "")
    if nocore and Path(nocore).exists():
        env["LD_PRELOAD"] = (nocore + ":" + env["LD_PRELOAD"]) if env.get("LD_PRELOAD") else nocore
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "w") as f:
        p = subprocess.Popen(argv, env=env, stdout=f, stderr=subprocess.STDOUT, preexec_fn=disable_core_and_setsid)
        try:
            p.wait(timeout=tmo)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            time.sleep(3)
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            p.wait()
            rc = -9
    wall = time.time() - t0
    return rc, wall, log_path.read_text(errors="replace")


def parse_qwen(txt):
    m_mtp = re.search(r"MTP k=\d+ \(device loop\): (\d+) steps, ([\d.]+) tokens/step, ([\d.]+) tok/s", txt)
    m_step = re.search(r"decode step .*? median ([\d.]+) ms, mean ([\d.]+), p10 ([\d.]+), p90 ([\d.]+), min ([\d.]+) ms", txt)
    m_pref = re.search(r"prompt (\d+) tokens in ([\d.]+) s", txt)
    m_gen = re.search(r"^generated: (.+)$", txt, re.M)
    gen_ids = [int(x) for x in re.findall(r"-?\d+", m_gen.group(1))] if m_gen else None
    med = float(m_step.group(1)) if m_step else None
    pf_tps = (int(m_pref.group(1)) / float(m_pref.group(2))) if m_pref and float(m_pref.group(2)) > 0 else None
    return {
        "tps_loop": float(m_mtp.group(3)) if m_mtp else None,
        "tokens_step": float(m_mtp.group(2)) if m_mtp else None,
        "nd_tps": round(1000.0 / med, 2) if med else None,
        "step_ms_stats": [float(x) for x in m_step.groups()] if m_step else None,
        "prompt_n": int(m_pref.group(1)) if m_pref else None,
        "prefill_tps": round(pf_tps, 1) if pf_tps else None,
        "gen_ids": gen_ids,
    }


def parse_muse(txt):
    lines = txt.splitlines()
    toks = None
    idx = next((i for i, ln in enumerate(lines) if ln.startswith("ready after")), None)
    if idx is not None:
        for ln in lines[idx + 1:idx + 6]:
            s = ln.strip()
            if s and all(w.lstrip("-").isdigit() for w in s.split()):
                toks = [int(w) for w in s.split()]
                break
    ms = SUMMARY_RE.findall(txt)
    if not ms:
        return {"tps": None, "token_ids": toks}
    t = ms[-1]
    return {"tps": float(t[4]), "per_step": float(t[2]), "draft_ms": float(t[5]), "verify_ms": float(t[6]), "token_ids": toks}


def tokenize_qwen_prompts(model_dir, tokenizer_python):
    code = (
        "import json,sys" + chr(10)
        + "from tokenizers import Tokenizer" + chr(10)
        + "t = Tokenizer.from_file(sys.argv[1])" + chr(10)
        + "P = json.loads(sys.argv[2])" + chr(10)
        + "out = {}" + chr(10)
        + "nl = chr(10)" + chr(10)
        + "for name, text, think in P:" + chr(10)
        + "    s = '<|im_start|>user' + nl + text + '<|im_end|>' + nl + '<|im_start|>assistant' + nl" + chr(10)
        + "    if not think:" + chr(10)
        + "        s += '<think>' + nl + nl + '</think>' + nl + nl" + chr(10)
        + "    out[name] = t.encode(s, add_special_tokens=False).ids" + chr(10)
        + "print(json.dumps(out))" + chr(10)
    )
    r = subprocess.run(
        [tokenizer_python, "-c", code, str(Path(model_dir) / "tokenizer.json"), json.dumps(QWEN_PROMPTS)],
        capture_output=True, text=True, timeout=90, check=True,
    )
    return json.loads(r.stdout)


def median(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.median(vals), 2) if vals else None


def main():
    ap = argparse.ArgumentParser(description="Topology benchmark tool for T-Engine on Turing (sm_75)")
    ap.add_argument("--suite", choices=("all", "qwen4", "muse"), default="all")
    ap.add_argument("--out", default="./tengine_topology_bench", help="Output directory for logs and JSON")
    ap.add_argument("--profile", choices=("canonical", "exactness"), default="canonical",
                   help="canonical = published speed flags (non-draft PFB=0; k=4 PFB=1, MOE_DN_FX default off); "
                        "exactness = adds FLASH_MOE_DN_FX=1 for k=0 vs k=4 batch-invariant equality tests")
    ap.add_argument("--qwen4-model", default=os.environ.get("TENGINE_QWEN4_MODEL", ""))
    ap.add_argument("--qwen4-bin", default=os.environ.get("TENGINE_QWEN4_BIN", str(REPO / "build" / "qwen4_sm75" / "flash_run_q35_sm75")))
    ap.add_argument("--qwen4-build", default=os.environ.get("TENGINE_QWEN4_BUILD", str(REPO / "build" / "qwen4_sm75")))
    ap.add_argument("--muse-model", default=os.environ.get("TENGINE_MUSE_MODEL", ""))
    ap.add_argument("--muse-drafter", default=os.environ.get("TENGINE_MUSE_DRAFTER", ""))
    ap.add_argument("--muse-bin", default=os.environ.get("TENGINE_MUSE_BIN", str(REPO / "build" / "glimmer_sm75" / "glimmer_run")))
    ap.add_argument("--muse-build", default=os.environ.get("TENGINE_GLIMMER_BUILD", str(REPO / "build" / "glimmer_sm75")))
    ap.add_argument("--ids-dir", default=None, help="Directory containing pre-tokenized <name>.ids files (comma or whitespace separated)")
    ap.add_argument("--tokenizer-python", default="python3", help="Python interpreter with 'tokenizers' installed (when --ids-dir is not used)")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--nruns-k0", type=int, default=2, help="Measured runs per non-draft prompt (median; 1 warmup per topology first)")
    ap.add_argument("--nruns-k4", type=int, default=2, help="Measured runs per DFlash2 prompt")
    ap.add_argument("--llama-swap-url", default=None, help="Optional llama-swap base URL (e.g. http://127.0.0.1:8090) to wait for idle before each run")
    ap.add_argument("--nocore-so", default=None, help="Path to nocore.so (defaults to <build-dir>/nocore.so if present)")
    ap.add_argument("--dry-run", action="store_true", help="Print planned runs and exit without executing")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    log_dir = out_dir / "logs"
    ids_dir = Path(args.ids_dir).resolve() if args.ids_dir else (out_dir / "ids")
    out_dir.mkdir(parents=True, exist_ok=True)
    ids_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"

    res = {"meta": {"started_cet": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "profile": args.profile, "ctx": args.ctx, "gen": args.gen},
           "qwen4": {}, "muse": {}, "exactness": {}}
    if results_path.exists() and not args.dry_run:
        try:
            res.update(json.loads(results_path.read_text()))
        except Exception:
            pass

    def save():
        if args.dry_run:
            return
        tmp = results_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
        os.replace(tmp, results_path)

    def base_env(vis, build_dir, extra, extra_ld, default_nocore):
        e = dict(os.environ)
        e.update({"CUDA_VISIBLE_DEVICES": vis, "TMPDIR": str(out_dir / "tmp"), "XDG_CACHE_HOME": str(out_dir / "cache")})
        Path(e["TMPDIR"]).mkdir(parents=True, exist_ok=True)
        Path(e["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
        ld = str(build_dir)
        if e.get("LD_LIBRARY_PATH"):
            ld += ":" + e["LD_LIBRARY_PATH"]
        e["LD_LIBRARY_PATH"] = ld
        e.update(extra or {})
        e["NOCORE_SO"] = args.nocore_so or str(default_nocore)
        return e

    # QWEN4 SUITE
    if args.suite in ("all", "qwen4"):
        qmodel = args.qwen4_model or "/path/to/Qwen4-KF4"
        if not args.dry_run and not Path(args.qwen4_bin).exists():
            raise SystemExit(f"Qwen4 binary not found: {args.qwen4_bin} (set --qwen4-bin or TENGINE_QWEN4_BIN)")
        if args.ids_dir:
            q_paths = {}
            for pn, _, _ in QWEN_PROMPTS:
                p = ids_dir / f"{pn}.ids"
                if not p.exists():
                    raise SystemExit(f"--ids-dir missing {p}")
                q_paths[pn] = str(p)
        elif not args.dry_run:
            ids_map = tokenize_qwen_prompts(qmodel, args.tokenizer_python)
            q_paths = {}
            for pn, ids in ids_map.items():
                p = ids_dir / f"{pn}.ids"
                p.write_text(",".join(map(str, ids)))
                q_paths[pn] = str(p)
        else:
            q_paths = {pn: str(ids_dir / f"{pn}.ids") for pn, _, _ in QWEN_PROMPTS}

        for topo in QWEN_TOPOLOGIES:
            tname = topo["key"]
            res["qwen4"].setdefault(tname, {"desc": topo["desc"], "runs": {}, "summary": {}})
            for k, plist, nruns in ((0, ("hu_moe", "hu_math", "hu_nothink"), args.nruns_k0),
                                    (4, ("code_py", "hu_math", "hu_moe", "hu_nothink"), args.nruns_k4)):
                pfb = "1" if k == 4 else ("0" if args.profile == "canonical" else "1")
                topo_env = {"FLASH_PFB": pfb, "FLASH_DN_CHUNK": "0", "QE_SM75_W4M1": "1", "FLASH_PAR": "tp"}
                if args.profile == "exactness":
                    topo_env["FLASH_MOE_DN_FX"] = "1"
                topo_env.update(topo["env"])

                def launch(label, pn, gen):
                    argv = [args.qwen4_bin, "--model", qmodel, "--dev", topo["dev"], "--ctx", str(args.ctx),
                            "--gen", str(gen), "--k", str(k), "--ids", "@" + q_paths[pn]]
                    e = base_env(topo["vis"], args.qwen4_build, topo_env, None, Path(args.qwen4_build) / "nocore.so")
                    logp = log_dir / f"q_{tname}_{label}.log"
                    if args.dry_run:
                        print(f"[Qwen4 {tname}] CUDA_VISIBLE_DEVICES={topo['vis']} " +
                              " ".join(f"{kk}={vv}" for kk, vv in topo_env.items()) + "  " +
                              " ".join(str(a) for a in argv))
                        return {"rc": 0, "wall_s": 0.0, **{x: None for x in ("tps_loop", "tokens_step", "nd_tps", "step_ms_stats", "prompt_n", "prefill_tps", "gen_ids")}}
                    if not wait_gpu_idle(args.llama_swap_url):
                        raise RuntimeError(f"GPUs not idle before {label}")
                    rc, wall, txt = run_proc(argv, e, logp, 240)
                    return {"rc": rc, "wall_s": round(wall, 2), **parse_qwen(txt)}

                launch(f"warm_k{k}", "code_py", 64)
                metric = "nd_tps" if k == 0 else "tps_loop"
                per_p = {}
                for pn in plist:
                    runs = []
                    for ri in range(nruns):
                        r = launch(f"k{k}_{pn}_r{ri}", pn, args.gen)
                        res["qwen4"][tname]["runs"][f"k{k}_{pn}_r{ri}"] = r
                        runs.append(r.get(metric))
                        save()
                    per_p[pn] = median(runs)
                res["qwen4"][tname]["summary"][f"k{k}_per_prompt_{metric}"] = per_p
                res["qwen4"][tname]["summary"][f"k{k}_median_{metric}"] = median(list(per_p.values()))
                save()

    # MUSE SUITE
    if args.suite in ("all", "muse"):
        mmodel = args.muse_model or "/path/to/Muse-INT4"
        mdrafter = args.muse_drafter or (mmodel + "-assistant")
        m_prompts = ("code_py", "hu_math", "hu_nothink")
        m_ids = {pn: str(ids_dir / f"muse_{pn}.ids") for pn in m_prompts}
        if not args.dry_run and not args.ids_dir:
            # Tokenize via simple assistant format compatible with Muse tokenizer.json (or pass pre-tokenized --ids-dir recommended)
            code = (
                "import json,sys" + chr(10)
                + "from tokenizers import Tokenizer" + chr(10)
                + "t = Tokenizer.from_file(sys.argv[1])" + chr(10)
                + "P = {'code_py':'Write a Python function is_balanced(s: str) -> bool with examples.',"
                  "'hu_math':'Bike rider math prompt', 'hu_nothink':'Danube morning port description'}" + chr(10)
                + "out = {k: t.encode(v, add_special_tokens=False).ids for k, v in P.items()}" + chr(10)
                + "print(json.dumps(out))" + chr(10)
            )
            r = subprocess.run([args.tokenizer_python, "-c", code, str(Path(mmodel) / "tokenizer.json")],
                               capture_output=True, text=True, timeout=90, check=True)
            imap = json.loads(r.stdout)
            for pn, ids in imap.items():
                p = ids_dir / f"muse_{pn}.ids"
                p.write_text(" ".join(str(x) for x in ids))
        for topo in MUSE_TOPOLOGIES:
            tname = topo["key"]
            res["muse"].setdefault(tname, {"desc": topo["desc"], "runs": {}, "summary": {}})
            for mode, dr in (("d0", "0"), ("d15", "15")):
                for pn in m_prompts:
                    vals = []
                    for ri in range(args.nruns_k4):
                        label = f"{mode}_{pn}_r{ri}"
                        argv = [args.muse_bin, "--model", mmodel, "--drafter", mdrafter, "--devices", topo["dev"],
                                "--ids", m_ids[pn], "--drafts", dr, "--gen", str(args.gen)]
                        e = base_env(topo["vis"], args.muse_build, topo["env"], None, Path(args.muse_build) / "nocore.so")
                        logp = log_dir / f"m_{tname}_{label}.log"
                        if args.dry_run:
                            print(f"[Muse {tname}] CUDA_VISIBLE_DEVICES={topo['vis']} " +
                                  " ".join(f"{kk}={vv}" for kk, vv in topo["env"].items()) + "  " +
                                  " ".join(str(a) for a in argv))
                            continue
                        if not wait_gpu_idle(args.llama_swap_url):
                            raise RuntimeError(f"GPUs not idle before {label}")
                        rc, wall, txt = run_proc(argv, e, logp, 240)
                        p = parse_muse(txt)
                        res["muse"][tname]["runs"][label] = {"rc": rc, "wall_s": round(wall, 2), **p}
                        vals.append(p.get("tps"))
                        save()
                    if not args.dry_run:
                        res["muse"][tname]["summary"][f"{mode}_tps_median"] = median(vals)
                        save()

    res["meta"]["finished_cet"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    save()
    if not args.dry_run:
        print(f"Topology benchmark finished. Results: {results_path}")


if __name__ == "__main__":
    main()
