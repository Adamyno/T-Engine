#!/usr/bin/env python3
"""Run Qwen4-35B-A3B (flash_run_q35_sm75) on Turing (sm_75) locally.

No sudo or systemd required. Runs the CLI binary with prlimit --core=0:0 and (if present)
LD_PRELOAD=nocore.so to prevent pipe-style coredump handlers from dumping GPU processes.

Examples:
  # DFlash2 speculative (k=4), default 1 visible GPU:
  python3 tools/tengine/run_qwen4_sm75.py --model /path/to/Qwen4-KF4 --gpu 1 --prompt "Write a Python LRU cache."

  # Non-draft (k=0) on 2 NVLink GPUs:
  python3 tools/tengine/run_qwen4_sm75.py --model /path/to/Qwen4-KF4 --gpu 1,2 --k 0 --gen 256 --prompt "Explain NVLink."
"""
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description="Run Qwen4 on T-Engine sm_75 (local subprocess)")
    ap.add_argument("--model", default=os.environ.get("TENGINE_QWEN4_MODEL", ""), help="QEngine Qwen4 model directory (or env TENGINE_QWEN4_MODEL)")
    ap.add_argument("--bin", default=os.environ.get("TENGINE_QWEN4_BIN", str(REPO / "build" / "qwen4_sm75" / "flash_run_q35_sm75")))
    ap.add_argument("--build-dir", default=os.environ.get("TENGINE_QWEN4_BUILD", str(REPO / "build" / "qwen4_sm75")))
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES (e.g. '0' or '1,2')")
    ap.add_argument("--dev", default=None, help="engine --dev ordinals (default: 0 for 1 GPU, 0,1 for 2 GPUs)")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--k", type=int, default=4, help="DFlash2 draft depth (0 = non-draft)")
    ap.add_argument("--timeout", type=int, default=600, help="inner timeout in seconds")
    ap.add_argument("--ids", default=None, help="comma-separated token ids")
    ap.add_argument("--ids-file", default=None, help="file containing token ids")
    ap.add_argument("--prompt", default=None, help="user text (wrapped in ChatML user/assistant tags, thinking closed by default)")
    ap.add_argument("--prompt-raw", default=None, help="raw text tokenized directly without chat wrapper")
    ap.add_argument("--think", action="store_true", help="leave thinking block open for prompt")
    ap.add_argument("--env", action="append", default=[], help="extra env KEY=VAL (repeatable)")
    ap.add_argument("--log", default=None, help="log output file (default: <build_dir>/last_run.log)")
    args = ap.parse_args()

    if not args.model:
        raise SystemExit("Provide --model or set TENGINE_QWEN4_MODEL")
    model_dir = Path(args.model).resolve()
    bin_path = Path(args.bin).resolve()
    if not bin_path.exists():
        raise SystemExit(f"Binary not found: {bin_path} — build first with tools/tengine/build_qwen4_sm75.py")

    bdir = Path(args.build_dir).resolve()
    tmpdir = bdir / "tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    import time as _time
    default_log = bdir / f"run_{_time.strftime('%Y%m%d-%H%M%S')}.log"
    log_path = Path(args.log).resolve() if args.log else default_log

    ids_path = bdir / "last_prompt.ids"
    if args.ids_file:
        ids_path.write_text(Path(args.ids_file).read_text().strip() + "\n")
    elif args.ids:
        ids_path.write_text(args.ids.strip() + "\n")
    elif args.prompt is not None or args.prompt_raw is not None:
        tok = model_dir / "tokenizer.json"
        if not tok.exists():
            raise SystemExit(f"tokenizer.json not found in {model_dir} — pass --ids instead")
        try:
            from tokenizers import Tokenizer
        except ImportError:
            raise SystemExit("Python package 'tokenizers' is required for --prompt (pip install tokenizers==0.22.2), or pass --ids")
        t = Tokenizer.from_file(str(tok))
        if args.prompt_raw is not None:
            s = args.prompt_raw
        else:
            s = "<|im_start|>user\n" + args.prompt + "<|im_end|>\n<|im_start|>assistant\n"
            if not args.think:
                s += "<think>\n\n</think>\n"
        ids = t.encode(s, add_special_tokens=False).ids
        ids_path.write_text(",".join(str(x) for x in ids) + "\n")
    else:
        raise SystemExit("Provide --ids, --ids-file, --prompt or --prompt-raw")

    n_prompt = len([x for x in ids_path.read_text().strip().split(",") if x.strip()])
    n_vis = len([x for x in args.gpu.split(",") if x.strip()])
    dev = args.dev or ("0" if n_vis <= 1 else "0," + ",".join(str(i) for i in range(1, n_vis)))

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env["TMPDIR"] = str(tmpdir)
    env.setdefault("FLASH_PFB", "1")
    env.setdefault("FLASH_DN_CHUNK", "0")
    env.setdefault("QE_SM75_W4M1", "1")
    # Keep non-draft host loop off pinned busy cores unless user asks; run unpinned by default.
    env.pop("LD_PRELOAD", None)
    nocore = bdir / "nocore.so"
    if nocore.exists():
        env["LD_PRELOAD"] = str(nocore)

    for kv in args.env:
        if "=" not in kv:
            raise SystemExit(f"Invalid --env (expected KEY=VAL): {kv}")
        k, v = kv.split("=", 1)
        env[k] = v

    prlimit = ["/usr/bin/prlimit", "--core=0:0"] if Path("/usr/bin/prlimit").exists() else []
    timeout_cmd = ["timeout", "--signal=TERM", "--kill-after=10", str(args.timeout)] if args.timeout > 0 else []
    inner = timeout_cmd + prlimit + [
        str(bin_path), "--model", str(model_dir), "--dev", dev,
        "--ctx", str(args.ctx), "--gen", str(args.gen), "--k", str(args.k),
        "--ids", f"@{ids_path}",
    ]

    print(f"[run_qwen4_sm75] prompt_tokens={n_prompt} CUDA_VISIBLE_DEVICES={args.gpu} dev={dev} k={args.k} gen={args.gen}", flush=True)
    print("$ " + " ".join(shlex.quote(x) for x in inner), flush=True)
    with open(log_path, "w", encoding="utf-8") as f:
        r = subprocess.run(inner, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=args.timeout + 30 if args.timeout > 0 else None)
        f.write(r.stdout or "")
        f.flush()

    txt = r.stdout or ""
    lines = txt.splitlines()
    print(f"[run_qwen4_sm75] exit_code={r.returncode} log={log_path}")
    keys = ("loaded", "allocated", "prefill", "decode", "DFlash", "MTP", "tok/s", "GPU step time", "wall", "top5", "generated:", "prompt ", "error", "Error")
    hits = [l for l in lines if any(k in l for k in keys)]
    for l in hits[-35:]:
        print(l[:240])
    # Decode generated tokens into readable text when possible
    gen_ids = []
    for l in lines:
        if l.startswith("generated:"):
            gen_ids = [int(x) for x in l.split()[1:] if x.lstrip("-").isdigit()]
    if gen_ids:
        try:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
            print("--- generated text ---")
            print(tok.decode(gen_ids, skip_special_tokens=True))
        except Exception as ex:
            print(f"(token decode skipped: {ex})")
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
