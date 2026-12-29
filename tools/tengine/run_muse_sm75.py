#!/usr/bin/env python3
"""Run Muse Glimmer 30B (glimmer_run CLI) on Turing (sm_75) locally.

No sudo or systemd required. Uses temperature=0 (greedy), prlimit --core=0:0 and optional nocore.so preload.

Examples:
  # DFlash-2 adaptive speculative decode on 1 GPU:
  python3 tools/tengine/run_muse_sm75.py --model /path/to/Muse-Glimmer-INT4 --gpu 1 --drafts 15 --prompt "Hello!"

  # Non-draft on 2 NVLink GPUs:
  python3 tools/tengine/run_muse_sm75.py --model /path/to/Muse-Glimmer-INT4 --gpu 1,2 --drafts 0 --prompt "Explain NVLink."
"""
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description="Run Muse Glimmer on T-Engine sm_75 (local subprocess)")
    ap.add_argument("--model", default=os.environ.get("TENGINE_MUSE_MODEL", ""), help="Muse Glimmer INT4 model directory (or env TENGINE_MUSE_MODEL)")
    ap.add_argument("--drafter", default=os.environ.get("TENGINE_MUSE_DRAFTER", ""), help="optional DFlash-2 assistant dir (defaults to <model>-assistant)")
    ap.add_argument("--bin", default=os.environ.get("TENGINE_MUSE_BIN", str(REPO / "build" / "glimmer_sm75" / "glimmer_run")))
    ap.add_argument("--build-dir", default=os.environ.get("TENGINE_GLIMMER_BUILD", str(REPO / "build" / "glimmer_sm75")))
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES (e.g. '0' or '1,2')")
    ap.add_argument("--devices", default=None, help="engine --devices ordinals (default: 0 for 1 GPU, 0,1 for 2 GPUs)")
    ap.add_argument("--drafts", type=int, default=15, help="max draft depth (0 = non-draft, 15 = adaptive DFlash-2 default)")
    ap.add_argument("--fixed", action="store_true", help="fixed draft depth instead of adaptive")
    ap.add_argument("--gen", type=int, default=128, help="tokens to generate (without --stops it runs fixed length; add --stops for EOS stops)")
    ap.add_argument("--stops", action="store_true", help="stop on EOS token")
    ap.add_argument("--timeout", type=int, default=300, help="timeout in seconds")
    ap.add_argument("--ids", default=None, help="comma- or space-separated token ids")
    ap.add_argument("--ids-file", default=None, help="file containing token ids")
    ap.add_argument("--prompt", default=None, help="user message (wrapped in Muse <|start|>... format)")
    ap.add_argument("--prompt-raw", default=None, help="raw text tokenized directly without chat wrapper")
    ap.add_argument("--log", default=None, help="log file path (default: <build_dir>/last_run.log)")
    args = ap.parse_args()

    if not args.model:
        raise SystemExit("Provide --model or set TENGINE_MUSE_MODEL")
    model_dir = Path(args.model).resolve()
    bin_path = Path(args.bin).resolve()
    if not bin_path.exists():
        raise SystemExit(f"Binary not found: {bin_path} — build first with tools/tengine/build_glimmer_sm75.py")

    bdir = Path(args.build_dir).resolve()
    tmpdir = bdir / "tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log).resolve() if args.log else bdir / "last_run.log"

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
            s = "<|start|>user<|message|>" + args.prompt + "<|eot|><|start|>assistant"
        ids = t.encode(s, add_special_tokens=False).ids
        ids_path.write_text(" ".join(str(x) for x in ids) + "\n")
    else:
        raise SystemExit("Provide --ids, --ids-file, --prompt or --prompt-raw")

    n_prompt = len(ids_path.read_text().strip().split())
    n_vis = len([x for x in args.gpu.split(",") if x.strip()])
    devices = args.devices or ("0" if n_vis <= 1 else "0," + ",".join(str(i) for i in range(1, n_vis)))

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env["TMPDIR"] = str(tmpdir)
    env.pop("LD_PRELOAD", None)
    nocore = bdir / "nocore.so"
    if not nocore.exists():
        default_nc = REPO / "build" / "qwen4_sm75" / "nocore.so"
        if default_nc.exists():
            nocore = default_nc
    if nocore.exists():
        env["LD_PRELOAD"] = str(nocore)
    if args.drafter:
        env["GLIMMER_DRAFTER"] = args.drafter

    inner = []
    if args.timeout > 0:
        inner += ["timeout", "--signal=TERM", "--kill-after=10", str(args.timeout)]
    if Path("/usr/bin/prlimit").exists():
        inner += ["/usr/bin/prlimit", "--core=0:0"]
    inner += [
        str(bin_path), "--model", str(model_dir), "--devices", devices,
        "--ids", str(ids_path), "--gen", str(args.gen), "--drafts", str(args.drafts),
    ]
    if args.fixed:
        inner.append("--fixed")
    if args.stops:
        inner.append("--stops")

    print(f"[run_muse_sm75] prompt_tokens={n_prompt} CUDA_VISIBLE_DEVICES={args.gpu} devices={devices} drafts={args.drafts} gen={args.gen}", flush=True)
    print("$ " + " ".join(shlex.quote(x) for x in inner), flush=True)
    r = subprocess.run(inner, cwd=str(REPO), env=env, capture_output=True, text=True, timeout=args.timeout + 30 if args.timeout > 0 else None)
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    log_path.write_text(txt, encoding="utf-8")

    print(f"[run_muse_sm75] exit_code={r.returncode} log={log_path}")
    for l in (txt.splitlines())[-45:]:
        print(l[:240])
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
