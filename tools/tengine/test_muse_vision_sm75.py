#!/usr/bin/env python3
"""Smoke-test a T-Engine Muse vision HTTP server (--vision 1) with synthetic or custom images.

No GPU access needed by this script itself — it is an HTTP client for a running server.

Usage (start server first, e.g. VISION=1 ./tools/tengine/start_muse_http_sm75.sh 18097):
  # Generate 3 synthetic test images and check expected answers:
  python3 tools/tengine/test_muse_vision_sm75.py --synthetic-dir /tmp/muse_vis

  # Test your own image with your own question:
  python3 tools/tengine/test_muse_vision_sm75.py --image photo.jpg --prompt "Describe this image."

Environment: Python 3 with Pillow (`pip install Pillow`).
"""
import argparse
import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def make_synthetic(d: Path):
    from PIL import Image, ImageDraw, ImageFont
    d.mkdir(parents=True, exist_ok=True)

    im1 = Image.new("RGB", (640, 360), "white")
    dr1 = ImageDraw.Draw(im1)
    dr1.rectangle([60, 100, 240, 280], fill=(220, 30, 30), outline="black", width=3)
    dr1.ellipse([380, 110, 560, 290], fill=(30, 90, 220), outline="black", width=3)
    p1 = d / "shapes_red_square_blue_circle.png"
    im1.save(p1)

    im2 = Image.new("RGB", (720, 460), "white")
    dr2 = ImageDraw.Draw(im2)
    dr2.line([(80, 380), (660, 380)], fill="black", width=3)
    dr2.line([(80, 40), (80, 380)], fill="black", width=3)
    for x, val, name, col in [(140, 2, "green", (40, 180, 60)), (320, 5, "yellow", (235, 205, 30)), (500, 3, "purple", (150, 60, 180))]:
        h = val * 55
        dr2.rectangle([x, 380 - h, x + 100, 380], fill=col, outline="black", width=2)
        dr2.text((x + 35, 400), name, fill="black")
    p2 = d / "bar_chart_2_5_3.png"
    im2.save(p2)

    im3 = Image.new("RGB", (640, 360), (240, 240, 240))
    dr3 = ImageDraw.Draw(im3)
    font = None
    for fp in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"):
        if Path(fp).exists():
            font = ImageFont.truetype(fp, 180)
            break
    dr3.text((200, 70), "42", fill="black", font=font or ImageFont.load_default())
    p3 = d / "text_42.png"
    im3.save(p3)

    return [
        {"id": "shapes", "path": str(p1), "prompt": "What shapes and colors do you see in this image? Answer in one short sentence.", "expect_all": ["red", "square", "blue", "circle"]},
        {"id": "number_42", "path": str(p3), "prompt": "What number is written in this image? Answer with just the number.", "expect_all": ["42"]},
        {"id": "bar_chart", "path": str(p2), "prompt": "How many bars are in this bar chart, and what color is the tallest bar? Answer briefly.", "expect_all": ["3", "yellow"]},
    ]


def post_chat(base_url: str, model: str, prompt: str, image_path: str, max_tokens: int, timeout: int):
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    suffix = ".png" if image_path.lower().endswith(".png") else "jpeg"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/{suffix};base64,{b64}"}},
            {"type": "text", "text": prompt},
        ]}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
        dt = time.time() - t0
    ch = (body.get("choices") or [{}])[0]
    content = (ch.get("message") or {}).get("content") or ""
    return content, dt, body.get("usage")


def main():
    ap = argparse.ArgumentParser(description="Muse vision HTTP smoke test (client)")
    ap.add_argument("--base-url", default="http://127.0.0.1:18097", help="server base URL (default http://127.0.0.1:18097)")
    ap.add_argument("--model", default="muse-vision-sm75", help="model field to send in OpenAI requests")
    ap.add_argument("--synthetic-dir", default=None, help="generate 3 synthetic images here and test them")
    ap.add_argument("--generate-only", action="store_true", help="only write synthetic PNGs, do not call HTTP")
    ap.add_argument("--image", default=None, help="custom image path for a single test")
    ap.add_argument("--prompt", default="Describe this image briefly.", help="prompt used with --image")
    ap.add_argument("--expect", action="append", default=[], help="keyword expected in response (repeatable, case-insensitive)")
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args()

    cases = []
    if args.synthetic_dir:
        cases = make_synthetic(Path(args.synthetic_dir))
    elif args.image:
        cases = [{"id": "custom", "path": args.image, "prompt": args.prompt, "expect_all": args.expect}]
    else:
        raise SystemExit("Pass either --synthetic-dir DIR or --image FILE")

    if args.generate_only:
        print("Synthetic images written:")
        for c in cases:
            print(" ", c["path"])
        return

    results = []
    all_ok = True
    for c in cases:
        rec = {"id": c["id"], "path": c["path"], "prompt": c["prompt"]}
        try:
            content, dt, usage = post_chat(args.base_url, args.model, c["prompt"], c["path"], args.max_tokens, args.timeout)
            low = content.lower()
            missing = [w for w in c.get("expect_all", []) if w.lower() not in low]
            rec.update({"content": content, "wall_s": round(dt, 2), "usage": usage, "missing_keywords": missing, "ok": not missing and bool(content.strip())})
        except urllib.error.HTTPError as ex:
            rec.update({"ok": False, "http_status": ex.code, "error": ex.read().decode(errors="replace")[:400]})
        except Exception as ex:
            rec.update({"ok": False, "error": repr(ex)})
        results.append(rec)
        all_ok = all_ok and rec["ok"]
        print(f"[{c['id']}] ok={rec['ok']} wall={rec.get('wall_s')}s content={str(rec.get('content', rec.get('error', '')))[:200]!r}")

    print(json.dumps({"all_ok": all_ok, "results": results}, indent=2, ensure_ascii=False))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
