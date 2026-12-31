#!/usr/bin/env python3
"""Static guard checker for the Inkling sm_75 (Turing) port (no nvcc, ptxas or GPU required).

Verifies for src/models/inkling:
1. Preprocessor simulation of #if / #ifdef / #ifndef / #else / #elif / #endif for both
   QE_SM75_PORT undefined (upstream sm_86 path) and QE_SM75_PORT=1 (Turing path).
2. Every sm_80+ PTX asm statement from the 24-line audit (plus the two m16n8k16 fp16 mma
   statements also illegal on sm_75) is present byte-for-byte verbatim, only inside
   QE_SM75_PORT-undefined branches (never compiled when QE_SM75_PORT is defined), and every
   verbatim copy of those asm strings in the file is guarded.
3. Code active when QE_SM75_PORT=1 contains zero cp.async / mbarrier / bf16.bf16 / m16n8k16
   strings (comment-stripped), raw lines inside QE_SM75_PORT-true branches contain zero such
   strings even in comments, and every inline asm statement active under QE_SM75_PORT across
   ALL src/models/inkling .cu/.cuh sources uses sm_75-legal PTX only.
4. Host load-time guards: k_bresZ4<4> and k_pattn cudaFuncSetAttribute calls are inactive
   under QE_SM75_PORT=1, and build.sh keeps the original sm_86 NV line verbatim.
5. Optional (--git-diff): asserts `git diff` and untracked files touch only src/models/inkling/
   and tools/tengine/ and delete zero source lines in touched C/C++/shell source files.

Usage:
  python3 tools/tengine/check_inkling_sm75_guards.py [--repo PATH] [--git-diff]
Exit status: 0 on success, 1 on any failed check.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
INK = "src/models/inkling"

# Expected original sm_80+ asm blocks, taken verbatim from origin/main.
# `extra: True` marks m16n8k16 fp16 mma (also sm_80+ only) beyond the 24 audit lines.
EXPECTED = {'kernels/attention.cuh': [{'start': 202,
                            'end': 204,
                            'extra': False,
                            'label': 'bf16 mma (m16n8k16 f32.bf16.bf16.f32)',
                            'lines': ['    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 '
                                      '{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"',
                                      '                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])',
                                      '                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), '
                                      '"r"(b1));'],
                            'expected_hits': 1},
                           {'start': 212,
                            'end': 214,
                            'extra': True,
                            'label': 'fp16 mma (m16n8k16 f32.f16.f16.f32) — audit follow-up',
                            'lines': ['    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 '
                                      '{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"',
                                      '                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])',
                                      '                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), '
                                      '"r"(b1));'],
                            'expected_hits': 1}],
 'kernels/prefill.cuh': [{'start': 35,
                          'end': 35,
                          'extra': False,
                          'label': 'cp.async 16B src-size zero-fill (cpa16)',
                          'lines': ['    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" '
                                    '::"r"(sa), "l"(g), "r"(src));'],
                          'expected_hits': 1},
                         {'start': 39,
                          'end': 39,
                          'extra': False,
                          'label': 'cp.async 4B (cpa4)',
                          'lines': ['    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(sa), '
                                    '"l"(g));'],
                          'expected_hits': 1},
                         {'start': 41,
                          'end': 41,
                          'extra': False,
                          'label': 'cp.async.commit_group (cpa_commit)',
                          'lines': ['__device__ __forceinline__ void cpa_commit() { asm '
                                    'volatile("cp.async.commit_group;" ::: "memory"); }'],
                          'expected_hits': 1},
                         {'start': 43,
                          'end': 43,
                          'extra': False,
                          'label': 'cp.async.wait_group N (cpa_wait)',
                          'lines': ['__device__ __forceinline__ void cpa_wait() { asm '
                                    'volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }'],
                          'expected_hits': 1},
                         {'start': 50,
                          'end': 52,
                          'extra': True,
                          'label': 'fp16 mma (m16n8k16 in mma16) — audit follow-up',
                          'lines': ['    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 '
                                    '{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"',
                                    '                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])',
                                    '                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), '
                                    '"r"(b1));'],
                          'expected_hits': 1},
                         {'start': 400,
                          'end': 400,
                          'extra': False,
                          'label': 'mbarrier.init.shared.b64 (mb_init)',
                          'lines': ['    asm volatile("mbarrier.init.shared.b64 [%0], %1;" '
                                    '::"r"((unsigned)__cvta_generic_to_shared(b)), "r"(n) : "memory");'],
                          'expected_hits': 1},
                         {'start': 403,
                          'end': 403,
                          'extra': False,
                          'label': 'mbarrier.arrive.shared.b64 (mb_arrive)',
                          'lines': ['    asm volatile("{ .reg .b64 st; mbarrier.arrive.shared.b64 st, [%0]; '
                                    '}" ::"r"((unsigned)__cvta_generic_to_shared(b)) : "memory");'],
                          'expected_hits': 1},
                         {'start': 409,
                          'end': 409,
                          'extra': False,
                          'label': 'mbarrier.test_wait.parity (mb_wait)',
                          'lines': ['        asm volatile("{ .reg .pred p; '
                                    'mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; '
                                    '}" : "=r"(ok) : "r"(a), "r"(par) : "memory");'],
                          'expected_hits': 1},
                         {'start': 825,
                          'end': 827,
                          'extra': False,
                          'label': 'bf16 mma (m16n8k16 in mmab)',
                          'lines': ['    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 '
                                    '{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"',
                                    '                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])',
                                    '                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), '
                                    '"r"(b1));'],
                          'expected_hits': 1}],
 'kernels/moe_tcx.cuh': [{'start': 87,
                          'end': 87,
                          'extra': False,
                          'label': 'cp.async 16B (moe_tcx ldc)',
                          'lines': ['                asm volatile("cp.async.cg.shared.global [%0], [%1], '
                                    '16;" ::"r"(d), "l"(cg + (size_t)r * RBC + off));'],
                          'expected_hits': 1},
                         {'start': 136,
                          'end': 136,
                          'extra': False,
                          'label': 'cp.async.commit_group (moe_tcx prologue)',
                          'lines': ['        asm volatile("cp.async.commit_group;" ::: "memory");'],
                          'expected_hits': 1},
                         {'start': 141,
                          'end': 141,
                          'extra': False,
                          'label': 'cp.async.wait_group NS-2 (moe_tcx loop)',
                          'lines': ['        asm volatile("cp.async.wait_group %0;" ::"n"(NS - 2) : '
                                    '"memory");'],
                          'expected_hits': 1},
                         {'start': 149,
                          'end': 149,
                          'extra': False,
                          'label': 'cp.async.commit_group (moe_tcx stage)',
                          'lines': ['        asm volatile("cp.async.commit_group;" ::: "memory");'],
                          'expected_hits': 1}],
 'kernels/attention_tc3.cuh': [{'start': 56,
                                'end': 56,
                                'extra': False,
                                'label': 'cp.async 16B loop (k_attn_tc3 issue)',
                                'lines': ['        for (int i = 0; i < 8; i++) asm '
                                          'volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sb + '
                                          'sw16(rI, hh * 8 + i)), "l"(sp + 16 * i));'],
                                'expected_hits': 1},
                               {'start': 57,
                                'end': 57,
                                'extra': False,
                                'label': 'cp.async.commit_group (k_attn_tc3 issue)',
                                'lines': ['        asm volatile("cp.async.commit_group;" ::: "memory");'],
                                'expected_hits': 1},
                               {'start': 65,
                                'end': 65,
                                'extra': False,
                                'label': 'cp.async.wait_group 1 (k_attn_tc3 K wait)',
                                'lines': ['        asm volatile("cp.async.wait_group 1;" ::: "memory");   // '
                                          'K of this chunk (V may still be in flight)'],
                                'expected_hits': 1},
                               {'start': 128,
                                'end': 128,
                                'extra': False,
                                'label': 'cp.async.wait_group 1 (k_attn_tc3 V wait, nxt)',
                                'lines': ['        if (nxt) asm volatile("cp.async.wait_group 1;" ::: '
                                          '"memory");   // V of this chunk (the next K may be in flight)'],
                                'expected_hits': 1},
                               {'start': 129,
                                'end': 129,
                                'extra': False,
                                'label': 'cp.async.wait_group 0 (k_attn_tc3 V wait, tail)',
                                'lines': ['        else asm volatile("cp.async.wait_group 0;" ::: '
                                          '"memory");'],
                                'expected_hits': 1}],
 'kernels/attention_tb3.cuh': [{'start': 40,
                                'end': 40,
                                'extra': False,
                                'label': 'cp.async 16B loop (k_attn_tb3 issue)',
                                'lines': ['        for (int i = 0; i < 8; i++) asm '
                                          'volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sb + '
                                          'sw16(rI, hh * 8 + i)), "l"(sp + 16 * i));'],
                                'expected_hits': 1},
                               {'start': 41,
                                'end': 41,
                                'extra': False,
                                'label': 'cp.async.commit_group (k_attn_tb3 issue)',
                                'lines': ['        asm volatile("cp.async.commit_group;" ::: "memory");'],
                                'expected_hits': 1},
                               {'start': 92,
                                'end': 92,
                                'extra': False,
                                'label': 'cp.async.wait_group 1 (k_attn_tb3 K wait)',
                                'lines': ['        asm volatile("cp.async.wait_group 1;" ::: "memory");'],
                                'expected_hits': 1},
                               {'start': 184,
                                'end': 184,
                                'extra': False,
                                'label': 'cp.async.wait_group 1 (k_attn_tb3 V wait, nxt)',
                                'lines': ['        if (nxt) asm volatile("cp.async.wait_group 1;" ::: '
                                          '"memory");'],
                                'expected_hits': 1},
                               {'start': 185,
                                'end': 185,
                                'extra': False,
                                'label': 'cp.async.wait_group 0 (k_attn_tb3 V wait, tail)',
                                'lines': ['        else asm volatile("cp.async.wait_group 0;" ::: '
                                          '"memory");'],
                                'expected_hits': 1},
                               {'start': 202,
                                'end': 202,
                                'extra': False,
                                'label': 'cp.async.wait_group 0 (k_attn_tb3 post-loop)',
                                'lines': ['    asm volatile("cp.async.wait_group 0;" ::: "memory");'],
                                'expected_hits': 1}]}

FORBIDDEN_SM75_SUBSTR = ("cp.async", "mbarrier", "bf16.bf16", "m16n8k16", "wgmma", "cp.async.bulk")

# PTX instruction mnemonics allowed to remain active under QE_SM75_PORT in inkling sources.
# All are native on sm_75 (ldmatrix m8n8 b16 and %globaltimer are Turing-supported; ldmatrix
# usage matches the proven mistral5 sm_75 port).
ALLOWED_SM75_PTX_PREFIX = (
    "ldmatrix.sync.aligned.m8n8.",
    "ex2.approx.ftz.f32",
    "ld.shared.",
    "st.shared.",
    "ld.global.nc.",
    "ld.global.",
    "st.global.",
    "ld.volatile.global.",
    "st.volatile.global.",
    "mov.u64",          # mov.u64 %r, %globaltimer
    "membar.",
)


def strip_comments(text: str) -> str:
    """Remove // and /* ... */ comments while keeping exact line count and column positions."""
    out = []
    i, n = 0, len(text)
    in_block = False
    while i < n:
        if in_block:
            if text.startswith("*/", i):
                in_block = False
                out.append("  ")
                i += 2
            else:
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
        else:
            if text.startswith("//", i):
                while i < n and text[i] != "\n":
                    out.append(" ")
                    i += 1
            elif text.startswith("/*", i):
                in_block = True
                out.append("  ")
                i += 2
            else:
                out.append(text[i])
                i += 1
    return "".join(out)


def eval_pp_expr(expr: str, macros: dict) -> bool:
    e = expr.strip()

    def repl_defined(m):
        name = m.group(1) or m.group(2)
        return "1" if name in macros else "0"

    e = re.sub(r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)|defined\s+([A-Za-z_]\w*)", repl_defined, e)

    def repl_ident(m):
        name = m.group(0)
        if name in ("and", "or", "not", "True", "False"):
            return name
        val = macros.get(name, 0)
        try:
            return str(int(val))
        except (TypeError, ValueError):
            return "1"

    e = re.sub(r"[A-Za-z_]\w*", repl_ident, e)
    e = re.sub(r"(\d+)[uUlL]+", r"\1", e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    try:
        return bool(eval(e, {"__builtins__": {}}, {}))
    except Exception:
        return False


def preprocess_states(source: str, qe_defined: bool):
    """Simulate #if/#ifdef/#ifndef/#else/#elif/#endif.

    Returns (active_lines, qe_branch_lines):
      active_lines     -- set of 1-based non-directive physical line numbers compiled in this config
      qe_branch_lines  -- subset of active_lines that are inside a directly QE_SM75_PORT-true #ifdef branch
    """
    raw_lines = source.splitlines()
    code_lines = strip_comments(source).splitlines()

    # Build logical directive lines (merge trailing backslash continuations on directive lines only).
    logical = []
    idx = 0
    while idx < len(raw_lines):
        start = idx
        line = code_lines[idx]
        while line.rstrip().endswith("\\") and idx + 1 < len(code_lines):
            idx += 1
            line = line.rstrip()[:-1] + " " + code_lines[idx]
        logical.append((start, line, idx - start + 1))
        idx += 1

    macros = {"QE_SM75_PORT": "1"} if qe_defined else {}
    # Frame: [parent_active, branch_taken, active, is_qe_branch]
    stack = []
    active_set = set()
    qe_branch_set = set()

    def is_qe_directive_true(directive, rest):
        if directive == "ifdef" and rest.strip() == "QE_SM75_PORT":
            return qe_defined
        if directive == "ifndef" and rest.strip() == "QE_SM75_PORT":
            return not qe_defined
        if directive == "if" and rest.strip() in ("QE_SM75_PORT", "defined(QE_SM75_PORT)"):
            return qe_defined
        return False

    for start, line, span in logical:
        stripped = line.strip()
        cur_active = all(fr[2] for fr in stack)
        if stripped.startswith("#"):
            parts = stripped[1:].strip().split(None, 1)
            if not parts:
                continue
            directive = parts[0]
            rest = parts[1] if len(parts) > 1 else ""
            parent_active = stack[-1][0] if stack else True
            if directive in ("if", "ifdef", "ifndef"):
                if directive == "ifdef":
                    cond = rest.strip() in macros
                elif directive == "ifndef":
                    cond = rest.strip() not in macros
                else:
                    cond = eval_pp_expr(rest, macros)
                stack.append([parent_active, cond, parent_active and cond, is_qe_directive_true(directive, rest)])
            elif directive == "elif":
                assert stack, f"unmatched #elif at line {start + 1}"
                fr = stack[-1]
                pa = fr[0]
                if fr[1]:
                    stack[-1] = [pa, True, False, False]
                else:
                    cond = eval_pp_expr(rest, macros)
                    stack[-1] = [pa, cond, pa and cond, False]
            elif directive == "else":
                assert stack, f"unmatched #else at line {start + 1}"
                fr = stack[-1]
                pa = fr[0]
                # #else after #ifdef QE_SM75_PORT is the !QE_SM75_PORT branch
                stack[-1] = [pa, True, pa and not fr[1], False]
            elif directive == "endif":
                assert stack, f"unmatched #endif at line {start + 1}"
                stack.pop()
            elif directive == "define" and cur_active:
                dparts = rest.split(None, 1)
                if dparts and "(" not in dparts[0]:
                    macros[dparts[0]] = (dparts[1].strip() if len(dparts) > 1 else "1") or "1"
            elif directive == "undef" and cur_active:
                macros.pop(rest.strip(), None)
            continue

        if cur_active:
            in_qe_br = any(fr[3] and fr[2] for fr in stack)
            for off in range(span):
                active_set.add(start + off + 1)
                if in_qe_br:
                    qe_branch_set.add(start + off + 1)
    assert not stack, f"unclosed preprocessor conditional(s): {stack}"
    return active_set, qe_branch_set


def find_blocks(lines: list, block_lines: list) -> list:
    """Return all 0-based start indices where block_lines occurs verbatim consecutively."""
    hits = []
    k = len(block_lines)
    for i in range(0, len(lines) - k + 1):
        if lines[i:i + k] == block_lines:
            hits.append(i)
    return hits


def check_host_guards(ink_dir: Path, errors: list) -> None:
    mem = (ink_dir / "memory.inc").read_text(encoding="utf-8")
    qe1, _ = preprocess_states(mem, True)
    for i, l in enumerate(mem.splitlines()):
        if "cudaFuncSetAttribute(k_bresZ4<4>" in l and (i + 1) in qe1:
            errors.append("memory.inc: k_bresZ4<4> SetAttribute still active under QE_SM75_PORT")

    pf = (ink_dir / "prefill_impl.inc").read_text(encoding="utf-8")
    pqe1, _ = preprocess_states(pf, True)
    kp = [i + 1 for i, l in enumerate(pf.splitlines()) if "cudaFuncSetAttribute(pf::k_pattn<" in l]
    if len(kp) != 4:
        errors.append(f"prefill_impl.inc: expected 4 k_pattn SetAttribute lines, found {len(kp)}")
    # Compute sm_75 PA_SMEM from the guarded kernel constants and verify Turing's 65,536 B opt-in ceiling,
    # plus SetAttribute presence whenever smem exceeds the default 48 KiB launch limit.
    import re as _re
    ehd = (ink_dir / "engine.h").read_text(encoding="utf-8")
    mhd = _re.search(r"\bHD\s*=\s*(\d+)", ehd)
    pc_src = (ink_dir / "kernels" / "prefill.cuh").read_text(encoding="utf-8")
    pc_lines = pc_src.splitlines()
    pc_qe1, _ = preprocess_states(pc_src, True)
    def _active_int_expr(prefix):
        for i, l in enumerate(pc_lines):
            if l.strip().startswith(prefix) and (i + 1) in pc_qe1:
                rhs = l.split("=", 1)[1].split(";", 1)[0].strip()
                return int(rhs, 0)
        raise ValueError(f"no QE_SM75_PORT-active line starting with {prefix!r}")
    try:
        hd = int(mhd.group(1), 0) if mhd else 128
        kt_m = next(l for l in pc_lines if "constexpr int PA_KT" in l and "PA_LD" in l)
        vals = {k: int(v) for k, v in _re.findall(r"(PA_KT|PA_GW)\s*=\s*(\d+)", kt_m)}
        pa_nb = _active_int_expr("constexpr int PA_NB")
        pa_smem_sm75 = pa_nb * 2 * vals["PA_KT"] * (hd + 8) * 2 + 12 * 16 * vals["PA_GW"] * 4
    except Exception as ex:
        pa_smem_sm75 = None
        errors.append(f"prefill_impl.inc: failed to compute sm_75 PA_SMEM: {ex}")
    if pa_smem_sm75 is not None:
        if pa_smem_sm75 > 65536:
            errors.append(f"sm_75 PA_SMEM {pa_smem_sm75} > 65,536 B opt-in max")
            for ln in kp:
                if ln in pqe1:
                    errors.append(f"prefill_impl.inc:{ln}: k_pattn SetAttribute active with oversized PA_SMEM on sm_75")
        else:
            if pa_smem_sm75 > 49152:
                for ln in kp:
                    if ln not in pqe1:
                        errors.append(f"prefill_impl.inc:{ln}: PA_SMEM {pa_smem_sm75} > 49,152 B default limit requires active SetAttribute on sm_75")

    # bres2_tt default and step_ops k_bresZ4<4> launch guard
    so = (ink_dir / "step_ops.inc").read_text(encoding="utf-8")
    sqe1, _ = preprocess_states(so, True)
    for i, l in enumerate(so.splitlines()):
        if "k_bresZ4<4><<<" in l and (i + 1) in sqe1:
            errors.append("step_ops.inc: k_bresZ4<4> launch active under QE_SM75_PORT")

    bs = (ink_dir / "build.sh").read_text(encoding="utf-8")
    orig_nv = 'NV="$NVCC -O3 -std=c++20 -arch=sm_86 -ccbin $CXX ${EXTRA:-}"'
    if orig_nv not in bs.splitlines():
        errors.append("build.sh: original sm_86 NV line not preserved verbatim")
    if "-arch=sm_75 -DQE_SM75_PORT=1" not in bs:
        errors.append("build.sh: sm_75 branch missing -arch=sm_75 -DQE_SM75_PORT=1")


def check_all_ink_ptx(ink_dir: Path, errors: list) -> dict:
    """Scan every .cuh/.cu in inkling for inline asm active under QE_SM75_PORT=1 and verify PTX allowlist."""
    seen_ops = {}
    for p in sorted(ink_dir.rglob("*")):
        if p.suffix not in (".cuh", ".cu"):
            continue
        src = p.read_text(encoding="utf-8")
        qe1, _ = preprocess_states(src, True)
        code_lines = strip_comments(src).splitlines()
        # Blank out inactive lines so string offsets map 1:1 to original line numbers
        active_code = "\n".join(code_lines[i] if (i + 1) in qe1 else "" for i in range(len(code_lines)))
        for m in re.finditer(r"\basm(?:\s+volatile)?\s*\((.*?)\)\s*;", active_code, re.S):
            body = m.group(1)
            qs = re.search(r'"([^"]*)"', body)
            if not qs:
                continue
            first = qs.group(1).strip().split()[0] if qs.group(1).strip() else ""
            ok = any(first.startswith(pre) for pre in ALLOWED_SM75_PTX_PREFIX)
            rel = str(p.relative_to(ink_dir))
            if not ok:
                orig_ln = active_code[:m.start()].count("\n") + 1
                errors.append(f"{rel}:{orig_ln}: non-sm_75 inline asm active under QE_SM75_PORT: {first!r}")
            seen_ops[first] = seen_ops.get(first, 0) + 1
    return seen_ops


def check_git_diff(repo: Path, errors: list) -> None:
    inside = subprocess.run(["git", "-C", str(repo), "rev-parse", "--is-inside-work-tree"],
                            capture_output=True, text=True)
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        errors.append("--git-diff requested but repo is not inside a git work tree")
        return
    r = subprocess.run(["git", "-C", str(repo), "diff", "--name-only", "HEAD"], capture_output=True, text=True, check=True)
    untracked = subprocess.run(["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard"],
                               capture_output=True, text=True, check=True).stdout.splitlines()
    paths = sorted(set(r.stdout.splitlines() + untracked))
    allowed_prefixes = (INK + "/", "tools/tengine/")
    for p in paths:
        if not any(p.startswith(pre) for pre in allowed_prefixes):
            errors.append(f"git diff/untracked touches disallowed path: {p}")
    src_exts = (".cuh", ".cu", ".inc", ".cpp", ".h")
    for p in r.stdout.splitlines():
        if p.startswith(INK + "/") and (p.endswith(src_exts) or p.endswith("build.sh")):
            d = subprocess.run(["git", "-C", str(repo), "diff", "HEAD", "--", p], capture_output=True, text=True, check=True).stdout
            removed = [l for l in d.splitlines() if l.startswith("-") and not l.startswith("---")]
            if removed:
                errors.append(f"{p}: {len(removed)} original source line(s) deleted instead of preserved verbatim: {removed[:2]}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Static guard checker for Inkling sm_75 port (pure Python, no nvcc/GPU)")
    ap.add_argument("--repo", default=str(REPO), help="T-Engine repository root (default: auto-detected from script path)")
    ap.add_argument("--git-diff", action="store_true", help="also check git diff path scope and zero deleted source lines")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    ink_dir = repo / INK
    if not ink_dir.is_dir():
        print(f"FAIL: inkling source dir not found: {ink_dir}", file=sys.stderr)
        return 1

    errors = []
    summary = {}
    total_audit = 0
    total_extra = 0
    total_asm_src_lines = 0

    for rel, entries in EXPECTED.items():
        path = ink_dir / rel
        raw_text = path.read_text(encoding="utf-8")
        lines = raw_text.splitlines()
        qe0, _ = preprocess_states(raw_text, False)
        qe1, qe_br1 = preprocess_states(raw_text, True)
        code_lines = strip_comments(raw_text).splitlines()

        # 1a. All code active under QE_SM75_PORT=1 must be free of banned PTX strings (comment-stripped).
        for ln in sorted(qe1):
            code_l = code_lines[ln - 1]
            for tok in FORBIDDEN_SM75_SUBSTR:
                if tok in code_l:
                    errors.append(f"{rel}:{ln}: forbidden {tok!r} in QE_SM75_PORT-active code: {lines[ln - 1].strip()}")
        # 1b. Raw lines inside explicit QE_SM75_PORT true branches are also string-clean (even comments).
        for ln in sorted(qe_br1):
            raw_l = lines[ln - 1]
            for tok in ("cp.async", "mbarrier", "bf16.bf16", "m16n8k16"):
                if tok in raw_l:
                    errors.append(f"{rel}:{ln}: forbidden {tok!r} inside QE_SM75_PORT branch line: {raw_l.strip()}")

        # 2. Group identical original blocks so repeated lines (e.g. two commit_group lines) are all verified.
        groups = {}
        for ent in entries:
            key = tuple(ent["lines"])
            groups.setdefault(key, []).append(ent)

        audit_count = 0
        extra_count = 0
        src_lines = 0
        for key, ents in groups.items():
            block = list(key)
            hits = find_blocks(lines, block)
            expected_hits = sum(e.get("expected_hits", 1) for e in ents)
            if len(hits) != expected_hits:
                errors.append(f"{rel}: block {ents[0]['label']!r} found {len(hits)} verbatim copy(ies), expected {expected_hits}")
                continue
            # Assign each expected entry a distinct hit in order
            for idx, ent in enumerate(ents):
                i0 = hits[idx]
                for ln in range(i0 + 1, i0 + 1 + len(block)):
                    if ln not in qe0:
                        errors.append(f"{rel}:{ln}: original sm_80+ asm line NOT active when QE_SM75_PORT is undefined")
                    if ln in qe1:
                        errors.append(f"{rel}:{ln}: original sm_80+ asm line IS active under QE_SM75_PORT")
                if ent["extra"]:
                    extra_count += 1
                else:
                    audit_count += 1
                src_lines += len(block)
            # Verify every copy found in file is inside !QE_SM75_PORT (all hits checked above since len(hits)==expected_hits)

        summary[rel] = {
            "audit_sm80_ptx_lines_guarded": audit_count,
            "extra_f16_mma_asm_statements_guarded": extra_count,
            "verbatim_sm80_asm_source_lines_checked": src_lines,
        }
        total_audit += audit_count
        total_extra += extra_count
        total_asm_src_lines += src_lines

    # Sweep all other .cuh/.inc/.cu files for unguarded sm_80+ PTX active under QE_SM75_PORT
    for p in sorted(ink_dir.rglob("*")):
        if p.suffix not in (".cuh", ".cu", ".inc"):
            continue
        rel = str(p.relative_to(ink_dir))
        if rel in EXPECTED:
            continue
        src = p.read_text(encoding="utf-8")
        qe1, _ = preprocess_states(src, True)
        lines = src.splitlines()
        for ln in sorted(qe1):
            for tok in FORBIDDEN_SM75_SUBSTR:
                if tok in strip_comments(lines[ln - 1]):
                    errors.append(f"{rel}:{ln}: unguarded sm_80+ PTX token {tok!r} active under QE_SM75_PORT: {lines[ln-1].strip()}")

    check_host_guards(ink_dir, errors)
    remaining_ptx = check_all_ink_ptx(ink_dir, errors)
    if args.git_diff:
        check_git_diff(repo, errors)

    report = {
        "ok": not errors,
        "files": summary,
        "totals": {
            "audit_24_ptx_lines_guarded": total_audit,
            "extra_f16_mma_asm_statements_guarded": total_extra,
            "verbatim_sm80_asm_source_lines_in_non_qe_branches": total_asm_src_lines,
        },
        "sm75_remaining_inline_ptx_mnemonics": dict(sorted(remaining_ptx.items())),
    }
    print(json.dumps(report, indent=2))
    if errors:
        print(f"\nGUARD CHECK FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for e in errors[:50]:
            print("  - " + e, file=sys.stderr)
        return 1
    print("\nGUARD CHECK PASSED: 24/24 audit PTX lines (+2 extra m16n8k16 fp16 mma) verbatim only in !QE_SM75_PORT branches; "
          "sm_75 code contains zero cp.async / mbarrier / bf16.bf16 / m16n8k16 PTX.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
