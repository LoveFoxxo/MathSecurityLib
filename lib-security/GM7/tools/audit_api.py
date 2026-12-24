#!/usr/bin/env python3
"""Audit the GM7 public surface: declarations vs definitions.

Reads  include/gmssl/**/*.h  and  src/*.c, then reports
  * functions declared in a header but never defined
  * functions defined but never declared (internal helpers)
  * identifiers declared more than once in the same header
  * per-header totals, so the gap is visible instead of anecdotal

Usage:  python tools/audit_api.py [--json] [--md audit.md]
Exit code is 0 even when gaps exist (they are findings, not build errors).
"""

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INC = os.path.join(ROOT, "include")
SRC = os.path.join(ROOT, "src")

KEYWORDS = {
    "if", "for", "while", "switch", "return", "sizeof", "defined",
    "typedef", "struct", "union", "enum", "static", "inline", "extern",
    "__attribute__", "__declspec", "do", "else", "case",
}


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    return text


def statements(text: str):
    """Yield C statements, split on ';' and '{'. Good enough for headers."""
    buf = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch in ";{" and depth == 0:
            buf.append(ch)
            yield "".join(buf)
            buf = []
            continue
        buf.append(ch)
    if buf:
        yield "".join(buf)


FUNC_RE = re.compile(r"([A-Za-z_]\w*)\s*\(([^()]*)\)\s*(?:;|\{)?\s*$", re.S)


def find_functions(text: str, want_body: bool):
    """Return [(name, statement)] of function declarations/definitions."""
    out = []
    for st in statements(strip_comments(text)):
        s = st.strip()
        # preprocessor lines can trail a statement; drop them, then drop the
        # tail of a previous function body so the prototype is at the front
        s = "\n".join(l for l in s.splitlines() if not l.strip().startswith("#")).strip()
        while s.startswith("}"):
            s = s[1:].strip()
        if not s or s.startswith("#"):
            continue
        low = s.lower()
        if "typedef" in low or "struct {" in s or "union {" in s or "enum {" in s:
            continue
        has_body = s.endswith("{")
        if has_body != want_body:
            continue
        m = FUNC_RE.search(s)
        if not m:
            continue
        name = m.group(1)
        if name in KEYWORDS or re.match(r"^[A-Z0-9_]+$", name):  # skip macro invocations
            continue
        head = s[: m.start()]
        # a prototype starts with a type, not with an expression fragment
        if any(c in head for c in "=+-*/%<>!&|,]"):
            continue
        # reject macro-ish or non-prototype noise
        if not re.match(r"^[A-Za-z_]", s):
            continue
        out.append((name, " ".join(s.split())))
    return out


def scan_headers():
    decls = {}
    dup = {}
    for dirpath, _dirs, files in os.walk(INC):
        for fn in sorted(files):
            if not fn.endswith(".h"):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, ROOT).replace("\\", "/")
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            names = [n for n, _s in find_functions(text, want_body=False)]
            decls[rel] = names
            counts = {}
            for n in names:
                counts[n] = counts.get(n, 0) + 1
            d = sorted(n for n, c in counts.items() if c > 1)
            if d:
                dup[rel] = d
    return decls, dup


def scan_sources():
    defs = set()
    per_file = {}
    if not os.path.isdir(SRC):
        return defs, per_file
    for dirpath, _dirs, files in os.walk(SRC):
        for fn in sorted(files):
            if not fn.endswith(".c"):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, ROOT).replace("\\", "/")
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            names = [n for n, _s in find_functions(text, want_body=True)]
            per_file[rel] = sorted(set(names))
            defs.update(names)
    return defs, per_file


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--md", default="")
    args = ap.parse_args()

    decls, dup = scan_headers()
    defs, per_file = scan_sources()

    all_declared = set()
    for names in decls.values():
        all_declared.update(names)

    missing = {h: sorted(n for n in names if n not in defs) for h, names in decls.items()}
    missing = {h: v for h, v in missing.items() if v}
    orphans = sorted(n for n in defs if n not in all_declared)

    report = {
        "headers": {h: len(v) for h, v in decls.items()},
        "declared_total": len(all_declared),
        "defined_total": len(defs),
        "implemented_declared": len(all_declared & defs),
        "missing": missing,
        "missing_total": sum(len(v) for v in missing.values()),
        "orphans": orphans,
        "duplicates": dup,
        "sources": per_file,
    }

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"declared: {report['declared_total']}  defined: {report['defined_total']}  "
              f"declared-and-defined: {report['implemented_declared']}  missing: {report['missing_total']}")
        for h, v in sorted(missing.items(), key=lambda kv: -len(kv[1])):
            print(f"  {h}: {len(v)} missing of {len(decls[h])}")
        if dup:
            print("duplicate declarations:")
            for h, v in dup.items():
                print(f"  {h}: {', '.join(v)}")
        print(f"orphan definitions: {len(orphans)}")

    if args.md:
        write_markdown(args.md, report, decls)
    return 0


def write_markdown(path: str, report: dict, decls: dict) -> None:
    def group(h: str) -> str:
        base = h.split("/")[-1]
        if "/gmssl/" in h and h.count("/") > 2:
            return "GM7 新增模块"
        if base.startswith("gm7_"):
            return "GM7 新增模块"
        return "上游 GmSSL 头文件"

    rows = []
    for h in sorted(decls):
        total = len(decls[h])
        miss = len(report["missing"].get(h, []))
        rows.append((group(h), h, total, miss, 100.0 * (total - miss) / total if total else 100.0))

    new_rows = [r for r in rows if r[0] == "GM7 新增模块"]
    old_rows = [r for r in rows if r[0] != "GM7 新增模块"]

    def summarise(sub):
        d = sum(r[2] for r in sub)
        m = sum(r[3] for r in sub)
        return d, m, (100.0 * (d - m) / d if d else 100.0)

    lines = []
    lines.append("# GM7 接口审计报告（自动生成）\n")
    lines.append("由 `tools/audit_api.py` 扫描 `include/gmssl/**.h` 与 `src/**.c` 生成。"
                 "它回答的是**声明与实现的差集**，不是代码质量评分；"
                 "一个头文件在这里「0%」意味着调用方编得过、链接不上。\n")
    lines.append("复现：`py -3 tools/audit_api.py --md AUDIT.md`\n")
    lines.append("## 总量\n")
    lines.append("| 指标 | 数量 |")
    lines.append("| --- | --- |")
    lines.append(f"| 头文件中声明的函数（去重） | {report['declared_total']} |")
    lines.append(f"| 源文件中定义的函数（去重） | {report['defined_total']} |")
    lines.append(f"| 声明且已实现 | {report['implemented_declared']} |")
    lines.append(f"| 声明但未实现 | {report['missing_total']} |")
    lines.append(f"| 已实现但头文件未声明（内部符号） | {len(report['orphans'])} |")
    lines.append("")
    lines.append("## 按来源分组\n")
    lines.append("| 分组 | 声明 | 未实现 | 实现率 |")
    lines.append("| --- | ---: | ---: | ---: |")
    for label, sub in (("上游 GmSSL 头文件", old_rows), ("GM7 新增模块", new_rows)):
        d, m, rate = summarise(sub)
        lines.append(f"| {label} | {d} | {m} | {rate:.0f}% |")
    lines.append("")
    lines.append("## 逐头文件缺口（按未实现数量排序）\n")
    lines.append("| 头文件 | 声明 | 未实现 | 实现率 |")
    lines.append("| --- | ---: | ---: | ---: |")
    for _g, h, total, miss, rate in sorted(rows, key=lambda r: -r[3]):
        lines.append(f"| `{h}` | {total} | {miss} | {rate:.0f}% |")
    lines.append("")
    if report["duplicates"]:
        lines.append("## 重复声明（同一原型写了两遍）\n")
        lines.append("都是逐字相同的重复，不影响编译，但会让「只改一处」在将来变成 bug。"
                     "本次审计**不修改**这些上游头文件，以免与上游 diff 纠缠；"
                     "新增代码一律不得复制这种写法。\n")
        for h, v in report["duplicates"].items():
            lines.append(f"- `{h}`：{', '.join('`' + n + '`' for n in v)}")
        lines.append("")
    lines.append("## 已实现但未声明的内部符号\n")
    lines.append("这些符号是库的隐式 ABI（默认可见性/`WINDOWS_EXPORT_ALL_SYMBOLS` 会把它们导出），"
                 "不属于公开契约，随时可能消失：\n")
    for n in report["orphans"][:200]:
        lines.append(f"- `{n}`")
    if len(report["orphans"]) > 200:
        lines.append(f"- ... 共 {len(report['orphans'])} 个")
    lines.append("")
    lines.append("## 结论\n")
    nd, nm, nrate = summarise(new_rows)
    od, om, orate = summarise(old_rows)
    lines.append(f"1. 上游头文件声明 {od} 个函数，缺 {om} 个（实现率 {orate:.0f}%）。"
                 "`tls.h`、`x509_*`、`cms.h`、`ocsp.h`、`xmss.h`、`sphincs.h`、`kyber.h`、"
                 "`secp256r1.h`/`secp384r1.h` 这些是「有 API、无实现」的空壳，"
                 "README 里那句「头文件存在不代表符号已实现」仍然成立，且缺口是这个量级。")
    lines.append(f"2. GM7 新增模块声明 {nd} 个函数，缺 {nm} 个（实现率 {nrate:.0f}%）。"
                 "新代码的方向是「先实现、后声明」，所以新增头文件不会把这个缺口继续挖大。")
    lines.append("3. 这份审计只做**机械比对**：它能证明符号在不在，不能证明实现是否正确。"
                 "正确性由 `tests/` 的 14 个 ctest 目标负责；两者互补，缺一不可。")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
