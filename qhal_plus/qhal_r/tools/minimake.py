#!/usr/bin/env python3
"""A small Makefile runner, used because GNU make is not installed here.

Supports the subset this project's Makefile uses: variable assignment
(:= ?= =), target/prerequisite rules, tab-indented recipes, .PHONY, and
$(VAR) expansion.  It executes the real dependency graph and the real
recipes, so a failure here is a real failure; it is not a test of GNU
make's own parsing.
"""
import glob
import os
import re
import subprocess
import sys

VAR = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(\?=|:=|=)\s*(.*)$")


BASE = os.path.dirname(os.path.abspath(__file__)) + "/.."


def _fn(name, arg):
    if name == "wildcard":
        out = []
        for pat in arg.split():
            out.extend(sorted(glob.glob(os.path.join(BASE, pat))))
        return " ".join(os.path.relpath(p, BASE) for p in out)
    if name == "shell":
        return subprocess.run(arg, shell=True, cwd=BASE, capture_output=True,
                              text=True).stdout.strip()
    return ""


def expand(s, vars_):
    for _ in range(6):
        m = re.search(r"\$\((wildcard|shell)\s+([^()]*)\)", s)
        if m:
            s = s[:m.start()] + _fn(m.group(1), m.group(2)) + s[m.end():]
            continue
        m = re.search(r"\$\(([A-Za-z_][A-Za-z0-9_]*)\)", s)
        if m:
            s = s[:m.start()] + vars_.get(m.group(1), "") + s[m.end():]
            continue
        break
    return s


def parse(path):
    vars_, rules, order = {}, {}, []
    cur = None
    with open(path) as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line or line.lstrip().startswith("#"):
                continue
            if line.startswith("\t"):
                if cur is None:
                    raise SystemExit("recipe before any rule")
                rules[cur]["recipes"].append(line[1:])
                continue
            m = VAR.match(line.strip())
            if m and not line.startswith(" "):
                name, op, val = m.groups()
                val = expand(val, vars_)
                if op == "?=" and name in vars_:
                    pass
                else:
                    vars_[name] = val
                continue
            if ":" in line:
                tgt, deps = line.split(":", 1)
                tgt = expand(tgt.strip(), vars_)
                deps = expand(deps.strip(), vars_)
                cur = tgt
                rules[cur] = {"deps": deps.split(), "recipes": []}
                order.append(cur)
                continue
            raise SystemExit(f"cannot parse: {line}")
    return vars_, rules, order


def main():
    args = sys.argv[1:]
    overrides = {}
    rest = []
    for a in args:
        if "=" in a and not a.startswith("-"):
            k, v = a.split("=", 1)
            overrides[k] = v
        else:
            rest.append(a)
    target = rest[0] if rest else "all"
    mk = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Makefile")
    vars_, rules, _ = parse(mk)
    vars_.update(overrides)
    phony = set()
    if ".PHONY" in rules:
        phony = set(expand(rules[".PHONY"]["deps"][0] if rules[".PHONY"]["deps"]
                           else "", vars_).split())
    done = set()

    def run(t):
        if t in done:
            return
        if t not in rules:
            if os.path.exists(t):
                done.add(t)
                return
            raise SystemExit(f"no rule for target {t}")
        for d in rules[t]["deps"]:
            run(d)
        deps = rules[t]["deps"]
        for r in rules[t]["recipes"]:
            r = r.replace("$@", t)
            r = r.replace("$<", deps[0] if deps else "")
            r = r.replace("$^", " ".join(deps))
            cmd = expand(r, vars_)
            if not cmd.strip():
                continue
            print(f"[{t}] {cmd}", flush=True)
            rc = subprocess.call(cmd, shell=True, cwd=os.path.dirname(mk) or ".")
            if rc != 0:
                raise SystemExit(f"recipe failed for {t} (exit {rc})")
        done.add(t)

    run(target)
    print(f"minimake: {target} ok")


if __name__ == "__main__":
    main()
