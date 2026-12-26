#!/usr/bin/env python3
"""Parse every C++ source with tree-sitter and report syntax errors.

This is not a compiler. It catches syntax errors, not type errors or missing
declarations, so it is a first filter, not a substitute for build.sh.

Why it exists: the build sandbox's compiler became unspawnable (the process
table filled with zombie compilers left by earlier failed builds, and PID 1
does not reap them). Parsing needs no fork, so this still works.

    python3 tools/syntax_check.py

Requires: pip install tree-sitter tree-sitter-cpp
"""
import glob
import sys

# Constructs tree-sitter's C++ grammar cannot parse but every compiler
# accepts.  Matched on the source line so a real error nearby is not hidden.
KNOWN_GRAMMAR_GAPS = [
    "= {}",          # default argument initialised from an empty braced list
]


def main():
    try:
        import tree_sitter
        import tree_sitter_cpp
    except ImportError:
        print("tree-sitter not installed; skipping "
              "(pip install tree-sitter tree-sitter-cpp)")
        return 0

    lang = tree_sitter.Language(tree_sitter_cpp.language())
    parser = tree_sitter.Parser(lang)

    files = sorted(glob.glob("include/qhal/*.hpp") + glob.glob("src/*.cpp")
                   + glob.glob("tests/*.cpp") + glob.glob("examples/*.cpp"))
    if not files:
        print("no C++ files found; run from the repository root")
        return 1

    real = 0
    skipped = 0
    for f in files:
        src = open(f, "rb").read()
        lines = src.decode("utf-8", "replace").splitlines()
        tree = parser.parse(src)
        errs = []

        def walk(node):
            if node.type == "ERROR" or node.is_missing:
                errs.append(node.start_point[0] + 1)
            for c in node.children:
                walk(c)

        walk(tree.root_node)
        for ln in errs:
            text = lines[ln - 1] if 0 < ln <= len(lines) else ""
            if any(g in text for g in KNOWN_GRAMMAR_GAPS):
                skipped += 1
                continue
            real += 1
            print(f"{f}:{ln}: syntax error")
            if text.strip():
                print(f"    {text.strip()}")

    print(f"\n{len(files)} files parsed, {real} real error(s), "
          f"{skipped} known grammar gap(s) skipped")
    return 1 if real else 0


if __name__ == "__main__":
    sys.exit(main())
