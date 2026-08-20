#!/usr/bin/env python3
r"""Check that every \cite-family key used in the .tex sources exists in References.bib.

Run it after every Zotero re-export: Better BibTeX rewrites citekeys when items are
added, deduped or edited, which silently breaks citations that used to resolve.

    python3 check_citations.py

Exits 1 if any cited key is missing.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIB = ROOT / "include" / "Backmatter" / "References.bib"
CITE = re.compile(r"\\[a-zA-Z]*cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}")
ENTRY = re.compile(r"^@[a-zA-Z]+\{([^,]+),", re.M)


def main() -> int:
    bib_text = BIB.read_text(encoding="utf-8")
    defined = set(ENTRY.findall(bib_text))

    cited: dict[str, list[str]] = {}
    for tex in sorted(ROOT.rglob("*.tex")):
        if "build" in tex.parts:
            continue
        for line_no, line in enumerate(tex.read_text(encoding="utf-8").splitlines(), 1):
            for group in CITE.findall(line):
                for key in (k.strip() for k in group.split(",")):
                    if key and key != "*":
                        cited.setdefault(key, []).append(
                            f"{tex.relative_to(ROOT)}:{line_no}"
                        )

    missing = {k: v for k, v in sorted(cited.items()) if k not in defined}
    for key, uses in missing.items():
        print(f"MISSING  {key}")
        for use in uses:
            print(f"         {use}")

    print(f"\n{len(cited)} keys cited, {len(defined)} entries in the .bib, "
          f"{len(missing)} missing, {len(defined - set(cited))} uncited.")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
