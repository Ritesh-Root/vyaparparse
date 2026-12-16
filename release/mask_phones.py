"""Replace random real-format Indian mobile numbers in tracked data with a known dummy.

gen_synth.py used to draw "9" + 9 random digits for the "mera number ..." distractor, and
Adaption localization carried them into every language. Random 10-digit numbers starting
6-9 mostly belong to real subscribers, so every such number (in any script's digits) becomes
9876543210 written in the same digit script. Golds never contain the number, so labels do
not change. Usage: uv run python release/mask_phones.py [--check]
"""
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DUMMY = "9876543210"
ALLOW = {"9876543210", "9822012345"}
# 10 digits (any script), optional +91, not part of a longer digit run
PAT = re.compile(r"(?<!\d)(\+91[ -]?)?(\d{10})(?!\d)")


def ascii_digits(s):
    return "".join(str(unicodedata.digit(c)) for c in s)


def fix(m):
    num = m.group(2)
    a = ascii_digits(num)
    if a[0] not in "6789" or a in ALLOW:
        return m.group(0)
    zero = ord(num[0]) - unicodedata.digit(num[0])  # code point of this script's 0
    return (m.group(1) or "") + "".join(chr(zero + int(d)) for d in DUMMY)


def mask(text):
    return PAT.sub(fix, text)


assert mask("mera number 9123456780 hai") == "mera number 9876543210 hai"
assert mask("+91 9123456780") == "+91 9876543210"
assert mask("९१२३४५६७८०") == "९८७६५४३२१०"
assert mask("9822012345 and 1234567890 and 91234567801") == "9822012345 and 1234567890 and 91234567801"

if __name__ == "__main__":
    check = "--check" in sys.argv
    files = subprocess.run(["git", "ls-files", "*.jsonl", "*.csv", "*.json"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.split()
    files += [str(p.relative_to(ROOT)) for p in (ROOT / "data/splits").glob("*.jsonl") if p.is_file()]
    files += [str(p.relative_to(ROOT)) for p in (ROOT / "data/synth").glob("*.jsonl") if p.is_file()]
    changed = 0
    for f in sorted(set(files)):
        p = ROOT / f
        if not p.is_file():
            continue
        s = p.read_text(encoding="utf-8")
        t = mask(s)
        if t != s:
            changed += 1
            print(("NEEDS MASK " if check else "masked ") + f)
            if not check:
                p.write_text(t, encoding="utf-8")
    print(f"files {'needing mask' if check else 'changed'}: {changed}")
    sys.exit(1 if check and changed else 0)
