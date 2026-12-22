"""Fetch optimizer.py, train.py and the original cavity.py (C. J. McDevitt) from their public copy in FlowMLLab, at a fixed commit, and check SHA-256.
They are not redistributed here; see NOTICE.md.  usage: python get_dependencies.py"""
import hashlib, os, urllib.request
BASE = "https://raw.githubusercontent.com/Ehsan-Roohi/FlowMLLab/85b2762b5e21dc5e5530bb49a017f41ef7961949/data/week13_d5/author_source/"
FILES = {"cavity.py": "29ff1f7ba495de25c088b4eefcd200202f1a2da020248d4b3e2a43a7e07ba1dd",   # saved as cavity_original.py, used by the 2D self-test only
         "optimizer.py": "1a69e52dd45f463ad9187434f22f12d98c24e969c9b908c9c094d29d87548d4d",
         "train.py": "62f21872b6358518ded273c37ebb255d72f35881cf1f3689b3a8142cdb8ebc7b"}
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "external"); os.makedirs(here, exist_ok=True)
for name, sha in FILES.items():
    data = urllib.request.urlopen(BASE + name, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != sha: raise SystemExit("checksum of %s does not match" % name)
    open(os.path.join(here, "cavity_original.py" if name == "cavity.py" else name), "wb").write(data); print("ok", name)
print("add this folder to PYTHONPATH:", here)
