"""Pack the inkling_tp package into one notebook cell (one line) for Kaggle.

Usage: python tools/build_cell.py [SUFFIX] > bundle_cell.txt
The cell writes the package to /kaggle/working/inkling_tp_src (deleting modules no longer in the package), imports
inkling_tp.nb as nb, prints the build id, then runs SUFFIX (Python statements, e.g. "nb.download();nb.selftest()").
"""
import base64
import hashlib
import json
import os
import sys
import zlib

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pkg = os.path.join(root, "inkling_tp")
files = {}
for name in sorted(os.listdir(pkg)):
    if name.endswith(".py"):
        files[f"inkling_tp/{name}"] = open(os.path.join(pkg, name)).read()
blob = json.dumps(files, sort_keys=True).encode()
build = hashlib.sha256(blob).hexdigest()[:12]
files["inkling_tp/BUILD"] = build
payload = base64.b64encode(zlib.compress(json.dumps(files).encode(), 9)).decode()
suffix = sys.argv[1] if len(sys.argv) > 1 else ""
cell = (
    "import base64,zlib,json,os,sys,importlib;"
    f'F=json.loads(zlib.decompress(base64.b64decode("{payload}")));'
    'R="/kaggle/working/inkling_tp_src";'
    "[(os.makedirs(os.path.dirname(os.path.join(R,k)),exist_ok=True),open(os.path.join(R,k),\"w\").write(v)) "
    "for k,v in F.items()];"
    # modules removed from the package since an earlier cell: delete them so the folder matches this build
    'S=[n for n in os.listdir(R+"/inkling_tp") if n.endswith(".py") and "inkling_tp/"+n not in F];'
    '[os.remove(R+"/inkling_tp/"+n) for n in S];'
    'S and print("removed stale modules:",*S);'
    "sys.path.insert(0,R);import inkling_tp.nb as nb;importlib.reload(nb);"
    f'print("inkling_tp build {build}: wrote",len(F),"files to",R)'
    + (";" + suffix if suffix else "")
)
sys.stdout.write(cell)
sys.stderr.write(f"build {build}, {len(cell)} characters\n")
