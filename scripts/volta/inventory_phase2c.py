#!/usr/bin/env python3
"""Record the actual native header closure and binary dependency/SASS evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


def digest(path):
    with path.open("rb") as handle:return hashlib.file_digest(handle,"sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cat-root",type=Path,required=True)
    parser.add_argument("--cutlass-root",type=Path,required=True)
    parser.add_argument("--results",type=Path,default=Path("build-volta-phase2c/results"))
    args=parser.parse_args()
    deps=shlex.split((args.results/"dense-headers.d").read_text().replace("\\\n"," "))[2:]
    rows=[]
    for dep in sorted(set(deps)):
        path=Path(dep).resolve()
        for name,root in [("1Cat",args.cat_root.resolve()),("CUTLASS",args.cutlass_root.resolve())]:
            if path.is_relative_to(root):rows.append(dict(source=name,path=str(path.relative_to(root)),sha256=digest(path),bytes=path.stat().st_size))
    if not rows or any("ATen" in dep or "/torch/" in dep or "/c10/" in dep for dep in deps):
        raise ValueError("unexpected native dependency closure")
    binary=Path("build-volta-dense/test_volta_dense")
    ldd=subprocess.check_output(["ldd",str(binary)],text=True)
    sass=subprocess.check_output(["cuobjdump","--dump-sass",str(binary)],text=True)
    output=dict(header_closure=rows,total_dependency_headers=len(set(deps)),external_header_count=len(rows),
        native_binary_sha256=digest(binary),native_ldd=ldd,compiler=subprocess.check_output(["nvcc","--version"],text=True),
        sass_sha256=hashlib.sha256(sass.encode()).hexdigest(),sass_hmma_lines=sum("HMMA" in line for line in sass.splitlines()),
        sass_ldmatrix_lines=sum("LDSM" in line for line in sass.splitlines()),sass_cp_async_lines=sum("LDGSTS" in line for line in sass.splitlines()),
        licenses={"1Cat":digest(args.cat_root/"flash-attention-v100/LICENSE"),"CUTLASS":digest(args.cutlass_root/"LICENSE.txt")})
    (args.results/"native-inventory.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":main()
