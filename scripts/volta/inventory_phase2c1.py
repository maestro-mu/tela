#!/usr/bin/env python3
"""Hash the native closure and summarize sm70 binary/notice provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from collect_phase2c import digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",type=Path,default=Path("build-volta-component"))
    parser.add_argument("--cat-root",type=Path,required=True)
    parser.add_argument("--cutlass-root",type=Path,required=True)
    args=parser.parse_args()
    build=args.build.resolve()
    paths=set()
    for obj in ["compat.cu.o","compat/leaf.cu.o","compat/prepare.cu.o","compat/component.cpp.o"]:
        output=subprocess.check_output(["ninja","-C",str(build),"-t","deps","CMakeFiles/h3_volta.dir/src/kernels/attn/"+obj],text=True)
        paths.update(Path(line.strip()).resolve() for line in output.splitlines() if line.startswith("    "))
    if not paths or any("/torch/" in str(p) or "/ATen/" in str(p) or "/c10/" in str(p) for p in paths):
        raise ValueError("missing closure or unexpected Torch dependency")
    headers=[]
    roots={"1Cat":args.cat_root.resolve(),"CUTLASS":args.cutlass_root.resolve()}
    for path in sorted(paths):
        for source,root in roots.items():
            if path.is_relative_to(root):headers.append(dict(source=source,path=str(path.relative_to(root)),sha256=digest(path),bytes=path.stat().st_size))
    binary=build/"test_volta_component"
    sass=subprocess.check_output(["cuobjdump","--dump-sass",str(binary)],text=True)
    ldd=subprocess.check_output(["ldd",str(binary)],text=True)
    report=dict(header_closure=headers,external_header_count=len(headers),total_dependencies=len(paths),
        binary_sha256=digest(binary),sass_sha256=hashlib.sha256(sass.encode()).hexdigest(),native_ldd=ldd,
        sass_hmma_lines=sum("HMMA" in line for line in sass.splitlines()),
        sass_ldmatrix_lines=sum("LDSM" in line for line in sass.splitlines()),
        sass_cp_async_lines=sum("LDGSTS" in line for line in sass.splitlines()),
        compiler=subprocess.check_output(["nvcc","--version"],text=True),
        gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version,memory.total,memory.used,power.limit,clocks.sm,clocks.mem,ecc.mode.current,ecc.errors.uncorrected.volatile.total","--format=csv"],text=True),
        external_head={name:subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip() for name,root in roots.items()},
        notice_sha256={p.name:digest(p) for p in (build/"notices").iterdir()},
        component_sha256={str(p):digest(p) for p in list(Path("native/src/kernels/attn/compat").glob("*"))+
            [Path("native/src/kernels/attn/compat.h"),Path("native/src/kernels/attn/compat.cu"),Path("native/tests/volta/component.cpp"),Path("native/tests/volta/component_oracle.h")] if p.is_file()})
    if not report["external_header_count"] or not report["sass_hmma_lines"] or report["sass_ldmatrix_lines"] or report["sass_cp_async_lines"] or any(s in ldd.lower() for s in ["libtorch","libc10"]):
        raise ValueError("native closure or ISA gate failed")
    (build/"results"/"inventory.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":main()
