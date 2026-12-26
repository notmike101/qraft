"""Compile the isolated Q8 activation layout with the installed CUDA 13.3 NVVM library."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys


def compile_ir(out):
    lib = ct.CDLL(str(Path(os.environ["CUDA_PATH"])/"nvvm/bin/x64/nvvm64_40_0.dll"))
    version = ct.c_int()
    target = b"compute_86"
    assert lib.nvvmLLVMVersion(target,ct.byref(version))==0 and version.value==7
    print("compute_86 LLVM dialect",version.value)
    program = ct.c_void_p()
    assert lib.nvvmCreateProgram(ct.byref(program))==0

    def result(key):
        size = ct.c_size_t()
        assert getattr(lib,"nvvmGet"+key+"Size")(program,ct.byref(size))==0
        data = ct.create_string_buffer(size.value)
        assert getattr(lib,"nvvmGet"+key)(program,data)==0
        return data.value
    try:
        source = Path("tests/zip_positions.ll").read_bytes()
        assert lib.nvvmAddModuleToProgram(program,source,ct.c_size_t(len(source)),b"zip4")==0
        options = (ct.c_char_p*1)(b"-arch="+target)
        for action in (lib.nvvmVerifyProgram,lib.nvvmCompileProgram):
            rc = action(program,1,options)
            if rc:
                raise ValueError(rc,result("ProgramLog").decode())
        ptx = result("CompiledResult")
    finally:
        lib.nvvmDestroyProgram(ct.byref(program))
    assert b".entry zip4" in ptx
    out.mkdir(exist_ok=False)
    (out/"zip4.ptx").write_bytes(ptx)
    subprocess.run(["ptxas","-arch=sm_86","-v",out/"zip4.ptx","-o",out/"zip4.cubin"],check=True)


if __name__=="__main__":
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit("pass a new build directory and enable assertions")
    compile_ir(Path(sys.argv[1]))
