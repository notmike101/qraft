"""Produce independent reference values using the ggml b12973 CPU readers."""
from ctypes import (CDLL, CFUNCTYPE, POINTER, Structure, c_bool, c_char_p,
                    c_float, c_int, c_int64, c_size_t, c_void_p)
from pathlib import Path
import sys
from layout224 import directory, TYPES


class Traits(Structure):
    _fields_ = [("name", c_char_p), ("block", c_int64), ("interleave", c_int64),
                ("size", c_size_t), ("quantized", c_bool), ("to_float", c_void_p)]


def samples(runtime, root, medium=False, small=False):
    lib = CDLL(str(runtime.resolve() / "ggml-base.dll"))
    lib.ggml_get_type_traits.argtypes = [c_int]
    lib.ggml_get_type_traits.restype = POINTER(Traits)
    tensors = {}
    first = "UD-Q5_K_S" if small else "UD-Q5_K_M" if medium else "UD-Q5_K_XL"
    for folder,pattern in ((first,"*00001-of*.gguf"),("UD-Q5_K_XL","*00002-of*.gguf")):
        f, = (root/folder).glob(pattern)
        with f.open("rb") as handle:
            base, records = directory(handle.read(16 << 20))
        for name, (_, kind, pos) in records.items():
            tensors[name] = f, base+pos, kind
    token = ("token_embd","Q8_0",2176) if small else (
        "token_embd","Q5_K" if medium else "Q6_K",1408 if medium else 1680)
    def rows():
        for i in (0, 5555, 248077, 248319):
            for name,kind,stride in (token,("per_layer_token_embd","Q5_1",1536),("output","Q8_0",2176)):
                yield i,name,kind,stride
        if small:
            for layer in (0,7):
                for role in ("gate","up"):
                    for row in (0,5555,65535,131071):
                        yield row,f"blk.{layer}.ffn_{role}_exps","IQ4_XS",1088
    for i,name,kind,stride in rows():
        f, pos, fmt = tensors[name+".weight"]
        assert fmt == kind
        t = lib.ggml_get_type_traits(TYPES.index(fmt)).contents
        assert t.name.decode().upper() == kind and t.to_float and t.size*2048 == t.block*stride
        with f.open("rb") as handle:
            handle.seek(pos + i*stride)
            data = handle.read(stride)
            assert len(data) == stride
        result = (c_float*2048)()
        CFUNCTYPE(None, c_void_p, POINTER(c_float), c_int64)(t.to_float)(data, result, 2048)
        yield bytes(result)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    if sys.argv[4:] not in ([],["--medium"],["--small"]):
        raise SystemExit("gold233.py runtime revision-root destination [--medium|--small]")
    data = b"".join(samples(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[4:]==["--medium"], sys.argv[4:]==["--small"]))
    with open(sys.argv[3], "xb") as stream:
        stream.write(data)
