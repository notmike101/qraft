"""Verify that the memory changes kept all CUDA kernels bit-identical."""
import sys

from isa84 import check, compare
from opening58 import B, read
from session85 import NATIVE, BINARY, save


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if sys.argv[1:]==["export"]:
        save("instructions",list(compare(NATIVE,BINARY)))
    else:
        assert len(sys.argv)==1
    check(85)
    assert read(B/"v85-instructions.csv")==read(B/"v84-instructions.csv")
