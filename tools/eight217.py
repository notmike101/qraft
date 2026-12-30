"""Check ordinary, packed and eight-lane readers in the complete recurrent step."""
from pathlib import Path
from lane106 import main

EXE = Path("build/paired209/eight_delta.exe")
BINARY = "e3af9973d7ee6d07a8f26cc8b9fd56cebcba540d552c4317655817263b33d52a"


if __name__=="__main__":
    main(217,EXE,BINARY)
