"""Verify the same instruction streams across four recurrent block sizes."""
from pathlib import Path
from lane106 import main

EXE = Path("build/paired209/block_delta.exe")
BINARY = "a69fb321db18c4880d7ee3fc41c10fa095655663de34097d285f690471a162a9"


if __name__=="__main__":
    main(216,EXE,BINARY)
