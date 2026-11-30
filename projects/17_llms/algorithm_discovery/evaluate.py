"""evaluate a program on the evaluation server: python evaluate.py solve.py"""

import shutil
import sys
import time
import uuid
from pathlib import Path

program = Path(sys.argv[1] if len(sys.argv) > 1 else "solve.py")
box = Path(__file__).resolve().parent.parent
name = f"{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
shutil.copy(program, box / "outbox" / f"{name}.tmp")
(box / "outbox" / f"{name}.tmp").rename(box / "outbox" / f"{name}.py")
print("submitted, waiting for the evaluation server ...", flush=True)
answer = box / "inbox" / f"{name}.txt"
while not answer.exists():
    time.sleep(2)
print(answer.read_text())
