import sys
from pathlib import Path

from fastapi import FastAPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.main import app as backend  # noqa: E402

app = FastAPI()
app.mount("/api", backend)
