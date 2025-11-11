from pathlib import Path
import os
DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
MODELS_DIR = Path("/models")
CONFIG_DIR = Path("/config")
