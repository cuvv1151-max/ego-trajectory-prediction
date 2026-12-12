from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts"
OUT.mkdir(exist_ok=True)
CFG = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
