import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
VALIDATOR = REPO.parent / "materials" / "foundry" / "foundry_validate.py"


@pytest.mark.skipif(os.environ.get("TRIAGEMATE_SKIP_PACK_TESTS") == "1",
                    reason="switched off by TRIAGEMATE_SKIP_PACK_TESTS=1")
def test_foundry_validator_passes():
    assert VALIDATOR.exists(), f"validator not found at {VALIDATOR}"
    out = subprocess.run([sys.executable, str(VALIDATOR), str(REPO)], capture_output=True, text=True,
                         check=False)
    assert out.returncode == 0, out.stdout


def test_manifest_is_suggest_only():
    m = yaml.safe_load((REPO / "foundry" / "app.yaml").read_text())
    assert m["governance"]["autonomyLevel"] == "L0"
    assert m["governance"]["dataClassification"] == "confidential"
    assert m["services"]["web"] == {"role": "web", "healthPath": "/health", "port": 8000}
