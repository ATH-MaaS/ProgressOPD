"""Put the training modules, the vendored verl and the harness on the path.

    cd <repo> && python3 -m pytest train/tests

The tests import by bare module name, the same way the trainer does with
`PYTHONPATH=train/src:verl:eval/src`.
"""
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent.parent
for _p in (_REPO / "train" / "src", _REPO / "verl", _REPO / "eval" / "src"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)
