"""Old name of mmff_params.py, kept so that scripts written before the rename
(2026-12-05) keep working, as an import and as a file. Use mmff_params."""

import sys

try:
    from . import mmff_params as _real
except ImportError:  # loaded as a file: no package around it
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        "mmff_params", Path(__file__).with_name("mmff_params.py"))
    _real = importlib.util.module_from_spec(_spec)
    sys.modules.setdefault("mmff_params", _real)
    _spec.loader.exec_module(_real)

if __name__ == "__main__":
    sys.exit(_real.main(sys.argv[1:]))

# Both ways of loading see the real module's names: an import gets the module
# itself, a load by path gets them copied onto this one.
globals().update({k: v for k, v in vars(_real).items() if not k.startswith("__")})
sys.modules[__name__] = _real
