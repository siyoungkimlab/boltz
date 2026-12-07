"""Old name of gaff_params.py, kept so that scripts written before the rename
(2026-12-05) keep working, as an import and as a file. Use gaff_params."""

import sys

try:
    from . import gaff_params as _real
except ImportError:  # loaded as a file: no package around it
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        "gaff_params", Path(__file__).with_name("gaff_params.py"))
    _real = importlib.util.module_from_spec(_spec)
    sys.modules.setdefault("gaff_params", _real)
    _spec.loader.exec_module(_real)

if __name__ == "__main__":
    sys.exit(_real.main(sys.argv[1:]))

# Both ways of loading see the real module's names: an import gets the module
# itself, a load by path gets them copied onto this one.
globals().update({k: v for k, v in vars(_real).items() if not k.startswith("__")})
sys.modules[__name__] = _real
