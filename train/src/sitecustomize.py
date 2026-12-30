"""Register Δ-OPD and standard OPD in each worker that imports the verl losses."""

import sys

TRIGGER = "verl.trainer.distillation.losses"


def _load_patch() -> None:
    try:
        import delta_patch  # noqa: F401  Importing registers the two losses.
    except Exception as exc:
        print(f"[sitecustomize] delta_patch not loaded: {type(exc).__name__}: {exc}")


class _PatchAfterTriggerImport:
    """A one-shot meta-path finder that runs `_load_patch` after TRIGGER executes."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname != TRIGGER:
            return None
        try:
            sys.meta_path.remove(self)
        except ValueError:
            return None
        spec = None
        for finder in sys.meta_path:
            find_spec = getattr(finder, "find_spec", None)
            if find_spec is None:
                continue
            spec = find_spec(fullname, path, target)
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return spec

        loader = spec.loader
        original_exec_module = loader.exec_module

        def exec_module(module):
            original_exec_module(module)
            _load_patch()

        loader.exec_module = exec_module
        return spec


if TRIGGER in sys.modules:
    _load_patch()
else:
    sys.meta_path.insert(0, _PatchAfterTriggerImport())
