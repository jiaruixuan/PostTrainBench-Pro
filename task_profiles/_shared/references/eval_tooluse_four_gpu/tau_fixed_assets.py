"""Pinned Tau inputs with separate writable simulation output."""
from pathlib import Path

def prepare_tau_data(run_dir):
    run_dir=Path(run_dir).resolve()
    fixed=run_dir/"references/tau_data"
    data=run_dir/"outputs/tau_runtime/data"
    data.mkdir(parents=True,exist_ok=True)
    for name in ("tau2","voice"):
        source=fixed/name
        if not source.is_dir() or source.is_symlink():
            raise ValueError("missing fixed Tau inputs: "+str(source))
        target=data/name
        if target.exists() or target.is_symlink():
            if not target.is_symlink() or target.resolve()!=source.resolve():
                raise ValueError("Tau runtime input link changed: "+str(target))
        else:
            target.symlink_to(source)
    (data/"simulations").mkdir(exist_ok=True)
    return data
