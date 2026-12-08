"""Writes a compact hardware/software environment summary to results/tables/environment.json."""
import json, os, platform, subprocess, sys
import matplotlib, numpy, pandas, scipy, sklearn
from common import TABLES

def cpu():
    try:
        return next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        return platform.processor()

mem = None
try:
    mem = round(int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal"))) / 1024**2, 1)
except Exception:
    pass
info = {"os": platform.platform(), "python": sys.version.split()[0], "cpu": cpu(), "logical_cores": os.cpu_count(),
        "ram_gb": mem, "numpy": numpy.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
        "gpu_used": False, "random_seed": 42,
        "parallelism": "LogReg/NB searches n_jobs=-1 (16); kNN 4; trees/ensembles 6; Q5 kNN CV folds serial"}
(TABLES / "environment.json").write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
