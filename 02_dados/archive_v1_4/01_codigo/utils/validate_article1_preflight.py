"""Read-only preflight validation for the Article 1 confirmatory campaign."""
from __future__ import annotations

import importlib.metadata
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "01_codigo" / "mobo" / "config.json"
INITIAL = ROOT / "02_dados" / "resultados_mobo" / "openmc_results_ready.csv"
PROTOCOL = ROOT / "03_artigos" / "artigo_01_heuristica" / "protocol_article1_confirmatory.md"


def fail(message: str) -> None:
    print(f"FAIL: {message}")
    raise SystemExit(1)


def version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "MISSING"


def main() -> None:
    for path in (CONFIG, INITIAL, PROTOCOL):
        if not path.is_file():
            fail(f"required file missing: {path.relative_to(ROOT)}")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    required = {"n_inicial": 50, "n_iteracoes": 20, "lote": 1, "n_obj": 4}
    for key, expected in required.items():
        if config.get(key) != expected:
            fail(f"config {key}={config.get(key)!r}; expected {expected!r}")
    reference = config.get("fixed_ref_point")
    if not isinstance(reference, list) or len(reference) != 4:
        fail("fixed_ref_point must contain four physical objective values")
    packages = {name: version(name) for name in ("openmc", "botorch", "gpytorch", "pymoo", "torch")}
    missing = [name for name, value in packages.items() if value == "MISSING"]
    if missing:
        fail(f"missing dependencies: {', '.join(missing)}")
    print("PASS: Article 1 preflight")
    print(f"Python: {sys.version.split()[0]}")
    print("Packages: " + ", ".join(f"{k}={v}" for k, v in packages.items()))
    print("Confirmatory seeds: 44-49 (6 new matched pairs; 20 iterations x batch size 1)")
    print("Production policy fidelity: 100 batches, 20 inactive batches, 1,000,000 particles")
    print("Reference analysis: frozen physical HV reference point; no independent reference campaign")
    print("No simulation was started and no data were modified.")


if __name__ == "__main__":
    main()
