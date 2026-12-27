"""Démonstration de la dérive en 5 phases (étape A8).

python -m scripts.demo_drift           pause entre les phases (soutenance)
python -m scripts.demo_drift --fast    sans pause (répétition)
python -m scripts.demo_drift --backup  plan B : ouvre le dernier rapport généré
"""
import argparse
import webbrowser
from pathlib import Path

from scripts.make_sample_data import make_log

OUT = Path("reports/demo")
FEATURES = ["brightness_mean", "sharpness", "noise_level", "model_confidence"]


def phase(number: int, title: str, fast: bool) -> None:
    if number > 1 and not fast:
        input("\n[Entrée pour continuer]")
    print(f"\n=== Phase {number}/5 : {title} ===")


def show(report: Path, open_browser: bool) -> None:
    print(f"Rapport : {report}")
    if open_browser:
        webbrowser.open(report.resolve().as_uri())


def backup(open_browser: bool) -> None:
    reports = sorted(OUT.glob("drift-*.html"))
    if not reports:
        raise SystemExit("Aucun rapport de secours : lancez d'abord --fast.")
    print("PLAN B : rapport généré auparavant.")
    show(reports[-1], open_browser)


def run(fast: bool, open_browser: bool) -> None:
    # Import ici pour que le plan B marche même si Evidently est cassé
    from src.monitoring.report import build_report

    OUT.mkdir(parents=True, exist_ok=True)
    ref_path, cur_path = OUT / "reference.csv", OUT / "current.csv"

    phase(1, "situation normale", fast)
    reference = make_log(500, 0.0, 42, "2026-12-01")
    reference.to_csv(ref_path, index=False)
    print(f"{len(reference)} prédictions de référence (simulées).")

    phase(2, "injection d'une dérive (images plus sombres et floues)", fast)
    current = make_log(300, 1.0, 43, "2026-12-20")
    current.to_csv(cur_path, index=False)
    print(f"{len(current)} nouvelles prédictions (simulées).")

    phase(3, "comparaison", fast)
    shift = (current[FEATURES].mean() - reference[FEATURES].mean()).abs()
    shift /= reference[FEATURES].std()
    for name in FEATURES:
        print(f"  {name:<18} écart de la moyenne : {shift[name]:.1f} écart-type")

    phase(4, "rapport Evidently", fast)
    show(build_report(ref_path, cur_path, OUT), open_browser)

    phase(5, "réaction (NON IMPLÉMENTÉE, à expliquer à l'oral)", fast)
    print("Prévu : alerte Prometheus, réentraînement Prefect, bascule Blue/Green.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="sans pause")
    parser.add_argument("--backup", action="store_true", help="plan B")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.backup:
        backup(not args.no_browser)
        return
    try:
        run(args.fast, not args.no_browser)
    except Exception as error:  # la démo ne doit pas s'arrêter devant le jury
        print(f"Erreur : {error}")
        backup(not args.no_browser)


if __name__ == "__main__":
    main()
