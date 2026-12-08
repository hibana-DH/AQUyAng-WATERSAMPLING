"""Rebuild the seven main and twenty supplementary figures from this plotting package."""
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    scripts = [f"figure{number}.py" for number in range(1, 8)] + [
        "plot_supp_priority.py",
        "plot_supp_remaining.py",
        "plot_supp_fig17_hongkong.py",
        "supplementary18_20.py",
    ]
    for name in scripts:
        print(f"Rendering {name}", flush=True)
        subprocess.run([sys.executable, "-B", str(root / "Plotting" / name)], cwd=root, check=True)
    print(f"Figures are in {root / 'RenderedFigures'}")


if __name__ == "__main__":
    main()
