"""Build numerical macros, vector figures, and manuscript PDF in an empty build directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent

EXPECTED_FROZEN_SHA = "51d95fd4399e2ad3a1131acb774549d67ad6ec584747fd49bd3111fc178e3beb"
EXPECTED_NUMBERS_SHA = "3f769bfa856252f92433288ade0a78493d2debc57befe05d7ac21f42a1fd0caf"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs() -> None:
    frozen_path = ROOT / "data" / "frozen_rules_p3.json"
    assert sha256_file(frozen_path) == EXPECTED_FROZEN_SHA, "frozen_rules_p3.json SHA-256 mismatch."
    rules = json.loads(frozen_path.read_text(encoding="utf-8"))

    data_files = rules["data_manifest_hash"]["files"]
    for rel_key, exp_sha in data_files.items():
        fpath = ROOT / rel_key
        assert fpath.exists(), f"Missing input file {rel_key}"
        assert sha256_file(fpath) == exp_sha, f"SHA-256 mismatch on {rel_key}"
    comb_data = hashlib.sha256(
        "|".join(f"{k}:{v}" for k, v in sorted(data_files.items())).encode("utf-8")
    ).hexdigest()
    assert comb_data == rules["data_manifest_hash"]["combined_sha256"]

    code_files = rules["analysis_code_hash"]["files"]
    for rel_key, exp_sha in code_files.items():
        cpath = ROOT / rel_key
        assert cpath.exists(), f"Missing script {rel_key}"
        assert sha256_file(cpath) == exp_sha, f"SHA-256 mismatch on {rel_key}"
    comb_code = hashlib.sha256(
        "|".join(f"{k}:{v}" for k, v in sorted(code_files.items())).encode("utf-8")
    ).hexdigest()
    assert comb_code == rules["analysis_code_hash"]["combined_sha256"]


def find_tex_bin(tool: str) -> str:
    extra_dirs = [
        "/usr/local/texlive/2023/bin/universal-darwin",
        "/usr/local/texlive/2023/bin/x86_64-linux",
        "/Library/TeX/texbin",
    ]
    search_path = os.pathsep.join(extra_dirs + [os.environ.get("PATH", "")])
    resolved = shutil.which(tool, path=search_path)
    if not resolved:
        raise RuntimeError(f"Required TeX executable '{tool}' not found on PATH.")
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="Compile build/main.pdf with pdflatex and bibtex")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Recompute all radiative-transfer, slab, Monte Carlo, and forecast JSON tables from scratch",
    )
    args = parser.parse_args()

    build = ROOT / "build"
    if build.exists() and any(build.iterdir()):
        parser.error("Use a fresh checkout or move the existing build/ directory aside.")
    (build / "figures").mkdir(parents=True, exist_ok=True)
    (build / "mpl-cache").mkdir(parents=True, exist_ok=True)

    verify_inputs()
    print("[1/4] Verified protocol and input manifest SHA-256 checksums.")

    stage = build / "stage"
    for sub in ("data", "src"):
        shutil.copytree(ROOT / sub, stage / sub)
    (stage / "paper").mkdir(parents=True, exist_ok=True)
    (stage / "figures").mkdir(parents=True, exist_ok=True)

    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(build / "mpl-cache"),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "LRD_OUTPUT_ROOT": str(stage),
    }
    src_dir = stage / "src"

    if args.full:
        print("[2/4] Recomputing radiative-transfer, slab, population, Balmer, and Paschen suites ...")
        for script_name in (
            "forward_models.py",
            "competing_slab.py",
            "balmer_wings.py",
            "population_covariance.py",
            "paschen_forecasts.py",
            "make_numbers_core.py",
            "closure_sensitivity.py",
            "extreme_mc_tp2.py",
            "paschen_width_matched.py",
            "make_numbers_bounds.py",
            "make_numbers_microphysics.py",
        ):
            subprocess.run([sys.executable, "-B", str(src_dir / script_name)], cwd=stage, env=env, check=True)
    else:
        print("[2/4] Reconstructing and verifying numerical macros ...")
        subprocess.run([sys.executable, "-B", str(src_dir / "make_numbers_core.py")], cwd=stage, env=env, check=True)
        export_snip = (
            "import json, sys; from pathlib import Path; "
            "ws = Path.cwd(); sys.path.insert(0, str(ws / 'src')); "
            "import closure_sensitivity as cs, extreme_mc_tp2 as em, paschen_width_matched as pw; "
            "rdir = ws / 'data' / 'results'; "
            "cs.export_extended_macros(json.loads((rdir / 'closure_sensitivity_checks.json').read_text())); "
            "em.export_macros(json.loads((rdir / 'extreme_mc_and_tp2_checks.json').read_text())); "
            "d_pw = json.loads((rdir / 'width_matched_paschen_results.json').read_text()); "
            "pw.export_paschen_macros(d_pw['saha_shell_microphysics'], d_pw)"
        )
        subprocess.run([sys.executable, "-B", "-c", export_snip], cwd=stage, env=env, check=True)
        subprocess.run([sys.executable, "-B", str(src_dir / "make_numbers_bounds.py")], cwd=stage, env=env, check=True)
        subprocess.run([sys.executable, "-B", str(src_dir / "make_numbers_microphysics.py")], cwd=stage, env=env, check=True)

    part_names = (
        "numbers_core.tex",
        "numbers_ext.tex",
        "numbers_mc.tex",
        "numbers_paschen.tex",
        "numbers_bounds.tex",
        "numbers_microphysics.tex",
    )
    macro_lines: list[str] = []
    seen_names: set[str] = set()
    prefix = "\\newcommand{\\"
    for pname in part_names:
        for line in (stage / "paper" / pname).read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith(prefix) and "}{" in s and s.endswith("}"):
                mname = s[len(prefix):s.index("}{")]
                assert mname not in seen_names, f"Duplicate macro {mname}"
                seen_names.add(mname)
                macro_lines.append(s)
    assert len(macro_lines) == 1216, f"Expected 1216 macros, got {len(macro_lines)}"
    numbers_tex = build / "numbers.tex"
    numbers_tex.write_text("\n".join(macro_lines) + "\n", encoding="utf-8")
    if EXPECTED_NUMBERS_SHA != "__NUMBERS_SHA__":
        assert sha256_file(numbers_tex) == EXPECTED_NUMBERS_SHA, f"numbers.tex SHA-256 mismatch: {sha256_file(numbers_tex)}"
    print(f"      Verified {len(macro_lines)} macros in build/numbers.tex.")

    print("[3/4] Regenerating publication vector figures ...")
    subprocess.run([sys.executable, "-B", str(src_dir / "figures_main.py")], cwd=stage, env=env, check=True)
    subprocess.run([sys.executable, "-B", str(src_dir / "figure4_paschen.py")], cwd=stage, env=env, check=True)
    for fig_name in (
        "fig1_transport_stokes_bounds.pdf",
        "fig2_multilevel_ablation_slab.pdf",
        "fig3_native_pixel_confrontation.pdf",
        "fig4_paschen_forecasts.pdf",
    ):
        src_fig = stage / "figures" / fig_name
        assert src_fig.exists() and src_fig.stat().st_size > 10_000, f"Missing figure {fig_name}"
        shutil.copy2(src_fig, build / "figures" / fig_name)

    shutil.rmtree(stage)
    shutil.rmtree(build / "mpl-cache")

    for name in ("main.tex", "references.bib"):
        shutil.copy2(ROOT / "manuscript" / name, build / name)

    if args.pdf:
        print("[4/4] Typesetting build/main.pdf ...")
        pdflatex = find_tex_bin("pdflatex")
        bibtex = find_tex_bin("bibtex")
        tex_env = {
            **env,
            "PATH": os.pathsep.join([str(Path(pdflatex).parent), os.environ.get("PATH", "")]),
        }
        subprocess.run([pdflatex, "-halt-on-error", "-interaction=nonstopmode", "main.tex"], cwd=build, env=tex_env, check=True, stdout=subprocess.DEVNULL)
        subprocess.run([bibtex, "main"], cwd=build, env=tex_env, check=True, stdout=subprocess.DEVNULL)
        for _ in range(3):
            subprocess.run([pdflatex, "-halt-on-error", "-interaction=nonstopmode", "main.tex"], cwd=build, env=tex_env, check=True, stdout=subprocess.DEVNULL)
        log_txt = (build / "main.log").read_text(encoding="latin-1")
        assert (build / "main.pdf").exists() and "Undefined" not in log_txt and "LaTeX Warning:" not in log_txt
        print(f"      Built {build / 'main.pdf'}.")
    else:
        print("[4/4] Skipped PDF compilation (pass --pdf to build build/main.pdf).")

    bad = [p for p in ROOT.rglob("*") if p.name in ("__pycache__", ".DS_Store") or p.suffix in (".pyc", ".pyo")]
    assert not bad, f"Unexpected cache files: {bad}"


if __name__ == "__main__":
    main()
