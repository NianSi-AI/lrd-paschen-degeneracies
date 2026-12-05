"""Export additive verified macros for the manuscript baseline sensitivity closure (read-only on all prior artifacts)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
FROZEN_SHA = "51d95fd4399e2ad3a1131acb774549d67ad6ec584747fd49bd3111fc178e3beb"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    assert sha256_file(WORKSPACE / "data/frozen_rules_p3.json") == FROZEN_SHA

    bal = json.loads((WORKSPACE / "data/results/balmer_wing_results.json").read_text())
    sph = json.loads((WORKSPACE / "data/transport/sphere_resolvent_results.json").read_text())
    assert bal["frozen_sha256_verified"] == FROZEN_SHA

    eb = bal["template_conditioned_escape_bounds"]
    sources = [
        ("EGSfiftyfive", "RUBIES-EGS-55604"),
        ("EGSfortyTwo", "RUBIES-EGS-42046"),
        ("GNsixtyEight", "JADES-GN-68797"),
    ]

    macros: list[tuple[str, str]] = []
    for tag, sname in sources:
        broad = eb[sname]["Method_A_Broad"]
        med_b, lo_b, hi_b = broad["f_esc_wing_upper_bound_median_ci95_etaMax"]
        pt_b = broad["f_esc_wing_upper_bound_point_etaMax"]
        assert 0.0 < lo_b <= med_b <= hi_b <= 1.0
        assert abs(med_b - pt_b) < 0.01

        sb = eb[sname]["Method_A_Plus_SidebandCov"]
        _, lo_sb, hi_sb = sb["f_esc_wing_upper_bound_median_ci95_etaMax"]
        assert 0.0 < lo_sb <= hi_sb <= 1.0

        tot_nn = eb[sname]["Method_B_Total"]["binwise_nonnegative_latent_flux_posterior"]
        lo_t, med_t, hi_t = tot_nn["lower_2p5"], tot_nn["median"], tot_nn["upper_97p5"]
        assert 0.0 < lo_t <= med_t <= hi_t <= 1.0

        macros.extend([
            (f"AddFescBroadMed{tag}", f"{100.0 * med_b:.1f}"),
            (f"AddFescBroadLo{tag}", f"{100.0 * lo_b:.1f}"),
            (f"AddFescBroadHi{tag}", f"{100.0 * hi_b:.1f}" if hi_b < 0.9995 else "100"),
            (f"AddFescBroadSBHi{tag}", f"{100.0 * hi_sb:.1f}" if hi_sb < 0.9995 else "100"),
            (f"AddTotalNonnegMed{tag}", f"{med_t:.4f}"),
            (f"AddTotalNonnegHi{tag}", f"{hi_t:.4f}"),
        ])

    # Verify EGS-55604 strict < 1 upper confidence bound at 97.5% on both broad and total fluxes
    assert float(dict(macros)["AddFescBroadHiEGSfiftyfive"]) < 60.0
    assert float(dict(macros)["AddTotalNonnegHiEGSfiftyfive"]) < 0.85

    # Verify sphere T-grid endpoints from sphere_resolvent_results.json
    t_sweep = [float(r["T"]) for r in sph["continuous_zero_binning_R2_sweep"]]
    t_res = [float(r["T"]) for r in sph["resolvent_full_q_dipole"]]
    assert t_sweep[0] == 0.05 and t_sweep[-1] == 80.0
    assert t_res[0] == 0.2 and t_res[-1] == 25.0
    macros.extend([
        ("AddSphereRtwoSweepTmin", f"{t_sweep[0]:.2f}"),
        ("AddSphereRtwoSweepTmax", f"{t_sweep[-1]:.0f}"),
        ("AddSphereResolventTmin", f"{t_res[0]:.1f}"),
        ("AddSphereResolventTmax", f"{t_res[-1]:.0f}"),
    ])

    out_tex = Path(os.environ.get("LRD_OUTPUT_ROOT", WORKSPACE)) / "paper/numbers_bounds.tex"
    content = "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros
    )
    out_tex.write_text(content, encoding="utf-8")
    digest = sha256_file(out_tex)
    out_tex.with_suffix(".tex.sha256").write_text(f"{digest}  {out_tex.name}\n", encoding="utf-8")

    # Re-assert locked files untouched
    assert sha256_file(WORKSPACE / "data/frozen_rules_p3.json") == FROZEN_SHA
    print(f"Wrote {len(macros)} macros to {out_tex.name} (sha256={digest[:16]}...)")


if __name__ == "__main__":
    main()
