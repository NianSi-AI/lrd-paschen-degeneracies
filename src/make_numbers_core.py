"""pipeline baseline paper macros, physical figures and deterministic release verification."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get("LRD_OUTPUT_ROOT", WORKSPACE)).resolve()
DATA = Path("data/results")
FROZEN = "51d95fd4399e2ad3a1131acb774549d67ad6ec584747fd49bd3111fc178e3beb"
INPUTS = {
    "freeze":"data/frozen_rules_p3.json",
    "sphere":"data/transport/sphere_resolvent_results.json",
    "mirror":"data/transport/stokes_dichotomy_summary.json",
    "op":"data/transport/multilevel_ablation_results.json",
    "check":"data/transport/transport_closure_summary.json",
    "power":"data/transport/power_analysis_results.json",
    "qtab":DATA/"quantum_continuum_opacity_table.json",
    "slab":DATA/"competing_slab_and_cavity.json",
    "bal":DATA/"balmer_wing_results.json",
    "pop":DATA/"population_covariance_results.json",
    "pa":DATA/"paschen_baseline_results.json",
}
PAIRS={"SLTEvsV":"S_LTE_vs_V","SLTEcbarOnevsV":"S_LTE_cbar1_vs_V","SFFvsV":"S_FF_vs_V",
       "SVvsV":"SV_vs_V","SVvsSLTE":"SV_vs_S_LTE","SLTEvsVpl":"S_LTE_vs_V_powerlaw"}
FAMILIES={"Suntuned":"S_untuned","Stuned":"S_finetuned","Vfunnel":"V_funnel","SVhybrid":"SV_hybrid"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def write_json(p, payload):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")


def lookup(obj, route):
    for key in route.split("/") if route else ():
        obj=obj[int(key)] if isinstance(obj,list) else obj[key]
    return obj


def bounds_round(value, upper):
    return float(Decimal(str(value)).quantize(Decimal(".001"),rounding=ROUND_CEILING if upper else ROUND_FLOOR))


def inputs(root=OUTPUT_ROOT):
    paths={k:(root if DATA in Path(p).parents else WORKSPACE)/p for k,p in INPUTS.items()}
    assert sha(paths["freeze"]) == FROZEN
    art={k:read(p) for k,p in paths.items()}
    assert all(art[k]["frozen_sha256_verified"] == FROZEN for k in ("qtab","slab","bal","pop","pa"))
    return paths,art


def export_macros(paths, art):
    records={}
    def add(name,route,fmt,transform=None,description=None):
        key,_,field=route.partition("/")
        value=lookup(art[key],field)
        raw=transform(value) if transform else value
        assert name not in records and re.fullmatch("[A-Za-z]+",name)
        records[name]={"file":str(INPUTS[key]),"field":field,"derivation":description,"format":fmt,"expected":format(raw,fmt)}
    def group(root,d):
        for name,(field,fmt) in d.items():
            add(name,root+"/"+field,fmt)
    add("FrozenProtoSHAshort","freeze","",lambda x:sha(paths["freeze"])[:12],"SHA256, first 12 characters")
    add("JointFWERbooleUB","freeze/primary_endpoints/Tier_II_Global_Verdict",".2f",
        lambda x:float(re.search(r"alpha_global\s*=\s*([0-9.]+)",x).group(1)),"extract alpha_global")
    thin="sphere/exact_analytical_thin_limits/"
    for prefix in ("Iso","Dip"):
        p=prefix.lower()
        add("Rtwo"+prefix+"ThinExact",thin+"R2_"+p+"_T0_exact",".4f")
        add("Rtwo"+prefix+"MinNum","sphere/continuous_zero_binning_R2_sweep",".4f",lambda rows:min(r["R2_"+p+"_continuous_exact"] for r in rows),"minimum of "+p+" R2")
    for label,tau in (("zero","0.0"),("mid","1.5"),("opt","2.6"),("high","8.0")):
        path="slab/baffled_cavity_actual_thermal_width_i60/tau_b="+tau+"/"
        add("CavityEquivFWHM"+label+"Kms",path+"fwhm_gaussian_equiv_Te1e4_kms",".0f")
        if label=="opt":
            add("CavityPlinOptPct",path+"P_lin_60deg_pct",".1f"); add("CavityPlinOptSePct",path+"P_lin_60deg_se_pct",".1f")
    for label,inc in (("ThirtyFive",35),("Sixty",60),("Ninety",90)):
        add("PolarMirPlin"+label+"Pct",f"mirror/polar_biconical_mirror_30deg_tau0.4_eclipsed_torus/i={inc}deg/P_lin_single_scatter_pct",".1f")
    fields={"Rba":"R_beta_alpha","Rpa":"R_Paa_alpha","Dwc":"D_wing_over_core"}
    for suffix,field in fields.items():
        add("CSabl"+suffix,"op/ablation_self_consistent_tauHa_7p25_tauHb/A=DopplerGauss_R=Reset/CS/"+field,".3f")
    add("LeibnizCosineSim","check/G4/G4_1_leibniz_L2_non_orthogonality/cosine_similarity_t1_t2",".3f")
    slab_modes={"Unif":"Uniform_Cospatial","Jrad":"SelfConsistent_Jrad_Weighted","Outer":"Outer_Skin_z2","Detached":"Detached_Outer_Skin_z_gt_0p92H"}
    for label,k in slab_modes.items():
        for suff,field in fields.items():
            if suff=="Dwc" and label not in ("Unif","Detached"):continue
            add("Slab"+label+suff,"slab/exact_competing_1d_E3_slab/HaRes_True_Nz_convergence/"+k+"/Nz=96/"+field,".3f" if suff=="Dwc" else ".4f")
            if suff!="Dwc" and label in ("Unif","Detached"):
                add("SlabNoHaRes"+label+suff,"slab/exact_competing_1d_E3_slab/HaRes_False_Nz48_control/"+k+"/"+field,".4f")
    add("PureHetaMin","qtab/eta_pure_H_min_exact",".3f",lambda v:bounds_round(v,False),"floor to .001")
    add("PureHetaMax","qtab/eta_pure_H_max_exact",".3f",lambda v:bounds_round(v,True),"ceil to .001")
    for name,branch,l,t,fmt in (("HaHbLTEtenK","HI_LTE_bf_ff","Ha",10000,".3f"),("PabHbLTEtenK","HI_LTE_bf_ff","Pab",10000,".2f"),("PaaHbLTEtenK","HI_LTE_bf_ff","Paa",10000,".2f"),("PaaHbFFtenK","HI_ff_only","Paa",10000,".2f"),("PaaHbLTEsixK","HI_LTE_bf_ff","Paa",6000,".2f"),("PaaHbHminusSixK","H_minus_LTE","Paa",6000,".3f")):
        add("Eta"+name,f"qtab/{branch}/{l}/"+str(art["qtab"]["T_grid_K"].index(t)),fmt)
    sources={"EGSfiftyfive":"RUBIES-EGS-55604","EGSfortyTwo":"RUBIES-EGS-42046","GNsixtyEight":"JADES-GN-68797"}
    obs="bal/observed_3sources_5windows"
    for label,key in (("WC","delta_op_wing_over_core_matched"),("Bin","delta_op_single_bin_max_matched")):
        add("DeltaOpMatched"+label+"maxPct" if label=="WC" else "DeltaOpMatchedBinMaxPct",obs,".2f",
            lambda rows:100*max(r[key] for r in rows.values()),"100 * max("+key+")")
    for prefix,key in sources.items():
        src="bal/template_conditioned_escape_bounds/"+key
        for suffix,field in (("DcBroad","D_core_0_1000"),("DwBroad","D_wing_1500_3500")):
            add(prefix+suffix,src+"/Method_A_Broad/"+field,".2f")
        for model,tag in (("Broad","Method_A_Broad"),("Total","Method_B_Total")):
            for suffix,field in (("Pct","f_esc_wing_upper_bound_point_etaMax"),("OuterBinPct","single_bin_2500_3500_vs_0_300_f_esc_ub")):
                if prefix=="EGSfiftyfive" or (model=="Broad" and suffix=="Pct"):
                    add(prefix+"FescTemplate"+model+suffix,src+"/"+tag+"/"+field,".1f",lambda v:100*v,"percent")
    add("EGSfiftyfiveDeltaOpBinPct",obs+"/"+sources["EGSfiftyfive"]+"/delta_op_single_bin_max_matched",".2f",lambda v:100*v,"percent")
    group("pop/M1",{"NcleanJWST":("S0_baseline_40/N","d"),"NtrainLowZ":("holdout_and_cv/train_z_le_5p5_N","d"),"NtestHighZ":("holdout_and_cv/test_z_gt_5p5_N","d"),
       "ObsSigmaWcondDex":("S0_baseline_40/sigma_w_obs_cond_dex",".4f"),"IntSigmaWcondDex":("intrinsic_sigma_w_cond_point_dex",".4f"),
       "IntSigmaWcondUBDex":("intrinsic_sigma_w_cond_ub95_dex",".4f"),"ObsSigmaQcondDex":("S0_baseline_40/sigma_q_obs_cond_dex",".4f"),
       "ObsCorrWQcond":("S0_baseline_40/corr_w_q_cond","+.3f"),"DwDtauRealLo":("realistic_dw_dtau_range_FWHM_1500_4200/0",".2f"),
       "DwDtauRealHi":("realistic_dw_dtau_range_FWHM_1500_4200/1",".2f"),"DwDtauRep":("representative_dw_dtau",".2f"),
       "CocoonPureTauPtRepDex":("cocoon_sigma_log10_tau_es_point_rep_dex",".4f"),"CocoonPureTauUBRepDex":("cocoon_sigma_log10_tau_es_ub95_rep_dex",".4f"),
       "CocoonPureTauUBLoDex":("cocoon_sigma_log10_tau_es_ub95_range_dex/0",".3f"),"CocoonPureTauUBHiDex":("cocoon_sigma_log10_tau_es_ub95_range_dex/1",".3f"),
       "HighDmeanWresidDex":("high_balmer_decrement_sources_mean_w_residual_dex","+.3f")})
    for label,k in (("Scosp","S_4pi_cospatial"),("SextTwo","S_ext_2param_rep")):
        root="pop/M1/bootstrap_5000_results/"+k+"/"
        for suffix,f,fmt in (("ConeDist","d2_obs_0p15dex",".3f"),("ConeCrit","crit975_5000boot",".3f"),("Pval","calibrated_p_value_5000boot",".4f")):
            add(label+suffix,root+f,fmt)
        if label=="SextTwo":add(label+"SigmaTcritDex",root+"critical_sigma_T_max_dex",".3f")
    for suffix,k in (("Scosp","S_cosp"),("SextTwo","S_ext2")):
        for label,path in (("HetMLE","heteroscedastic_MLE/GLS_profile/delta_logL"),("HoldoutHighZ","holdout_and_cv/external_holdout_delta_logL"),("InternalCV","holdout_and_cv/internal_5fold_CV_delta_logL")):
            add(label+"DeltaLogLVvs"+suffix,"pop/M1/"+path+"_V_minus_"+k,"+.1f")
    group("pop/M2",{"ObsSigTwoFiveDex":("obs_sV_2500_ddof1_dex",".4f"),"ObsSigFourFiveDex":("obs_sV_4500_ddof1_dex",".4f"),
                    "ObsDeltaSigWinDex":("obs_delta_sV_4500_minus_2500_dex","+.4f"),"ObsSwitchTwoGOneGMedDex":("obs_log10_FWHM2G_over_1G_switching_median_ci95_dex/0",".4f")})
    models={"Vfun":"V_Funnel_Virial","Vpl":"V_Funnel_Powerlaw","Scont":"S_Cocoon_Cont","ScbarOne":"S_Cocoon_Cont_cbar1","SVcas":"SV_Cascade_Hybrid"}
    for label,method,split,groupkeys in (("Broad","Method_A_Broad","Primary_1000kms_rho0",list(models)),("Guard","Method_A_Broad","GuardBand_1500kms_rho0",["Vfun","Scont","SVcas"]),
                 ("CoreMean","Method_A_Broad","Primary_1000kms_coreMeanNorm",["Vfun","Scont"]),("SB","Method_A_Plus_SidebandCov","Primary_1000kms_rho0",["Vfun","Scont","SVcas"]),
                 ("SBGuard","Method_A_Plus_SidebandCov","GuardBand_1500kms_rho0",["Vfun","Scont"]),("Total","Method_B_Total","Primary_1000kms_rho0",["Vfun","Scont"])):
        for m in groupkeys:
            path="bal/m3_conditional_posterior_predictive_scores/"+method+"/"+split+"/"+models[m]+"/"
            add("Mthree"+label+"DeltaLog"+m,path+"delta_log_score_vs_M0","+.2f")
            if label=="Broad" and m in ("Vfun","Scont"):add("MthreeBroadMaha"+m,path+"joint_3source_mahalanobis2",".1f")
    add("TmplAllThirtyThreeRatio","bal/template_33_archive/all33/wing_over_core",".3f")
    add("TmplTopThreeSharePct","bal/template_33_archive/top3/weight_share",".1f",lambda v:100*v,"percent")
    for model,prefix in (("S_Cocoon_LTE","SLTE"),("S_Cocoon_LTE_cbar1","SLTEcbarOne"),("S_Cocoon_FF","SFF"),("V_Funnel_Virial","Vfun"),("V_Funnel_Powerlaw","Vpl"),("SV_Detached_Screen","SVdet")):
        root="pa/ensembles/"+model+"/"; name="Blind"+prefix
        suffix="Rpa" if prefix in ("SLTEcbarOne","Vpl","SVdet","Vfun") else "rpa"
        add(name+suffix+"DetMed",root+"R_Paa_alpha_detected_median_ci90/0",".3f")
        if prefix in ("Vpl","SLTEcbarOne"):continue
        if prefix in ("SLTE","SFF"):add(name+"detPct",root+"detection_rate_deep_MIRI",".0f",lambda v:100*v,"percent")
        if prefix=="SFF":add(name+"censorPct",root+"detection_rate_deep_MIRI",".0f",lambda v:100*(1-v),"100 * (1 - detection fraction)")
        if prefix!="SFF":
            add(name+("rbaMed" if prefix=="SLTE" else "RbaMed"),root+"R_beta_alpha_median_ci90/0",".3f")
            for i,end in ((1,"Lo"),(2,"Hi")): add(name+suffix+"Det"+end,root+"R_Paa_alpha_detected_median_ci90/"+str(i),".3f")
        case="r" if prefix in ("SLTE","SFF") else "R"
        add(name+case+"pbMed",root+"R_Pab_alpha_all_median_ci90/0",".3f")
        add(name+("fpahaMed" if case=="r" else "FpahaMed"),root+"F_Paa_over_F_Ha_median_ci90/0",".4f" if case=="r" else ".3f")
    for dim,groupname in (("two","two_dim_posterior_predictive_KL_SNR15"),("three","three_dim_with_flux_KL_SNR15")):
        for label,k in (("SLTEvsVnats","S_LTE_vs_V"),("SLTEcbarOnevsVnats","S_LTE_cbar1_vs_V"),("SFFvsVnats","S_FF_vs_V"),("SVvsVnats","SV_vs_V"),("SVvsSLTE","SV_vs_S_LTE")):
            if dim=="three" and "cbarOne" in label:continue
            add("BlindKL"+dim+"D"+label,"pa/"+groupname+"/"+k+"/D_KL_nats",".2f")

    for label,tau in (("Zero","0.0"),("Mid","1.5"),("Opt","2.6"),("Four","4.0"),("High","8.0")):
        root="slab/baffled_cavity_actual_thermal_width_i60/tau_b="+tau+"/"
        for suffix,field,fmt in (("ActualKms","fwhm_actual_mixture_Te1e4_kms",".0f"),
                ("EquivKms","fwhm_gaussian_equiv_Te1e4_kms",".0f"),("TailFraction","extrapolated_tail_fraction",".4f"),
                ("MaxOrder","highest_observed_order","d"),("ActualSeKms","mixture_fwhm_jackknife_se_kms",".1f")):
            add("Cavity"+label+suffix,root+field,fmt)
    group("slab",{"PolarMirrorWidthEqKms":("polar_mirror_single_scatter_fwhm_eq_kms",".2f"),
                  "PolarMirrorStageOneKms":("polar_mirror_rounded_convention_kms",".2f")})
    for label,k in (("Unif","Uniform_Cospatial"),("Detached","Detached_Outer_Skin_z_gt_0p92H")):
        branch="slab/exact_competing_1d_E3_slab/HaRes_True_Nz_convergence/"+k+"/Nz=96/"
        for suffix,field in (("RbaObs","R_beta_alpha_obs"),("RpaObs","R_Paa_alpha_obs"),("BelowSkin","column_fraction_below_0p92H")):
            add("Slab"+label+suffix,branch+field,".5f")
    for prefix,name in sources.items():
        root="bal/template_conditioned_escape_bounds/"+name+"/"
        for suffix,method in (("Broad","Method_A_Broad"),("Total","Method_B_Total")):
            add(prefix+"Valid"+suffix,root+method+"/valid_draw_fraction",".5f")
        add(prefix+"TotalNonnegLo",root+"Method_B_Total/binwise_nonnegative_latent_flux_posterior/lower_2p5",".4f")
    group("bal/m3_conditional_posterior_predictive_scores/alpha_grid_check",{
          "MthreeGridConfigurations":("configurations","d"),"MthreeLowEdgeMass":("max_endpoint_mass/0",".5g"),
          "MthreeHighEdgeMass":("max_endpoint_mass/1",".5g")})
    group("pop/M1",{
        "CocoonWidthWorstTauDex":("joint_optical_depth_bounds/width_only_worst/upper_dex",".4f"),
        "CocoonJointWorstTauDex":("joint_optical_depth_bounds/joint_given_width_limit/upper_dex",".4f"),
        "CocoonJointSimulTauDex":("joint_optical_depth_bounds/joint_simultaneous_95/upper_dex",".4f"),
        "CocoonJointGridLoDex":("grid_feasibility/joint_worst_pointwise_range_dex/0",".4f"),
        "CocoonJointGridHiDex":("grid_feasibility/joint_worst_pointwise_range_dex/1",".4f"),
        "CocoonWidthWorstLoDex":("grid_feasibility/width_worst_range_dex/0",".4f"),
        "CocoonWidthWorstHiDex":("grid_feasibility/width_worst_range_dex/1",".4f"),
        "SextRepFWHMKms":("grid_feasibility/representative/FWHM_sg_kms",".1f"),
        "CospGridRejected":("grid_feasibility/cosp_rejected_count","d"),"CospGridCount":("grid_feasibility/all","d"),
        "SextGridInRange":("grid_feasibility/in_range","d"),"SextGridExact":("grid_feasibility/ext2_exact_count","d"),
        "SextGridOffset":("grid_feasibility/ext2_nonzero_count","d"),
        "SextTwoFixedCritDex":("bootstrap_5000_results/S_ext_2param_rep/critical_fixed_reference_dex",".4f"),
        "LumStrictMedianN":("S1_lum_strict_median/N","d"),"LumProxyN":("S1_lum_m0p3_proxy/N","d")})
    for label,branch in (("OLS","OLS_fixed"),("GLS","GLS_profile")):
        for model,key in (("Cosp","S_cosp"),("ExtTwo","S_ext2")):
            add("Het"+label+"DeltaV"+model,"pop/M1/heteroscedastic_MLE/"+branch+"/delta_logL_V_minus_"+key,"+.2f")
    foldnames={"Holdout":"high_z","FoldOne":"cv0","FoldTwo":"cv1","FoldThree":"cv2","FoldFour":"cv3","FoldFive":"cv4"}
    for tag,fold in foldnames.items():
        for label,key in (("Cosp","cosp"),("ExtTwo","ext2")):
            for i,kind in enumerate(("GroupErr","IndividualErr")):
                add(tag+kind+"DeltaV"+label,f"pop/M1/noise_scoring_folds/{fold}/group_and_individual_delta_V_{key}/{i}","+.2f")
    for label,key in (("CatalogTwenty","catalog_20"),("CatalogForty","catalog_40"),("RefitTwenty","matched_pixel_refit_20")):
        base=f"pop/M2/observed_switching/{key}/"
        add("Switch"+label+"RawDex",base+"raw_dex",".4f")
        for i,tag in enumerate(("Median","Lo","Hi")):
            add("Switch"+label+tag+"Dex",base+"median_ci95_dex/"+str(i),".4f")
    group("pop/M2",{"MtwoPrimaryPassCount":("n_primary_pass","d"),"MtwoFamilyCount":("n_model_families","d"),
                      "MtwoForwardTrials":("n_trials_per_family","d")})
    for label,family in FAMILIES.items():
        base=f"pop/M2/forward_95_predictive_coverage/{family}/"
        add("Mtwo"+label+"Hits",base+"covered_count","d")
        add("Mtwo"+label+"SwitchMedian",base+"switching_predictive_median_dex",".4f")
        for i,tag in enumerate(("Lo","Hi")):
            add("Mtwo"+label+"Switch"+tag,base+"switching_predictive_ci95_dex/"+str(i),".4f")
            add("Mtwo"+label+"Raw"+tag,base+"raw_2G_1G_ci95_dex/"+str(i),".4f")
        for tag,key in (("CatalogTwenty","catalog_20"),("CatalogForty","catalog_40"),("RefitTwenty","matched_pixel_refit_20")):
            add("Mtwo"+label+"Cover"+tag,base+"switch_coverage/"+key,"d")
    for label,pair in PAIRS.items():
        for tag,path in (("TwoD","2D"),("ThreeDCalZero","3D_calibration/0.00"),("ThreeDCalFive","3D_calibration/0.05"),
                         ("ThreeDCalTen","3D_calibration/0.10"),("ThreeDCalFifteen","3D_calibration/0.15")):
            for metric,field in (("GaussKL","gaussian_KL"),("GaussBC","gaussian_BC"),("MixKL","mixture_KL"),
                            ("MixKLse","mixture_KL_se"),("MixBC","mixture_BC"),("MixBCse","mixture_BC_se")):
                add(label+tag+metric,f"pa/conditional_information/{pair}/{path}/{field}",".6g")
        for n,word in ((1,"One"),(2,"Two"),(3,"Three"),(5,"Five")):
            for metric,field in (("GaussShared","gaussian_shared_KL"),("GaussIndependent","gaussian_independent_KL"),
                            ("MixShared","mixture_shared_KL"),("MixSharedSe","mixture_shared_se"),
                            ("MixIndependent","mixture_independent_KL"),("MixIndependentSe","mixture_independent_numeric_se")):
                add(label+"Targets"+word+metric,f"pa/shared_zero_point_information/{pair}/by_target_count/{n}/{field}",".6g")
    group("pa/plot_statistics",{"PaschenFluxFloor":("plot_floor_flux_ratio",".1g"),"PaschenFluxLimit":("detection_flux_ratio",".3g"),
            "PaschenErrBetaTen":("err_Rba_SNR10",".5f"),"PaschenErrBetaTwelve":("err_Rba_SNR12",".5f"),
            "PaschenErrAlphaFifteen":("err_RPaa_SNR15",".5f"),"VirialToLTEFlux":("virial_to_lte_median_flux",".3f")})
    tex=OUTPUT_ROOT/"paper/numbers_core.tex"
    tex.parent.mkdir(parents=True,exist_ok=True)
    tex.write_text("".join("\\newcommand{\\"+name+"}{"+r["expected"]+"}\n" for name,r in records.items()))
    tex.with_suffix(".sha256").write_text(sha(tex)+"  "+tex.name+"\n")
    write_json(OUTPUT_ROOT/DATA/"macro_provenance.json",records)
    return records


def check_macros(root):
    """Re-open each original JSON and independently evaluate its recorded field and operation."""
    paths,art=inputs(root)
    entries=read(root/DATA/"macro_provenance.json")
    src={str(INPUTS[k]):(v,paths[k]) for k,v in art.items()}
    tex=root/"paper/numbers_core.tex"
    parsed={}
    for line in tex.read_text().splitlines():
        match=re.fullmatch(r"\\newcommand\{\\([A-Za-z]+)\}\{([^{}]+)\}",line)
        assert match and match[1] not in parsed,line
        parsed[match[1]]=match[2]
    assert set(parsed)==set(entries)
    for name,r in entries.items():
        obj,p=src[r["file"]]
        v=lookup(obj,r["field"]);how=r["derivation"]
        if how is None: pass
        elif how=="percent": v=v*100
        elif how=="100 * (1 - detection fraction)": v=(1-v)*100
        elif how=="SHA256, first 12 characters": v=sha(p)[:12]
        elif how=="extract alpha_global":
            v=float(v.split("alpha_global = ")[1].split(";")[0])
            assert v==2*art["freeze"]["test_calibration"]["joint_FWER_control"]["per_endpoint_alpha_M1_and_M3"]
        elif how in ("floor to .001","ceil to .001"):
            v=(math.floor(v*1000) if how.startswith("floor") else math.ceil(v*1000))/1000
        elif how.startswith("minimum of "):
            field=f"R2_{how.split()[2]}_continuous_exact"
            v=min(row[field] for row in v)
        elif how.startswith("100 * max(") and how.endswith(")"):
            field=how[len("100 * max("):-1]
            v=100*max(row[field] for row in v.values())
        else: raise AssertionError((name,how))
        assert format(v,r["format"])==r["expected"]==parsed[name],name
    assert tex.with_suffix(".sha256").read_text().split()==[sha(tex),tex.name]
    assert float(parsed["PureHetaMin"])<=art["qtab"]["eta_pure_H_min_exact"]<=art["qtab"]["eta_pure_H_max_exact"]<=float(parsed["PureHetaMax"])
    return len(parsed)


def check_population(art):
    """Independently reduce all saved native fits, refit switching, and held-out source scores."""
    m1,m2=art["pop"]["M1"],art["pop"]["M2"]
    names=m2["sources_20"];n=len(names)
    assert len(set(names))==m2["N_20"]==n
    observed=m2["per_source_pixel_refit"]
    rr=np.array([observed[k]["log10_FWHM_2G_over_1G"] for k in names])
    bb=np.array([observed[k]["BIC_1G_minus_2G"] for k in names])
    def scatter(r,d,u):
        prob=1/(1+np.exp(-np.clip(d,-30,30)/2))
        return np.std(np.where(u<prob,r,0),axis=-1,ddof=1)
    rng=np.random.default_rng(2026112623)
    target=np.median(scatter(rr,bb,rng.random((2000,n))))
    assert abs(target-m2["observed_switching"]["matched_pixel_refit_20"]["median_ci95_dex"][0])<1e-13
    fits=0
    for index,(family,entry) in enumerate(m2["forward_95_predictive_coverage"].items()):
        d=np.array(entry["native_fit_draws"])
        assert d.shape==(entry["n_trials"],n,2) and np.isfinite(d).all()
        rng=np.random.default_rng(2026112720+index)
        med=np.median(scatter(d[:,None,:,0],d[:,None,:,1],rng.random((len(d),256,n))),axis=1)
        interval=np.quantile(med,[.025,.975])
        np.testing.assert_allclose(interval,entry["switching_predictive_ci95_dex"],rtol=0,atol=1e-13)
        np.testing.assert_allclose(np.quantile(d[:,:,0].std(axis=1,ddof=1),[.025,.975]),entry["raw_2G_1G_ci95_dex"],rtol=0,atol=1e-13)
        hit={k:interval[0]<=v["median_ci95_dex"][0]<=interval[1] for k,v in m2["observed_switching"].items()}
        assert hit==entry["switch_coverage"]
        first=entry["ci95_sV_2500"];second=entry["ci95_delta_sV"]
        passes=[first[0]<=m2["obs_sV_2500_ddof1_dex"]<=first[1],
                second[0]<=m2["obs_delta_sV_4500_minus_2500_dex"]<=second[1],hit["matched_pixel_refit_20"]]
        assert sum(passes)==entry["covered_count"] and all(passes)==entry["passes_M2_sufficiency"]
        fits+=len(d)*n
    for r in m1["noise_scoring_folds"].values():
        assert len(r["per_source_log_scores"])==r["Ntest"]
        for model in ("cosp","ext2"):
            sums=[sum(v["V"][k]-v[model][k] for v in r["per_source_log_scores"].values()) for k in ("group_error","individual_error")]
            np.testing.assert_allclose(sums,r["group_and_individual_delta_V_"+model],rtol=1e-12,atol=1e-12)
    return fits



def main() -> None:
    paths, art = inputs()
    export_macros(paths, art)
    n_mac = check_macros(OUTPUT_ROOT)
    n_fits = check_population(art)
    print(f"Verified {n_mac} core macros and {n_fits} native-pixel synthetic fits.")


if __name__ == "__main__":
    main()
