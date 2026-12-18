"""Writes every experiment config under configs/ and configs/MANIFEST.tsv (config, paper table or figure, row, which
stages to run, which controllers to evaluate). Edit the tables here and re-run instead of editing YAMLs by hand.

python configs/make_configs.py"""
from pathlib import Path

import yaml

C = Path(__file__).resolve().parent
MAIN = "minicpmo45"
BACKBONES = {
    "stub": dict(backbone=dict(name="stub", d_model=64, n_layers=4, n_heads=4), device="cpu"),
    "minicpmo45": dict(backbone=dict(name="minicpmo45", ckpt="MiniCPM-o-4_5", lora_r=16, lora_alpha=32, frame_wh=[576, 324]),
                       cpa=dict(n_layers=4, n_heads=4, head_index_file="artifacts/heads/minicpmo45.json")),
    "qwen25omni7b": dict(backbone=dict(name="qwen25omni7b", ckpt="Qwen2.5-Omni-7B", lora_r=16, lora_alpha=32, max_pixels=87808),
                         cpa=dict(n_layers=4, n_heads=4, head_index_file="artifacts/heads/qwen25omni7b.json")),
    # LoRA on the attention projections only; adapters on the fused MoE experts double the per-row cost
    "qwen3omni30b": dict(backbone=dict(name="qwen3omni30b", ckpt="Qwen3-Omni-30B-A3B-Instruct", lora_r=16, lora_alpha=32,
                                       max_pixels=87808, lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"]),
                     cpa=dict(n_layers=4, n_heads=4, head_index_file="artifacts/heads/qwen3omni30b.json")),
}
CIGT_FULL = "artifacts/cigt/khat_c1"
NO_CPA = dict(cpa=dict(enabled=False))
IMMEDIATE = dict(controller=dict(type="immediate"))
TRIGGER = dict(controller=dict(type="trigger"))
CHA_EVALS = "cha;immediate;fixed1;fixed2;fixed4;fixed8;conf;trigger;distilled"

rows = []


def write(rel, body, table, row, stages, evals):
    p = C / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    depth = len(Path(rel).parts) - 1
    doc = {"base": "../" * depth + "base.yaml" if not body.get("base") else body.pop("base"), **body}
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    rows.append((rel, table, row, stages, evals))


def bb(name):
    return BACKBONES[name]


def merge(*ds):
    out = {}
    for d in ds:
        for k, v in d.items():
            out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


METHODS = {
    "zeroshot": (merge(NO_CPA, IMMEDIATE), "-", "eval"),
    "streamready": (merge(NO_CPA, TRIGGER), "-", "3,eval"),
    "answer_sft": (merge(NO_CPA, IMMEDIATE, dict(train=dict(objective="answer_sft", w_p=0))), "1", "1,3,eval"),
    "syncra": (merge(NO_CPA, IMMEDIATE, dict(train=dict(objective="syncra"))), "1", "1,3,eval"),
    "acpo": (merge(NO_CPA, IMMEDIATE, dict(train=dict(objective="acpo"))), "1", "1,3,eval"),
    "omnivinci": (merge(NO_CPA, IMMEDIATE, dict(train=dict(objective="answer_sft"), model=dict(temporal_encoding=True))), "1", "1,3,eval"),
    "cosar": ({}, "0-3", "0,1,2,3,eval"),
}

for b in ("minicpmo45", "qwen25omni7b", "qwen3omni30b"):
    for m, (over, _, stages) in METHODS.items():
        body = merge(bb(b), dict(train_data=dict(cigt_root=CIGT_FULL)), over)
        evals = CHA_EVALS if m == "cosar" else ("trigger" if m == "streamready" else "immediate;oracle")
        write(f"main/{b}_{m}.yaml", body, "tab:main", f"{b} / {m}", stages, evals)

base_main = merge(bb(MAIN), dict(train_data=dict(cigt_root=CIGT_FULL)))
CIGT_ROWS = [
    ("nat_only", dict(train_data=dict(natural_only=True)), "Natural data only", "1,3,eval"),
    ("uniform", dict(train_data=dict(cigt_root="artifacts/cigt/uniform_c0", group_mode="independent")), "+ uniform insertion", "1,3,eval"),
    ("khat_lags", dict(train_data=dict(cigt_root="artifacts/cigt/khat_c0", group_mode="independent")), "+ lags from Khat", "1,3,eval"),
    ("c1", dict(train_data=dict(group_mode="independent")), "+ cue independence (C1)", "1,3,eval"),
    ("c2", {}, "+ group distinctness (C2)", "1,3,eval"),
    ("grpo", {}, "+ group reward (GRPO) = full", "1,2,3,eval"),
]
for name, over, row, stages in CIGT_ROWS:
    write(f"ablations/cigt/{name}.yaml", merge(base_main, over), "tab:abl_cigt", row, stages, "oracle")
for K in (2, 3, 4):
    write(f"ablations/cigt/K{K}.yaml", merge(base_main, dict(train_data=dict(K=K))), "tab:abl_cigt + fig:sensitivity(a)",
          f"K={K}", "1,2,3,eval", "oracle")
for om in (0.0, 0.1, 0.3, 0.5, 0.7):
    write(f"ablations/cigt/omega{om:g}.yaml", merge(base_main, dict(train_data=dict(omega=om))),
          "tab:abl_cigt + fig:sensitivity(a)", f"omega={om:g}", "1,2,3,eval", "oracle")

CPA_ROWS = [
    ("no_prior", dict(cpa=dict(prior_form="none")), "No prior"),
    ("gauss0", dict(cpa=dict(prior_form="gauss0")), "Zero-centered Gaussian"),
    ("sym_learned", dict(cpa=dict(prior_form="sym_learned")), "Symmetric learned"),
    ("type_agnostic", dict(cpa=dict(prior_form="type_agnostic")), "Type-agnostic asymmetric"),
    ("full", {}, "Type-conditioned (full)"),
    ("no_null", dict(cpa=dict(null_slot=False)), "w/o null slot"),
    ("no_prior_loss", dict(train=dict(w_p=0.0)), "w/o L_prior"),
    ("random_init", dict(cpa=dict(init="random")), "Random init of psi_m"),
]
for name, over, row in CPA_ROWS:
    write(f"ablations/cpa/{name}.yaml", merge(base_main, over), "tab:abl_cpa", row, "1,2,3,eval", "oracle")
for lay in ("shallow", "mid", "deep", "all"):
    write(f"ablations/cpa/layers_{lay}.yaml", merge(base_main, dict(cpa=dict(layers=lay))), "tab:abl_cpa + fig:sensitivity(b)",
          f"layers {lay}", "1,2,3,eval", "oracle")
for L in (1, 2, 4, 8):
    write(f"ablations/cpa/Lb{L}.yaml", merge(base_main, dict(cpa=dict(n_layers=L))), "fig:sensitivity(b)", f"L_b={L}", "1,2,3,eval", "oracle")
for H in (1, 2, 4, 8):
    write(f"ablations/cpa/Hb{H}.yaml", merge(base_main, dict(cpa=dict(n_heads=H))), "tab:abl_cpa + fig:sensitivity(b)",
          f"H_b={H}", "1,2,3,eval", "oracle")
for M in (2, 3, 4, 5, 6):
    write(f"ablations/cpa/M{M}.yaml", merge(base_main, dict(coupling=dict(path=f"artifacts/coupling/khat_M{M}.npz"))),
          "tab:abl_cpa + fig:sensitivity(b)", f"M={M}", f"0(M={M}),1,2,3,eval", "oracle")

CHA_CTRL = {
    "immediate": dict(type="immediate"),
    "fixed1": dict(type="fixed", delay=1), "fixed2": dict(type="fixed", delay=2),
    "fixed4": dict(type="fixed", delay=4), "fixed8": dict(type="fixed", delay=8),
    "conf": dict(type="confidence", thr=0.8),
    "trigger": dict(type="trigger"),
    "hazard_agnostic": dict(type="cha", type_agnostic=True, offscreen=False),
    "hazard_typed": dict(type="cha", offscreen=False),
    "hazard_typed_offscreen": dict(type="cha"),
    "distilled": dict(type="distilled"),
    "rule_distilled": dict(type="cha", fallback=dict(type="distilled")),
    "oracle": dict(type="oracle"),
}
for name, ctrl in CHA_CTRL.items():
    write(f"ablations/cha/{name}.yaml", merge(base_main, dict(controller=ctrl)), "tab:abl_cha + fig:frontier",
          name, "eval(ckpt of main/minicpmo45_cosar)", name)

for cigt in (0, 1):
    for cpa in (0, 1):
        for cha in (0, 1):
            over = merge(dict(train_data=dict(natural_only=not cigt)), {} if cpa else NO_CPA,
                         {} if cha else IMMEDIATE)
            stages = "1,2,3,eval" if cigt else "1,3,eval"
            write(f"ablations/factorial/cigt{cigt}_cpa{cpa}_cha{cha}.yaml", merge(base_main, over), "tab:factorial",
                  f"CIGT={cigt} CPA={cpa} CHA={cha}", stages + (" (shares training with cha0/cha1 twin)" if cha else ""),
                  "cha" if cha else "immediate")

for rho in (0, 0.05, 0.1, 0.2, 0.4, 0.7, 1):
    write(f"sweeps/rho/rho{rho:g}.yaml", merge(base_main, dict(train_data=dict(rho=rho))), "fig:rq_audio(b)",
          f"rho={rho:g}", "1,3,eval", "immediate;cha")
for n in (1000, 3000, 10000, 30000):
    write(f"sweeps/ngroups/n{n}.yaml", merge(base_main, dict(train_data=dict(cigt_root="artifacts/cigt/khat_c1_cap16", n_groups=n))),
          "tab:transfer (lower)", f"{n} groups", "1,2,3,eval", "cha")
for lam in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
    write(f"sweeps/lambda/lam{lam:g}.yaml", merge(base_main, dict(controller=dict(lam=lam))), "fig:frontier + lambda selection",
          f"lambda={lam:g}", "eval(dev and test, ckpt of main/minicpmo45_cosar)", "cha")
for lam in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
    write(f"sweeps/lambda_qwen3omni30b/qwen3omni30b_lam{lam:g}.yaml",
          merge(bb("qwen3omni30b"), dict(train_data=dict(cigt_root=CIGT_FULL)), dict(controller=dict(lam=lam))),
          "lambda selection (Qwen3-Omni-30B-A3B)", f"lambda={lam:g}", "eval(dev, ckpt of main/qwen3omni30b_cosar)", "cha")

smoke = dict(base="../base.yaml", **merge(bb("stub"), dict(
    seed=0, device="cpu",
    stream=dict(frame_hw=[16, 16], context_s=4.0, max_wait_s=3.0),
    data=dict(media="synthetic"),
    coupling=dict(table="synthetic", synthetic=dict(n_sound=4, n_action=3, M=3)),
    cpa=dict(n_layers=2, n_heads=2),
    train=dict(steps=3, steps_stage2=2, G=4, log_every=1, save_every=0, det_annotations=False, groups_per_step=1),
    train_data=dict(cigt_root="bench/out/v3_local", omega=0.0, natural=[], families=["F3", "F4"]),
    calibration=dict(limit=4, max_steps=6),
    out_dir="runs/smoke")))
for name in ("stub_cosar",):
    write(f"smoke/{name}.yaml", dict(smoke), "smoke", "CPU smoke run of stages 1-3 and Algorithm 1", "1,2,3,eval", "cha;immediate")
for m, stages in (("acpo", "1,3,eval"), ("cosar", "1,2,3,eval")):
    write(f"smoke/qwen3omni30b_{m}_smoke.yaml",
          merge(bb("qwen3omni30b"), dict(train_data=dict(cigt_root=CIGT_FULL)), METHODS[m][0],
                dict(train=dict(steps=20, steps_stage2=4, save_every=0, log_every=1), calibration=dict(limit=40))),
          "smoke", f"GPU memory and speed check of qwen3omni30b / {m} (20 + 4 steps)", stages,
          "immediate;trigger" if m == "acpo" else "cha;oracle")

with open(C / "MANIFEST.tsv", "w") as f:
    f.write("config\ttable_or_figure\trow\tstages\tcontrollers_evaluated\n")
    for r in rows:
        f.write("\t".join(map(str, r)) + "\n")
print(len(rows), "configs written")
