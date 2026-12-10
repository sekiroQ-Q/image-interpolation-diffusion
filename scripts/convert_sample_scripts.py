"""Turn the author's per-pair scripts (controlnet/sample_scripts/*.py) into YAML configs.

Each script ends with one *active* ``CM.interpolate_qc(...)`` call (older
experiments are commented out). We parse it with ``ast`` -- nothing is
executed -- and record the working resolution, prompts, CLIP-ranking prompts,
whether pose guidance is used and every keyword argument verbatim.

usage: python scripts/convert_sample_scripts.py
"""
import ast
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "controlnet", "sample_scripts")
DST = os.path.join(ROOT, "configs")
SKIP_KW = {"qc_prompts", "controls", "cond_path", "out_dir", "prompt", "n_prompt"}


def literal(node, env):
    if isinstance(node, ast.Name):
        return env.get(node.id)
    return ast.literal_eval(node)


def convert(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    env, size, call, pose_kwargs = {}, None, None, {}
    for node in tree.body:  # module level only (wc.py re-binds `prompt` inside an if-block)
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            try:
                env[name] = ast.literal_eval(node.value)
            except Exception:
                pass
            if name == "img1":
                for sub in ast.walk(node.value):
                    if isinstance(sub, ast.Call) and getattr(sub.func, "attr", "") == "resize":
                        size = list(ast.literal_eval(sub.args[0]))
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) \
                and getattr(node.value.func, "attr", "") in ("interpolate_qc", "interpolate"):
            call = node.value
    for sub in ast.walk(tree):  # get_pose options (may sit inside an if-block)
        if isinstance(sub, ast.Call) and getattr(sub.func, "attr", "") == "get_pose":
            for kw in sub.keywords:
                if kw.arg == "filter_largest":
                    pose_kwargs["filter_largest"] = ast.literal_eval(kw.value)
    if call is None:
        return None
    kws = {kw.arg: kw for kw in call.keywords}
    cfg = {
        "name": os.path.splitext(os.path.basename(path))[0],
        "method": call.func.attr,
        "size": size,  # [W, H]
        "prompt": env.get("prompt"),
        "n_prompt": env.get("n_prompt"),
        "qc_prompts": [env.get("qc_prompt"), env.get("qc_neg_prompt")] if "qc_prompts" in kws else None,
        "use_pose": "controls" in kws,
        "pose_filter_largest": pose_kwargs.get("filter_largest", True),
        "kwargs": {k: literal(v.value, env) for k, v in kws.items() if k not in SKIP_KW},
        "notes": [],
    }
    if "prompt" not in kws:
        cfg["notes"].append("original call passes no prompt (relied on a cached embedding file); "
                            "the script-level prompt is used here")
    return cfg


def main():
    os.makedirs(DST, exist_ok=True)
    for fn in sorted(os.listdir(SRC)):
        if not fn.endswith(".py"):
            continue
        cfg = convert(os.path.join(SRC, fn))
        if cfg is None:
            print(f"skip {fn}: no active interpolate call")
            continue
        with open(os.path.join(DST, cfg["name"] + ".yaml"), "w", encoding="utf-8") as f:
            f.write(f"# generated from controlnet/sample_scripts/{fn} by scripts/convert_sample_scripts.py\n")
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True, width=120)
        print(f"{cfg['name']:11s} {cfg['method']:15s} size={cfg['size']} pose={cfg['use_pose']} "
              f"kw={cfg['kwargs']}")


if __name__ == "__main__":
    main()
