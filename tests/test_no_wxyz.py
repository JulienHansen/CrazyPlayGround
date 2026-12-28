"""Static checks that keep Isaac Lab 2's (w, x, y, z) out of the sim code, which reads (x, y, z, w).

None of these mistakes raises at run time: a wrong order only flies wrong.
"""

import ast
import os

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
SIM_DIRS = [os.path.join(ROOT, "source", "CrazyPlayGround"), os.path.join(ROOT, "scripts")]
OBS_FUNCTIONS = {"_get_observations", "_get_states"}
ORDER_DEFINED_IN = os.path.join("controllers", "utils", "math_utils.py")  # the controller's own (x, y, z, w) maths


def python_files(*dirs):
    for top in dirs:
        for folder, _, names in os.walk(top):
            for name in names:
                if name.endswith(".py"):
                    yield os.path.join(folder, name)


def parse(path):
    with open(path, encoding="utf-8") as f:
        return ast.parse(f.read(), filename=path)


def where(path, node):
    return f"{os.path.relpath(path, ROOT)}:{node.lineno}"


def is_number(node, value):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return is_number(node.operand, -value)
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and node.value == value


def scalar_first_identities(path):
    """[1, 0, 0, 0] / (1., 0., 0., 0.) literals: the identity in the old order."""
    return [where(path, n) for n in ast.walk(parse(path))
            if isinstance(n, (ast.List, ast.Tuple)) and len(n.elts) == 4
            and all(is_number(e, v) for e, v in zip(n.elts, (1, 0, 0, 0)))]


def quat_components(path):
    """quat[:, k] / quat[..., k:]: picks components by position, so it depends on the order."""
    if path.endswith(ORDER_DEFINED_IN):
        return []
    found = []
    for n in ast.walk(parse(path)):
        # one index (q[i]) picks an env; the component is the last of several
        if not isinstance(n, ast.Subscript) or not isinstance(n.slice, ast.Tuple) \
                or "quat" not in ast.unparse(n.value).lower():
            continue
        index = n.slice.elts[-1]
        bounds = [index] if not isinstance(index, ast.Slice) else [index.lower, index.upper]
        if any(isinstance(b, ast.Constant) and isinstance(b.value, int) for b in bounds):
            found.append(where(path, n))
    return found


def raw_quats_in_observations(path):
    """A *_quat_w tensor listed as is in an observation or state: the policy should see rot_mat (9)."""
    found = []
    for fn in ast.walk(parse(path)):
        if not isinstance(fn, ast.FunctionDef) or fn.name not in OBS_FUNCTIONS:
            continue
        for seq in ast.walk(fn):
            if isinstance(seq, (ast.List, ast.Tuple)):
                found += [where(path, e) for e in seq.elts
                          if isinstance(e, ast.Attribute) and e.attr.endswith("quat_w")]
    return found


@pytest.mark.parametrize("check", [scalar_first_identities, quat_components, raw_quats_in_observations])
def test_sim_code(check):
    hits = [hit for path in python_files(*SIM_DIRS) for hit in check(path)]
    assert hits == [], f"{check.__doc__.strip()}\n" + "\n".join(hits)


def test_deploy_does_not_import_the_sim_package():
    """execution/ keeps cflib's (w, x, y, z); importing sim maths would mix the two orders."""
    hits = []
    for path in python_files(os.path.join(ROOT, "execution")):
        for n in ast.walk(parse(path)):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            hits += [f"{where(path, n)} {m}" for m in names
                     if m.split(".")[0] in ("CrazyPlayGround", "controllers", "isaaclab")]
    assert hits == [], "\n".join(hits)
