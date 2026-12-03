import importlib.util
from pathlib import Path
from unittest.mock import patch

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "bgc" / "create_p0_splits.py"
spec = importlib.util.spec_from_file_location("create_p0_splits", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_approved_split_rule_is_disjoint_and_has_exact_role_counts():
    classes = {
        class_id: [f"c{class_id:04d}_{index:02d}.jpeg" for index in range(50)]
        for class_id in range(1000)
    }
    with patch.object(module, "_discover_images", return_value=classes):
        roles, histogram = module.build_plan(Path("unused"))
    counts = module.audit_roles(roles)
    assert counts == {
        "meta_train": 10000,
        "meta_holdout": 5000,
        "dev": 5000,
        "final": 30000,
    }
    assert len(histogram) == 1000
    assert histogram["0"] == {
        "meta_train": 10,
        "meta_holdout": 5,
        "dev": 5,
        "final": 30,
    }
    # Every class contributes exactly its own files; disjointness is asserted
    # by audit_roles and all 50 files are represented once.
    all_names = sum(roles.values(), [])
    assert len(all_names) == 50000
    assert len(set(all_names)) == 50000


def test_approved_split_rule_preserves_sorted_order():
    classes = {
        class_id: [f"n{class_id:04d}_{i:02d}.jpeg" for i in range(50)]
        for class_id in range(1000)
    }
    with patch.object(module, "_discover_images", return_value=classes):
        roles, _ = module.build_plan(Path("unused"))
    assert roles["meta_train"][:10] == classes[0][0:10]
    assert roles["meta_holdout"][:5] == classes[0][10:15]
    assert roles["dev"][:5] == classes[0][15:20]
    assert roles["final"][:30] == classes[0][20:50]
