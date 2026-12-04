"""Classify one prospective exact CoreML stock/default/ORT-CPU triplet."""
import hashlib
import json
import sys
import unittest

TARGET = "CoreMLExecutionProvider_4690602444414826299_CoreML_4690602444414826299_4_4"
EXACT_OPTIONS = {
    "model_format": "MLProgram", "static_input_shapes": True,
    "compute_units": "CPUAndNeuralEngine",
}
ROLES = ("stock", "default", "ort-cpu")
PINNED_ARCHIVE = "4033efca0e6c1606bd2ec3870d4cb19d0dba0ad0160dbfb616e66cae969ed68c"
PINNED_STATIC = "8a9d7b9ce57feaa0456df9b5c158c4c0ff948925edb58f523126a3bf27136641"
EXPECTED_TEXT_SHA = hashlib.sha256(
    "шестьдесят тысяч тенге сколько будет стоить".encode()
).hexdigest()

def valid_digest(value, size=64):
    return isinstance(value, str) and len(value) == size and all(ch in "0123456789abcdef" for ch in value)

def classify(arms):
    if not isinstance(arms, dict) or set(arms) != set(ROLES):
        return "INCONCLUSIVE_ARM_SET"
    stock, default, cpu = (arms[role] for role in ROLES)
    if not all(isinstance(arm, dict) for arm in (stock, default, cpu)):
        return "INCONCLUSIVE_ARM_SET"
    exact = ("application_binary", "native_archive", "native_static_lib", "source_tree",
             "pack", "fixture")
    if any(not valid_digest(stock.get(key), 40 if key == "source_tree" else 64) or
           any(other.get(key) != stock[key] for other in (default, cpu)) for key in exact):
        return "INCONCLUSIVE_IDENTITY"
    if (stock["native_archive"] != PINNED_ARCHIVE or stock["native_static_lib"] != PINNED_STATIC
            or any(arm.get("cold_cache") is not True or arm.get("native_commit") != "402979a"
                   for arm in (stock, default, cpu))):
        return "INCONCLUSIVE_RUNTIME_OR_CACHE"
    for arm, strategy in ((stock, "FastPrediction"), (default, "Default")):
        if (arm.get("options") != EXACT_OPTIONS or arm.get("specialization_readback") != strategy
                or arm.get("assignment_api") != 24 or arm.get("coreml_count", 0) <= 0
                or not valid_digest(arm.get("ordered_assignments"))):
            return "INCONCLUSIVE_COREML_CONFIGURATION"
    if (cpu.get("exit") != 0 or cpu.get("execution_provider") != "cpu"
            or cpu.get("text_sha256") != EXPECTED_TEXT_SHA or cpu.get("coreml_count") != 0
            or cpu.get("cpu_count", 0) <= 0):
        return "INCONCLUSIVE_CPU_CONTROL"
    if (stock.get("exit") == 0 or stock.get("failure_stage") != "engine_warmup"
            or stock.get("error_apple_code") != -1 or stock.get("error_node") != TARGET):
        return "INCONCLUSIVE_STOCK_PREDICATE"
    if stock["ordered_assignments"] != default["ordered_assignments"]:
        return "INCONCLUSIVE_ASSIGNMENT_CHANGED"
    # A failure event can lack output tensors. Require a matched valid input event
    # and inspect successful output signature independently. Do not infer I/O from
    # counts or from the parent graph output schema.
    witness = stock.get("target_event")
    candidate = default.get("target_event")
    if (not isinstance(witness, dict) or not isinstance(candidate, dict)
            or any(e.get("node") != TARGET or e.get("provider") != "CoreMLExecutionProvider"
                   for e in (witness, candidate))
            or not valid_digest(witness.get("input_types_shapes"))
            or witness["input_types_shapes"] != candidate.get("input_types_shapes")):
        return "INCONCLUSIVE_TARGET_EVENT_OR_INPUT"
    if (default.get("exit") != 0 and default.get("failure_stage") == "engine_warmup"
            and default.get("error_apple_code") == -1 and default.get("error_node") == TARGET):
        return "DEFAULT_NOT_SUFFICIENT_ON_MATCHED_ARM"
    if (default.get("exit") == 0 and default.get("execution_provider") == "coreml"
            and default.get("text_sha256") == EXPECTED_TEXT_SHA
            and default.get("fallback_detected") is False
            and valid_digest(candidate.get("output_types_shapes"))):
        return "DEFAULT_CANDIDATE_ON_MATCHED_COREML_EXECUTION"
    return "INCONCLUSIVE_DEFAULT"

def synthetic():
    exact = {key: str(i) * 64
             for i, key in enumerate(("application_binary", "native_archive", "native_static_lib",
                                      "source_tree", "pack", "fixture"))}
    base = exact | {"source_tree": "a" * 40, "native_archive": PINNED_ARCHIVE,
                    "native_static_lib": PINNED_STATIC, "native_commit": "402979a", "cold_cache": True}
    target = {"node": TARGET, "provider": "CoreMLExecutionProvider", "input_types_shapes": "a" * 64}
    core = base | {"options": EXACT_OPTIONS.copy(), "assignment_api": 24, "coreml_count": 1,
                   "ordered_assignments": "b" * 64}
    failure = {"exit": 101, "failure_stage": "engine_warmup", "error_apple_code": -1, "error_node": TARGET}
    return {
        "stock": core | failure | {"specialization_readback": "FastPrediction", "target_event": target.copy()},
        "default": core | {"specialization_readback": "Default", "exit": 0, "execution_provider": "coreml",
                           "text_sha256": EXPECTED_TEXT_SHA, "fallback_detected": False,
                           "target_event": target | {"output_types_shapes": "c" * 64}},
        "ort-cpu": base | {"exit": 0, "execution_provider": "cpu", "text_sha256": EXPECTED_TEXT_SHA,
                           "coreml_count": 0, "cpu_count": 1},
    }

class ControlTests(unittest.TestCase):
    def test_success_requires_target_acceleration(self):
        arm = synthetic()
        self.assertEqual(classify(arm), "DEFAULT_CANDIDATE_ON_MATCHED_COREML_EXECUTION")
        arm["default"]["target_event"]["provider"] = "CPUExecutionProvider"
        self.assertEqual(classify(arm), "INCONCLUSIVE_TARGET_EVENT_OR_INPUT")

    def test_stopped_failure_and_placement_changes_are_distinct(self):
        arm = synthetic()
        arm["default"].update({k: arm["stock"][k] for k in
                               ("exit", "failure_stage", "error_apple_code", "error_node")})
        self.assertEqual(classify(arm), "DEFAULT_NOT_SUFFICIENT_ON_MATCHED_ARM")
        arm["default"]["ordered_assignments"] = "e" * 64
        self.assertEqual(classify(arm), "INCONCLUSIVE_ASSIGNMENT_CHANGED")

    def test_each_required_witness_fails_closed(self):
        for role, name, value in (
            ("stock", "error_node", "unexpected"),
            ("stock", "target_event", None),
            ("stock", "cold_cache", False),
            ("default", "specialization_readback", "FastPrediction"),
            ("default", "assignment_api", 0),
            ("default", "fallback_detected", True),
            ("default", "application_binary", "f" * 64),
            ("ort-cpu", "text_sha256", "f" * 64),
        ):
            with self.subTest(role=role, name=name):
                a = synthetic()
                a[role][name] = value
                self.assertTrue(classify(a).startswith("INCONCLUSIVE_"))

if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        unittest.main(argv=sys.argv[:1])
    else:
        print(classify(json.load(sys.stdin)))
