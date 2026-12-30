"""Stage C2 — Matched Recurrent Controls Package (Validation-Only, Inference-Only)."""

RECOVERY_HF_REPO = "mustaphaelkady/mmbert-alif-checkpoints-public"
RECOVERY_HF_REVISION = "8ee056257edcedf7c2f0fd2f47cb752fc2d91e48"
DEFAULT_C2_OUTPUT_DIR = "results/wojood_matched_repetition_c2_v1"
ALL_FIVE_ARMS = ("hard_carry", "soft_carry", "dual_gru_matched", "dual_lstm_matched", "linear_focal")
ALL_READOUTS = ("direction_aware_endpoint", "first_copy", "last_copy", "mean_copies")
PRIMARY_READOUT = "direction_aware_endpoint"
PRIMARY_PAIR = ("hard_carry", "dual_gru_matched")
PRIMARY_CONDITION = "D1_k4"
SECONDARY_PAIRS = (
    ("hard_carry", "soft_carry"),
    ("hard_carry", "dual_lstm_matched"),
    ("soft_carry", "dual_gru_matched"),
    ("soft_carry", "dual_lstm_matched"),
)

# Historical validation-only regression references (seed 42; verification only — NEVER hardcoded outputs)
EXPECTED_SEED42_CLEAN_F1 = {
    "hard_carry": 0.914141,
    "soft_carry": 0.917098,
    "dual_gru_matched": 0.914216,
    "dual_lstm_matched": 0.917171,
    "linear_focal": 0.913974,
}
EXPECTED_SEED42_ENDPOINT_REPETITION_F1 = {
    "hard_carry": {"D1_k2": 0.91304, "D1_k3": 0.91153, "D1_k4": 0.911403},
    "soft_carry": {"D1_k2": 0.91427, "D1_k3": 0.91053, "D1_k4": 0.897377},
}
