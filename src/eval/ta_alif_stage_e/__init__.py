"""Stage E — Tokenization-Aware ALIF (TA-ALIF) Natural Tokenization Inference-Only Screening."""

RECOVERY_HF_REPO = "mustaphaelkady/mmbert-alif-checkpoints-public"
RECOVERY_HF_REVISION = "8ee056257edcedf7c2f0fd2f47cb752fc2d91e48"
DEFAULT_STAGE_E_ROOT = "results/wojood_ta_alif_stage_e_v1"

ALIF_ARMS = ("hard_carry", "soft_carry")
CONDITIONS = ("E0_ORIGINAL", "E1_READOUT", "E2_TEMPORAL", "E3_TA_ALIF")
DEFAULT_NOISE_PROBS = (0.00, 0.10, 0.20, 0.30)
DEFAULT_NOISE_SEEDS = (301, 302, 303)

# Archived Stage B SHA-256 dataset/noise hashes (from ALIF_Diagnostics_Final.zip) for strict verification
EXPECTED_STAGE_B_HASHES = {
    "0.00": {
        "0": "3a7ed5a8ccf83fbe5e8c9d5dc3cccc7181fedb1359f05f6b7d2189382edb4ba0",
    },
    "0.10": {
        "301": "0049c506c7e45f5dbbf94a82bf3e642f50cdc1920b4052a06808129e0eb5affb",
        "302": "0ca22d31fd9672d66de33d236b83b5151fd140dfab6156fc9b6825b835ab0270",
        "303": "265c058976b2fd1c9985eb0c309dc502f95dfd3bb5e2ae36485a7ea9689bf451",
    },
    "0.20": {
        "301": "c849d3d91a959d02e19f8ed3e6221558877b6b433d676eee5501eda3ee7d645c",
        "302": "e31ccdebff774c2707003cc50ffb78fc375972eb1936ef0bccb47806530bea3d",
        "303": "ae7f7f9fae7d16b1eb7ec9fdf43229db59014592841111fb6709b52f5eaa0d3b",
    },
    "0.30": {
        "301": "ee58d871c8bc0f26f98bc9ae4c306578e8ca9c9604a4711436835e0252301e0c",
        "302": "5d585550fd3c18dacd209590c451cc65216aadc4abca3c14e9412aa1e60fd2f2",
        "303": "ce0d403c19ad90b2d2b4fb34300f4012e264838d933d7927cb1ce55a02a110b6",
    },
}

# Stage B regression references (seed 42; verification ONLY — never used to generate outputs)
EXPECTED_STAGE_B_SEED42_F1 = {
    "hard_carry": {"0.00": 91.4141, "0.10": 81.5391, "0.20": 70.6790, "0.30": 59.6019},
    "soft_carry": {"0.00": 91.7098, "0.10": 81.4976, "0.20": 70.2815, "0.30": 59.7171},
}

# Predeclared comparison specification
PRIMARY_ARM = "hard_carry"
PRIMARY_NOISE_PROB = "0.20"
PRIMARY_CONTRAST = ("E3_TA_ALIF", "E0_ORIGINAL")

# Decision criteria thresholds (percentage points)
DECISION_PRIMARY_MIN_GAIN_PTS = 1.0
DECISION_CLEAN_MAX_DROP_PTS = 0.5
ASPIRATIONAL_P20_F1_PTS = 73.0
ASPIRATIONAL_P30_F1_PTS = 62.0
