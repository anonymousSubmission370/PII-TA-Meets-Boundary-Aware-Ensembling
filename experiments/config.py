"""
Experiment configurations — matches the notebook (triet_15_5.ipynb) settings.
"""

import os
from typing import Dict, List

# ==========================================================
# SHARED CONFIG
# ==========================================================
DATASETS = [
    "trinhtrantran122/gen_aug_dataset",
]

LABEL_DIR = "label_descriptions"
OUTPUT_DIR = "benchmark_outputs_gliner"
PRED_DIR = os.path.join(OUTPUT_DIR, "predictions_json")

LANGUAGE: List[str] = ["en", "de", "vi"]

FAST_TEST = False
MAX_SAMPLES = 20 if FAST_TEST else 100000
IOU_THRESHOLD = 0.5
THRESHOLD = 0.5
NEW_MAX_WIDTH = 100
RANDOM_SEED = 123

for d in [LABEL_DIR, OUTPUT_DIR, PRED_DIR]:
    os.makedirs(d, exist_ok=True)

# ==========================================================
# PII LABEL DEFINITIONS
# ==========================================================
PII_LABEL_DESCRIPTIONS: Dict[str, str] = {
    "PREFIX": "Personal titles and prefixes",
    "PERSONAL_NAME": "Full, given, and family names",
    "SEX": "Biological sex and gender identities",
    "AGE": "Age values",
    "DOB": "Dates of birth",
    "PHONE_NUMBER": "Telephone and mobile numbers",
    "EMAIL": "Email addresses",
    "LOCATION": "Geographic regions and cities",
    "STREET_ADDRESS": "Specific local and street addresses",
    "ZIPCODE": "Postal and ZIP codes",
    "GPS_COORDINATE": "GPS coordinates and latitude/longitude",
    "USERNAME": "Usernames and digital aliases",
    "PASSWORD": "Passwords and login credentials",
    "PIN": "Personal Identification Numbers (PINs)",
    "URL": "URLs and web addresses",
    "IP_ADDRESS": "IP addresses",
    "ACCOUNT_NUMBER": "Bank account numbers",
    "AMOUNT": "Monetary amounts and values",
    "CREDIT_CARD_ISSUER": "Credit card issuers and brands",
    "CREDIT_CARD_NUMBER": "Credit card numbers",
    "CREDIT_CARD_CVV": "Credit card verification values (CVV/CVC)",
    "IBAN": "International Bank Account Numbers (IBAN)",
    "BIC_SWIFT": "BIC and SWIFT codes",
    "CRYPTO_ADDRESS": "Cryptocurrency addresses",
    "OCCUPATION": "Occupations, job titles, and industries",
    "SSN_CCCD": "Social Security and national identification numbers",
    "PASSPORT_NUM": "Passport numbers",
    "DRIVER_LICENSE": "Driver's license numbers",
    "TAX_ID": "Tax identification numbers",
    "DATE": "General calendar dates",
    "TIME": "Specific times of day",
    "MARITAL_STATUS": "Marital and legal relationship status",
    "RELIGION": "Religious affiliations and beliefs",
    "ETHNICITY": "Ethnicities and cultural backgrounds",
    "TRADE_UNION_INFO": "Trade union membership and affiliations",
    "NATIONALITY": "Nationalities and citizenships",
    "HEALTH_INSURANCE": "Health insurance numbers and identifiers",
    "HEALTH_STATUS": "Health status and medical conditions",
}

ALL_LABELS = list(PII_LABEL_DESCRIPTIONS.keys())

# ==========================================================
# FINE-TUNING CONFIG
# ==========================================================
FINETUNE_CONFIG = {
    "HF_TOKEN": os.getenv("HF_TOKEN", ""),
    "HF_USERNAME": "quynong",
    "REPO_NAME": "gliner2-rosenxt-multi-v8",
    "BASE_MODEL": "fastino/gliner2-multi-v1",
    "DATASET_ID": "quynong/rosenxt-combine-ne-v2",
    "LANGUAGE": ["en", "de", "vi"],
    "OUTPUT_DIR": "./output",
    "MAX_TRAIN_SAMPLES": 1000000,
    "MAX_VAL_SAMPLES": 100,
    "USE_LABEL_DESCRIPTIONS": True,
    "USE_LORA": False,
    "NEW_MAX_WIDTH": 30,
    "TOTAL_EPOCHS": 3,
    "BATCH_SIZE": 8,
    "CHECKPOINT_NAME": "final",
}

# ==========================================================
# EXPERIMENT DEFINITIONS (benchmark)
# ==========================================================


def get_experiments() -> Dict[str, callable]:
    """
    Returns a dict of experiment_name -> builder_function.
    Each builder function creates a model wrapper for benchmark.
    """
    from models.wrappers import (
        GLiNER2FinetunedWrapper,
        GLiNER2Wrapper,
        GLiNERWrapper,
        mmBERTWrapper,
    )

    experiments = {
        "multi_1": lambda: GLiNER2FinetunedWrapper(
            finetuned_repo="MinhTriet/gliner2-multi-v1-3e-20260514",
            use_label_description=False,
            use_rules=True,
            threshold=0.7,
            MAX_SPAN=30,
        ),
        # ── Uncomment to add more experiments ──
        # "gliner_baseline": lambda: GLiNERWrapper(
        #     model_name="MinhTriet/gliner_multi-v2.1-maxlen768-5epochs-best",
        #     threshold=THRESHOLD,
        # ),
        # "mmBERT-multilingual": lambda: mmBERTWrapper(
        #     hf_repo="quynong/multilingual",
        #     subfolder="jhu-clsp-mmBERT-base",
        #     threshold=0.5,
        #     use_rules=False,
        # ),
        # "XLMBERT": lambda: mmBERTWrapper(
        #     hf_repo="quynong/multilingualv1",
        #     subfolder="FacebookAI-xlm-roberta-base",
        #     threshold=0.5,
        #     use_rules=True,
        # ),
        # "gliner2_lora_adapter": lambda: GLiNER2Wrapper(
        #     model_name="fastino/gliner2-base-v1",
        #     adapter_repo="quynong/gliner2-ai45000en-pii-lora",
        #     checkpoint_folder="best",
        #     use_label_description=True,
        #     use_rules=True,
        #     threshold=THRESHOLD,
        # ),
    }
    return experiments
