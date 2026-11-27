"""Validate archived and current evaluator receipts after the docs directory move."""
from copy import deepcopy


# Only these exact source revisions changed together with the protocol paths.
# Receipts for new runs always record the actual evaluator digest.
RELOCATED_EVALUATORS = {
    # eval_abo_viewpoint_gap.py
    "a31821af41a2a916f5b00eb99a82f07041af0e00b787df454d5c9e9337fb2c7e":
        "6bd20efc852882fde1b5673a3b9bac17961d55193de4e520fd5e2216b7d1aa9c",
    # eval_gaussian_retrieval.py
    "bfd9306bcaacfb63cd72594bedb46e614aa3db1b20e169e63d50f95f63645853":
        "da5005d7677548ccf7d0efbb45bd3a1c473eb0abc56e100100d532e76f05b4c5",
}


def verify_evaluator_receipt(saved, measured):
    if saved == measured:
        return

    expected = deepcopy(saved)
    # Gaussian stores its evaluator under files. The viewpoint lock is flat.
    fields = expected.get("files", expected)
    migrated = RELOCATED_EVALUATORS.get(fields.get("evaluator"))
    if migrated is not None:
        fields["evaluator"] = migrated
    if expected != measured:
        raise ValueError("Evaluator or locked inputs differ from the saved receipt")
