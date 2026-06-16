"""Translator config for OpenAI API models.

Set ``OPENAI_API_KEY`` before running live Temporal HERMES workflows. The
model can be changed here or overridden from the Temporal CLI.
"""
import os

from prover.utils import AttrDict


batch_size = 4
pass_k = 1
model_path = os.getenv("HERMES_OPENAI_TRANSLATOR_MODEL", "gpt-5.4-mini")
model_args = AttrDict(
    mode="cot",
    temperature=0.3,
    max_tokens=8192,
    max_completion_tokens=8192,
    top_p=0.95,
    timeout=300,
    reasoning_effort="medium",
)

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
api_mode = True


translation_prompt = (
    "Please autoformalize the following natural language problem statement in Lean 4. "
    "Use the following theorem name: test\n"
    "The natural language statement is:\n"
    "<question>\n"
    "Think before you provide the lean statement, then enclose the final Lean 4 "
    "statement in a ```lean4 ... ``` block."
)
