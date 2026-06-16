"""Prover config for OpenAI API models.

Set ``OPENAI_API_KEY`` before running live Temporal HERMES workflows. The
model can be changed here or overridden from the Temporal CLI.
"""
import os

from prover.utils import AttrDict


batch_size = 4
pass_k = 1
model_path = os.getenv("HERMES_OPENAI_PROVER_MODEL", "gpt-5.4-mini")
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


theorem_prompt = """Complete the following Lean 4 code:

```lean4
<header>

<body>```

Before producing the Lean 4 code to formally prove the given theorem, provide a detailed proof plan outlining the main proof steps and strategies.
The plan should highlight key ideas, intermediate lemmas, and proof structures that will guide the construction of the final formal proof. Enclose the formal proof in a ```lean4 block.
"""
