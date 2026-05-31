"""
llm_module_weighting.py

Calls Gemini (or a heuristic fallback) to produce per-module lambda weights
for the Evidence-Calibrated Modular Policy Gradient (ECMPG) method.

Lambda modes:
    llm        – call Gemini; fall back to heuristic on error
    heuristic  – statistics-based weights, no API call
    fixed      – all lambdas = 1.0
    random     – uniform [0, 2]
"""

import os
import re
import json
import time
import random
from typing import Dict, List, Optional

from agent.policy.modular_policy_gradient import MODULE_NAMES

# ---------------------------------------------------------------------------
# Prompt audit
# ---------------------------------------------------------------------------

# Substring patterns that must never appear in a prompt we send to the LLM.
# Direction words use word-boundary regex to avoid false positives in words
# like "output", "downtown", etc.
_SUBSTRING_FORBIDDEN = [
    "CliffWalking",
    "cliff",
    "grid",
    "4x12",
    "goal location",
    "reach the goal at",
    "coordinates",
    "-100",
]
_WORD_FORBIDDEN = ["up", "down", "left", "right", "start"]


def audit_prompt(prompt: str, save_path: Optional[str] = None) -> None:
    """
    Raise ValueError (and optionally save the bad prompt) if any forbidden
    string is present in prompt.
    """
    found = []
    for f in _SUBSTRING_FORBIDDEN:
        if f in prompt:
            found.append(repr(f))
    for w in _WORD_FORBIDDEN:
        if re.search(rf"\b{re.escape(w)}\b", prompt, re.IGNORECASE):
            found.append(repr(w))

    if found:
        msg = f"[PROMPT AUDIT FAILED] forbidden strings: {found}"
        print(f"\n{'!'*60}\n{msg}\n{'!'*60}")
        if save_path:
            with open(save_path, "w") as fh:
                fh.write(prompt)
        raise ValueError(msg)


# ---------------------------------------------------------------------------
# Heuristic fallback
# ---------------------------------------------------------------------------

def _heuristic_weights(summary: dict) -> dict:
    bins = summary.get("reward_bin_counts", {})
    total = max(1, sum(bins.values()))
    very_low_frac = bins.get("very_low", 0) / total

    scores = summary.get("rank_normalized_scores", [0.5])
    mean_score = float(sum(scores) / max(1, len(scores)))

    n_states = summary.get("unique_anonymous_states_visited", 1)
    stochastic = summary.get("stochastic_like_state_action_pairs", 0)

    return {
        "goal":        round(max(0.2, 2.0 * (1.0 - mean_score)), 3),
        "risk":        round(min(2.0, 0.5 + 3.0 * very_low_frac), 3),
        "exploration": round(max(0.2, 2.0 - n_states / 24.0), 3),
        "uncertainty": round(min(2.0, 0.5 + stochastic * 0.2), 3),
        "evidence":    ["heuristic fallback – no LLM call"],
    }


# ---------------------------------------------------------------------------
# LLM module weighter
# ---------------------------------------------------------------------------

class LLMModuleWeighter:
    """
    Produces module weights {goal, risk, exploration, uncertainty} ∈ [0, 2]
    from an anonymised trajectory summary.
    """

    def __init__(
        self,
        model_name: str = "gemini-1.5-flash",
        lambda_mode: str = "llm",
        fallback_on_error: bool = True,
    ):
        self.model_name = model_name
        self.lambda_mode = lambda_mode
        self.fallback_on_error = fallback_on_error
        self._client = None

        if lambda_mode == "llm":
            self._init_client()

    # ------------------------------------------------------------------
    # Client initialisation
    # ------------------------------------------------------------------

    def _init_client(self):
        from openai import OpenAI
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not api_key:
            raise EnvironmentError(
                "DEEPSEEK_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        self._client = OpenAI(
            api_key=api_key,
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )
        print(f"[LLMModuleWeighter] Using DeepSeek ({self.model_name})")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_weights(
        self,
        summary: dict,
        prompt_save_path: Optional[str] = None,
    ) -> dict:
        """
        Returns dict with keys [goal, risk, exploration, uncertainty, evidence].
        """
        if self.lambda_mode == "fixed":
            return {n: 1.0 for n in MODULE_NAMES} | {"evidence": ["fixed lambdas"]}
        if self.lambda_mode == "random":
            return {n: round(random.uniform(0.0, 2.0), 3) for n in MODULE_NAMES} | {
                "evidence": ["random lambdas"]
            }
        if self.lambda_mode == "heuristic":
            return _heuristic_weights(summary)
        # llm mode
        return self._llm_weights(summary, prompt_save_path)

    def build_prompt(self, summary: dict) -> str:
        summary_str = json.dumps(summary, indent=2)
        return (
            "You are analyzing an UNKNOWN discrete decision process.\n"
            "The environment identity and semantics are completely hidden.\n"
            "State tokens (e.g. S0, S17) and action codes (integers) are anonymous.\n"
            "Reward bins: very_low, low, medium, high (exact values are hidden).\n"
            "Scores are rank-normalized in [0, 1] (1.0 = best observed, 0.0 = worst).\n\n"
            "Your task: assign lambda weights for a modular policy gradient method.\n"
            "The weights scale auxiliary losses that guide gradient-based RL training.\n\n"
            "Modules:\n"
            "  goal        – learns from the advantage/return signal\n"
            "  risk        – penalizes actions that lead to unusually poor outcomes\n"
            "  exploration – encourages diverse action selection via entropy\n"
            "  uncertainty – focuses entropy on stochastic-looking state-action pairs\n\n"
            "Rules:\n"
            "1. Return ONLY valid JSON, no markdown fences.\n"
            "2. Each weight must be a float in [0.0, 2.0].\n"
            "3. Include an 'evidence' list (max 4 short strings) explaining the choice.\n"
            "4. Do NOT mention the environment name, map layout, named movement\n"
            "   directions, or spatial positions. Do not guess the task.\n\n"
            f"Trajectory summary:\n{summary_str}\n\n"
            "Return JSON:\n"
            "{\n"
            '  "goal": <float>,\n'
            '  "risk": <float>,\n'
            '  "exploration": <float>,\n'
            '  "uncertainty": <float>,\n'
            '  "evidence": [<string>, ...]\n'
            "}"
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _parse_response(self, text: str) -> dict:
        text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON object in LLM response: {text[:300]}")
        data = json.loads(match.group())
        weights = {}
        for name in MODULE_NAMES:
            w = float(data.get(name, 1.0))
            weights[name] = round(max(0.0, min(2.0, w)), 4)
        weights["evidence"] = data.get("evidence", [])
        return weights

    def _llm_weights(
        self, summary: dict, prompt_save_path: Optional[str] = None
    ) -> dict:
        prompt = self.build_prompt(summary)
        # Audit before sending
        bad_prompt_path = (
            prompt_save_path.replace(".txt", "_BAD.txt")
            if prompt_save_path
            else None
        )
        audit_prompt(prompt, save_path=bad_prompt_path)

        if prompt_save_path:
            with open(prompt_save_path, "w") as fh:
                fh.write(prompt)

        for attempt in range(3):
            try:
                completion = self._client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = completion.choices[0].message.content
                return self._parse_response(text)
            except Exception as exc:
                print(f"[LLMModuleWeighter] attempt {attempt + 1} failed: {exc}")
                if attempt < 2:
                    time.sleep(15)

        if self.fallback_on_error:
            print("[LLMModuleWeighter] all retries failed – using heuristic weights.")
            return _heuristic_weights(summary)
        raise RuntimeError("LLM module weighting failed after 3 attempts.")
