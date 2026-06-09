"""
llm_local_policy_prior.py

DeepSeek interface for anonymous local policy-prior hypotheses.
"""

import json
import os
import random
import re
import time
from typing import Optional


def _clamp_conf(x) -> float:
    try:
        return round(max(0.0, min(1.0, float(x))), 4)
    except Exception:
        return 0.0


class LLMLocalPolicyPrior:
    def __init__(
        self,
        model_name: str = "deepseek-chat",
        mode: str = "llm",
        fallback_on_error: bool = True,
    ):
        self.model_name = model_name
        self.mode = mode
        self.fallback_on_error = fallback_on_error
        self._client = None
        if mode == "llm":
            self._init_client()

    def _init_client(self):
        from openai import OpenAI

        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not api_key:
            raise EnvironmentError(
                "DEEPSEEK_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        timeout_s = float(os.environ.get("DEEPSEEK_TIMEOUT_SECONDS", "45"))
        self._client = OpenAI(
            api_key=api_key,
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            timeout=timeout_s,
        )
        print(f"[LLMLocalPolicyPrior] Using DeepSeek ({self.model_name}, timeout={timeout_s:g}s)")

    def build_prompt(self, summary: dict) -> str:
        summary_str = json.dumps(summary, indent=2)
        return (
            "You are analyzing an UNKNOWN finite decision process.\n"
            "The environment identity, state meanings, action meanings, map/geometry, "
            "and exact reward values are hidden.\n"
            "You must not guess the task identity in this policy-advice response.\n\n"
            "Use the anonymous empirical transition evidence to produce LOCAL policy "
            "hypotheses. Prefer conservative advice supported by repeated evidence.\n\n"
            "Return ONLY valid JSON with these keys:\n"
            "{\n"
            '  "avoid": [{"state": "S<num>", "action": <int>, "confidence": <0..1>, "reason": "..."}],\n'
            '  "prefer": [{"state": "S<num>", "action": <int>, "confidence": <0..1>, "reason": "..."}],\n'
            '  "explore": [{"state": "S<num>", "actions": [<int>, ...], "confidence": <0..1>, "reason": "..."}],\n'
            '  "evidence": ["short note", "..."]\n'
            "}\n\n"
            "Guidelines:\n"
            "- avoid: actions with repeated very_low reward bins, low normalized "
            "reward stats, or low ranked episodes.\n"
            "- prefer: actions appearing in higher ranked episodes without many bad bins.\n"
            "- explore: states/actions with limited visits or multiple successors.\n"
            "- Do not infer the total number of environment states from observed "
            "anonymous state counts; only recent-window visited states are shown.\n"
            "- Keep each list to at most 12 entries.\n\n"
            f"Anonymous empirical summary:\n{summary_str}\n"
        )

    def _parse(self, text: str) -> dict:
        text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON object in response: {text[:300]}")
        data = json.loads(match.group())
        out = {"avoid": [], "prefer": [], "explore": [], "evidence": []}

        for key in ["avoid", "prefer"]:
            for item in data.get(key, [])[:20]:
                out[key].append(
                    {
                        "state": str(item.get("state", "")),
                        "action": int(item.get("action", 0)),
                        "confidence": _clamp_conf(item.get("confidence", 0.0)),
                        "reason": str(item.get("reason", ""))[:160],
                    }
                )

        for item in data.get("explore", [])[:20]:
            actions = item.get("actions", [])
            if not isinstance(actions, list):
                actions = [actions]
            out["explore"].append(
                {
                    "state": str(item.get("state", "")),
                    "actions": [int(a) for a in actions[:8]],
                    "confidence": _clamp_conf(item.get("confidence", 0.0)),
                    "reason": str(item.get("reason", ""))[:160],
                }
            )
        out["evidence"] = [str(x)[:160] for x in data.get("evidence", [])[:6]]
        return out

    def _heuristic_prior(self, summary: dict) -> dict:
        avoid, prefer, explore = [], [], []
        for row in summary.get("state_action_evidence", []):
            visits = max(1, int(row.get("visits", 0)))
            very_low = row.get("reward_bin_counts", {}).get("very_low", 0)
            very_low_norm_frac = float(
                row.get("normalized_reward_stats", {}).get("very_low_fraction", 0.0)
            )
            low_frac = float(row.get("low_score_fraction", 0.0))
            high_frac = float(row.get("high_score_fraction", 0.0))
            state = row.get("anon_state")
            action = int(row.get("action_code", 0))
            if very_low >= 2 or very_low_norm_frac >= 0.2 or low_frac >= 0.55:
                avoid.append(
                    {
                        "state": state,
                        "action": action,
                        "confidence": round(min(1.0, very_low / visits + low_frac), 3),
                        "reason": "repeated low reward bins or low ranked episodes",
                    }
                )
            elif visits >= 2 and high_frac >= 0.55 and very_low == 0:
                prefer.append(
                    {
                        "state": state,
                        "action": action,
                        "confidence": round(min(1.0, high_frac), 3),
                        "reason": "appears mostly in higher ranked episodes",
                    }
                )
            if visits <= 2 or len(row.get("successor_counts", [])) > 1:
                explore.append(
                    {
                        "state": state,
                        "actions": [action],
                        "confidence": 0.4 if visits <= 2 else 0.6,
                        "reason": "sparse evidence or multiple observed successors",
                    }
                )
        return {
            "avoid": avoid[:12],
            "prefer": prefer[:12],
            "explore": explore[:12],
            "evidence": ["heuristic local prior fallback"],
        }

    def get_prior(self, summary: dict, prompt_save_path: Optional[str] = None) -> dict:
        if self.mode == "none":
            return {"avoid": [], "prefer": [], "explore": [], "evidence": ["no prior"]}
        if self.mode == "heuristic":
            return self._heuristic_prior(summary)
        if self.mode == "random":
            rows = summary.get("state_action_evidence", [])
            picks = random.sample(rows, min(6, len(rows))) if rows else []
            return {
                "avoid": [
                    {
                        "state": r["anon_state"],
                        "action": int(r["action_code"]),
                        "confidence": 0.3,
                        "reason": "random baseline",
                    }
                    for r in picks[:3]
                ],
                "prefer": [
                    {
                        "state": r["anon_state"],
                        "action": int(r["action_code"]),
                        "confidence": 0.3,
                        "reason": "random baseline",
                    }
                    for r in picks[3:]
                ],
                "explore": [],
                "evidence": ["random local prior baseline"],
            }

        prompt = self.build_prompt(summary)
        if prompt_save_path:
            with open(prompt_save_path, "w") as fh:
                fh.write(prompt)

        for attempt in range(3):
            try:
                completion = self._client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                )
                return self._parse(completion.choices[0].message.content)
            except Exception as exc:
                print(f"[LLMLocalPolicyPrior] attempt {attempt + 1} failed: {exc}")
                if attempt < 2:
                    time.sleep(15)

        if self.fallback_on_error:
            print("[LLMLocalPolicyPrior] all retries failed; using heuristic prior.")
            return self._heuristic_prior(summary)
        raise RuntimeError("LLM local policy prior failed after 3 attempts.")

    def get_potentials(self, summary: dict, prompt_save_path: Optional[str] = None) -> dict:
        prompt = (
            "You are analyzing an UNKNOWN finite decision process. State tokens are "
            "anonymous, action meanings and exact rewards are hidden, and you must not "
            "guess the task identity.\n\n"
            "Infer anonymous state potentials phi in [0,1]. Higher phi should mean the "
            "state appears closer to successful/high-score trajectories; lower phi "
            "should mean the state appears associated with low-score or bad outcomes. "
            "Use conservative confidence values.\n\n"
            "Return ONLY JSON:\n"
            '{"potentials":[{"state":"S<num>","phi":<0..1>,"confidence":<0..1>,'
            '"reason":"..."}],"evidence":["..."]}\n\n'
            f"Anonymous empirical summary:\n{json.dumps(summary, indent=2)}\n"
        )
        if prompt_save_path:
            with open(prompt_save_path, "w") as fh:
                fh.write(prompt)
        if self.mode != "llm":
            return self._heuristic_potentials(summary)
        for attempt in range(3):
            try:
                completion = self._client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                )
                return self._parse_potentials(completion.choices[0].message.content)
            except Exception as exc:
                print(f"[LLMLocalPolicyPrior potentials] attempt {attempt + 1} failed: {exc}")
                if attempt < 2:
                    time.sleep(15)
        if self.fallback_on_error:
            return self._heuristic_potentials(summary)
        raise RuntimeError("LLM potential generation failed after 3 attempts.")

    def _parse_potentials(self, text: str) -> dict:
        text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON object in response: {text[:300]}")
        data = json.loads(match.group())
        out = {"potentials": [], "evidence": []}
        for item in data.get("potentials", [])[:40]:
            out["potentials"].append(
                {
                    "state": str(item.get("state", "")),
                    "phi": _clamp_conf(item.get("phi", 0.5)),
                    "confidence": _clamp_conf(item.get("confidence", 0.0)),
                    "reason": str(item.get("reason", ""))[:160],
                }
            )
        out["evidence"] = [str(x)[:160] for x in data.get("evidence", [])[:6]]
        return out

    def _heuristic_potentials(self, summary: dict) -> dict:
        by_state = {}
        for row in summary.get("state_action_evidence", []):
            state = row.get("anon_state")
            high = float(row.get("high_score_fraction", 0.0))
            low = float(row.get("low_score_fraction", 0.0))
            mean = float(row.get("mean_rank_score_when_seen", 0.5))
            score = max(0.0, min(1.0, 0.5 * mean + 0.35 * high + 0.15 * (1.0 - low)))
            visits = int(row.get("visits", 0))
            old = by_state.get(state)
            if old is None or visits > old["visits"]:
                by_state[state] = {"phi": score, "visits": visits}
        return {
            "potentials": [
                {"state": s, "phi": round(v["phi"], 3), "confidence": 0.5, "reason": "heuristic potential fallback"}
                for s, v in list(by_state.items())[:40]
            ],
            "evidence": ["heuristic potentials"],
        }

    def get_schedule(self, summary: dict, prompt_save_path: Optional[str] = None) -> dict:
        prompt = (
            "You are diagnosing an UNKNOWN finite decision process from blinded training "
            "diagnostics. Do not guess the environment identity. Choose a bounded high-level "
            "training schedule, not direct policy advice.\n\n"
            "Return ONLY JSON:\n"
            '{"failure_mode":"catastrophic_failures|looping_no_progress|insufficient_exploration|'
            'stochastic_instability|inefficient_success|mixed","confidence":<0..1>,'
            '"schedule":{"epsilon_multiplier":<float>,"entropy_multiplier":<float>,'
            '"intrinsic_beta_multiplier":<float>,"risk_mode":"low|medium|high"},'
            '"duration_updates":<20..80>,"evidence":["..."]}\n\n'
            f"Anonymous diagnostics:\n{json.dumps(summary, indent=2)}\n"
        )
        if prompt_save_path:
            with open(prompt_save_path, "w") as fh:
                fh.write(prompt)
        if self.mode != "llm":
            return self._heuristic_schedule(summary)
        for attempt in range(3):
            try:
                completion = self._client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                )
                return self._parse_schedule(completion.choices[0].message.content)
            except Exception as exc:
                print(f"[LLMLocalPolicyPrior schedule] attempt {attempt + 1} failed: {exc}")
                if attempt < 2:
                    time.sleep(15)
        if self.fallback_on_error:
            return self._heuristic_schedule(summary)
        raise RuntimeError("LLM schedule generation failed after 3 attempts.")

    def get_aux_weights(
        self,
        summary: dict,
        prompt_save_path: Optional[str] = None,
        style: str = "standard",
    ) -> dict:
        if style == "rich_locked":
            extra_guidance = (
                "You are given richer blinded learning-curve, action-distribution, "
                "transition-stochasticity, optimizer-control, and empirical-potential "
                "context. Use it to decide whether training needs exploration, "
                "stabilization, or exploitation. The downstream controller may lock "
                "into exploitation after competence, so prefer weights that help the "
                "next short phase rather than long-term scheduling.\n\n"
            )
        elif style == "rich_open":
            extra_guidance = (
                "You are given richer blinded context and will be queried repeatedly. "
                "There is no permanent exploit lock in this variant, so explicitly "
                "reduce exploration and entropy when returns/lengths suggest competence. "
                "Avoid repeatedly asking for exploration merely because some anonymous "
                "state-action pairs remain uncertain.\n\n"
            )
        elif style == "rich_open_exploit":
            extra_guidance = (
                "You are given richer blinded context and will be queried repeatedly. "
                "There is no permanent lock, but this variant should preserve competent "
                "behavior aggressively once recent raw returns improve and episode lengths "
                "shorten. Prefer exploit or stabilize weights in that case: lower epsilon, "
                "entropy, intrinsic reward, and shaping enough to avoid reintroducing broad "
                "exploration. Only increase exploration when both recent returns and lengths "
                "show clear regression or stagnation. Do not guess the environment.\n\n"
            )
        elif style == "lock_guard":
            extra_guidance = (
                "You are being consulted at a possible permanent exploit-lock point in "
                "a rule-based phase controller. The controller has detected competent "
                "recent returns, but a hard lock can either preserve a good policy or "
                "prematurely freeze a brittle one. Use the richer blinded learning curve, "
                "episode lengths, action distribution, transition stochasticity, and "
                "optimizer controls to choose one of these phases: lock_exploit, "
                "soft_lock_exploit, open_exploit, defer, or recover. Use lock_exploit "
                "only when recent returns and lengths are stable and clearly competent. "
                "Use soft_lock_exploit for competent but still noisy behavior. Use "
                "open_exploit or defer when the policy is improving but unstable, so the "
                "outer controller should avoid permanent lock. Do not guess the environment.\n\n"
            )
        elif style == "rich_aggressive":
            extra_guidance = (
                "You are given richer blinded context and this variant will trust your "
                "weights more directly. Make a decisive but bounded correction: increase "
                "exploration only when recent trend and lengths clearly show stagnation; "
                "otherwise stabilize or exploit. Do not reveal or guess the environment.\n\n"
            )
        else:
            extra_guidance = ""
        prompt = (
            "You are analyzing an UNKNOWN finite decision process from blinded training "
            "diagnostics. Do not guess the environment identity. Choose bounded scalar "
            "auxiliary weights for an RL optimizer; do not give state/action policy advice.\n\n"
            "The optimizer has these auxiliary controls:\n"
            "- epsilon_multiplier: scales random rollout exploration.\n"
            "- entropy_multiplier: scales the entropy bonus.\n"
            "- intrinsic_beta_multiplier: scales count-based intrinsic reward.\n"
            "- shaping_beta_multiplier: scales empirical potential-based reward shaping.\n\n"
            "Return ONLY JSON:\n"
            '{"phase":"explore|stabilize|exploit|mixed","confidence":<0..1>,'
            '"weights":{"epsilon_multiplier":<float>,"entropy_multiplier":<float>,'
            '"intrinsic_beta_multiplier":<float>,"shaping_beta_multiplier":<float>},'
            '"duration_updates":<40..120>,"evidence":["..."]}\n\n'
            "Guidelines: if recent episodes are very long or low-scoring, increase exploration "
            "moderately; if recent scores are competent, reduce exploration and entropy. Keep "
            "all multipliers conservative.\n\n"
            f"{extra_guidance}"
            f"Anonymous diagnostics:\n{json.dumps(summary, indent=2)}\n"
        )
        if prompt_save_path:
            with open(prompt_save_path, "w") as fh:
                fh.write(prompt)
        if self.mode != "llm":
            return self._heuristic_aux_weights(summary)
        for attempt in range(3):
            try:
                completion = self._client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                )
                return self._parse_aux_weights(completion.choices[0].message.content)
            except Exception as exc:
                print(f"[LLMLocalPolicyPrior aux] attempt {attempt + 1} failed: {exc}")
                if attempt < 2:
                    time.sleep(15)
        if self.fallback_on_error:
            return self._heuristic_aux_weights(summary)
        raise RuntimeError("LLM auxiliary weighting failed after 3 attempts.")

    def _parse_aux_weights(self, text: str) -> dict:
        text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON object in response: {text[:300]}")
        data = json.loads(match.group())
        weights = data.get("weights", {})
        return {
            "phase": str(data.get("phase", "mixed")),
            "confidence": _clamp_conf(data.get("confidence", 0.5)),
            "weights": {
                "epsilon_multiplier": max(0.35, min(1.8, float(weights.get("epsilon_multiplier", 1.0)))),
                "entropy_multiplier": max(0.35, min(1.8, float(weights.get("entropy_multiplier", 1.0)))),
                "intrinsic_beta_multiplier": max(0.35, min(1.8, float(weights.get("intrinsic_beta_multiplier", 1.0)))),
                "shaping_beta_multiplier": max(0.0, min(1.8, float(weights.get("shaping_beta_multiplier", 1.0)))),
            },
            "duration_updates": int(max(40, min(120, int(data.get("duration_updates", 80))))),
            "evidence": [str(x)[:160] for x in data.get("evidence", [])[:6]],
        }

    def _heuristic_aux_weights(self, summary: dict) -> dict:
        mean_len = float(summary.get("mean_episode_length", 0.0))
        mean_score = float(summary.get("mean_rank_normalized_score", 0.5))
        if mean_len > 150 or mean_score < 0.35:
            phase = "explore"
            eps, ent, intr, shaping = 1.25, 1.2, 1.2, 1.0
        elif mean_score > 0.65:
            phase = "exploit"
            eps, ent, intr, shaping = 0.55, 0.55, 0.55, 0.7
        else:
            phase = "stabilize"
            eps, ent, intr, shaping = 0.85, 0.8, 0.8, 0.9
        return {
            "phase": phase,
            "confidence": 0.5,
            "weights": {
                "epsilon_multiplier": eps,
                "entropy_multiplier": ent,
                "intrinsic_beta_multiplier": intr,
                "shaping_beta_multiplier": shaping,
            },
            "duration_updates": 80,
            "evidence": ["heuristic auxiliary weights"],
        }

    def _parse_schedule(self, text: str) -> dict:
        text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON object in response: {text[:300]}")
        data = json.loads(match.group())
        sched = data.get("schedule", {})
        return {
            "failure_mode": str(data.get("failure_mode", "mixed")),
            "confidence": _clamp_conf(data.get("confidence", 0.5)),
            "schedule": {
                "epsilon_multiplier": max(0.5, min(2.0, float(sched.get("epsilon_multiplier", 1.0)))),
                "entropy_multiplier": max(0.5, min(2.0, float(sched.get("entropy_multiplier", 1.0)))),
                "intrinsic_beta_multiplier": max(0.5, min(2.0, float(sched.get("intrinsic_beta_multiplier", 1.0)))),
                "risk_mode": str(sched.get("risk_mode", "medium")),
            },
            "duration_updates": int(max(20, min(80, int(data.get("duration_updates", 20))))),
            "evidence": [str(x)[:160] for x in data.get("evidence", [])[:6]],
        }

    def _heuristic_schedule(self, summary: dict) -> dict:
        mean_len = float(summary.get("mean_episode_length", 0.0))
        bad = float(summary.get("global_normalized_reward_stats", {}).get("very_low_fraction", 0.0))
        if mean_len > 150:
            mode, eps, ent, intr = "looping_no_progress", 1.5, 1.3, 1.5
        elif bad > 0.05:
            mode, eps, ent, intr = "catastrophic_failures", 0.8, 1.1, 1.0
        else:
            mode, eps, ent, intr = "mixed", 1.0, 1.0, 1.0
        return {
            "failure_mode": mode,
            "confidence": 0.5,
            "schedule": {
                "epsilon_multiplier": eps,
                "entropy_multiplier": ent,
                "intrinsic_beta_multiplier": intr,
                "risk_mode": "medium",
            },
            "duration_updates": 20,
            "evidence": ["heuristic schedule fallback"],
        }

    def guess_environment(self, summary: dict, save_path: Optional[str] = None) -> dict:
        if self.mode != "llm":
            result = {"guess": "not_run", "reason": "guess requires llm mode"}
            if save_path:
                with open(save_path, "w") as fh:
                    json.dump(result, fh, indent=2)
            return result

        prompt = (
            "You are auditing whether an anonymized decision-process summary leaks "
            "environment identity. The summary hides names, coordinates, exact rewards, "
            "and action meanings. Try to guess the most likely benchmark environment. "
            "If the evidence is insufficient, answer unknown.\n\n"
            "Important: observed anonymous state counts are recent-window coverage, "
            "not total environment state count. Do not cite them as total states.\n\n"
            "Return ONLY JSON:\n"
            '{"guess": "...", "confidence": <0..1>, "reasons": ["...", "..."]}\n\n'
            f"Anonymous empirical summary:\n{json.dumps(summary, indent=2)}\n"
        )
        try:
            completion = self._client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
            )
            result = self._parse_guess(completion.choices[0].message.content)
        except Exception as exc:
            result = {"guess": "error", "confidence": 0.0, "reasons": [str(exc)]}

        if save_path:
            with open(save_path, "w") as fh:
                json.dump(result, fh, indent=2)
        return result

    def _parse_guess(self, text: str) -> dict:
        text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return {"guess": text[:120], "confidence": 0.0, "reasons": []}
        data = json.loads(match.group())
        return {
            "guess": str(data.get("guess", "unknown"))[:120],
            "confidence": _clamp_conf(data.get("confidence", 0.0)),
            "reasons": [str(x)[:200] for x in data.get("reasons", [])[:6]],
        }
