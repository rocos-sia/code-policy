"""V14.1 selection and generation behavior."""


class Improver:
    def select_memory(self, prompt, skill_cards, failure_memory, max_items):
        return skill_cards[:max_items]

    def diagnose_dev(
        self,
        mode,
        prompt,
        probe_summary,
        parent_dev,
        attempt_history,
        external_retry: bool,
    ):
        return {}

    def compose_brief(
        self,
        mode,
        prompt,
        diagnosis,
        selected_memory,
        gen,
        max_gens,
        remaining_episodes,
        external_retry: bool,
    ):
        return ""

    def plan_dev_verification(
        self, gen, dev_rows, parent_dev_metrics, remaining_episodes
    ):
        return {"repeat_seeds": [], "validate_now": True, "reject_reason": ""}

    def rank_for_validation(self, trials, parent_dev_metrics):
        ordered = sorted(
            trials, key=lambda t: (t["dev"]["full"], t["dev"]["mean"]), reverse=True
        )
        return [t["key"] for t in ordered]

    def distill_outcome(
        self, outcome, mode, prompt, dev_history, final_code, existing_memory
    ):
        return existing_memory
