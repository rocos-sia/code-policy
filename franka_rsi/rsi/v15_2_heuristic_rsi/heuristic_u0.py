"""The linear, memory-preserving control."""


class HeuristicPolicy:
    def select_memory(self, prompt, skill_cards, failure_memory, max_items):
        return skill_cards[:max_items]

    def select_parents(self, mode, archive, external_retry, gen, max_gens):
        return {
            "primary_gen": archive[-1]["gen"] if archive else None,
            "complement_gen": None,
            "contrast_gen": None,
            "strategy_tag": "linear",
        }

    def check_novelty(self, candidate_stats, archive, external_retry):
        return {"accept": True, "reason": ""}

    def compose_micro_signal(
        self, mode, archive, parent_selection, external_retry, gen, max_gens
    ):
        return ""

    def rank_for_validation(self, trials, parent_dev_metrics):
        ordered = sorted(
            trials, key=lambda t: (t["dev"]["full"], t["dev"]["mean"]), reverse=True
        )
        return [t["key"] for t in ordered]

    def distill_memory(self, outcome, prompt, archive, existing_memory):
        return existing_memory
