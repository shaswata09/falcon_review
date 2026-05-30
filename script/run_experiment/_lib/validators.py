"""Family-agnostic wrapper around the three FALCON validators.

`ValidatorBundle(family)` lazily loads the per-family syntactic / semantic /
performance validators from `src/validator/...`. The bundle exposes:

- `syntactic(rule)`           -> dict with `status`, `error_comment`
- `semantic(rule, gt_rule)`   -> dict with `status`, `scores`
- `performance(rule)`         -> dict with `score`, `risk_level`, `issues`
- `all(rule, gt_rule)`        -> dict bundling the three, used as the
                                  mandatory final-rule validator pass.

The bundle owns the semantic encoder + tokenizer instance so the loop loops
don't re-load the model 15 times per CTI.
"""
import os

from . import encoder as _encoder


_PERFORMANCE_PASS_THRESHOLD = 20  # 0=worst, ~100=best -- per existing convention

# Semantic pass threshold for sim(generated_rule, input_CTI) under the CTI-Rule
# bi-encoder. These are the F1-optimal CTI<->rule decision thresholds from the
# final (RUN=4) fine-tuning eval --
# script/fine_tuning/bi-encoder/<family>/all-mpnet-base-v2/metrics.json. The old
# 0.9 was calibrated for rule-vs-rule similarity and far above the cross-modal
# CTI<->rule range (matched-pair mean ~0.97, F1 boundary ~0.71), so nothing
# converged. Override per run via FALCON_SEMANTIC_THRESHOLD.
_SEMANTIC_THRESHOLD_DEFAULTS = {"snort": 0.7112, "yara": 0.7107}


def _semantic_threshold(family: str) -> float:
    env = os.environ.get("FALCON_SEMANTIC_THRESHOLD")
    if env not in (None, ""):
        return float(env)
    return _SEMANTIC_THRESHOLD_DEFAULTS[family]


class ValidatorBundle:
    def __init__(self, family: str):
        assert family in ("snort", "yara"), f"unknown family {family!r}"
        self.family = family
        self._semantic_threshold = _semantic_threshold(family)
        self._model, self._tokenizer, self._device = _encoder.load(family)

        if family == "snort":
            from src.validator.syntactic.snort.snortparser import snort_syntax_checker
            from src.validator.semantic.snort.snort_semantic_validator import snort_semantic_evaluator
            from src.validator.performance.snort.snort_performance_evaluator import evaluate as snort_performance_evaluate
            self._syntactic_fn   = snort_syntax_checker
            self._semantic_fn    = snort_semantic_evaluator
            self._performance_fn = snort_performance_evaluate
        else:
            from src.validator.syntactic.yara.yaraparser import yara_syntax_checker
            from src.validator.semantic.yara.yara_semantic_validator import yara_semantic_evaluator
            from src.validator.performance.yara.yara_performance_evaluator import evaluate as yara_performance_evaluate
            self._syntactic_fn   = yara_syntax_checker
            self._semantic_fn    = yara_semantic_evaluator
            self._performance_fn = yara_performance_evaluate

    # ------------- individual validators -------------

    def syntactic(self, rule: str) -> dict:
        return self._syntactic_fn(rule)

    def semantic(self, rule: str, cti: str, threshold: float | None = None) -> dict:
        """Cosine similarity between the candidate rule and the *input CTI* under
        the CTI-Rule bi-encoder -- the deployment-realistic signal (there is no
        ground-truth rule at inference time). Threshold defaults to the family's
        calibrated F1-optimal CTI<->rule boundary."""
        thr = self._semantic_threshold if threshold is None else threshold
        return self._semantic_fn(rule, [cti], threshold=thr,
                                 model=self._model, tokenizer=self._tokenizer)

    def performance(self, rule: str) -> dict:
        res = self._performance_fn(rule)
        # YARA evaluate() returns List[dict] (one per parsed rule); SNORT returns dict.
        if isinstance(res, list):
            if not res:
                return {"score": 999, "risk_level": "unknown", "reasons": ["no rule parsed"], "suggestions": [], "details": {}}
            res = res[0]
        return res

    # ------------- final-pass bundle -------------

    def all(self, rule: str, cti: str, *, short_circuit: bool = False) -> dict:
        """Sequential syntactic -> semantic -> performance pass.

        The validators run in a fixed order. With ``short_circuit=True`` (used
        inside the chain-validator loop) the chain stops at the first failing
        stage and the later validators are reported as ``skipped`` -- a rule that
        does not compile never reaches the semantic/performance stages, so the
        feedback the model sees is exactly the first thing it must fix. With
        ``short_circuit=False`` (default, used for the final evaluation snapshot)
        all three always run so downstream scoring has every field. The semantic
        step scores the rule against the input CTI (no ground-truth rule)."""
        skipped = {"status": None, "skipped": True}
        syn = self.syntactic(rule)
        if short_circuit and not bool(syn.get("status")):
            return self._bundle(syn, dict(skipped), dict(skipped), failed_at="syntax")

        sem = self.semantic(rule, cti)
        if short_circuit and not bool(sem.get("status")):
            return self._bundle(syn, sem, dict(skipped), failed_at="semantic")

        perf = self.performance(rule)
        return self._bundle(syn, sem, perf, failed_at=None)

    @staticmethod
    def _bundle(syn: dict, sem: dict, perf: dict, *, failed_at: str | None) -> dict:
        """Assemble the validation dict, computing all_passed + which stage failed
        from whichever validators actually ran (skipped ones count as not-passed)."""
        syn_ok  = bool(syn.get("status"))
        sem_ok  = bool(sem.get("status"))
        perf_ok = perf.get("score") is not None and perf.get("score", 999) <= _PERFORMANCE_PASS_THRESHOLD
        if failed_at is None and not (syn_ok and sem_ok and perf_ok):
            failed_at = "syntax" if not syn_ok else "semantic" if not sem_ok else "performance"
        return {
            "syntax":      syn,
            "semantic":    sem,
            "performance": perf,
            "all_passed":  bool(syn_ok and sem_ok and perf_ok),
            "failed_at":   failed_at,
        }
