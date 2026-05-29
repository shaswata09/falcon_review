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
from . import encoder as _encoder


_PERFORMANCE_PASS_THRESHOLD = 20  # 0=worst, ~100=best -- per existing convention
_SEMANTIC_PASS_THRESHOLD    = 0.9


class ValidatorBundle:
    def __init__(self, family: str):
        assert family in ("snort", "yara"), f"unknown family {family!r}"
        self.family = family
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

    def semantic(self, rule: str, gt_rule: str, threshold: float = _SEMANTIC_PASS_THRESHOLD) -> dict:
        return self._semantic_fn(rule, [gt_rule], threshold=threshold,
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

    def all(self, rule: str, gt_rule: str) -> dict:
        """Sequential syntactic -> semantic -> performance pass.

        Attached to every emitted rule (regardless of mode) so downstream
        scoring has a uniform validator footprint per output."""
        syn = self.syntactic(rule)
        sem = self.semantic(rule, gt_rule)
        perf = self.performance(rule)
        passed = bool(syn.get("status")) \
                 and bool(sem.get("status")) \
                 and (perf.get("score", 999) <= _PERFORMANCE_PASS_THRESHOLD)
        return {
            "syntax":      syn,
            "semantic":    sem,
            "performance": perf,
            "all_passed":  passed,
        }
