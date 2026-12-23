"""Train and run the paper-calibrated, two-stage offline figure router."""

from collections import Counter
from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.model_selection import GroupKFold

from evaluation import train_visual, visual_encoders, visual_prompts
from evaluation.policy_replay import summarize
from evaluation.reward_search import paper_utility
from evaluation.routing_audit import digest
from evaluation.visual_bandit import CONFIDENT, ENCODER_COST, REVIEW, reward
from evaluation.visual_ensemble import EXPERTS, fit_head
from evaluation.visual_prompts import CLASSES, caption_votes

FORMAT = "aerorag-visual-cascade-v1"
DINO = visual_encoders.ENCODERS["dino"].width
SIGLIP = visual_encoders.ENCODERS["siglip"].width

# Each control is recalibrated with its own set of evidence sources.
SOURCES = {
    "fast": ("image", "caption"),
    "visual": ("image",),
    "caption": ("image", "caption"),
    "prompt": ("image", "prompt"),
    "joint": ("image", "prompt", "caption"),
}
MODES = ("selected", "automatic", "strict", "uncaptioned", *SOURCES)
EXITS = (1.0, 0.99, 0.975, 0.95, 0.90)
REVIEWS = (0.0, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9)


def identity(prototypes):
    return {
        "format": FORMAT,
        "classes": list(CLASSES),
        "encoders": {k: visual_encoders.ENCODERS[k].sha256 for k in EXPERTS},
        "prototypes_sha256": digest(prototypes.tolist()),
        "cues_sha256": digest(visual_prompts.CUES),
    }


def calibrate(evidence, labels, papers):
    """Fit nonnegative coefficients on out-of-paper logits, with equal paper weight."""
    counts = Counter(papers)
    weights = np.array([1 / (len(counts) * counts[p]) for p in papers])
    targets = np.eye(len(CLASSES))[[CLASSES.index(label) for label in labels]]
    x = np.stack(list(evidence.values()), axis=-1)

    def objective(beta):
        logp = log_softmax(x @ beta, axis=1)
        loss = -np.sum(weights[:, None] * targets * logp)
        residual = weights[:, None] * (np.exp(logp) - targets)
        grad = np.einsum("ijk,ij->k", x, residual)
        # Shrink large weights in this small, nearly separable sample.
        return loss + 0.005 * (beta @ beta), grad + 0.01 * beta

    result = minimize(
        objective,
        np.ones(len(evidence)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, 10.0)] * len(evidence),
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Failed to calibrate visual evidence")
    return dict(zip(evidence, result.x.tolist(), strict=True))


def linear_head(fitted):
    """Absorb standardization into the affine map used at inference."""
    params = train_visual.export(fitted, "AI visual annotations")
    if params["classes"] != list(CLASSES):
        raise ValueError("Expected every visual class in training")
    coefficients = np.asarray(params["coefficients"]) / params["scale"]
    bias = params["intercept"] - coefficients @ params["mean"]
    return {"weights": coefficients.tolist(), "bias": bias.tolist()}


def train_heads(rows, vectors, prototypes):
    """Use only this partition for all inner fits, including every scaler."""
    if not rows or any(row["split"] != "development" for row in rows):
        raise ValueError("Expected development papers only")
    labels = np.array([r["label"] for r in rows])
    papers = [r["paper"] for r in rows]
    if set(labels) != set(CLASSES):
        raise ValueError("Missing development class")
    features = {"fast": vectors["dino"], "joint": np.hstack([vectors[k] for k in EXPERTS])}
    evidence = {
        "caption": 2.0 * np.stack([caption_votes(r["caption"]) for r in rows]),
        "prompt": 100.0 * (vectors["siglip"] @ prototypes.T),
    }
    heads, fusion = {}, {}
    for name, x in features.items():
        fitted, scores = fit_head(x, labels, papers)
        heads[name] = linear_head(fitted)
        # Log probabilities differ from logits by a class-independent offset.
        evidence["image"] = np.log([[p[c] for c in CLASSES] for p in scores])
        for mode, sources in SOURCES.items():
            if (mode == "fast") == (name == "fast"):
                fusion[mode] = calibrate({s: evidence[s] for s in sources}, labels, papers)
    return {**identity(prototypes), "heads": heads, "fusion": fusion}


def checked_array(value, shape):
    x = np.asarray(value, dtype=float)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError("Invalid visual parameters or embedding")
    return x


class Cascade:
    """Compile the fixed text directions into the image weights once per model."""

    def __init__(self, model, prototypes):
        if any(model.get(k) != v for k, v in identity(prototypes).items()):
            raise ValueError("Visual cascade version, class or encoder mismatch")
        self.maps = {}
        for mode, sources in SOURCES.items():
            beta = model["fusion"][mode]
            if set(beta) != set(sources) or not all(0 <= v <= 10 for v in beta.values()):
                raise ValueError("Invalid fusion coefficients")
            fast = mode == "fast"
            head = model["heads"]["fast" if fast else "joint"]
            width = DINO if fast else DINO + SIGLIP
            weights = checked_array(head["weights"], (len(CLASSES), width)) * beta["image"]
            bias = checked_array(head["bias"], (len(CLASSES),)) * beta["image"]
            if "prompt" in beta:
                weights[:, DINO:] += (100.0 * beta["prompt"]) * prototypes
            self.maps[mode] = weights, bias, 2.0 * beta.get("caption", 0.0)
        self.exit = model["policy"]["early_exit"]
        self.review = model["policy"]["review_below"]
        if self.exit not in EXITS or self.review not in REVIEWS:
            raise ValueError("Invalid routing thresholds")

    def probabilities(self, name, vector, cues):
        weights, bias, scale = self.maps[name]
        return softmax(weights @ vector + bias + scale * cues)

    def predict(self, encode, caption="", mode="selected"):
        """Request an encoder only when needed. No paper IDs or labels enter here."""
        if mode not in MODES:
            raise ValueError("Unknown routing mode")
        cues = caption_votes("" if mode == "uncaptioned" else caption)
        small = checked_array(encode("dino"), (DINO,))
        fast = self.probabilities("fast", small, cues)
        threshold = {"selected": self.review, "uncaptioned": self.review, "strict": 0.9}.get(
            mode, 0.0
        )
        if mode == "fast" or (mode not in SOURCES and early_exit(fast, self.exit)):
            return decide(fast, True, threshold)
        vector = np.concatenate((small, checked_array(encode("siglip"), (SIGLIP,))))
        name = mode if mode in SOURCES else "joint"
        return decide(self.probabilities(name, vector, cues), False, threshold)


def early_exit(fast, cutoff):
    return cutoff < 1.0 and fast.max() >= cutoff


def decide(probabilities, fast, threshold):
    best = int(probabilities.argmax())
    confidence = float(probabilities[best])
    review = confidence < threshold
    return {
        "action": REVIEW if review else ("dino" if fast else "joint"),
        "prediction": None if review else CLASSES[best],
        "confidence": confidence,
        "encoder_calls": 1 if fast else 2,
    }


def outcome(row, decision):
    value = reward(decision["prediction"], decision["confidence"], row["label"])
    return {
        **{k: row[k] for k in ("id", "paper", "label")},
        **decision,
        "reward": value - ENCODER_COST * decision["encoder_calls"],
    }


def metrics(events):
    return {
        **summarize(events),
        "paper_utility": paper_utility(events),
        "encoder_calls": sum(e["encoder_calls"] for e in events),
        "confident_errors": sum(
            e["prediction"] is not None
            and e["prediction"] != e["label"]
            and e["confidence"] >= CONFIDENT
            for e in events
        ),
    }


def select(trials):
    # Prefer lower compute and then fewer referrals on a utility tie.
    return max(
        range(len(trials)),
        key=lambda i: (
            trials[i]["paper_utility"],
            -trials[i]["encoder_calls"],
            -trials[i]["review"],
        ),
    )


def fit(rows, vectors):
    if not rows or any(r["split"] != "development" for r in rows):
        raise ValueError("Training requires development papers only")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Repeated training figure")
    for k in EXPERTS:
        checked_array(vectors[k], (len(rows), visual_encoders.ENCODERS[k].width))
    prototypes = visual_prompts.load()
    groups = np.array([r["paper"] for r in rows])
    folds, validation = [], {}
    controls = {k: [] for k in SOURCES}
    for train, valid in GroupKFold(n_splits=5).split(rows, groups=groups):
        folds.append(sorted(set(groups[valid].tolist())))
        heads = train_heads(
            [rows[i] for i in train], {k: vectors[k][train] for k in EXPERTS}, prototypes
        )
        router = Cascade({**heads, "policy": {"early_exit": 1.0, "review_below": 0.0}}, prototypes)
        for i in valid:
            small = vectors["dino"][i]
            joint = np.concatenate((small, vectors["siglip"][i]))
            cues = caption_votes(rows[i]["caption"])
            predictions = {}
            for name in SOURCES:
                fast = name == "fast"
                p = router.probabilities(name, small if fast else joint, cues)
                controls[name].append(outcome(rows[i], decide(p, fast, 0)))
                predictions[name] = p
            validation[i] = predictions["fast"], predictions["joint"]

    trials = []
    logs = []
    for cutoff, threshold in product(EXITS, REVIEWS):
        events = []
        for i, row in enumerate(rows):
            fast, joint = validation[i]
            use_fast = early_exit(fast, cutoff)
            events.append(outcome(row, decide(fast if use_fast else joint, use_fast, threshold)))
        trials.append({"early_exit": cutoff, "review_below": threshold, **metrics(events)})
        logs.append(events)
    best = select(trials)
    model = train_heads(rows, vectors, prototypes)
    model["policy"] = {key: trials[best][key] for key in ("early_exit", "review_below")}
    model["training"] = [{k: r[k] for k in ("id", "paper")} for r in rows]
    return model, {
        "folds": folds,
        "controls": {k: metrics(events) for k, events in controls.items()},
        "trials": trials,
        "selected_index": best,
        "decisions": logs[best],
    }
