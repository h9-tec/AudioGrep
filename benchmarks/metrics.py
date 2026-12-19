"""Evaluate retrieval on whole recordings with one-to-one temporal assignments."""

from collections import defaultdict
from statistics import median


def assignments(truth, hits):
    """Greedy in result rank order. Require same recording and temporal IoU >= 0.3."""
    matched = {}
    for rank, hit in enumerate(hits):
        a, b = hit["start"], hit["end"]
        options = []
        for i, t in enumerate(truth):
            if i in matched or hit["file"] != t["file"]:
                continue
            c, d = t["start"], t["end"]
            iou = (min(b, d) - max(a, c)) / (max(b, d) - min(a, c))
            if iou >= 0.3:
                options.append((iou, i))
        if options:
            _, i = max(options)
            matched[i] = rank
    return matched


def metrics(records, method, duration_h, threshold=0.0):
    """Compute micro precision and recall, mAP and independent recovery vs fuzzy search."""
    errors, average_precision, latency = [], [], []
    tp = fp = positives = negatives = false_absent = recovered = missed = 0
    for row in records:
        truth = row["truth"]
        hits = [h for h in row["hits"][method] if h["score"] >= threshold]
        correct = assignments(truth, hits)
        tp += len(correct)
        fp += len(hits) - len(correct)
        positives += len(truth)
        if truth:
            total = sum((j + 1) / (rank + 1) for j, rank in enumerate(sorted(correct.values())))
            average_precision.append(total / len(truth))
        else:
            negatives += 1
            false_absent += bool(hits)
        if "transcript" in row["hits"]:
            missing = set(range(len(truth))) - assignments(truth, row["hits"]["transcript"]).keys()
            missed += len(missing)
            recovered += len(missing.intersection(correct))
        for i, rank in correct.items():
            errors.extend(abs(hits[rank][field] - truth[i][field]) for field in ("start", "end"))
        if method in row.get("ms", {}):
            latency.append(row["ms"][method])
    return {
        "queries": len(records),
        "absent_queries": negatives,
        "false_absent": false_absent,
        "positives": positives,
        "true_positives": tp,
        "false_positives": fp,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / positives if positives else None,
        "mean_average_precision": sum(average_precision) / len(average_precision)
        if average_precision
        else None,
        "false_alarms_per_query_hour": fp / (len(records) * duration_h),
        "transcript_misses": missed,
        "recovered": recovered,
        "recovered_fraction": recovered / missed if missed else None,
        "median_boundary_error_ms": round(median(errors) * 1000, 2) if errors else None,
        "median_query_ms": round(median(latency), 2) if latency else None,
    }


def calibrate(records, method, duration_h):
    """Highest recall reaching 90% precision. Never call with held-out test records."""
    # Scores affect filtering, not hit order. Count every false alarm, including negatives.
    scores = {h["score"] for r in records for h in r["hits"][method]}
    for threshold in sorted(scores):
        m = metrics(records, method, duration_h, threshold)
        if m["precision"] >= 0.90:
            return float(threshold)
    return None


def summarize(records, duration_h, thresholds=None):
    groups = defaultdict(list)
    for row in records:
        groups[row["language"]].append(row)
    groups["overall"] = records
    return {
        lang: {
            m: metrics(group, m, duration_h, (thresholds or {}).get(m, 0.0))
            for m in records[0]["hits"]
        }
        for lang, group in groups.items()
    }
