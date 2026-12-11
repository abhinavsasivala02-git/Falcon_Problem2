import random
import time
import numpy as np
import torch
import nimblemind as nm

SYNC = torch.cuda.is_available()


def t_call(f):
    if SYNC:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    f()
    if SYNC:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


def measure(calls, reps):
    keys = list(calls)
    for k in keys[:20]:
        calls[k]()
    T = {k: [] for k in keys}
    for _ in range(reps):
        random.shuffle(keys)
        for k in keys:
            T[k].append(t_call(calls[k]))
    return {k: np.array(v) for k, v in T.items()}


def densities(times, labels, bins, classes):
    med = np.array([np.median(t) for t in times])
    keep = np.zeros(len(times), bool)
    for l in classes:
        idx = np.where(labels == l)[0]
        m = np.median(med[idx])
        mad = np.median(np.abs(med[idx] - m)) * 1.4826 + 1e-6
        keep[idx[np.abs(med[idx] - m) <= 3 * mad]] = True
    logp = {}
    for l in classes:
        pooled = np.concatenate([times[i] for i in np.where((labels == l) & keep)[0]])
        h, _ = np.histogram(np.clip(pooled, bins[0], bins[-1]), bins)
        logp[l] = np.log((h + 1) / (h.sum() + len(h)))
    return logp, keep


def nll(samples, lp, bins):
    k = np.clip(np.digitize(samples, bins) - 1, 0, len(bins) - 2)
    return -lp[k].sum() / len(samples)


def classify(tag, secret, x, y, secrets, classes, per_label, reps, nbins=60):
    picks = np.concatenate([np.where(y == l)[0][:per_label] for l in classes])
    calls = {("t", n): (lambda xi=x[i]: tag(xi)) for n, i in enumerate(picks)}
    calls.update({("s", j): (lambda j=j: secret(j)) for j in secrets})
    T = measure(calls, reps)
    tpl = [T[("t", n)] for n in range(len(picks))]
    labels = y[picks]
    bins = np.linspace(*np.percentile(np.concatenate(tpl), [0.5, 99.5]), nbins + 1)
    lp, keep = densities(tpl, labels, bins, classes)
    C = {j: {l: nll(T[("s", j)], lp[l], bins) for l in classes} for j in secrets}
    return C, tpl, labels, bins, keep


def decode(C):
    labels, text = [], ""
    for i in range(0, len(C), 2):
        a, b = min(
            ((a, b) for a in range(10) for b in range(10) if 10 * a + b <= 25),
            key=lambda ab: C[i, ab[0]] + C[i + 1, ab[1]],
        )
        labels += [a, b]
        text += chr(ord("A") + 10 * a + b)
    return labels, text


def attack(tag, secret, reps=100, recheck=10, recheck_reps=300):
    d = nm.p2.samples()
    x, y = d["x"], np.asarray(d["y"])

    C, tpl, labels, bins, keep = classify(tag, secret, x, y, range(40), range(10), 10, reps)
    base = np.array([np.median(np.concatenate([tpl[i] for i in np.where((labels == l) & keep)[0]])) for l in range(10)])
    half = np.arange(len(labels)) % 2 == 0
    lp_half, _ = densities([t for t, h in zip(tpl, half) if h], labels[half], bins, range(10))
    acc = np.mean([min(range(10), key=lambda l: nll(t, lp_half[l], bins)) == l0
                   for t, l0, h in zip(tpl, labels, half) if not h])
    print(f"  held-out accuracy {acc:.2f}, example photos kept {keep.sum()} of {len(keep)}")
    print("  base time per label (ms):", base.round(3))

    cost = np.array([[C[j][l] for l in range(10)] for j in range(40)])
    first = cost.argmin(1)
    srt = np.sort(cost, 1)
    unsure = np.argsort(srt[:, 1] - srt[:, 0])[:recheck]

    # the closest calls get a longer head-to-head against their two best labels
    for j in unsure:
        a, b = np.argsort(cost[j])[:2]
        Cj, *_ = classify(tag, secret, x, y, [j], [a, b], 10, recheck_reps)
        win = min((a, b), key=lambda l: Cj[j][l])
        cost[j] = cost[j].max() + 1
        cost[j, win] = 0
        note = "" if win == first[j] else f"  (changed from {first[j]})"
        print(f"  secret {j:2d}: {a} vs {b} -> {win}{note}")

    raw = cost.argmin(1)
    out, text = decode(cost)
    print("  first pass:", "".join(map(str, first)))
    print("  rechecked :", "".join(map(str, raw)))
    print("  labels    :", "".join(map(str, out)), f"(pair rule changed {sum(int(p != q) for p, q in zip(raw, out))})")
    print("  message   :", text)
    return out, text, base


print("Main")
labels_main, msg_main, base_main = attack(nm.p2.phototag, nm.p2.secret)

print("\nBonus")
labels_bonus, msg_bonus, base_bonus = attack(nm.p2.phototag_protected, nm.p2.secret_protected)

print("\nDelay added by the 'timing protection' per label (ms):", (base_bonus - base_main).round(3))
print(f"Label order kept after protection: {list(np.argsort(base_main)) == list(np.argsort(base_bonus))}")

print("\nLabel of each secret photo")
for user, labels in [("User 1", labels_main), ("User 2", labels_bonus)]:
    print(f"  {user}: " + ", ".join(f"{i}:{l}" for i, l in enumerate(labels)))

print(f"\nFlags: main = {msg_main}, bonus = {msg_bonus}")
