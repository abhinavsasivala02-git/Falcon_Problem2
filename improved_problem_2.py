# run in the same notebook right after problem_2.py
import matplotlib.pyplot as plt


def full_measure(tag, secret, reps=300, per_label=10):
    d = nm.p2.samples()
    x, y = d["x"], np.asarray(d["y"])
    picks = np.concatenate([np.where(y == l)[0][:per_label] for l in range(10)])
    calls = {("t", n): (lambda xi=x[i]: tag(xi)) for n, i in enumerate(picks)}
    calls.update({("s", j): (lambda j=j: secret(j)) for j in range(40)})
    T = measure(calls, reps)
    tpl = [T[("t", n)] for n in range(len(picks))]
    return tpl, y[picks], np.array([T[("s", j)] for j in range(40)])


def heldout(tpl, labels):
    bins = np.linspace(*np.percentile(np.concatenate(tpl), [0.5, 99.5]), 61)
    half = np.arange(len(labels)) % 2 == 0
    lp, _ = densities([t for t, h in zip(tpl, half) if h], labels[half], bins, range(10))
    return np.mean([min(range(10), key=lambda l: nll(t, lp[l], bins)) == l0
                    for t, l0, h in zip(tpl, labels, half) if not h])


def accuracy_curve(tpl, labels, sec, truth, sizes, trials=30):
    bins = np.linspace(*np.percentile(np.concatenate(tpl), [0.5, 99.5]), 61)
    lp, _ = densities(tpl, labels, bins, range(10))
    truth = np.array(truth)
    rng = np.random.default_rng(0)
    label_acc, msg_ok = [], []
    for n in sizes:
        acc, ok = [], []
        for _ in range(trials):
            sub = [rng.choice(s, n, replace=False) for s in sec]
            cost = np.array([[nll(s, lp[l], bins) for l in range(10)] for s in sub])
            got = np.array(decode(cost)[0])
            acc.append((cost.argmin(1) == truth).mean())
            ok.append((got == truth).all())
        label_acc.append(np.mean(acc))
        msg_ok.append(np.mean(ok))
    return np.array(label_acc), np.array(msg_ok)


def needed(sizes, msg_ok):
    hit = [n for n, p in zip(sizes, msg_ok) if p >= 0.95]
    return hit[0] if hit else None


SIZES = [2, 5, 10, 20, 50, 100, 200]

print("Attack cost")
tpl_m, lab_m, sec_m = full_measure(nm.p2.phototag, nm.p2.secret)
tpl_p, lab_p, sec_p = full_measure(nm.p2.phototag_protected, nm.p2.secret_protected)
acc_m, ok_m = accuracy_curve(tpl_m, lab_m, sec_m, labels_main, SIZES)
acc_p, ok_p = accuracy_curve(tpl_p, lab_p, sec_p, labels_bonus, SIZES)

print(f"  {'timings':>8s}  {'labels right':>14s}  {'message right':>14s}")
print(f"  {'/photo':>8s}  {'plain':>6s} {'prot.':>7s}  {'plain':>6s} {'prot.':>7s}")
for n, a, b, c, e in zip(SIZES, acc_m, acc_p, ok_m, ok_p):
    print(f"  {n:8d}  {a:6.2f} {b:7.2f}  {c:6.2f} {e:7.2f}")

n_m, n_p = needed(SIZES, ok_m), needed(SIZES, ok_p)
print(f"  timings per photo for a correct message 95% of the time: plain {n_m}, protected {n_p}")
if n_m and n_p:
    cost_m = n_m * np.median(sec_m)
    cost_p = n_p * np.median(sec_p)
    print(f"  attack time per photo: plain {cost_m:.0f} ms, protected {cost_p:.0f} ms "
          f"-> the protection makes the attack {cost_p / cost_m:.1f}x slower, not impossible")

plt.plot(SIZES, ok_m, "o-", label="plain PhotoTag")
plt.plot(SIZES, ok_p, "s-", label="'protected' PhotoTag")
plt.xscale("log")
plt.xlabel("timings per secret photo")
plt.ylabel("message decoded correctly (share of trials)")
plt.title("The 'timing protection' only raises the attack cost")
plt.legend()
plt.show()


def padded(f, budget_ms):
    def g():
        t0 = time.perf_counter()
        f()
        if SYNC:
            torch.cuda.synchronize()
        while (time.perf_counter() - t0) * 1e3 < budget_ms:
            pass
    return g


print("\nConstant-time padding")
budget = 1.1 * np.percentile(np.concatenate(tpl_m), 99.5)
d = nm.p2.samples()
x, y = d["x"], np.asarray(d["y"])
picks = np.concatenate([np.where(y == l)[0][:10] for l in range(10)])
calls = {n: padded(lambda xi=x[i]: nm.p2.phototag(xi), budget) for n, i in enumerate(picks)}
T = measure(calls, 50)
tpl_pad = [T[n] for n in range(len(picks))]
print(f"  every call padded to {budget:.2f} ms")
print(f"  template accuracy: plain {heldout(tpl_m, lab_m):.2f}, NimbleMind protection {heldout(tpl_p, lab_p):.2f}, "
      f"padding {heldout(tpl_pad, y[picks]):.2f} (chance is 0.10)")
print(f"  cost: median call {np.median(np.concatenate(tpl_m)):.2f} ms -> {np.median(np.concatenate(tpl_pad)):.2f} ms")
