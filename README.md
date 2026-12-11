# Problem 2: Tell-Tale Clock

ML Security Hackathon 2026, IIT Kharagpur.

PhotoTag sorts private photos into 10 labels and returns nothing. After picking a label it does extra work that depends on the label, so the request time leaks it. We recover the labels of 40 intercepted secret photos from timing alone, then read them in pairs (00 = A … 25 = Z) to get the message.

## Approach

1. Time 10 example photos per label together with the 40 secret photos, taking turns in random order every round, so GPU speed changes hit everything equally.
2. Build a timing histogram for each label. Example photos whose timing disagrees with their label are dropped.
3. Label each secret by the histogram that best explains its timings.
4. Recheck the 10 closest calls head-to-head: 300 more timings of the secret against its two best labels only.
5. Decode the pairs; a pair above 25 is not a letter, so the cheapest valid pair is used.

The bonus runs the same attack through the "timing protection" update.

## Results

![problem_2.py output](images/problem_2_output.png)

| | Message (flag) | Held-out accuracy | First pass | After recheck |
|---|---|---|---|---|
| Main | `CLOCKSNEVERLIEFRIEND` | 1.00 | 40/40 | 40/40 |
| Bonus | `NOISECANNOTHIDETRUTH` | 1.00 | 38/40 | 40/40 |

In the bonus, the recheck changed secret 7 from label 3 to 8 and secret 15 from label 8 to 3. The first pass alone would have read `NOINECASNOTHIDETRUTH`. The pair rule changed nothing in either run.

### The "timing protection"

| Label | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Plain (ms) | 4.190 | 3.870 | 4.397 | 4.578 | 3.500 | 3.672 | 4.039 | 5.125 | 4.751 | 4.963 |
| Protected (ms) | 4.821 | 4.455 | 4.985 | 5.183 | 4.123 | 4.283 | 4.621 | 5.696 | 5.295 | 5.549 |
| Added (ms) | 0.631 | 0.585 | 0.588 | 0.605 | 0.622 | 0.611 | 0.582 | 0.571 | 0.544 | 0.587 |

Every label gets 0.54–0.63 ms slower and the order of labels from fastest to slowest stays the same, so the difference between labels still leaks.

### Attack cost (`improved_problem_2.py`)

Decoding again from a random subset of timings per secret photo, 30 trials each:

| Timings per photo | 2 | 5 | 10 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|---|
| Labels right, plain | 0.63 | 0.75 | 0.90 | 0.96 | 1.00 | 1.00 | 1.00 |
| Labels right, protected | 0.34 | 0.55 | 0.67 | 0.80 | 0.92 | 0.99 | 1.00 |
| Message right, plain | 0.00 | 0.00 | 0.07 | 0.50 | 0.93 | 1.00 | 1.00 |
| Message right, protected | 0.00 | 0.00 | 0.00 | 0.00 | 0.13 | 0.70 | 0.97 |

A correct message 95% of the time needs 100 timings per photo on plain PhotoTag and 200 on the protected one: 419 ms against 975 ms of attack time per photo.

![Attack cost output](images/attack_cost_output.png)

![Attack cost](images/attack_cost.png)

The protection makes the attack 2.3x slower. It does not stop it.

### Constant-time padding

Padding every call to a fixed 22.71 ms removes the leak:

| | Template accuracy | Median call |
|---|---|---|
| Plain PhotoTag | 1.00 | 4.53 ms |
| NimbleMind protection | 1.00 | – |
| Constant-time padding | 0.10 (chance) | 22.75 ms |

![Padding output](images/padding_output.png)

### Labels of the secret photos

| Photo | 0–9 | 10–19 | 20–29 | 30–39 |
|---|---|---|---|---|
| User 1 | 0 2 1 1 1 4 0 2 1 0 | 1 8 1 3 0 4 2 1 0 4 | 1 7 1 1 0 8 0 4 0 5 | 1 7 0 8 0 4 1 3 0 3 |
| User 2 | 1 3 1 4 0 8 1 8 0 4 | 0 2 0 0 1 3 1 3 1 4 | 1 9 0 7 0 8 0 3 0 4 | 1 9 1 7 2 0 1 9 0 7 |

## Running

On Google Colab with a T4 GPU and Python 3.13:

```
!pip install nimblemind-1.0-cp313-cp313-linux_x86_64.whl
```

Run `problem_2.py`, then `improved_problem_2.py` in the same notebook. `Falcon_Problem2.ipynb` is the run behind the results above.
