# Analysis plan

Written and committed before any model saw a test patient. Known until then: the number of patients, hours and sepsis
cases of both hospitals and the results of the challenge, all from its paper (Reyna et al., Critical Care Medicine, 2020).
There the best teams, trained on hospitals A and B, scored 0.43 on both and −0.12 on a third hospital that nobody had seen.
Changes after this commit are listed in the README, not here.

## Question

A model that warns of sepsis is trained in one hospital and used in another. How much worse does it get, are its
probabilities still right, how many false alarms does it ring, and what do 200 patients of the new hospital repair?

## Data

PhysioNet/Computing in Cardiology Challenge 2019, public part: hospital A (Beth Israel Deaconess, 20,336 stays) and
B (Emory, 20,000 stays), one row an hour. The label turns to 1 six hours before the onset of sepsis (Sepsis-3).

## Split

The record has no date, so nothing can be split in time. In each hospital, patients are divided by a hash of their name:
six in ten *train*, two *tune* (settings, cuts, calibration), two *test*. The test patients of both hospitals are scored
once. Inputs at hour *t* use hours up to *t* only; `check_causal` tests this by cutting stays off.

**The comparison is on the same patients.** On the test patients of B, a model from A is compared with a model from B, and
the other way round. The difference is what moving costs. A score of A on A next to a score of A on B is also shown, but it
mixes the model with how hard the patients are.

## Models

- Bedside rules: SIRS, and qSOFA without the mental state, which is not in the data.
- Logistic regression and LightGBM, tuned in the home hospital only.
- New: **TabICLv2**, a foundation model for tables, reading a sample of labelled hours; and a small **recurrent network**
  (GRU) that reads the stay hour by hour.

LightGBM runs with five seeds, the network with three. A LightGBM trained on both hospitals is shown as well.

## Measures

1. **AUROC over hours**, the main number: B's test patients, model from B minus model from A; and the reverse.
2. **Score of the challenge** (utility): 1 is perfect, 0 is no alarm at all. The cut comes from the tune patients of the
   home hospital and travels with the model.
3. **Calibration**: ECE over ten groups, slope and intercept.
4. **The ward**: alarms per 100 patient days, patients caught from 12 hours before the onset to 3 after it, false alarms per
   caught patient, hours of warning. An alarm does not ring again for the same patient within 6 hours.
5. **Net benefit** per 1,000 hours at thresholds from 1% to 10%, against "never" and "always".

## Repair with few patients

50, 100, 200, 500 and 1,000 patients drawn from the tune part of the new hospital, 200 times: a new intercept; a new slope
and intercept; a new cut. Judged on its test patients.

## What the staff already knew

A measurement that was ordered shows a suspicion. LightGBM is trained on four sets of inputs: values and pattern; values
with visible gaps; values with gaps filled; pattern only. The model called LightGBM elsewhere has values and pattern.

## Tests

Paired bootstrap over patients, 1,000 times, with all their hours. A difference whose 95% interval includes zero is
written as "not shown".

## Controls

- Labels shuffled in training: AUROC near 0.5.
- Inputs from the future (gaps filled backwards, a window that looks 6 hours ahead): the AUROC jumps, and `check_causal`
  stops the training.
- The hour of the stay alone, and as one more input: how much does this shortcut give? It is not an input of any model.
- Patients of both hospitals dealt at random into two made-up hospitals: the cost of moving disappears.
- Hours divided at random instead of patients: how much better does it look?
