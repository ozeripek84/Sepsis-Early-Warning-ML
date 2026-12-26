# Sepsis Early Warning ML

**Not medical advice, and not for the care of patients.** An independent portfolio project, not a hospital's or an
employer's system. The data are real, public and without names; no row of them is in this repository.

## Purpose

- **The problem.** Sepsis is a life-threatening answer of the body to an infection, and treatment works better the earlier it
  starts. A model can watch every patient every hour. But a hospital often buys a model that learned somewhere else.
- **The data.** One row is one hour of one patient in intensive care, in two hospitals: vital signs, blood tests, age. The target
  turns to 1 six hours before the onset of sepsis, and it is rare.
- **The method.** Models from a rule of the bedside to boosted trees, a recurrent network and a foundation model, learned in one
  hospital and used in the other. The guest is compared with a local model on the same patients.
- **What I learned.** A model loses more on the way than the usual check shows, and a few labelled patients do not bring it back.

[walkthrough.ipynb](walkthrough.ipynb) teaches the way there step by step: a first look at the data, the right split, rare labels,
models from simple to strong, and which measure to trust. `uv run --group notebook jupyter lab walkthrough.ipynb` opens it.

## The question

A model that warns of sepsis is trained in one hospital and used in another. How much worse does it get, are its
probabilities still right, and how many false alarms does it ring?

**The short answer: it gets clearly worse, and the usual check misjudges by how much.** The model from hospital A orders the hours of B's patients as well as
those of its own (AUROC <!--=moving/models/boosting/A on B/auc:f3-->0.806<!--/--> against
<!--=moving/models/boosting/A on A/auc:f3-->0.804<!--/-->), so it seems to travel well. But a model trained in B reaches
<!--=moving/models/boosting/B on B/auc:f3-->0.862<!--/--> on the same patients.
From B to A the usual check errs the other way: <!--=moving/models/boosting/B on B/auc:f3-->0.862<!--/--> falls to
<!--=moving/models/boosting/B on A/auc:f3-->0.721<!--/-->, but A's patients are harder, and the local model gets only
<!--=moving/models/boosting/A on A/auc:f3-->0.804<!--/--> there. In the ward the difference is large:

- **From A to B it goes quiet.** It warns in time for <!--=ward/boosting/A on B/caught:f0-->155<!--/--> of
  <!--=ward/boosting/A on B/with sepsis:f0-->253<!--/--> patients with sepsis; the local model warns for
  <!--=ward/boosting/B on B/caught:f0-->218<!--/-->.
- **From B to A it cries wolf.** An alarm rings for
  <!--=ward/boosting/B on A/patients without sepsis and with an alarm:pct-->76.0%<!--/--> of the patients who never get sepsis; with
  the local model for <!--=ward/boosting/A on A/patients without sepsis and with an alarm:pct-->38.0%<!--/-->.
- **200 labelled patients repair the probabilities only where they were badly wrong,** and hardly the alarms. Training on both
  hospitals removes the loss.

Neither new method, a foundation model for tables and a recurrent network, beats LightGBM, at home or as a guest.

![What each model loses in the other hospital](docs/moving.svg)

```mermaid
flowchart LR
  A[Hospital A<br/>train patients] --> M[Model and alarm cut]
  T[Hospital A<br/>tune patients] --> M
  M --> H[Test patients of A<br/>at home]
  M --> B[Test patients of B<br/>as a guest]
  L[Local model of B] --> B
  B --> C{Same patients:<br/>guest against local}
  R[50 to 1,000 labelled<br/>patients of B] -- new line, new cut --> C
```

The same is done the other way round, from B to A.

## Results

Scored once, after the [plan](docs/ANALYSIS_PLAN.md) and all settings were committed:
<!--=test/A/patients:n-->4,048<!--/--> test patients of A (<!--=test/A/with sepsis:n-->330<!--/--> with sepsis) and
<!--=test/B/patients:n-->3,997<!--/--> of B (<!--=test/B/with sepsis:n-->253<!--/-->). Each hour in intensive care gets a score;
the label turns to 1 six hours before the onset. Differences carry a 95% interval over patients; "not shown" means that it
includes zero.

### What moving costs

AUROC over hours:

<!-- table auroc -->
| Model | A, stays at home | A, moves to B | B, stays at home | B, moves to A |
| --- | ---: | ---: | ---: | ---: |
| SIRS, 0 to 4 points | 0.613 | 0.686 | 0.686 | 0.613 |
| qSOFA without the mental state | 0.575 | 0.567 | 0.567 | 0.575 |
| Logistic regression | 0.751 | 0.753 | 0.797 | 0.678 |
| LightGBM | 0.804 | 0.806 | 0.862 | 0.721 |
| GRU network | 0.798 | 0.780 | 0.829 | 0.681 |
| TabICLv2 | 0.774 | 0.775 | 0.828 | 0.694 |
| LightGBM, trained in both | 0.802 |  | 0.862 |  |
<!-- /table -->

Read the columns "moves to B" and "B, stays at home" together: they are the same patients. The local model minus the guest:

<!-- table moving -->
| Model | AUROC, in B | AUROC, in A | Score of the challenge, in B | in A |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | +0.044 (+0.025 to +0.063) | +0.073 (+0.055 to +0.091) | +0.147 (+0.102 to +0.192) | +0.157 (+0.121 to +0.193) |
| LightGBM | +0.057 (+0.040 to +0.073) | +0.083 (+0.066 to +0.103) | +0.155 (+0.109 to +0.199) | +0.180 (+0.138 to +0.228) |
| GRU network | +0.049 (+0.027 to +0.071) | +0.116 (+0.095 to +0.137) | +0.073 (+0.024 to +0.120) | +0.243 (+0.199 to +0.289) |
| TabICLv2 | +0.053 (+0.033 to +0.075) | +0.080 (+0.059 to +0.102) | +0.158 (+0.107 to +0.204) | +0.142 (+0.101 to +0.186) |
<!-- /table -->

Every model loses in both directions. The score of the challenge rewards an early warning and punishes a false or a late
one: 1 is perfect, 0 is a system that never rings. The alarm cut travels with the model:

<!-- table utility -->
| Model | A, stays at home | A, moves to B | B, stays at home | B, moves to A |
| --- | ---: | ---: | ---: | ---: |
| SIRS, 0 to 4 points | 0.033 | 0.043 | 0.105 | 0.049 |
| qSOFA without the mental state | -0.009 | -0.148 | 0.020 | 0.008 |
| Logistic regression | 0.271 | 0.162 | 0.309 | 0.115 |
| LightGBM | 0.357 | 0.279 | 0.434 | 0.177 |
| GRU network | 0.362 | 0.259 | 0.332 | 0.118 |
| TabICLv2 | 0.286 | 0.194 | 0.352 | 0.144 |
| LightGBM, trained in both | 0.355 |  | 0.417 |  |
<!-- /table -->

Nothing new beats LightGBM, which takes seconds to train:

<!-- table against -->
| AUROC minus that of LightGBM | A on A | A on B | B on B | B on A |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | -0.053 (-0.069 to -0.039) | -0.053 (-0.074 to -0.030) | -0.065 (-0.082 to -0.048) | -0.042 (-0.062 to -0.024) |
| GRU network | -0.006 (-0.018 to +0.006), not shown | -0.026 (-0.043 to -0.009) | -0.034 (-0.047 to -0.020) | -0.039 (-0.058 to -0.021) |
| TabICLv2 | -0.030 (-0.040 to -0.020) | -0.031 (-0.046 to -0.017) | -0.034 (-0.047 to -0.023) | -0.026 (-0.041 to -0.012) |
| LightGBM, trained in both | -0.002 (-0.007 to +0.003), not shown | +0.057 (+0.045 to +0.069) | -0.000 (-0.007 to +0.007), not shown | +0.082 (+0.067 to +0.098) |
<!-- /table -->

### The alarms in the ward

An alarm does not ring again for the same patient within six hours. "In time" is from 12 hours before the onset to 3 hours
after it.

<!-- table ward -->
| Model and way | Alarms per 100 patient days | Caught in time | False alarms per caught patient | First right alarm before the onset, median | Patients without sepsis who set off an alarm |
| --- | ---: | ---: | ---: | ---: | ---: |
| SIRS, A on A | 208 | 272 of 330 | 48 | 8 h | 79.0% |
| SIRS, A on B | 162 | 212 of 253 | 47 | 7 h | 67.0% |
| SIRS, B on B | 48 | 118 of 253 | 24 | 5 h | 26.0% |
| SIRS, B on A | 76 | 160 of 330 | 30 | 5 h | 43.0% |
| LightGBM, A on A | 104 | 269 of 330 | 23 | 8 h | 38.0% |
| LightGBM, A on B | 47 | 155 of 253 | 17 | 7 h | 21.0% |
| LightGBM, B on B | 80 | 218 of 253 | 21 | 7 h | 34.0% |
| LightGBM, B on A | 186 | 295 of 330 | 39 | 8 h | 76.0% |
<!-- /table -->

In A the guest catches the most, and it rings for three of four patients who never get sepsis. Sensitivity alone would call
it the winner. Even at home there are <!--=ward/boosting/A on A/false alarms per caught patient:f0-->23<!--/--> false alarms for every
patient caught in time. SIRS, the rule from the bedside, needs
<!--=ward/sirs/A on A/false alarms per caught patient:f0-->48<!--/-->.

### Are the probabilities still right?

![Calibration in both hospitals](docs/calibration.svg)

<!-- table calibration -->
| Model and way | Mean risk said | Seen | ECE | Slope (right: 1) |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression, A on A | 2.2% | 2.0% | 0.0020 | 1.08 |
| Logistic regression, A on B | 10.9% | 1.6% | 0.0931 | 0.26 |
| Logistic regression, B on B | 1.4% | 1.6% | 0.0021 | 1.03 |
| Logistic regression, B on A | 2.3% | 2.0% | 0.0072 | 0.61 |
| LightGBM, A on A | 2.2% | 2.0% | 0.0016 | 1.04 |
| LightGBM, A on B | 1.3% | 1.6% | 0.0039 | 1.26 |
| LightGBM, B on B | 1.4% | 1.6% | 0.0017 | 0.98 |
| LightGBM, B on A | 2.8% | 2.0% | 0.0111 | 0.63 |
| GRU network, A on A | 2.3% | 2.0% | 0.0047 | 0.83 |
| GRU network, A on B | 1.6% | 1.6% | 0.0059 | 0.73 |
| GRU network, B on B | 1.5% | 1.6% | 0.0062 | 0.71 |
| GRU network, B on A | 2.9% | 2.0% | 0.0229 | 0.36 |
| TabICLv2, A on A | 1.1% | 2.0% | 0.0091 | 0.67 |
| TabICLv2, A on B | 0.6% | 1.6% | 0.0099 | 0.95 |
| TabICLv2, B on B | 0.5% | 1.6% | 0.0103 | 0.65 |
| TabICLv2, B on A | 0.6% | 2.0% | 0.0144 | 0.48 |
<!-- /table -->

The LightGBM model from A says too little in B, the one from B too much in A. Logistic regression from A
says far too much in B, and I looked for the reason after the test. **Hospital A never measured EtCO2, B does.** For a column
that is empty at home a weight is never really learned, and in B it met real values. On the tune patients of B the mean risk is
<!--=never measured at home/as it came/mean probability:pct-->10.8%<!--/--> with EtCO2 and
<!--=never measured at home/without EtCO2/mean probability:pct-->1.6%<!--/--> without it, where
<!--=never measured at home/share of hours:pct-->1.5%<!--/--> is right. Its order is
flattered by the same accident: without EtCO2 the AUROC there falls from
<!--=never measured at home/as it came/auc:f3-->0.742<!--/--> to <!--=never measured at home/without EtCO2/auc:f3-->0.686<!--/-->. LightGBM never splits on an empty column, and the network has
such columns blanked. TabICLv2 says too little even at home: it saw a sample in which a third of the hours were positive, and
after the correction for that its risks are too low.

Net benefit weighs caught hours against false alarms at the risk from which one would act (higher is better, 0 is never
acting):

<!-- table net benefit -->
| Per 1,000 hours | 1% | 2% | 3% | 5% | 7.5% | 10% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| in A: a model of this hospital | 13.15 | 9.21 | 6.75 | 3.77 | 2.00 | 1.23 |
| in A: the model of the other hospital | 11.45 | 6.47 | 3.44 | 0.06 | -1.36 | -1.96 |
| in A: an alarm in every hour | 10.21 | 0.11 | -10.20 | -31.47 | -59.34 | -88.77 |
| in A: the other hospital's, recalibrated | 11.78 | 6.46 | 3.48 | 1.22 | 0.31 | -0.04 |
| in B: a model of this hospital | 10.28 | 8.03 | 6.63 | 4.45 | 2.80 | 1.83 |
| in B: the model of the other hospital | 9.04 | 5.95 | 4.35 | 2.20 | 0.95 | 0.40 |
| in B: an alarm in every hour | 5.61 | -4.54 | -14.89 | -36.26 | -64.27 | -93.83 |
| in B: the other hospital's, recalibrated | 9.10 | 5.96 | 4.49 | 2.60 | 1.32 | 0.65 |
<!-- /table -->

In A, at a threshold of 5%, the guest is worth as much as no model at all.

### What a few labelled patients repair

Patients of the new hospital with known outcome, drawn 200 times (mean, and the range of nine draws in ten):

<!-- table repair -->
| Labelled patients of the new hospital | ECE, new slope and intercept | ECE, new intercept | Score of the challenge, new cut |
| --- | ---: | ---: | ---: |
| B on A, as it came | 0.0108 |  | 0.169 |
| B on A, a model of this hospital | 0.0017 |  | 0.353 |
| B on A, 50 patients | 0.0103 (0.0032 to 0.0193) | 0.0107 | 0.132 (-0.046 to 0.199) |
| B on A, 100 patients | 0.0072 (0.0026 to 0.0149) | 0.0095 | 0.158 (0.073 to 0.198) |
| B on A, 200 patients | 0.0049 (0.0019 to 0.0097) | 0.0086 | 0.175 (0.123 to 0.200) |
| B on A, 500 patients | 0.0036 (0.0016 to 0.0070) | 0.0083 | 0.185 (0.160 to 0.198) |
| B on A, 1000 patients | 0.0028 (0.0015 to 0.0046) | 0.0081 | 0.191 (0.175 to 0.200) |
| A on B, as it came | 0.0039 |  | 0.276 |
| A on B, a model of this hospital | 0.0017 |  | 0.434 |
| A on B, 50 patients | 0.0109 (0.0030 to 0.0250) | 0.0073 | 0.219 (0.034 to 0.304) |
| A on B, 100 patients | 0.0076 (0.0021 to 0.0169) | 0.0061 | 0.248 (0.064 to 0.307) |
| A on B, 200 patients | 0.0050 (0.0015 to 0.0097) | 0.0044 | 0.273 (0.179 to 0.308) |
| A on B, 500 patients | 0.0033 (0.0013 to 0.0057) | 0.0037 | 0.294 (0.257 to 0.308) |
| A on B, 1000 patients | 0.0025 (0.0012 to 0.0043) | 0.0033 | 0.300 (0.287 to 0.309) |
<!-- /table -->

From B to A, 200 patients halve the error of the probabilities. From A to B the error was small, and 200 patients make it
**larger** on average: only about 6% of B's patients have sepsis, so 200 of them hold about a dozen cases. A new cut hardly
helps either. A line and a cut cannot repair the order of the patients, and the order is what is lost. A model trained on
both hospitals is level with the local one in each. How few patients such a training needs was not measured.

### What the staff already knew

Someone who orders a lactate test suspects something. How much of the model is medicine and how much is the suspicion of the
staff? The same LightGBM with other inputs:

<!-- table staff -->
| Inputs of LightGBM | A on A | A on B | B on B | B on A |
| --- | ---: | ---: | ---: | ---: |
| values and pattern | 0.804 | 0.806 | 0.862 | 0.721 |
| values, gaps visible | 0.788 | 0.795 | 0.852 | 0.713 |
| values, gaps filled | 0.787 | 0.792 | 0.842 | 0.712 |
| pattern only, not a single value | 0.713 | 0.665 | 0.761 | 0.632 |
<!-- /table -->

<!-- table staff, differences -->
| AUROC minus that with all inputs | A on A | A on B | B on B | B on A |
| --- | ---: | ---: | ---: | ---: |
| values, gaps visible | -0.015 (-0.020 to -0.011) | -0.010 (-0.016 to -0.004) | -0.010 (-0.015 to -0.005) | -0.008 (-0.019 to +0.003), not shown |
| values, gaps filled | -0.016 (-0.024 to -0.008) | -0.014 (-0.022 to -0.006) | -0.020 (-0.027 to -0.014) | -0.009 (-0.020 to +0.001), not shown |
| pattern only | -0.091 (-0.111 to -0.071) | -0.141 (-0.169 to -0.112) | -0.101 (-0.124 to -0.079) | -0.088 (-0.113 to -0.065) |
<!-- /table -->

- **When and how often something was measured, without one single value, reaches
  <!--=staff/A on A/pattern only/auc:f3-->0.713<!--/--> and <!--=staff/B on B/pattern only/auc:f3-->0.761<!--/-->.** That is more than
  SIRS, a rule made of values. So yes: the order for a test gives the illness away.
- **Most of it is also in the values.** With the gaps filled, the values alone lose only
  <!--=staff/A on A/values, gaps filled/against all inputs:gap-->-0.016 (-0.024 to -0.008)<!--/--> in A and
  <!--=staff/B on B/values, gaps filled/against all inputs:gap-->-0.020 (-0.027 to -0.014)<!--/--> in B.
- **The habit of measuring travels worst from A to B:**

<!-- table staff, moving -->
| Inputs of LightGBM | lost from A to B | lost from B to A |
| --- | ---: | ---: |
| values and pattern | +0.057 (+0.040 to +0.073) | +0.083 (+0.066 to +0.103) |
| values, gaps visible | +0.057 (+0.040 to +0.073) | +0.075 (+0.057 to +0.095) |
| values, gaps filled | +0.050 (+0.031 to +0.068) | +0.076 (+0.059 to +0.094) |
| pattern only | +0.096 (+0.076 to +0.119) | +0.081 (+0.056 to +0.105) |
<!-- /table -->

### Shift, and time

The record has no dates, so nothing can be said about ageing over the years. Two things take its place. The first is the
shift between the hospitals (PSI; over 0.25 counts as large):

<!-- table shift -->
| Input | PSI from A to B |
| --- | ---: |
| HCO3 | 4.88 |
| HCO3 hours ago | 4.76 |
| Chloride hours ago | 3.33 |
| Chloride | 3.21 |
| HCO3 change | 2.66 |
| BaseExcess | 2.63 |
| BaseExcess hours ago | 2.19 |
| BaseExcess change | 2.04 |
| Chloride change | 1.94 |
| DBP mean | 1.48 |
<!-- /table -->

The scores alone give the move away, without one label: PSI
<!--=shift/scores of the model of A/in the other hospital:f2-->0.26<!--/--> from A to B and
<!--=shift/scores of the model of B/in the other hospital:f2-->0.61<!--/--> from B to A, against
<!--=shift/scores of the model of A/other patients at home:f3-->0.001<!--/--> for other patients at home. The alarm of `sepsis visit`
is built on this. The second is the hour of the stay:

<!-- table along the stay -->
| Hour in intensive care | A on A | A on B | B on B | B on A |
| --- | ---: | ---: | ---: | ---: |
| 1 to 12 | 0.762 | 0.734 | 0.833 | 0.613 |
| 13 to 24 | 0.782 | 0.762 | 0.827 | 0.696 |
| 25 to 48 | 0.806 | 0.818 | 0.857 | 0.761 |
| 49 to 96 | 0.675 | 0.743 | 0.807 | 0.647 |
| from 97 | 0.593 | 0.671 | 0.741 | 0.637 |
<!-- /table -->

The model of A is weak after the fourth day, even at home.

### Controls

| Control | Expected | Found |
| --- | --- | --- |
| Labels shuffled | AUROC near 0.5 | <!--=controls/A/labels shuffled:f3-->0.517<!--/--> in A, <!--=controls/B/labels shuffled:f3-->0.485<!--/--> in B |
| Patients dealt into two made-up hospitals | moving costs nothing | <!--=controls/A/made-up hospitals, cost of moving:gap-->-0.003 (-0.011 to +0.006), not shown<!--/-->; <!--=controls/B/made-up hospitals, cost of moving:gap-->+0.009 (-0.000 to +0.019), not shown<!--/--> |
| Inputs that look six hours ahead | looks better, and the training stops | <!--=controls/A/looks ahead:gap-->+0.082 (+0.069 to +0.096)<!--/--> in A; `check_causal` stops it, `tests/test_run.py` |
| Hours divided at random, not patients | looks better than it is | <!--=controls/A/split by hour:gap-->+0.033 (+0.029 to +0.037)<!--/--> in A, <!--=controls/B/split by hour:gap-->+0.029 (+0.024 to +0.034)<!--/--> in B |
| The hour of the stay alone | a shortcut | AUROC <!--=controls/A/hour alone:f3-->0.695<!--/--> in A, <!--=controls/B/hour alone:f3-->0.719<!--/--> in B |
| The hour of the stay as one more input | a shortcut | <!--=controls/A/with the hour:gap-->+0.028 (+0.018 to +0.037)<!--/--> in A, <!--=controls/B/with the hour:gap-->+0.009 (+0.003 to +0.017)<!--/--> in B |

The last two lines matter: how long somebody has been there says more than SIRS does. I left it out. It describes how these stays were chosen and labelled, not the patient.

### The new method, and what it costs

TabICLv2 (2026) is not trained on the task: it reads labelled hours as examples and answers. A pilot on tune patients of A
set how many it reads. With 20,000 the free machine broke off.

<!-- table pilot -->
| Model | Hours read | AUROC | Reads or trains, s | 1,000 answers, s |
| --- | ---: | ---: | ---: | ---: |
| LightGBM | 3,000 | 0.759 | 0.3 | 0.0 |
| TabICLv2 | 3,000 | 0.752 | 76.1 | 18.65 |
| LightGBM | 5,000 | 0.764 | 0.2 | 0.0 |
| TabICLv2 | 5,000 | 0.764 | 112.0 | 17.57 |
| LightGBM | 10,000 | 0.778 | 0.2 | 0.0 |
| TabICLv2 | 10,000 | 0.761 | 222.5 | 16.45 |
| LightGBM | 475,327 | 0.784 | 7.2 | 0.0 |
<!-- /table -->

<!-- table costs -->
| Model | Hours of training | Training, s | 1,000 answers, s |
| --- | ---: | ---: | ---: |
| Logistic regression | 475,327 | 5.58 | 0.007 |
| LightGBM | 475,327 | 5.87 | 0.004 |
| GRU network | 475,327 | 85.83 | 0.006 |
| TabICLv2 | 10,000 | 149.39 | 12.102 |
<!-- /table -->

Four processor cores of GitHub Actions, no money spent. The shipped model has <!--=shipped/full/size, MB:f2-->0.98<!--/--> MB.

## Try it

```bash
uv sync && uv run sepsis train         # gets the data (no account) and trains in hospital A
uv run sepsis visit                    # does it still fit in hospital B? shift, alarms, result
uv run sepsis serve                    # http://127.0.0.1:8000/docs
```

`sepsis recalibrate --patients 200` sets new probabilities and a new cut for B; `sepsis predict folder/` scores `.psv` files
in the format of the challenge. The service refuses impossible values, warns about values outside the training data and
names what raised a risk. [web/](web) holds a small model with sixteen inputs that runs in a browser without a server
(AUROC <!--=shipped/browser/A/auc:f3-->0.752<!--/--> at home, <!--=shipped/browser/B/auc:f3-->0.770<!--/--> in B); a test holds
JavaScript and Python to the same numbers. Use and limits: [model card](docs/MODEL_CARD.md).

The experiments ran on GitHub Actions (`experiments.yml`): `evals/tune.py`, `evals/pilot.py`, `evals/run.py`, then
`evals/measure.py`, `evals/ship.py` and `evals/readme.py`. CI turns red when a number on this page is not the measured one,
and when the shipped model falls under an AUROC of 0.79 in B.

## Decisions, and what did not work

- **Guest and local model on the same patients.** Comparing A's patients with B's mixes the model with how hard the patients
  are. Here it would have said "nothing lost" in one direction and far too much in the other.
- **The new methods did not win.** With equally few hours LightGBM is level or ahead as well, and it can read them all.
- **Recalibration with 200 patients is not a cure.** I expected it to be.
- **The network failed at first in A.** EtCO2 is empty there, and every input turned into "not a number". It showed because
  its AUROC was exactly 0.5; a test now covers it. I did not ask the same question of the logistic regression in time.
- **TabICLv2, not TabPFN**: the weights of the newer TabPFN are not free for commercial use, those of TabICLv2 are.

## Changes to the plan

The plan is as it was committed. Added after the test, from the same scores: what moving costs for each kind of input. Also
after it: the search for the reason behind the logistic regression, on tune patients. The logistic regression was not repaired;
its numbers are those of the one test. The network and the logistic regression were tuned a second time before the test,
with a wider grid, on tune patients only.

## Limits

- Two hospitals of one country. The third hospital of the challenge is not public; there the best teams fell to −0.12.
- The label comes from the record by a rule (Sepsis-3): suspicion of infection, seen in orders for antibiotics and cultures,
  and a rise of the SOFA score. So the staff is in the label as well, not only in the inputs.
- Nobody acted on these alarms. What a doctor does with them, and what tiring false alarms do to a ward, is not in the data.
- The intervals cover the choice of patients, not that of the two hospitals.
- qSOFA is without the mental state, which is not in the data, and so weaker than at a bedside.
- The scores of the challenge here are on other patients than those of its ranking and cannot be compared with it.

## Data and licences

[PhysioNet/Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/), public part:
hospital A is Beth Israel Deaconess, B is Emory. It is open to anyone, without an account. Two licences are named: the page
(published on 5 August 2019, read on 25 December 2026) says Creative Commons Attribution 4.0, the file `LICENSE.txt` in the
data (5 August 2019) is the Open Data Commons Open Database License. I follow both, and the stricter one where they differ:
no table made from the patients, no score of a single patient and no example row is in this repository or in what its runs
leave behind.

Please cite: Reyna et al., *Early Prediction of Sepsis from Clinical Data*, Critical Care Medicine 2020,
[doi 10.1097/CCM.0000000000004145](https://doi.org/10.1097/CCM.0000000000004145); data
[doi 10.13026/v64v-d857](https://doi.org/10.13026/v64v-d857).

Methods: [TabICLv2](https://arxiv.org/abs/2602.11139) (code and weights BSD-3-Clause),
[LightGBM](https://github.com/microsoft/LightGBM) (MIT). The code of this repository is MIT.
