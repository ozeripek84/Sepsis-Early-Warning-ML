# Model card

**Not medical advice, and not for the care of patients.** No hospital has tested or approved this model.

**Model.** LightGBM, trained by `uv run sepsis train` on the train patients of hospital A (Beth Israel Deaconess). For every
hour in intensive care it gives the probability that the label of the challenge is 1: sepsis begins within six hours, or
has begun. A cut, set on other patients of A, turns it into an alarm. A small relative with sixteen inputs runs in a
browser (`web/`).

**For.** Learning, and measuring what happens to such a model in another hospital. **Not for** any decision about a real
person.

**Data.** PhysioNet/Computing in Cardiology Challenge 2019, public part: 40,336 stays in two hospitals of the United States.

| Test patients, scored once | Full model | Browser model |
| --- | ---: | ---: |
| AUROC over hours, at home (A) | <!--=shipped/full/A/auc:f3-->0.805<!--/--> | <!--=shipped/browser/A/auc:f3-->0.752<!--/--> |
| AUROC over hours, in B | <!--=shipped/full/B/auc:f3-->0.807<!--/--> | <!--=shipped/browser/B/auc:f3-->0.770<!--/--> |
| Score of the challenge, at home (A) | <!--=shipped/full/A/utility:f3-->0.353<!--/--> | <!--=shipped/browser/A/utility:f3-->0.270<!--/--> |
| Score of the challenge, in B, cut of A | <!--=shipped/full/B/utility:f3-->0.276<!--/--> | new cut: <!--=shipped/browser/B/utility:f3-->0.246<!--/--> |
| Score of the challenge, in B, new cut | <!--=shipped/full/B, recalibrated/utility:f3-->0.306<!--/--> | as above |
| Calibration error (ECE), at home (A) | <!--=shipped/full/A/ece:f4-->0.0017<!--/--> | <!--=shipped/browser/A/ece:f4-->0.0026<!--/--> |
| Calibration error (ECE), in B | <!--=shipped/full/B/ece:f4-->0.0039<!--/--> | corrected: <!--=shipped/browser/B/ece:f4-->0.0009<!--/--> |
| Calibration error (ECE), in B, corrected | <!--=shipped/full/B, recalibrated/ece:f4-->0.0015<!--/--> | as above |
| Size, MB | <!--=shipped/full/size, MB:f2-->0.98<!--/--> | <!--=shipped/browser/size, MB:f2-->0.08<!--/--> |

The corrections use all tune patients of B; the README shows what fewer patients give. The browser model comes with the
correction for B built in.

**Groups.** One cut for all, LightGBM of hospital A:

<!-- table people -->
| Way and group | Patients | With sepsis | AUROC | Caught in time | Without sepsis, with an alarm |
| --- | ---: | ---: | ---: | ---: | ---: |
| A on A, under 50 | 858 | 72 | 0.831 | 84.7% | 34.6% |
| A on A, 50 to 69 | 1645 | 138 | 0.822 | 81.2% | 34.9% |
| A on A, 70 and older | 1545 | 120 | 0.768 | 75.0% | 37.8% |
| A on A, women | 1709 | 132 | 0.782 | 75.8% | 35.6% |
| A on A, men | 2339 | 198 | 0.820 | 82.3% | 36.2% |
| A on B, under 50 | 947 | 55 | 0.815 | 54.5% | 13.3% |
| A on B, 50 to 69 | 1794 | 116 | 0.796 | 59.5% | 20.7% |
| A on B, 70 and older | 1256 | 82 | 0.818 | 62.2% | 18.5% |
| A on B, women | 1857 | 121 | 0.814 | 62.0% | 14.9% |
| A on B, men | 2140 | 132 | 0.802 | 56.8% | 21.2% |
<!-- /table -->

The file has no ethnicity and no language, so nothing can be said about them.

**Known weaknesses.**

- It learns from what the staff ordered. Where tests are ordered by other habits, its inputs mean something else.
- The label is made from the record by a rule (Sepsis-3), not by a doctor at the bed, and is itself uncertain.
- It has never been tried where doctors see the alarms and act on them.

**Watching it.** `uv run sepsis visit folder/` compares new patients with those of the training: which inputs differ (PSI over
0.25), how often it would ring and, if outcomes are known, whether order and probabilities still hold.
`uv run sepsis recalibrate` sets new probabilities and a new cut from a few labelled patients. The service refuses
impossible values and names those outside the training data.
