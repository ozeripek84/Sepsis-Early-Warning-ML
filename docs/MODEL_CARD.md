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
| AUROC over hours, at home (A) | <!--=shipped/full/A/auc:f3--><!--/--> | <!--=shipped/browser/A/auc:f3--><!--/--> |
| AUROC over hours, in B | <!--=shipped/full/B/auc:f3--><!--/--> | <!--=shipped/browser/B/auc:f3--><!--/--> |
| Score of the challenge, at home (A) | <!--=shipped/full/A/utility:f3--><!--/--> | <!--=shipped/browser/A/utility:f3--><!--/--> |
| Score of the challenge, in B, cut of A | <!--=shipped/full/B/utility:f3--><!--/--> | new cut: <!--=shipped/browser/B/utility:f3--><!--/--> |
| Score of the challenge, in B, new cut | <!--=shipped/full/B, recalibrated/utility:f3--><!--/--> | as above |
| Calibration error (ECE), at home (A) | <!--=shipped/full/A/ece:f4--><!--/--> | <!--=shipped/browser/A/ece:f4--><!--/--> |
| Calibration error (ECE), in B | <!--=shipped/full/B/ece:f4--><!--/--> | corrected: <!--=shipped/browser/B/ece:f4--><!--/--> |
| Calibration error (ECE), in B, corrected | <!--=shipped/full/B, recalibrated/ece:f4--><!--/--> | as above |
| Size, MB | <!--=shipped/full/size, MB:f2--><!--/--> | <!--=shipped/browser/size, MB:f2--><!--/--> |

The corrections use all tune patients of B; the README shows what fewer patients give. The browser model comes with the
correction for B built in.

**Groups.** One cut for all, LightGBM of hospital A:

<!-- table people -->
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
