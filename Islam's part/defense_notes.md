# Defense notes: Islam (2-3 minutes)

All scores are 5-fold cross-validation on the 4,454 trainval lesions, unless stated otherwise.

## What to say

**1. Why ensembles help (20 s).**
"Different models make different errors. If we combine them well, some of the errors cancel. It only helps when a new model brings new information: adding the tabular data gained 0.03 macro-F1, but adding a model that saw the same data gained nothing."

**2. Bagging, OOB against CV (30 s).**
"In a random forest, each tree is trained on a random resample, so about 37% of the lesions are never seen by that tree. Testing on them gives a free estimate, called out-of-bag. We got 0.663 accuracy with out-of-bag and 0.665 with cross-validation: almost the same. Boosting is better on our data: macro-F1 0.41 for XGBoost, 0.27 for the forest."

**3. Stacking (35 s).**
"A second model learns how to combine three models: clinical image, dermoscopic image and tabular data. It must learn from out-of-fold predictions, made by models that never saw the lesion. Otherwise it would trust models that memorized the training data."

**4. Late or early fusion (20 s).**
"There is no clear winner. Stacking has the better AUC. On macro-F1, each one wins with one of the two encoders."

**5. Final model (45 s).**
"Our weak point was the rare classes, so the final model changes four things.
First, it adds models made for classes with few examples: most of them compare a lesion with class centres or with similar training lesions.
Second, it combines the models more carefully: rare classes mostly use weights shared by all classes.
Third, MAL_OTH, with only 8 lesions, gets its own separate detector.
Fourth, the final answer is chosen to maximize the expected macro-F1.
Macro-F1 goes from 0.548 to 0.582 when each lesion is decided alone, and to 0.612 when a whole batch is decided together."

## Likely questions

**Why two scores, 0.582 and 0.612?**
It is the same model with two ways of deciding. 0.582 uses rules learned on the training folds, so it works for one patient. 0.612 also looks at the predictions of the whole batch, without labels, so it needs many lesions at once.

**Is the batch version cheating?**
It never sees a label. But it uses the unlabelled test batch, so we say it openly and report both scores. For the internal test we propose the one-lesion version, because the team contract forbids fitting thresholds on test predictions.

**Did you solve MAL_OTH?**
No. The batch version finds 2 of the 8 lesions, with 17 false alarms. The single-patient version finds none.

**Is 0.612 what you expect on new data?**
Probably less. We compared many models on the same five folds, and some settings were fixed by hand. This makes the best score optimistic.

**Why is the official ISIC score lower?**
The class mix is different. BCC is 48% of our training data but about 13% of the official test. Our three submitted scores are 0.468, 0.491 and 0.504. Only the first is fully blind. The final model has not been submitted.

**Why not tune on the test set?**
A score on data used for tuning is too optimistic. The internal test set stays locked until Adel's final script.

**Are the MONET scores independent of the images?**
No. They are computed from the images, so they share information with the image models.

**Why a skin-specific encoder?**
At the same model size, it beats the general encoder DINOv3 in 5 of 5 folds (0.521 against 0.454 in the same stack). Its training data may include ISIC images, and we say this in the limitations.

## Words to know

- **OOF (out-of-fold):** a prediction made by a model that did not train on that lesion.
- **Macro-F1:** the F1 of each class, then the average. A rare class counts as much as a common one.
- **Calibration:** when the model says 80%, it is right about 80% of the time.
- **Chain rule (in our model):** first ask "is it MAL_OTH?", then "if not, which of the other 10 classes?"
