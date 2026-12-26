# Quick update on the kidney project (Dec 24)

Hey! Here's where we're at. Short version: **the professor's idea works**. Teaching the model *where to look* makes it better, and the extra "type" labels don't add much.

## The task, in one line
Look at a kidney ultrasound image and say **healthy or pathological**. The dataset is URI-CADS, 1,985 images. We care most about not missing sick kidneys, so we evaluate at **90% and 95% sensitivity** (we catch at least 90/95% of the sick ones) and then look at how many healthy ones we still get right (specificity).

## What we did these last few days
1. **Synced with the team.** I pulled everyone's work and merged main.
2. **Checked Sergio's nb14** (the "where's the kidney / where's the lesion" maps, 14×14 per image). It's basically solid. A few small issues: 1 image has an empty map because the detector missed the kidney, 8 crops cut off a lot of kidney, and his maps weren't rotated along with the image during augmentation. We didn't touch his notebook and handled all of this in ours instead: we switch the spatial loss off for those 8 images and rotate the maps together with the image.
3. **nb15: supervised attention pooling.** This is the professor's main recommendation. The model (URFM, an ultrasound-pretrained ViT) gives each of its 196 image patches a score, and we add a loss that pushes those scores toward Sergio's kidney/lesion map. We tried 16 settings: 2 starting weights × 2 pooling types × 4 strengths for the "look here" loss.
4. **nb16: multi-task.** On top of that, the model also has to predict *which* pathology it is (cysts, hydronephrosis, PCD, HC…). We tried 12 settings.

All of it uses proper nested 5-fold CV. Thresholds and model choice come from validation only, and the confidence intervals come from a bootstrap over patients. No ensembles, because the professor doesn't like them.

## The numbers

| model | AUC | Specificity @90% sens | Specificity @95% sens |
|---|---|---|---|
| ImageNet ViT (old baseline) | 0.828 | 0.53 | 0.39 |
| URFM, plain (nb11) | 0.874–0.879 | 0.60–0.63 | 0.45–0.47 |
| URFM + attention, no guidance | 0.878–0.883 | 0.65–0.66 | 0.47 |
| **URFM + attention + "look here" loss (nb15)** | **0.885–0.888** | **0.66–0.68** | **0.51–0.53** |
| ...+ pathology-type heads (nb16) | 0.889 | 0.68 | 0.52 |

(Ranges are the two starting weights: original URFM vs our externally adapted version.)

## What it means
- **The spatial guidance is the real win.** At 95% sensitivity, specificity goes from ~0.47 to ~0.52, so roughly **20–35 fewer healthy kidneys wrongly flagged** out of 450, and the confidence interval doesn't cross zero. It's not just because we switched to attention: the same model *without* the guidance loss doesn't get this gain.
- **Fun finding:** even without guidance, the model already puts ~95% of its attention on the kidney. So it already knew where the kidney was. What the guidance does is make it focus on the **lesion inside** the kidney.
- **The pathology-type heads (nb16) don't help the yes/no decision.** The gain is +0.004 AUC, which is within noise. They do learn the types pretty well, though, so they're nice for explaining a prediction: hydronephrosis 0.93 AUC, pyramids 0.88, HC 0.83, cysts 0.81, PCD 0.78.
- **Our "external adaptation" pretraining doesn't add anything** once the guidance is on. That matches what we saw before in nb11.
- Overall vs the old ImageNet baseline: **+0.06 AUC** and **+0.12 specificity at 95% sensitivity**. That's a big jump.

## Caveats
- Most runs used 14–15 of their 15 epochs, so longer training might squeeze out a bit more.
- It's still a single dataset with internal CV. No external test set yet.

## What's next
- Show the professor the nb15/nb16 tables and the attention heatmaps.
- Then try the huge **RadImageNet** set we found (~390k ultrasound images, 111k of them kidney). It only has organ labels, no pathology, so the idea is to use it for extra ultrasound pretraining and see whether it beats URFM's starting point. It's research-use only, so it stays off GitHub.
