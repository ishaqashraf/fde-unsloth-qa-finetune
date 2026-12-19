# Fine-tune a sub-1B model for QA with Unsloth

**FDE course, Day 2: Model Training and Fine-tuning exercise** (19 Dec 2026)

I fine-tuned Google's **Gemma 3 270M** on SQuAD so it answers questions from a passage, published it on Hugging Face, and tested it on 20 held-out questions before and after. The number decides, not the vibe.

**Model:** [huggingface.co/ishaq90/gemma-270m-squad-qa](https://huggingface.co/ishaq90/gemma-270m-squad-qa) (merged 16-bit weights, loads with one line)

## Result at a glance

![Before vs after](charts/before_after.png)

| Measure (20 tests) | Original | Fine-tuned | Change |
|---|---|---|---|
| Exact match | 1/20 (5%) | **13/20 (65%)** | +12 tests (+60 points) |
| Mean F1 | 0.180 | **0.735** | +0.555 |
| Median answer length (words) | 11 | 1 | −10 |
| Median seconds per answer | 0.20 | 0.16 | −0.04 |

| Verdict | Number of tests |
|---|---|
| Better | **15** |
| Worse | **0** |
| Same | 5 |

A test counts as better or worse when its F1 moves by more than 0.1.

## Setup

| | |
|---|---|
| **Path** | B: Unsloth in code (notebook, top to bottom) |
| **Base model** | `unsloth/gemma-3-270m-it` (270M parameters, instruction-tuned) |
| **Hardware** | Google Colab, NVIDIA T4 GPU |
| **Training data** | 3,000 examples from SQuAD's **train** split |
| **Method** | LoRA adapters, rank 16, on all attention and MLP projections; 150 steps, batch 8 × 2 accumulation, learning rate 2e-4 |
| **Loss** | Counted **only on the answer tokens** (`train_on_responses_only`), not on the passage and question |
| **Tests** | 20 questions from SQuAD's **validation** split, one per Wikipedia article; none of these articles appears in the training split (checked in the notebook) |
| **Scoring** | Lower-case, drop punctuation and a/an/the. Exact match = 1 if the answer equals a correct answer; F1 = partial credit for word overlap |
| **Published** | `push_to_hub_merged`, 16-bit merged model (not the adapter only) |

```mermaid
flowchart LR
    A["SQuAD train<br/>3,000 examples"] --> B["LoRA fine-tune<br/>rank 16 · 150 steps<br/>loss on answer only"]
    M["gemma-3-270m-it"] --> B
    B --> H["Hugging Face<br/>ishaq90/gemma-270m-squad-qa<br/>merged 16-bit"]
    V["SQuAD validation<br/>20 tests, 1 per article"] --> T1["Test original"]
    V --> T2["Test fine-tuned"]
    M --> T1
    H --> T2
    T1 --> S["Scorecard<br/>EM · F1 · length · time"]
    T2 --> S
```

## Training

![Loss curve](charts/loss_curve.png)

Loss on the answer tokens fell from 2.9 to about 0.8 within 15 steps, then levelled off around 0.5–0.7. Most of what the model learned, it learned in the first 15 steps.

## Every test, side by side

![Per-test F1](charts/per_test_f1.png)

| # | Question | Correct answer | Original said | Fine-tuned said | Verdict |
|---|---|---|---|---|---|
| 1 | How old must a person be to apply to be an MSP? | over the age of 18 / 18 | "Most a person be to apply to be an MSP." | 18 | better |
| 2 | In what year did Nikola Tesla emigrate to the United States? | 1884 | 1884 | 1884 | same |
| 3 | What type of vote must the Parliament have to block or suggest changes to the Commission's proposals? | a majority | "The Parliament must have to vote by a majority of all MEPs…" | majority | better |
| 4 | What two factors can generally increase a teacher's salary? | more experience and higher education | "Two factors… Graduated scales, Experience" | experience | better |
| 5 | Where is the chloroplast polypeptide synthesized? | in the cytosol | "…synthesized on a ribosome in the cytosol." | cytosol. | better |
| 6 | What is the lone MLS team that belongs to southern California? | LA Galaxy | "The lone MLS team… is the LA Galaxy." | LA Galaxy | better |
| 7 | How many research institutes does the university run on campus? | 12 | "The university runs 12 research institutes." | 12 | better |
| 8 | Who introduced plague to Europe? | Genoese traders | "The passage does not mention who introduced plague to Europe." | Genoese | better |
| 9 | What are private secondary schools in Germany called? | Ergänzungsschulen | "Private secondary schools in Germany are called." | post-secondary | same |
| 10 | What church runs some private schools in Victoria? | Roman Catholic Church | "The church that runs… is the **Roman Catholic Church**." | Roman Catholic Church | better |
| 11 | Which theorem would be invalid if the number 1 were considered prime? | Euclid's fundamental theorem of arithmetic | "…is that the number 1 would not be considered a prime." | Euclid's fundamental theorem of arithmetic | better |
| 12 | What was the theme of Super Bowl 50? | "golden anniversary" | 40-word sentence containing "golden anniversary" | golden anniversary | better |
| 13 | When was ABC1 discontinued because of low viewership? | September 8, 2007 | In 2004 | October | same |
| 14 | What may explain why some Americans who've become rich may have had a head start? | Inherited wealth | 19-word sentence starting "Inherited wealth…" | the same 19-word sentence | same |
| 15 | Full size working engines on what vehicles sometimes use oscillating cylinder steam engines? | ships | "…on vehicles where their compactness is valued." | ships | better |
| 16 | During what period did the drainage basin of the Amazon likely split? | the mid-Eocene | "…likely split during the mid-Eocene." | mid-Eocene | better |
| 17 | Which institution did the V&A partner with to open the first permanent architectural history gallery in the UK? | Royal Institute of British Architects | "…the RIBA Drawings and Archives Collection." | Royal Institute of British Architects | better |
| 18 | What is the title for a seminary graduate who serves a two-to-three-year term after being commissioned? | The provisional elder/deacon | "…is a **provisional elder**." | provisional elder | better |
| 19 | Some of the income went to arms purchases, which exacerbated political tension especially in which area? | Middle East | "…especially in the Middle East." | Middle East | better |
| 20 | What place had the Norman Arab architectural style? | Sicily | In southern Italy | Southern Italy | same |

Full answers, scores and timings: [`scorecard.csv`](scorecard.csv).

### Most interesting test

| Question | Correct answer | Original said | Fine-tuned said |
|---|---|---|---|
| Which theorem would be invalid if the number 1 were considered prime? | Euclid's fundamental theorem of arithmetic | "The theorem that would be invalid if the number 1 were considered prime is that the number 1 would not be considered a prime." | **Euclid's fundamental theorem of arithmetic** |

The original talked around the question and never found the span. The fine-tuned model copied exactly the right five words from the passage.

## What the numbers mean

- **It's mostly format, not knowledge.** In 8 of the 12 newly exact answers, the original already had the right answer inside a full sentence (for example "…is the LA Galaxy."). The fine-tune taught it to reply with just the span: median length fell from 11 words to 1.
- **But not only format.** In 4 tests (1, 11, 15, 17) the original never produced the answer at all, and the fine-tuned model found the right span. It got better at *extracting* from the passage, still without learning any new facts.
- **One hidden failure:** test 14 is "same" because the fine-tuned model repeated the original's 19-word sentence word for word; on that question the fine-tune changed nothing.
- **Still wrong on 3 tests:** 9 (a wrong span: "post-secondary"), 13 (a wrong date: "October"), 20 ("Southern Italy" instead of "Sicily").

## Questions

**1. Did the fine-tune win? Give the EM and F1 change, and say whether 20 tests is enough to be sure.**
Yes: exact match rose from 1 to 13 of 20 (+60 points) and mean F1 from 0.18 to 0.74 (+0.56), with 15 tests better and none worse. Twenty tests is too few to pin down the size of the gain (each test moves EM by 5 points), but a 15–0 split leaves no doubt about the direction.

**2. Look at the better tests. Did the model learn new facts, or did it learn to answer in short spans? What does that tell you about what fine-tuning is good for?**
Mostly short spans: in 8 of the 12 newly exact answers the original already had the answer buried in a full sentence, and median length fell from 11 words to 1. Fine-tuning is good for teaching format and behaviour (and here, sharper span extraction), while the facts still come from the passage in the prompt.

**3. Would you ship this 270M model for a client's FAQ bot instead of a cloud model plus retrieval? Name one reason for and one against.**
For: it's tiny, free to run, keeps the client's data private on their own hardware, and answers in 0.16 s. Against: it still needs retrieval to supply the passage, still got 7 of 20 wrong (for example "Southern Italy" instead of "Sicily"), and was only tested on SQuAD-style questions, not real FAQ wording.

## Traps checked

- **Testing on training data:** tests come from the validation split, one per article; the notebook asserts that 0 test articles appear in the training split.
- **Format, not knowledge:** answer length is reported (11 words to 1), and the analysis above separates format gains from real extraction gains.
- **Thinking turned on:** not relevant for Gemma; the notebook sets `enable_thinking=False` automatically if you switch to Qwen3.
- **Pushing the adapter only:** the merged 16-bit model was pushed; the notebook asserts `model.safetensors` is on the Hub.
- **Token without write access:** the notebook checks the token's role at login, before training.
- **Forgetting:** section 7 (five general questions with no passage) was not part of this run's hand-in, so **I don't claim the model is better overall**, only on passage-based QA.
- **Small sample:** better/worse/same counts reported alongside the averages.

## Files

| File | What it is |
|---|---|
| [`unsloth_qa_finetune.ipynb`](unsloth_qa_finetune.ipynb) | The notebook: tests, baseline, fine-tune, publish, re-test, scorecard, forgetting check |
| [`build_notebook.py`](build_notebook.py) | Generates the notebook |
| [`scorecard.csv`](scorecard.csv) | All 20 tests: question, correct answer, both models' answers, EM, F1, words, seconds, verdict |
| [`make_charts.py`](make_charts.py) | Builds `charts/` from `scorecard.csv` |
| [`Unsloth-QA-Finetune-Report.pdf`](Unsloth-QA-Finetune-Report.pdf) | The same write-up as a PDF |

## Run it yourself

1. Open `unsloth_qa_finetune.ipynb` in Google Colab; Runtime → Change runtime type → **T4 GPU**.
2. Add `HF_TOKEN` (a Hugging Face **Write** token) in Colab Secrets and switch on notebook access.
3. Set `HF_USER` in the first cell, then Runtime → Run all.

```python
# Use the published model
from transformers import pipeline
qa = pipeline("text-generation", model="ishaq90/gemma-270m-squad-qa")
```
