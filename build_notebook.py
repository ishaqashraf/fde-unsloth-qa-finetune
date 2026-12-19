"""Builds unsloth_qa_finetune.ipynb (Path B of the exercise). Run: python3 build_notebook.py"""
import json
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# Fine-tune a sub-1B model for QA with Unsloth (Path B: in code)

Fine-tune `unsloth/gemma-3-270m-it` on SQuAD, publish it on Hugging Face, and prove with **20 held-out tests** whether it got better or worse.

**Before you start**
1. **Runtime → Change runtime type → T4 GPU.**
2. Key icon (Secrets) on the left: add `HF_TOKEN` = a Hugging Face token with **Write** permission, and switch on notebook access.
3. Set `HF_USER` in the settings cell below.

Then run every cell top to bottom (**Runtime → Run all** works too).

| Section | What it does |
|---|---|
| 0 | Settings, install, GPU and Hugging Face login |
| 1 | Build the 20 tests (SQuAD validation split, one per article) |
| 2 | Training data (and the flat dataset for Path A, if you want it) |
| 3 | Measure the original model |
| 4 | Fine-tune: LoRA rank 16, 150 steps, 3,000 examples, loss on the answer only |
| 5 | Publish the merged model and re-test |
| 6 | Scorecard + `scorecard.csv` |
| 7 | Extra: 5 general questions with no passage, to see what the fine-tune broke |
""")

md("## 0. Settings, install, login")

code('''
# ===== Settings: edit HF_USER before you run anything =====
HF_USER = "ishaq90"                       # your Hugging Face username
BASE_MODEL = "unsloth/gemma-3-270m-it"    # extra run: "unsloth/Qwen3-0.6B"
FT_NAME = "gemma-270m-squad-qa" if "gemma" in BASE_MODEL.lower() else "qwen3-0.6b-squad-qa"
FT_REPO = f"{HF_USER}/{FT_NAME}"          # where the fine-tuned model is published

SCORE_ONLY = False         # Path A: True = skip training and score FT_REPO (trained in Unsloth Studio)
PUSH_FLAT_DATASET = False  # Path A: True = push <you>/squad-flat-3000 (alpaca format) for Studio

N_TESTS = 20
N_TRAIN = 3000
MAX_STEPS = 150
LORA_RANK = 16
MAX_NEW_TOKENS = 48        # SQuAD answers are short spans
SEED = 3407
print("Base model:", BASE_MODEL, "| fine-tuned repo:", FT_REPO, "| SCORE_ONLY:", SCORE_ONLY)
''')

code('''
# Install Unsloth (about 1-2 minutes on Colab)
!pip install -q unsloth 2>&1 | tail -n 2
''')

code('''
import unsloth  # import Unsloth first so it can patch transformers and TRL
from unsloth import FastLanguageModel
import os, re, string, time, random, collections, statistics, inspect
import numpy as np
import pandas as pd
import torch
from huggingface_hub import login, whoami, list_repo_files

assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> T4 GPU"
print("GPU:", torch.cuda.get_device_name(0))

try:
    from google.colab import userdata
    HF_TOKEN = userdata.get("HF_TOKEN")
except Exception:
    HF_TOKEN = os.environ.get("HF_TOKEN")
assert HF_TOKEN, "Add HF_TOKEN in Colab Secrets (key icon) and switch on notebook access"
login(HF_TOKEN)

me = whoami(HF_TOKEN)
role = (me.get("auth", {}).get("accessToken", {}) or {}).get("role")
print("Logged in as", me["name"], "| token role:", role)
assert HF_USER == me["name"], f"Set HF_USER = '{me['name']}' in the settings cell (it is '{HF_USER}')"
if role == "read":
    print("! This is a READ token: login works, but the push in section 5 will fail. Create a Write token.")
''')

md("""
## 1. Build the 20 tests

20 questions from SQuAD's **validation** split, one per Wikipedia article. SQuAD's train and validation splits use different articles, so the model cannot have memorised these passages; the cell checks it.
""")

code('''
from datasets import load_dataset

squad_val = load_dataset("rajpurkar/squad", split="validation")
squad_train = load_dataset("rajpurkar/squad", split="train")

rng = random.Random(SEED)
by_title = collections.defaultdict(list)
for i, title in enumerate(squad_val["title"]):
    by_title[title].append(i)
titles = sorted(by_title)
rng.shuffle(titles)

tests = []
for title in titles[:N_TESTS]:
    ex = squad_val[rng.choice(by_title[title])]
    tests.append({"title": title, "context": ex["context"], "question": ex["question"],
                  "answers": list(dict.fromkeys(ex["answers"]["text"]))})

overlap = {t["title"] for t in tests} & set(squad_train.unique("title"))
assert not overlap, f"Test articles found in training data: {overlap}"
print(f"{len(tests)} tests from {len(tests)} different articles; 0 articles shared with the training split")
pd.DataFrame([{"article": t["title"], "question": t["question"], "answer(s)": " | ".join(t["answers"])} for t in tests])
''')

code('''
# The prompt and the scoring, used the same way for the original and the fine-tuned model
INSTRUCTION = "Answer the question with a short span copied exactly from the passage. Reply with the answer only."
IS_QWEN = "qwen" in BASE_MODEL.lower()


def user_prompt(context, question):
    return f"{INSTRUCTION}\\n\\nPassage: {context}\\n\\nQuestion: {question}"


def chat(messages, add_generation_prompt):
    kw = {"enable_thinking": False} if IS_QWEN else {}   # trap: Qwen3 thinks unless this is off
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt, **kw)


def normalize(s):
    """SQuAD normalisation: lower-case, drop punctuation and a/an/the, squash spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\\b(a|an|the)\\b", " ", s)
    return " ".join(s.split())


def f1_one(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    same = sum((collections.Counter(p) & collections.Counter(g)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred, golds):
    return float(any(normalize(pred) == normalize(g) for g in golds))


def f1(pred, golds):
    return max(f1_one(pred, g) for g in golds)


print(exact_match("The Denver Broncos", ["Denver Broncos"]), round(f1("Denver Broncos won", ["Denver Broncos"]), 2))  # 1.0 0.8
''')

md("""
## 2. Training data

3,000 examples from SQuAD's **train** split. Path A only: set `PUSH_FLAT_DATASET = True` to push them as an alpaca-format dataset (`<you>/squad-flat-3000`) that Unsloth Studio can train on.
""")

code('''
train_pool = squad_train.shuffle(seed=SEED).select(range(N_TRAIN))

if PUSH_FLAT_DATASET:
    flat = train_pool.map(lambda ex: {"instruction": INSTRUCTION,
                                      "input": f"Passage: {ex['context']}\\n\\nQuestion: {ex['question']}",
                                      "output": ex["answers"]["text"][0]},
                          remove_columns=train_pool.column_names)
    flat.push_to_hub(f"{HF_USER}/squad-flat-{N_TRAIN}", token=HF_TOKEN)
    print("Pushed", f"https://huggingface.co/datasets/{HF_USER}/squad-flat-{N_TRAIN}")
print(len(train_pool), "training examples")
''')

md("""
## 3. Measure the original

**Before you run this, write down your guess for the original model's exact match (out of 20):** ______
""")

code('''
model, tokenizer = FastLanguageModel.from_pretrained(model_name=BASE_MODEL, max_seq_length=2048,
                                                     load_in_4bit=False, dtype=None)


def ask(m, messages):
    prompt = chat(messages, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(m.device)
    t = time.perf_counter()
    with torch.no_grad():
        out = m.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                         pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    sec = time.perf_counter() - t
    text = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return text, sec


def run_tests(m, label):
    FastLanguageModel.for_inference(m)
    ask(m, [{"role": "user", "content": "Say hi."}])   # warm-up, not counted
    rows = []
    for i, t in enumerate(tests):
        ans, sec = ask(m, [{"role": "user", "content": user_prompt(t["context"], t["question"])}])
        rows.append({"test": i + 1, "question": t["question"], "correct": " | ".join(t["answers"]),
                     f"{label}_answer": ans, f"{label}_em": exact_match(ans, t["answers"]),
                     f"{label}_f1": f1(ans, t["answers"]), f"{label}_words": len(ans.split()),
                     f"{label}_sec": sec})
    df = pd.DataFrame(rows)
    print(f"{label}: EM {int(df[f'{label}_em'].sum())}/{len(df)} | mean F1 {df[f'{label}_f1'].mean():.3f} | "
          f"median words {df[f'{label}_words'].median():.0f} | median s/answer {df[f'{label}_sec'].median():.2f}")
    return df


orig = run_tests(model, "orig")
orig[["test", "question", "correct", "orig_answer", "orig_em", "orig_f1"]]
''')

md("""
## 4. Fine-tune

LoRA adapters (rank 16) for 150 steps on 3,000 examples, with **loss counted only on the answer** (`train_on_responses_only`). Takes about 10 minutes on a T4. Watch the loss fall.
""")

code('''
if not SCORE_ONLY:
    model = FastLanguageModel.get_peft_model(
        model, r=LORA_RANK, lora_alpha=LORA_RANK, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=SEED)

    def to_text(ex):
        msgs = [{"role": "user", "content": user_prompt(ex["context"], ex["question"])},
                {"role": "assistant", "content": ex["answers"]["text"][0]}]
        return {"text": chat(msgs, add_generation_prompt=False).removeprefix("<bos>")}  # trainer adds <bos> itself

    train_ds = train_pool.map(to_text, remove_columns=train_pool.column_names)
    print(train_ds[0]["text"][-300:])
''')

code('''
if not SCORE_ONLY:
    from trl import SFTTrainer, SFTConfig
    from unsloth.chat_templates import train_on_responses_only

    cfg = dict(dataset_text_field="text", per_device_train_batch_size=8, gradient_accumulation_steps=2,
               warmup_steps=10, max_steps=MAX_STEPS, learning_rate=2e-4, logging_steps=5, optim="adamw_8bit",
               weight_decay=0.01, lr_scheduler_type="linear", seed=SEED, output_dir="outputs", report_to="none")
    # TRL renamed max_seq_length -> max_length and tokenizer -> processing_class; support both
    cfg["max_length" if "max_length" in inspect.signature(SFTConfig).parameters else "max_seq_length"] = 1024
    try:
        trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=train_ds, args=SFTConfig(**cfg))
    except TypeError:
        trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=train_ds, args=SFTConfig(**cfg))

    # Loss only on the answer, not on the passage and question
    if IS_QWEN:
        trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\\n",
                                          response_part="<|im_start|>assistant\\n")
    else:
        trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\\n",
                                          response_part="<start_of_turn>model\\n")

    labels = [x for x in trainer.train_dataset[0]["labels"] if x != -100]
    print("Tokens the loss is counted on (should be just the answer):", repr(tokenizer.decode(labels)))
''')

code('''
if not SCORE_ONLY:
    t0 = time.time()
    stats = trainer.train()
    print(f"Training took {(time.time() - t0) / 60:.1f} min")

    import matplotlib.pyplot as plt
    log = pd.DataFrame([x for x in trainer.state.log_history if "loss" in x])
    plt.figure(figsize=(7, 3.5))
    plt.plot(log["step"], log["loss"], marker="o")
    plt.xlabel("step"); plt.ylabel("training loss"); plt.title("Loss on the answer tokens")
    plt.grid(alpha=0.3); plt.savefig("loss_curve.png", dpi=130, bbox_inches="tight"); plt.show()
''')

md("""
## 5. Publish to Hugging Face and re-test

Pushes the **merged 16-bit model** (not the adapter only), so anyone can load it with one line. Then asks it the same 20 questions.
""")

code('''
if not SCORE_ONLY:
    model.push_to_hub_merged(FT_REPO, tokenizer, save_method="merged_16bit", token=HF_TOKEN)
    ft_model = model
else:
    ft_model, _ = FastLanguageModel.from_pretrained(model_name=FT_REPO, max_seq_length=2048,
                                                    load_in_4bit=False, dtype=None)

files = list_repo_files(FT_REPO, token=HF_TOKEN)
print("Files on the Hub:", files)
assert any(f.endswith(".safetensors") for f in files), "No model weights in the repo: did you push the adapter only?"
print("Model page: https://huggingface.co/" + FT_REPO)
''')

code('''
ft = run_tests(ft_model, "ft")
''')

md("""
## 6. Scorecard

A test counts as **better** or **worse** when F1 moves by more than 0.1; otherwise it's **same**. Copy these totals into the scorecard.
""")

code('''
card = orig.merge(ft[["test", "ft_answer", "ft_em", "ft_f1", "ft_words", "ft_sec"]], on="test")
card["f1_change"] = card.ft_f1 - card.orig_f1
card["verdict"] = np.where(card.f1_change > 0.1, "better", np.where(card.f1_change < -0.1, "worse", "same"))
card.to_csv("scorecard.csv", index=False)

summary = pd.DataFrame({
    "Measure (20 tests)": ["Exact match", "Mean F1", "Median answer length (words)", "Median seconds per answer"],
    "Original": [f"{int(card.orig_em.sum())}/20 ({card.orig_em.mean():.0%})", f"{card.orig_f1.mean():.3f}",
                 f"{card.orig_words.median():.0f}", f"{card.orig_sec.median():.2f}"],
    "Fine-tuned": [f"{int(card.ft_em.sum())}/20 ({card.ft_em.mean():.0%})", f"{card.ft_f1.mean():.3f}",
                   f"{card.ft_words.median():.0f}", f"{card.ft_sec.median():.2f}"],
})
verdicts = card.verdict.value_counts().reindex(["better", "worse", "same"], fill_value=0)

print(f"Model on Hugging Face: https://huggingface.co/{FT_REPO} | Path: B | Base model: {BASE_MODEL}\\n")
print("| " + " | ".join(summary.columns) + " |\\n|---|---|---|")
for row in summary.itertuples(index=False):
    print("| " + " | ".join(row) + " |")
print("\\n| Verdict | Number of tests |\\n|---|---|")
for v, n in verdicts.items():
    print(f"| {v.capitalize()} | {n} |")
print(f"\\nEM change: {int(card.ft_em.sum() - card.orig_em.sum()):+d} tests "
      f"({(card.ft_em.mean() - card.orig_em.mean()) * 100:+.0f} points) | "
      f"mean F1 change: {card.ft_f1.mean() - card.orig_f1.mean():+.3f}")
''')

code('''
# The most interesting test: the biggest F1 move either way
best = card.loc[card.f1_change.abs().idxmax()]
print("| Question | Correct answer | Original said | Fine-tuned said |\\n|---|---|---|---|")
print(f"| {best.question} | {best.correct} | {best.orig_answer} | {best.ft_answer} |")

pd.set_option("display.max_colwidth", 60)
card[["test", "question", "correct", "orig_answer", "ft_answer", "orig_f1", "ft_f1", "verdict"]]
''')

code('''
# Download the hand-in files
try:
    from google.colab import files as colab_files
    colab_files.download("scorecard.csv")
    if os.path.exists("loss_curve.png"):
        colab_files.download("loss_curve.png")
except Exception as e:
    print("Download them from the Files panel on the left:", e)
''')

md("""
## 7. Extra: what did the fine-tune break?

Five general questions with **no passage**. A model tuned only on SQuAD can forget how to do anything else.
""")

code('''
GENERAL = [
    "What is the capital of Japan?",
    "Explain in one sentence why the sky is blue.",
    "What is 12 times 7?",
    "Write a two-line poem about rain.",
    "Give me three tips for a job interview.",
]

base_model = model if SCORE_ONLY else None


def base_answer(q):
    msgs = [{"role": "user", "content": q}]
    if SCORE_ONLY:
        return ask(base_model, msgs)[0]
    with ft_model.disable_adapter():   # the same weights with the LoRA switched off = the original model
        return ask(ft_model, msgs)[0]


rows = []
for q in GENERAL:
    rows.append({"question": q, "original": base_answer(q),
                 "fine-tuned": ask(ft_model, [{"role": "user", "content": q}])[0]})
pd.set_option("display.max_colwidth", 120)
pd.DataFrame(rows)
''')

md("""
## Hand-in

- Model on Hugging Face: `https://huggingface.co/<you>/gemma-270m-squad-qa`
- The scorecard printed in section 6, plus `scorecard.csv`
- Three sentences:
  1. **Did the fine-tune win?** EM and F1 change, and is 20 tests enough to be sure?
  2. **Look at the better tests.** New facts, or short spans? What is fine-tuning good for?
  3. **Would you ship this 270M model for a client's FAQ bot instead of a cloud model plus retrieval?** One reason for, one against.
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).with_name("unsloth_qa_finetune.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("Wrote", out, "with", len(cells), "cells")
