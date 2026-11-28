"""Lab 3: Text generation with GPT-2 (decoding comparison + last-block fine-tune).

Follows the lab manual steps 1 to 4. Raw outputs are saved to lab_outputs/outputs.json
so that scoring in the README is done from the saved text. Run:  python lab3_gpt2.py
"""
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "lab_outputs"


def continue_text(net, tokenizer, device, prompt, *, sample=False, temperature=0.8, seed=42):
    torch.manual_seed(seed)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    options = {
        "do_sample": sample,
        "max_new_tokens": 45,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if sample:
        options.update(temperature=temperature, top_p=0.9)
    with torch.no_grad():
        tokens = net.generate(**inputs, **options)
    return tokenizer.decode(
        tokens[0, inputs.input_ids.size(1):],
        skip_special_tokens=True,
    ).strip()


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(exist_ok=True)
    print("Device:", device)

    # step 1: load model
    model_id = "openai-community/gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(model_id).to(device).eval()

    # step 2: compare prompts and decoding
    prompts = [
        "A story about a robot begins like this:",
        "In a school library, a tiny robot found a lost book. It",
    ]
    decoding = []
    for prompt in prompts:
        print("\nPROMPT:", prompt)
        greedy_text = continue_text(base_model, tokenizer, device, prompt)
        print("GREEDY:", greedy_text)
        decoding.append({"prompt": prompt, "setting": "greedy", "seed": None, "text": greedy_text})
        for temp in (0.6, 1.0):
            for seed in (42, 43):
                sampled_text = continue_text(
                    base_model, tokenizer, device, prompt,
                    sample=True, temperature=temp, seed=seed,
                )
                print(temp, seed, sampled_text)
                decoding.append({"prompt": prompt, "setting": f"temp {temp}", "seed": seed, "text": sampled_text})

    # step 3: fine-tune last block on the six supplied examples
    examples = [
        ("graphs", "Sketch a graph, then mark a path through three vertices."),
        ("Python loops", "Trace a loop by writing the counter after each step."),
        ("fractions", "Draw equal parts and label the fraction you shaded."),
        ("sets", "Draw a Venn diagram and label the intersection."),
        ("sorting", "Sort five values by hand and record each swap."),
        ("probability", "List the outcomes of two coin tosses before counting."),
    ]
    tuned = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    tuned.requires_grad_(False)
    tuned.transformer.h[-1].requires_grad_(True)
    opt = torch.optim.AdamW(tuned.transformer.h[-1].parameters(), lr=2e-5)
    n_train = sum(p.numel() for p in tuned.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in tuned.parameters())
    print(f"trainable params: {n_train:,} of {n_all:,}")

    losses = []
    for epoch in range(3):
        tuned.train()
        ep = []
        for topic, answer in examples:
            prefix = tokenizer.encode(f"Topic: {topic}\nStudy tip:")
            target = tokenizer.encode(" " + answer) + [tokenizer.eos_token_id]
            ids = torch.tensor([prefix + target], device=device)
            labels = torch.tensor([[-100] * len(prefix) + target], device=device)
            opt.zero_grad()
            loss = tuned(input_ids=ids, labels=labels).loss
            loss.backward()
            opt.step()
            ep.append(loss.item())
        last_loss = round(ep[-1], 3)
        mean_loss = round(sum(ep) / len(ep), 3)
        print("Epoch:", epoch + 1, "last example loss:", last_loss, "| mean loss:", mean_loss)
        losses.append({"epoch": epoch + 1, "last": last_loss, "mean": mean_loss})

    tuned.eval()
    tuned.save_pretrained(OUT_DIR / "study_tip_gpt2")
    tokenizer.save_pretrained(OUT_DIR / "study_tip_gpt2")

    # step 4: compare on held-out topics
    held_out = ["recursion", "matrices", "binary search"]
    heldout_rows = []
    for topic in held_out:
        prompt = f"Topic: {topic}\nStudy tip:"
        base_out = continue_text(base_model, tokenizer, device, prompt)
        tuned_out = continue_text(tuned, tokenizer, device, prompt)
        print(topic, "\n  base:", base_out, "\n  tuned:", tuned_out)
        heldout_rows.append({"topic": topic, "base": base_out, "tuned": tuned_out})

    with open(OUT_DIR / "outputs.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": SEED,
                "device": str(device),
                "trainable_params": n_train,
                "total_params": n_all,
                "decoding": decoding,
                "finetune_losses": losses,
                "heldout": heldout_rows,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
