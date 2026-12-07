"""Interactive chat with a saved first-stage adapter."""

from contextlib import nullcontext
from copy import deepcopy
import os
from pathlib import Path
import sys

from .common import read_json


def chat(run, gpu, compare=False, max_new_tokens=2048):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration, TextStreamer

    run = Path(run).expanduser().resolve()
    state = read_json(run / "run.json")
    if state.get("status") != "completed":
        raise ValueError("Choose a completed training run")
    model_path = state["base_model"]
    config = read_json(Path(model_path) / "config.json")
    is_vl = config.get("model_type") == "qwen3_vl"
    loader = AutoProcessor if is_vl else AutoTokenizer
    processor = loader.from_pretrained(model_path, local_files_only=True)
    tokenizer = processor.tokenizer if is_vl else processor
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model_class = Qwen3VLForConditionalGeneration if is_vl else AutoModelForCausalLM
    base = model_class.from_pretrained(model_path, dtype=dtype, device_map={"": device}, local_files_only=True)
    model = PeftModel.from_pretrained(base, str(run / "adapter")).eval()
    settings = deepcopy(model.generation_config)
    settings.do_sample = False
    settings.temperature = None
    settings.top_p = None
    settings.top_k = None
    settings.repetition_penalty = 1.0
    settings.no_repeat_ngram_size = 0
    settings.min_length = 0
    settings.min_new_tokens = None
    histories = {"Ori": [], "SFP": []} if compare else {"SFP": []}
    print(f"Adapter: {run / 'adapter'}\nGreedy decoding | max_new_tokens={max_new_tokens} | /clear | /exit")
    with torch.inference_mode():
        while True:
            print("User: ", end="", flush=True)
            raw = sys.stdin.buffer.readline()
            if not raw:
                return
            question = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if question.strip() == "/exit":
                return
            if question.strip() == "/clear":
                histories = {label: [] for label in histories}
                continue
            if not question.strip():
                continue
            for label in histories:
                def message(role, text):
                    return {"role": role, "content": [{"type": "text", "text": text}] if is_vl else text}

                messages = histories[label] + [message("user", question)]
                inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                      return_dict=True, return_tensors="pt", enable_thinking=False).to(device)
                length = inputs["input_ids"].shape[1]
                text_config = getattr(model.config, "text_config", model.config)
                remaining = text_config.max_position_embeddings - length
                if remaining <= 0:
                    print("Context capacity reached. Enter /clear to begin a new conversation.")
                    continue
                budget = min(remaining, max_new_tokens)
                print(f"\n[{label}]", flush=True)
                context = model.disable_adapter() if label == "Ori" else nullcontext()
                try:
                    with context:
                        output = model.generate(**inputs, generation_config=settings, use_model_defaults=False,
                                                max_new_tokens=budget,
                                                streamer=TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True))
                except KeyboardInterrupt:
                    print("\nGeneration interrupted.")
                    break
                tokens = output[0, length:].tolist()
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                eos = settings.eos_token_id
                eos = eos if isinstance(eos, list) else [eos]
                stop = "eos" if tokens and tokens[-1] in eos else "output_limit" if len(tokens) == budget else "other"
                histories[label] = messages + [message("assistant", text)]
                print(f"[tokens: {len(tokens)}, stop: {stop}]\n")
