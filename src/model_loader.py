
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def load_model(model_name: str = "EleutherAI/pythia-410m"):
    """
    Loads a small transformer language model.

    We use output_hidden_states=True because we want internal representations,
    not only generated text.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(model_name)

    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer, model, device
