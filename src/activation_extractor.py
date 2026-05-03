

import torch
import numpy as np
from tqdm import tqdm


def extract_hidden_states(
    texts,
    tokenizer,
    model,
    device,
    layer: int = -1,
    max_length: int = 64,
    pooling: str = "mean",
    prompt_template: str = "{text}"
):
    """
    Extracts hidden states from the language model.

    For each input sentence:
    - tokenize sentence
    - pass through model
    - get hidden states
    - take the final token representation

    Returns:
    numpy array of shape:
    [num_examples, hidden_dimension]
    """
    activations = []

    for text in tqdm(texts, desc="Extracting activations"):
        formatted_text = prompt_template.format(text=text)
        inputs = tokenizer(
            formatted_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=False
        )

        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)

        hidden_states = outputs.hidden_states[layer]
        attention_mask = inputs["attention_mask"].unsqueeze(-1).float()

        if pooling == "last":
            pooled = hidden_states[:, -1, :]
        else:
            masked_hidden = hidden_states * attention_mask
            lengths = attention_mask.sum(dim=1).clamp_min(1.0)
            pooled = masked_hidden.sum(dim=1) / lengths

        activations.append(pooled.cpu().numpy()[0])

    return np.array(activations)
