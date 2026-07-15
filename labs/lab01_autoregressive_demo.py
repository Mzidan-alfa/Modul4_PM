# lab01_autoregressive_demo.py

from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="distilgpt2"
)

prompt = "Artificial Intelligence is"

result = generator(
    prompt,
    max_length=50,
    do_sample=True,
    top_p=0.9
)

print(result[0]["generated_text"])  