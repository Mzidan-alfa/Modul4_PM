# lab01_sampling_comparison.py

from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="distilgpt2"
)

prompt = "The future of machine learning"

configs = [
    {"temperature":0.2},
    {"temperature":1.0},
    {"temperature":2.0},
]

for config in configs:
    print("="*50)
    print(f"Temperature: {config['temperature']}")

    result = generator(
        prompt,
        max_length=60,
        do_sample=True,
        temperature=config["temperature"]
    )

    print(result[0]["generated_text"])
    print()
    