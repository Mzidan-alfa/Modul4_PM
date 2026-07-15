from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float32
)

prompt = "A futuristic smart city at night, ultra realistic"

image = pipe(prompt).images[0]

image.save("assets/smart_city.png")

print("Image saved successfully!")