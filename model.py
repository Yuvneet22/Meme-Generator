import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPProcessor, CLIPModel, GPT2LMHeadModel, GPT2Tokenizer
import textwrap


# -----------------------------
# LOAD MODELS
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gpt2 = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
tokenizer.pad_token = tokenizer.eos_token



# -----------------------------
# EXTRACT VISUAL KEYWORDS FROM CLIP
# -----------------------------
def extract_keywords(image):
    tags = ["dog", "cat", "person", "car", "food", "sad", "funny", "angry",
            "happy", "computer", "party", "fight", "office", "phone"]

    inputs = clip_processor(text=tags, images=image, return_tensors="pt", padding=True).to(device)

    with torch.no_grad():
        outputs = clip_model(**inputs)
        logits = outputs.logits_per_image[0]

    best_indices = logits.topk(3).indices
    best_tags = [tags[i] for i in best_indices]

    return best_tags



# -----------------------------
# GENERATE MEME CAPTION USING GPT-2
# -----------------------------
def generate_caption(image_path):
    image = Image.open(image_path).convert("RGB")

    keywords = extract_keywords(image)
    keyword_text = ", ".join(keywords)

    prompt = (
        f"Generate a funny , sarcastic meme caption about an image containing: {keyword_text}. "
        f"Caption: "
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    output = gpt2.generate(
        **inputs,
        max_length=60,
        temperature=0.8,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )

    caption = tokenizer.decode(output[0], skip_special_tokens=True)
    caption = caption.replace(prompt, "").strip()

    print("Generated Caption:", caption)
    return caption



# -----------------------------
# CREATE THE FINAL MEME
# -----------------------------
def create_meme(image_path, caption, output_path="meme_output.jpg"):
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("impact.ttf", 40)
    except:
        font = ImageFont.truetype("arial.ttf", 40)

    W, H = img.size

    # WRAP CAPTION
    wrapped = textwrap.fill(caption, width=25)
    bbox = draw.multiline_textbbox((0, 0), wrapped, font=font)
    text_w = bbox[2] - bbox[0]
    x = (W - text_w) / 2

    draw.multiline_text(
        (x, 10),
        wrapped,
        font=font,
        fill="white",
        stroke_width=3,
        stroke_fill="black",
        align="center"
    )

    img.save(output_path)
    print("✔ Meme saved:", output_path)
    img.show()



# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    img_path = "input.jpg"
    caption = generate_caption(img_path)
    create_meme(img_path, caption)
