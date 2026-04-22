import os
from huggingface_hub import InferenceClient
from pathlib import Path
# ========================= CONFIGURATION =========================
# Optional: Put your HF token here (recommended even for public models)
HF_TOKEN = os.getenv("HF_TOKEN")  # ← "hf_..." if you have one

# Model you want to use (change if needed)
MODEL_ID = "google/vit-base-patch16-224"

# Try these providers one by one if hf-inference fails:
# "hf-inference" (default, free but sometimes strict)
# "novita", "fal-ai", "together", etc. (some are faster/better for images)
PROVIDER = "hf-inference"

# =================================================================

client = InferenceClient(
    token=HF_TOKEN,
    provider=PROVIDER,
    headers={"Content-Type": "image/jpeg"}   # ← This is the key fix
)

def classify_animal(image_path: str):
    try:
        image_path = Path(image_path)
        if not image_path.exists():
            print(f"❌ File not found: {image_path}")
            return None

        print(f"Processing: {image_path.name} ...")

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        results = client.image_classification(
            image=image_bytes,
            model=MODEL_ID
        )

        if results:
            top = results[0]
            print("\n" + "="*50)
            print("              ANALYSIS RESULT")
            print("="*50)
            print(f"Animal      : {top.label}")
            print(f"Confidence  : {top.score:.2%}")
            print("="*50)
            return top.label

    except Exception as e:
        print(f"\n❌ Error: {e}")
        return None


# ====================== RUN ======================
if __name__ == "__main__":
    print("Script started...\n")
    
    classify_animal("Tiger.jpeg")
    classify_animal("Bear.jpg")
    classify_animal("Lion_(Panthera_leo)_male_6y.jpg")
    classify_animal("C:/Users/priya/Downloads/360_F_326635341_X68XzOoky1QiXipWpovxPQHPbA91MCsj.jpg")
    
    print("\nScript finished.")