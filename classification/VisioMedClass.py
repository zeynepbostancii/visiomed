import os
import sys
import torch
import pandas as pd
from PIL import Image
from torchvision import transforms
import argparse
from tqdm import tqdm
import warnings

# Suppress warnings for a clean jury interface
warnings.filterwarnings("ignore")


TEAM_NAME = "VisioMed"
MODEL_FILENAME = 'VisioMedClassModel.pt'


OUTPUT_FILENAME = f"{TEAM_NAME} test_ground_truth.xlsx"
IMAGE_SIZE = (380, 380)


class VisioMedEnsemble(torch.nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = torch.nn.ModuleList(models)

    def forward(self, x):

        final_probs = 0
        for model in self.models:
            logits = model(x)
            final_probs += torch.softmax(logits, dim=1)
        return final_probs / len(self.models)

def run_inference(test_data_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*50}")
    print(f"🏆 {TEAM_NAME} INFERENCE SYSTEM ACTIVE")
    print(f"{'='*50}")
    print(f"🖥️  Device: {device}")


    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, MODEL_FILENAME)

    if not os.path.exists(model_path):
        print(f"❌ ERROR: Model file '{MODEL_FILENAME}' not found in {current_dir}")
        return

    try:

        model = torch.load(model_path, map_location=device, weights_only=False)
        model.eval()
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ CRITICAL ERROR: Failed to load model: {e}")
        return


    preprocess = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


    if not os.path.exists(test_data_dir):
        print(f"❌ ERROR: Test directory '{test_data_dir}' not found.")
        return

    results = []
    # Identify image files
    valid_exts = ('.png', '.jpg', '.jpeg')
    image_files = [f for f in os.listdir(test_data_dir) if f.lower().endswith(valid_exts)]

    print(f"🔍 Processing {len(image_files)} images...")

    with torch.no_grad():
        for img_name in tqdm(image_files, desc="Inference Progress"):
            try:
                img_path = os.path.join(test_data_dir, img_name)
                image = Image.open(img_path).convert('RGB')
                input_tensor = preprocess(image).unsqueeze(0).to(device)

                # Execute Prediction
                output = model(input_tensor)

                # Use argmax to get the class index (0-11)
                _, predicted = torch.max(output, 1)
                final_label = int(predicted.item())

                # OFFICIAL RULE: Image_ID must be without extension
                img_id = os.path.splitext(img_name)[0]

                results.append({
                    'Image_ID': int(img_id) if img_id.isdigit() else img_id,
                    'Label': final_label
                })
            except Exception as e:
                print(f"\n⚠️ Skipping {img_name} due to error: {e}")

    # 4. Generate Final Excel Submission
    if results:
        df = pd.DataFrame(results)
        # Ensure correct column order: Image_ID followed by Label
        df = df[['Image_ID', 'Label']]

        # Save without index as required
        df.to_excel(OUTPUT_FILENAME, index=False)

        print(f"\n{'='*50}")
        print(f"🎉 SUCCESS! Predictions saved to: {OUTPUT_FILENAME}")
        print(f"📊 Total Rows Processed: {len(df)}")

        # Verify count for 1276 images
        if len(df) == 1276:
            print("✅ Data validation complete: 1276/1276 records.")
        else:
            print(f"⚠️  WARNING: Found {len(df)} images, but 1276 were expected.")
        print(f"{'='*50}\n")
    else:
        print("❌ FAILED: No results were generated.")

if __name__ == "__main__":
    # Command-line argument handling for jury verification
    parser = argparse.ArgumentParser(description="VisioMed Official Classification Script")
    parser.add_argument("input_dir", help="Path to the test image directory")
    args = parser.parse_args()
    run_inference(args.input_dir)