import os
import glob
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from config import *
from model import build_model
from gradcam import make_gradcam_heatmap, overlay_heatmap
from report import generate_medical_report

def run_pipeline(img_path):
    print("="*50)
    print("AI MEDICAL INTELLIGENCE PIPELINE")
    print("="*50)
    
    print("\n1. Loading Model...")
    model = build_model()
    model.load_weights(MODEL_PATH)
    
    print("2. Preprocessing Image...")
    img = image.load_img(img_path, target_size=IMAGE_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    
    print("3. Making Prediction (Deep Learning)...")
    preds = model.predict(img_array)
    prob = preds[0][0]
    is_pneumonia = prob > 0.5
    print(f"   -> Prediction: {'Pneumonia' if is_pneumonia else 'Normal'}")
    print(f"   -> Probability Score: {prob:.4f}")
    
    print("\n4. Generating Explainable AI Heatmap (Grad-CAM)...")
    try:
        heatmap = make_gradcam_heatmap(img_array, model, "top_conv")
        heatmap_path = overlay_heatmap(img_path, heatmap, output_path="heatmap_output.jpg")
        print(f"   -> Success! Heatmap saved to: {heatmap_path}")
    except Exception as e:
        print(f"   -> Error generating heatmap: {e}")
    
    print("\n5. Requesting Medical Report from Gemini (LLM)...")
    print("   (This might take a few seconds...)")
    report = generate_medical_report(prob, is_pneumonia, img_path)
    
    print("\n" + "="*50)
    print("FINAL MEDICAL REPORT")
    print("="*50)
    print(report)
    print("="*50)
    
    # Save the report to a text file
    with open("report_output.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print("\n   -> Report saved to: report_output.txt")
    
    print("\nPipeline Complete!")

if __name__ == "__main__":
    # Pick a sample Pneumonia image from the test set
    pneumonia_images = glob.glob("../data/chest_xray/test/PNEUMONIA/*.jpeg")
    
    if pneumonia_images:
        test_img = pneumonia_images[0]
        print(f"Testing on image: {test_img}")
        run_pipeline(test_img)
    else:
        print("Could not find any test images in ../data/chest_xray/test/PNEUMONIA/")
