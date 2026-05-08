# backend/agents/ocr_agent.py
import cv2
import pytesseract
import re
from typing import Dict, Optional

class OCRAgent:
    def __init__(self, lang: str = "eng"):
        # Set Tesseract path/config once (avoids reloading per call)
        self.config = rf"--oem 3 --psm 6 -l {lang}"

    def preprocess_image(self, image_path: str) -> Optional[cv2.Mat]:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to load image: {image_path}")
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        return thresh

    def extract_text(self, image_path: str) -> str:
        processed_img = self.preprocess_image(image_path)
        return pytesseract.image_to_string(processed_img, config=self.config)

    def extract_kyc_fields(self, text: str) -> Dict:
        data = {}
        
        # Aadhaar (12 digits, with or without spaces)
        aadhaar = re.search(r"\b(\d{4}\s?\d{4}\s?\d{4})\b", text)
        if aadhaar:
            data["aadhaar_number"] = aadhaar.group().replace(" ", "")
            
        # PAN (Standard format)
        pan = re.search(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b", text)
        if pan:
            data["pan_number"] = pan.group()
            
        # DOB (DD/MM/YYYY or DD-MM-YYYY)
        dob = re.search(r"\b(\d{2}[-/]\d{2}[-/]\d{4})\b", text)
        if dob:
            data["dob"] = dob.group()
            
        return data

    def process_document(self, image_path: str) -> Dict:
        raw_text = self.extract_text(image_path)
        extracted_data = self.extract_kyc_fields(raw_text)
        
        return {
            "raw_text": raw_text.strip(),
            "extracted_data": extracted_data,
            "confidence": len(extracted_data) > 0  # Simple proxy for success
        }

if __name__ == "__main__":
    agent = OCRAgent()
    try:
        result = agent.process_document("sample_aadhaar.jpg")
        print("\n===== RAW TEXT =====\n")
        print(result["raw_text"][:300] + "..." if len(result["raw_text"]) > 300 else result["raw_text"])
        print("\n===== EXTRACTED DATA =====\n")
        print(result["extracted_data"])
    except Exception as e:
        print(f"❌ Error: {e}")