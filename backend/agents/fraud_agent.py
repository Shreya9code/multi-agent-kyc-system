# backend/agents/fraud_agent.py
import cv2
import numpy as np
import logging
import os
from typing import Dict, List, Optional
from PIL import Image, ExifTags

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FraudDetectionAgent:
    def __init__(
        self,
        blur_threshold: float = 80.0,
        brightness_min: float = 40.0,
        brightness_max: float = 220.0,
        edge_ratio_min: float = 0.01,
        edge_ratio_max: float = 0.25,
        screenshot_penalty: int = 25
    ):
        # Configurable thresholds (easy to tune per doc type)
        self.blur_threshold = blur_threshold
        self.brightness_min = brightness_min
        self.brightness_max = brightness_max
        self.edge_ratio_min = edge_ratio_min
        self.edge_ratio_max = edge_ratio_max
        self.screenshot_penalty = screenshot_penalty

    def _load_image(self, path: str) -> Optional[np.ndarray]:
        if not os.path.exists(path):
            return None
        img = cv2.imread(path)
        return img if img is not None else None

    def detect_blur(self, image: np.ndarray) -> Dict:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        score = cv2.Laplacian(gray, cv2.CV_64F).var()
        return {
            "is_blurry": score < self.blur_threshold,
            "blur_score": round(float(score), 2),
            "threshold": self.blur_threshold
        }

    def detect_brightness(self, image: np.ndarray) -> Dict:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        return {
            "brightness_score": round(brightness, 2),
            "poor_lighting": brightness < self.brightness_min or brightness > self.brightness_max,
            "range": [self.brightness_min, self.brightness_max]
        }

    def detect_screenshot(self, image_path: str) -> Dict:
        """Multi-heuristic screenshot detection"""
        try:
            img = Image.open(image_path)
            width, height = img.size
            
            # Heuristic 1: Common screen resolutions
            screen_resolutions = {(1920,1080),(1366,768),(1536,864),(1280,720),(2560,1440)}
            is_common_res = (width, height) in screen_resolutions
            
            # Heuristic 2: EXIF data absence (screenshots often lack camera metadata)
            exif_data = img._getexif()
            has_camera_metadata = bool(exif_data and any(
                tag in exif_data for tag in [ExifTags.Make, ExifTags.Model, ExifTags.DateTime]
            ))
            
            # Heuristic 3: Uniform background (screenshots often have solid borders)
            border = np.array(img.crop((0,0,10,height)))  # Left 10px strip
            border_std = np.std(border)
            is_uniform_border = border_std < 15
            
            is_screenshot = is_common_res and not has_camera_metadata and is_uniform_border
            
            return {
                "is_screenshot": is_screenshot,
                "resolution": f"{width}x{height}",
                "has_camera_metadata": has_camera_metadata,
                "border_uniformity": round(float(border_std), 2),
                "heuristics_used": ["resolution", "exif", "border_analysis"]
            }
        except Exception as e:
            logger.warning(f"Screenshot detection skipped: {e}")
            return {"is_screenshot": False, "error": str(e)}

    def detect_edge_density(self, image: np.ndarray) -> Dict:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        ratio = float(np.count_nonzero(edges) / edges.size)
        return {
            "edge_ratio": round(ratio, 4),
            "suspicious_edges": ratio < self.edge_ratio_min or ratio > self.edge_ratio_max,
            "range": [self.edge_ratio_min, self.edge_ratio_max]
        }

    def detect_copy_paste_artifacts(self, image: np.ndarray) -> Dict:
        """Simple heuristic: abrupt color transitions in small regions"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Compute local variance in 8x8 blocks
        block_size = 8
        h, w = gray.shape
        variances = []
        for y in range(0, h - block_size, block_size):
            for x in range(0, w - block_size, block_size):
                block = gray[y:y+block_size, x:x+block_size]
                variances.append(np.var(block))
        
        if not variances:
            return {"copy_paste_likelihood": "LOW", "variance_std": 0.0}
            
        variance_std = float(np.std(variances))
        # High variance std = abrupt changes = possible copy-paste
        likelihood = "HIGH" if variance_std > 800 else ("MEDIUM" if variance_std > 400 else "LOW")
        
        return {
            "copy_paste_likelihood": likelihood,
            "variance_std": round(variance_std, 2),
            "threshold_high": 800,
            "threshold_medium": 400
        }

    def analyze_metadata(self, image_path: str) -> Dict:
        """Check EXIF for editing software signatures"""
        try:
            img = Image.open(image_path)
            exif = img._getexif()
            if not exif:
                return {"has_exif": False, "software_signature": None}
                
            software = None
            for tag_id, value in exif.items():
                tag = ExifTags.TAGS.get(tag_id)
                if tag == "Software" and value:
                    software = str(value).lower()
                    break
                    
            suspicious_software = any(kw in (software or "") for kw in 
                                     ["photoshop", "gimp", "paint", "editor"])
            return {
                "has_exif": True,
                "software_signature": software,
                "suspicious_editing_software": suspicious_software
            }
        except Exception as e:
            return {"has_exif": False, "error": str(e)}

    def calculate_risk_score(self, analyses: Dict) -> Dict:
        """Transparent, configurable risk scoring"""
        score = 100
        flags: List[str] = []
        deductions = {
            "blurry": 30,
            "poor_lighting": 20,
            "screenshot": self.screenshot_penalty,
            "suspicious_edges": 25,
            "copy_paste_high": 35,
            "copy_paste_medium": 15,
            "suspicious_software": 40
        }
        applied_deductions = {}
        if analyses["blur"].get("is_blurry"):
            score -= deductions["blurry"]
            flags.append("BLURRY_DOCUMENT")
            applied_deductions["blurry"] = deductions["blurry"]
            
        if analyses["brightness"].get("poor_lighting"):
            score -= deductions["poor_lighting"]
            applied_deductions["poor_lighting"] = deductions["poor_lighting"]
            flags.append("POOR_LIGHTING")
            
        if analyses["screenshot"].get("is_screenshot"):
            score -= deductions["screenshot"]
            applied_deductions["screenshot"] = deductions["screenshot"]
            flags.append("SCREENSHOT_DETECTED")
            
        if analyses["edges"].get("suspicious_edges"):
            score -= deductions["suspicious_edges"]
            applied_deductions["suspicious_edges"] = deductions["suspicious_edges"]
            flags.append("SUSPICIOUS_EDGE_DENSITY")
            
        cp = analyses.get("copy_paste", {})
        if cp.get("copy_paste_likelihood") == "HIGH":
            score -= deductions["copy_paste_high"]
            applied_deductions["copy_paste_high"] = deductions["copy_paste_high"]
            flags.append("POSSIBLE_COPY_PASTE_TAMPERING")
        elif cp.get("copy_paste_likelihood") == "MEDIUM":
            score -= deductions["copy_paste_medium"]
            applied_deductions["copy_paste_medium"] = deductions["copy_paste_medium"]
            flags.append("MINOR_EDITING_ARTIFACTS")
            
        meta = analyses.get("metadata", {})
        if meta.get("suspicious_editing_software"):
            score -= deductions["suspicious_software"]
            applied_deductions["suspicious_software"] = deductions["suspicious_software"]
            flags.append("EDITING_SOFTWARE_DETECTED")
            
        score = max(0, min(100, score))
        status = "HIGH_RISK" if score < 50 else ("MEDIUM_RISK" if score < 75 else "LOW_RISK")
        
        return {
            "risk_score": score,
            "fraud_flags": flags,
            "fraud_status": status,
            "deductions_applied": applied_deductions
        }

    def analyze_document(self, image_path: str) -> Dict:
        """Full fraud analysis pipeline"""
        image = self._load_image(image_path)
        if image is None:
            return {"error": "Invalid or unreadable image", "risk_analysis": {"risk_score": 0, "fraud_status": "ERROR"}}
            
        try:
            analyses = {
                "blur": self.detect_blur(image),
                "brightness": self.detect_brightness(image),
                "screenshot": self.detect_screenshot(image_path),
                "edges": self.detect_edge_density(image),
                "copy_paste": self.detect_copy_paste_artifacts(image),
                "metadata": self.analyze_metadata(image_path)
            }
            risk = self.calculate_risk_score(analyses)
            
            return {**analyses, "risk_analysis": risk}
        except Exception as e:
            logger.error(f"Fraud analysis failed: {e}")
            return {"error": str(e), "risk_analysis": {"risk_score": 0, "fraud_status": "ERROR"}}


if __name__ == "__main__":
    agent = FraudDetectionAgent()
    result = agent.analyze_document("sample_aadhaar.jpg")
    print("\n===== FRAUD ANALYSIS =====\n")
    print(f"Risk Score: {result['risk_analysis']['risk_score']}/100")
    print(f"Status: {result['risk_analysis']['fraud_status']}")
    print(f"Flags: {result['risk_analysis']['fraud_flags']}")