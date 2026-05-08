# backend/agents/validation_agent.py
import re
from datetime import datetime
from typing import Dict, List

class ValidationAgent:
    def validate_aadhaar(self, aadhaar: str) -> bool:
        return bool(re.match(r"^\d{12}$", aadhaar.replace(" ", "")))

    def validate_pan(self, pan: str) -> bool:
        return bool(re.match(r"^[A-Z]{5}[0-9]{4}[A-Z]$", pan))

    def validate_dob(self, dob: str) -> bool:
        try:
            fmt = "%d/%m/%Y" if "/" in dob else "%d-%m-%Y"
            parsed = datetime.strptime(dob, fmt)
            # DOB must be in the past & realistic
            return parsed.date() <= datetime.now().date() and 1900 < parsed.year <= datetime.now().year
        except ValueError:
            return False

    def validate_document(self, extracted_data: Dict) -> Dict:
        result = {
            "aadhaar_valid": False, "pan_valid": False, "dob_valid": False,
            "overall_status": "FAILED", "flags": []
        }

        # Map fields to validation functions & error codes
        checks = {
            "aadhaar_number": ("aadhaar_valid", self.validate_aadhaar, "INVALID_AADHAAR_FORMAT"),
            "pan_number": ("pan_valid", self.validate_pan, "INVALID_PAN_FORMAT"),
            "dob": ("dob_valid", self.validate_dob, "INVALID_DOB_FORMAT")
        }

        for key, (flag_key, validator, error_msg) in checks.items():
            if key in extracted_data:
                is_valid = validator(extracted_data[key])
                result[flag_key] = is_valid
                if not is_valid:
                    result["flags"].append(error_msg)

        # KYC Rule: ALL provided fields must be valid
        provided_checks = []

        if "aadhaar_number" in extracted_data:
            provided_checks.append(result["aadhaar_valid"])

        if "pan_number" in extracted_data:
            provided_checks.append(result["pan_valid"])

        if "dob" in extracted_data:
            provided_checks.append(result["dob_valid"])
        
        result["overall_status"] = "PASSED" if all(provided_checks) else "FAILED"
        return result


if __name__ == "__main__":
    agent = ValidationAgent()
    
    # Test cases
    cases = [
        {"aadhaar_number": "1234 5678 9012", "pan_number": "ABCDE1234F", "dob": "12/04/2002"},
        {"aadhaar_number": "1234", "pan_number": "INVALID", "dob": "12/04/2099"},
        {"pan_number": "ABCDE1234F"}  # Partial doc
    ]
    
    for i, data in enumerate(cases, 1):
        print(f"\n=== Test {i} ===")
        print(agent.validate_document(data))