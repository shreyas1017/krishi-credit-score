# app/utils.py
import re

def parse_dms_to_dd(coord_str: str) -> float:
    """
    Parses a Degrees, Minutes, Seconds (DMS) coordinate string
    (e.g., '12° 45\' 55.69" N') into Decimal Degrees (DD).
    """
    try:
        # Check if it's already a float
        return float(coord_str)
    except (ValueError, TypeError):
        # It's a string, so we parse it
        parts = re.findall(r'(\d+\.?\d*|\w)', str(coord_str))

        if not parts:
            raise ValueError("Invalid coordinate format")

        degrees = float(parts[0]) if len(parts) > 0 else 0
        minutes = float(parts[1]) if len(parts) > 1 else 0
        seconds = float(parts[2]) if len(parts) > 2 else 0
        direction = parts[-1].upper() if parts[-1].isalpha() else ''

        dd = degrees + minutes / 60 + seconds / 3600

        if direction in ['S', 'W']:
            dd *= -1

        return dd