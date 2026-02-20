import os
import json
import argparse
import requests
from PIL import Image
from tqdm import tqdm


DEFAULT_API_URL = os.environ.get("WEBSTRUCT_API_URL", "http://localhost:8000/WebStruct")
DEFAULT_INPUT_DIR = os.environ.get("WEBSTRUCT_INPUT_DIR", "data/images")
DEFAULT_OUTPUT_DIR = os.environ.get("WEBSTRUCT_OUTPUT_DIR", "data/pred")
DEFAULT_TIMEOUT = int(os.environ.get("WEBSTRUCT_TIMEOUT", "10"))

def convert_to_labelme(api_response, image_path):
    """Convert API response to labelme format"""
    # Get image dimensions
    with Image.open(image_path) as img:
        width, height = img.size
    
    shapes = []
    for box in api_response.get("Data", []):
        x1, y1, x2, y2, label = box
        shapes.append({
            "label": label,
            "points": [[x1, y1], [x2, y2]],
            "group_id": None,
            "description": "",
            "shape_type": "rectangle",
            "flags": {},
            "mask": None
        })
    
    return {
        "version": "5.6.0a0",
        "flags": {},
        "imagePath": os.path.basename(image_path),
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
        "shapes": shapes
    }

def process_image(image_path, api_url, output_dir, timeout):
    """Process single image through API and save result"""
    # Verify image file
    try:
        with Image.open(image_path) as img:
            img.verify()
    except Exception as e:
        print(f"Invalid image file {image_path}: {str(e)}")
        return False

    # Make API request
    try:
        with open(image_path, 'rb') as img_file:
            response = requests.post(api_url, files={"Img": img_file}, timeout=timeout)
            response.raise_for_status()
            api_data = response.json()
    except requests.exceptions.RequestException as e:
        print(f"Network error processing {image_path}: {str(e)}")
        return False
    except Exception as e:
        print(f"Error calling API for {image_path}: {str(e)}")
        return False

    # Check API response
    if not api_data.get("Result", False):
        print(f"API error for {image_path}: {api_data.get('ErrInfo', 'Unknown error')}")
        with open("api_error_log.txt", "a") as log_file:
            log_file.write(f"{image_path} API response: {json.dumps(api_data)}\n")
        return False

    # Process successful response
    try:
        labelme_data = convert_to_labelme(api_data, image_path)
        os.makedirs(output_dir, exist_ok=True)
        json_path = os.path.join(
            output_dir,
            os.path.splitext(os.path.basename(image_path))[0] + ".json"
        )
        with open(json_path, 'w') as f:
            json.dump(labelme_data, f, indent=2)
        return True
    except Exception as e:
        print(f"Error saving result for {image_path}: {str(e)}")
        return False

            
    except requests.exceptions.RequestException as e:
        print(f"Network error processing {image_path}: {str(e)}")
        return False
    except Exception as e:
        print(f"Unexpected error processing {image_path}: {str(e)}")
        return False

def main():
    """Main processing function"""
    parser = argparse.ArgumentParser(description="Batch call a detection API and save LabelMe JSON.")
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help="Model API URL")
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR, help="Directory with input images")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory to save JSON outputs")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT, help="HTTP timeout in seconds")
    parser.add_argument("--ext", default=".jpg", help="Image file extension filter (e.g. .jpg)")
    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory {args.input_dir} does not exist")
        return

    processed = 0
    errors = 0

    for filename in tqdm(os.listdir(args.input_dir)):
        if filename.lower().endswith(args.ext.lower()):
            image_path = os.path.join(args.input_dir, filename)
            if process_image(image_path, args.api_url, args.output_dir, args.timeout):
                processed += 1
            else:
                errors += 1

    print(f"Processing complete. Success: {processed}, Errors: {errors}")

if __name__ == "__main__":
    main()
