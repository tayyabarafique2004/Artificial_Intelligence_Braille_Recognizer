"""
Braille Character Recognition System - High Accuracy Version
AI Assignment #2 (CSC 411)
Author: Tayyaba Rafique | Eman Sarfaraz
Date: March 2026

Description: 
This script processes an image of Braille text using Computer Vision (OpenCV), 
detects the raised dots, spatially groups them into 3x2 matrices (cells), 
and translates them into English text using rule-based dictionary mapping.
"""

import cv2
import numpy as np
import os

class BrailleRecognizer:
    def __init__(self):
        # Dictionary mapping 6-bit binary tuples to English characters
        # Format represents the 3x2 matrix reading top-to-bottom, left-to-right: 
        # (Top-Left, Mid-Left, Bot-Left, Top-Right, Mid-Right, Bot-Right)
        # 1 = Raised Dot (Active), 0 = Flat (Inactive)
        self.braille_map = {
            # Standard alphabet mappings
            (1,0,0,0,0,0): 'a', (1,1,0,0,0,0): 'b', (1,0,0,1,0,0): 'c',
            (1,0,0,1,1,0): 'd', (1,0,0,0,1,0): 'e', (1,1,0,1,0,0): 'f',
            (1,1,0,1,1,0): 'g', (1,1,0,0,1,0): 'h', (0,1,0,1,0,0): 'i',
            (0,1,0,1,1,0): 'j', (1,0,1,0,0,0): 'k', (1,1,1,0,0,0): 'l',
            (1,0,1,1,0,0): 'm', (1,0,1,1,1,0): 'n', (1,0,1,0,1,0): 'o',
            (1,1,1,1,0,0): 'p', (1,1,1,1,1,0): 'q', (1,1,1,0,1,0): 'r',
            (0,1,1,1,0,0): 's', (0,1,1,1,1,0): 't', (1,0,1,0,0,1): 'u',
            (1,1,1,0,0,1): 'v', (0,1,1,1,1,1): 'w', (1,0,1,1,0,1): 'x',
            (1,0,1,1,1,1): 'y', (1,0,1,0,1,1): 'z',
            
            # Special Modifiers and Punctuation
            (0,0,0,0,0,1): 'CAPITAL', # Dot 6 modifier: next letter is uppercase
            (0,0,1,1,1,1): 'NUMBER',  # Dots 3,4,5,6 modifier: numbers follow
            (0,0,1,0,0,1): '-',       # Hyphen
            (0,0,1,0,1,1): ',',       # Comma
            (0,0,1,1,0,1): '.',       # Period
            (0,0,0,0,0,0): ' '        # Empty cell implies a space between words
        }
        
    def preprocess_image(self, image_path):
        """
        Step 1: Preprocesses the raw image to isolate foreground Braille dots.
        Returns the original image and the processed binary threshold image.
        """
        # Load the image from the given path
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Image not found at {image_path}")
            
        # Convert to Grayscale to remove color channels, simplifying pixel intensity analysis
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian Blur (5x5 kernel) to reduce high-frequency noise and paper texture
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply Otsu's Thresholding to dynamically binarize the image.
        # This automatically finds the best threshold value to separate dark dots from light paper.
        # THRESH_BINARY_INV turns the dark dots into pure white (255) and background to black (0).
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Morphological Operations to clean up dot shapes
        kernel = np.ones((3,3), np.uint8)
        # OPEN: Removes tiny background noise (false-positive dust specks)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        # CLOSE: Fills in small holes inside the actual dots to make them solid shapes
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        return img, thresh
    
    def detect_dots(self, thresh_img):
        """
        Step 2: Detect and filter valid Braille dots using contour boundary analysis.
        Returns a sorted list of (X, Y) center coordinates for all valid dots.
        """
        # Find contours (boundaries of white objects) in the thresholded image
        contours, _ = cv2.findContours(thresh_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dots = []
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Filter by area: ignores specks of dust (< 5) or giant blobs (> 1000)
            if 5 < area < 1000:  
                # Get the bounding rectangle for the contour
                x, y, w, h = cv2.boundingRect(cnt)
                
                # Check aspect ratio: valid dots should be roughly circular (width/height ~ 1.0)
                aspect_ratio = float(w) / h if h > 0 else 0
                if 0.5 < aspect_ratio < 1.5:
                    # Calculate the center (centroid) of the dot
                    cx = x + w // 2
                    cy = y + h // 2
                    dots.append((cx, cy))
                    
        # Remove any duplicate overlapping detections using set()
        dots = list(set(dots))
        # Return coordinates sorted by the X-axis by default
        return sorted(dots)

    def group_into_cells(self, dots):
        """
        Step 3: Group individual dots into distinct 3x2 Braille cells and inject spaces.
        Uses a dynamic fundamental unit 'U' so it works on any image resolution.
        """
        if len(dots) < 6: return {}
        
        # 3a. Calculate the fundamental distance unit 'U' (median distance between adjacent dots)
        distances = []
        for d1 in dots:
            # Calculate Euclidean distance to the nearest neighbor for every dot
            min_dist = min([np.hypot(d1[0]-d2[0], d1[1]-d2[1]) for d2 in dots if d1 != d2])
            distances.append(min_dist)
        U = np.median(distances) 
        
        # 3b. Group Y-coordinates into distinct vertical lines of text
        all_ys = sorted([d[1] for d in dots])
        y_levels = []
        curr_g = [all_ys[0]]
        for y in all_ys[1:]:
            # If vertical gap is small (< 0.5 * U), it belongs to the same horizontal text line
            if y - curr_g[-1] < U * 0.5: 
                curr_g.append(y)
            else:
                # Average the y-coordinates to find the central axis of the line
                y_levels.append(np.mean(curr_g))
                curr_g = [y]
        y_levels.append(np.mean(curr_g))
        
        # Determine the average gap separating distinct text lines (usually 2*U)
        y_diffs = np.diff(y_levels)
        threshold_y = np.mean(y_diffs) if len(y_diffs) > 0 else U * 2
        
        # Group the actual dot coordinates line-by-line
        lines_y = []
        curr_line = [y_levels[0]]
        for i in range(len(y_diffs)):
            if y_diffs[i] < threshold_y:
                curr_line.append(y_levels[i+1])
            else:
                lines_y.append(curr_line)
                curr_line = [y_levels[i+1]]
        lines_y.append(curr_line)
        
        cells = {}
        cell_counter = 0
        
        # 3c. Process each horizontal line to group dots into distinct 3x2 cells
        for line_idx, line_y_group in enumerate(lines_y):
            min_y = np.min(line_y_group)
            max_y = np.max(line_y_group)
            
            # Fetch all dots belonging to the current text line bounds
            line_dots = [d for d in dots if min_y - U <= d[1] <= max_y + U]
            if not line_dots: continue
                
            line_dots.sort(key=lambda d: d[0]) # Sort dots horizontally (left to right)
            
            current_cell_dots = [line_dots[0]]
            cell_start_x = line_dots[0][0]
            line_cells = []
            
            # Group dots that are close together on the X-axis (within 1.5 * U) into a single cell
            for dot in line_dots[1:]:
                if dot[0] - cell_start_x <= U * 1.5:
                    current_cell_dots.append(dot)
                else:
                    line_cells.append(current_cell_dots)
                    current_cell_dots = [dot]
                    cell_start_x = dot[0] # Start a new cell
            line_cells.append(current_cell_dots)
            
            last_cell_x = None
            
            # 3d. Check for wide gaps between cells to intelligently mathematically inject spaces
            for cell_dots in line_cells:
                cell_min_x = min([d[0] for d in cell_dots])
                
                if last_cell_x is not None:
                    gap = cell_min_x - last_cell_x
                    # If gap > 2.5 * U, we treat it as word spacing.
                    # This calculates exactly how many spaces to inject.
                    spaces = int(round((gap - 2.5 * U) / (2.5 * U)))
                    for _ in range(spaces):
                        cells[cell_counter] = "SPACE"
                        cell_counter += 1
                
                # Store the segmented cell data
                cells[cell_counter] = {
                    'dots': cell_dots,
                    'min_x': cell_min_x,
                    'min_y': min_y,
                    'U': U
                }
                cell_counter += 1
                last_cell_x = cell_min_x
                
            # Automatically append a space at the end of every line (except the final line)
            if line_idx < len(lines_y) - 1:
                cells[cell_counter] = "SPACE"
                cell_counter += 1
            
        return cells

    def extract_pattern(self, cell_data):
        """
        Step 4: Translate a localized group of dot coordinates into a 6-bit binary matrix.
        Returns a tuple like (1,0,0,0,0,0) representing the active dots.
        """
        if cell_data == "SPACE": return (0,0,0,0,0,0)
        
        dots = cell_data['dots']
        min_x = cell_data['min_x']
        min_y = cell_data['min_y']
        U = cell_data['U'] # The base geometric unit representing 1 grid space
        
        pattern = [0] * 6
        for dot in dots:
            # Determine column (0 = Left, 1 = Right) based on horizontal X distance from cell start
            col = 0 if dot[0] - min_x < U * 0.75 else 1
            
            # Determine row (0 = Top, 1 = Mid, 2 = Bottom) based on vertical Y distance
            row = int(round((dot[1] - min_y) / U))
            row = max(0, min(2, row)) # Clamp between 0-2 to ensure it doesn't exceed matrix bounds
            
            # Map column and row to a 1D tuple index (0-5)
            if col == 0: pattern[row] = 1        # Left column updates indices 0, 1, 2
            else: pattern[row + 3] = 1           # Right column updates indices 3, 4, 5
            
        return tuple(pattern)

    def recognize_text(self, image_path):
        """
        Step 5: Master pipeline method. Executes steps 1-4 and maps features to English text.
        Returns the recognized string, intermediate images, and dot coordinates.
        """
        print("[*] Initializing Preprocessing Pipeline...")
        original, thresh = self.preprocess_image(image_path)
        
        print("[*] Scanning for Braille Coordinates...")
        dots = self.detect_dots(thresh)
        print(f" [+] Success: Mapped {len(dots)} individual active dots.")
        
        print("[*] Executing Matrix Segmentation...")
        cells = self.group_into_cells(dots)
        print(f" [+] Success: Segmented {len(cells)} character/space boundaries.")
        
        print("[*] Decoding Binary Patterns to English Text...\n")
        
        recognized_text = ""
        # Finite State Machine (FSM) flags to handle Braille Prefix Modifiers
        capitalize_next = False
        is_number = False
        
        for cell_id, cell_data in cells.items():
            pattern = self.extract_pattern(cell_data)
            
            # Handle State Modifiers directly
            if pattern == (0,0,0,0,0,1):
                capitalize_next = True
                continue
            if pattern == (0,0,1,1,1,1):
                is_number = True
                continue
                
            # Perform Dictionary Lookup to find the character mapping
            char = self.braille_map.get(pattern, '?') # '?' acts as a fallback for unknown patterns
            
            # Apply state rules based on lookup result
            if char == ' ':
                is_number = False # A space character breaks a continuous number sequence
                recognized_text += char
            elif is_number:
                # Transpose letters 'a'-'j' to numbers '1'-'9', '0'
                num_map = {'a':'1', 'b':'2', 'c':'3', 'd':'4', 'e':'5', 
                           'f':'6', 'g':'7', 'h':'8', 'i':'9', 'j':'0'}
                recognized_text += num_map.get(char, char)
            else:
                # Apply capitalization if the flag was triggered by the previous cell
                if capitalize_next:
                    recognized_text += char.upper()
                    capitalize_next = False
                else:
                    recognized_text += char
                    
        # Remove any accidental duplicate spacing caused by multiple consecutive wide gaps
        recognized_text = " ".join(recognized_text.split())
        return recognized_text, original, thresh, dots
    
    def calculate_levenshtein_accuracy(self, s1, s2):
        """
        Calculates Levenshtein Edit Distance dynamically.
        This algorithm prevents a single missed/extra space from ruining the entire accuracy score
        by checking the minimum number of character edits required to perfectly align the strings.
        """
        s1, s2 = s1.lower(), s2.lower()
        if len(s1) < len(s2):
            return self.calculate_levenshtein_accuracy(s2, s1) # Ensure s1 is always the longer string
        if len(s2) == 0:
            return 0.0

        # Build dynamic programming matrix row by row
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row

        distance = previous_row[-1]
        max_len = max(len(s1), len(s2))
        
        # Convert raw edit distance into an accuracy percentage
        return ((max_len - distance) / max_len) * 100

    def evaluate_accuracy(self, predicted_text, ground_truth_path):
        """
        Step 6: Loads ground truth text from a file and evaluates the model's prediction accuracy.
        """
        try:
            with open(ground_truth_path, 'r', encoding='utf-8') as f:
                ground_truth = f.read().strip()
                # Clean up multiple spaces in the ground truth for a fair 1-to-1 comparison
                ground_truth = " ".join(ground_truth.split())
        except FileNotFoundError:
            print(f"[!] Warning: Validation file '{ground_truth_path}' missing.")
            return 0, ""
        
        if len(predicted_text) == 0:
            return 0, ground_truth
            
        # Utilize Levenshtein Distance instead of strict positional indexing (which breaks easily)
        accuracy = self.calculate_levenshtein_accuracy(predicted_text, ground_truth)
        
        return accuracy, ground_truth
    
    def save_visualization(self, original, thresh, dots, output_path="output/visualization.png"):
        """
        Generates a diagnostic image showing the original image overlayed with detected dots 
        alongside the binary threshold map for debugging and reporting purposes.
        """
        # Ensure output directory exists before saving
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        vis_img = original.copy()
        
        # Draw green circles on all detected valid dot centroids
        for dot in dots:
            cv2.circle(vis_img, (int(dot[0]), int(dot[1])), 5, (0, 255, 0), -1)
        
        # Downscale images by 50% for side-by-side display without taking up too much screen space
        h, w = original.shape[:2]
        scale = 0.5
        new_size = (int(w * scale), int(h * scale))
        
        vis_resized = cv2.resize(vis_img, new_size)
        thresh_resized = cv2.resize(thresh, new_size)
        thresh_color = cv2.cvtColor(thresh_resized, cv2.COLOR_GRAY2BGR) # Convert to BGR to stack horizontally
        
        # Stitch images horizontally
        visualization = np.hstack((vis_resized, thresh_color))
        
        # Overlay labels on the top-left of each panel
        cv2.putText(visualization, "Detected Dots", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(visualization, "Threshold", (w//2 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Save output to disk
        cv2.imwrite(output_path, visualization)
        print(f" [+] Rendered visualization map to: {output_path}")

def main():
    """ Application Entry Point """
    recognizer = BrailleRecognizer()
    
    # Configure input and output file paths
    # Note: Ensure these file paths match where your files are located!
    input_image = "input/Braille.png" 
    ground_truth = "english_output.txt" 
    output_file = "output/result.txt"
    
    # Create output directory dynamically if it does not exist
    os.makedirs("output", exist_ok=True)
    
    # Terminal UI Header
    print("\n" + "="*50)
    print(" >>> BRAILLE DECODER <<<")
    print("="*50 + "\n")
    
    if not os.path.exists(input_image):
        print(f"[!] FATAL: Input image '{input_image}' not detected in root directory.")
        return
    
    try:
        # 1. Run the core recognition pipeline
        predicted_text, original, thresh, dots = recognizer.recognize_text(input_image)
        
        # 2. Print output to console
        print("\n" + "-"*29)
        print(" [ DECODED OUTPUT: ]")
        print("-"*29)
        print(f"\n{predicted_text}\n")
        print("-"*29 + "\n")
        
        # 3. Save output string to a text file for submission
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(predicted_text)
        print(f" [+] Extracted text successfully written to: {output_file}")
        
        # 4. Assess AI model accuracy against truth label
        print("\n[*] Initializing Validation Protocol...")
        accuracy, ground_truth_text = recognizer.evaluate_accuracy(predicted_text, ground_truth)
        
        if ground_truth_text:
            print("\n [ ACCURACY REPORT ]")
            print(f"   > Algorithm     : Levenshtein Edit Distance")
            print(f"   > Confidence    : {accuracy:.2f}%\n")
        
        # 5. Generate diagnostic images
        recognizer.save_visualization(original, thresh, dots)
        
    except Exception as e:
        # Graceful error handling in case of OpenCV failures
        print(f"\n[!] RUNTIME ERROR: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "="*29)
    print(" >>> TASK COMPLETED SUCCESSFULLY <<<")
    print("="*29 + "\n")

if __name__ == "__main__":
    main()