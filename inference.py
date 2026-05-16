import pandas as pd
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import os
from pathlib import Path


def load_openai_api_key():
    env_candidates = [Path.cwd() / ".env", *[parent / ".env" for parent in Path(__file__).resolve().parents]]
    seen = set()
    for env_path in env_candidates:
        if env_path in seen or not env_path.exists():
            continue
        seen.add(env_path)
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "OPENAI_API_KEY":
                return value.strip().strip("\"'")
    return None

# --- 1. CONFIGURATION ---
api_key = os.getenv("OPENAI_API_KEY") or load_openai_api_key()
if not api_key:
    raise ValueError("OpenAI API key not found. Add OPENAI_API_KEY to .env.")

client = OpenAI(api_key=api_key)

FINETUNED_MODEL_NAME = "ft:gpt-4.1-mini-YYYY-MM-DD:your-org::YOUR_MODEL_ID"  # replace with your fine-tuned model ID
INPUT_CSV_FILE = 'input.csv' # <-- Ensure this matches your filename
OUTPUT_CSV_FILE = 'inference-results-reebok.csv'
MAX_WORKERS = 50

# --- 2. SCRIPT LOGIC ---

def normalize_column_names(df):
    """
    Standardizes column names to lowercase and underscores for easier matching.
    Example: "Potential Dupe " -> "potential_dupe"
    """
    df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]
    return df

def get_prediction(row):
    # We look for normalized keys now (lowercase, underscores)
    # This handles "Keyword", "keyword", "potential dupe", "potential_dupe" etc.
    keyword1 = row.get('keyword') 
    keyword2 = row.get('potential_dupe')
    
    # Debug print if missing (only prints once per issue to avoid spam)
    if not keyword1 or not keyword2:
        return {'keyword': keyword1, 'potential_dupe': keyword2, 'predicted_score': 'error_missing_data'}

    system_prompt = (
        "You are an expert in fashion retail SEO and taxonomy. "
        "Determine if the two keywords have the same user search intent and should lead to the same category landing page. "
        "Respond with '1' if they are synonyms or interchangeable. "
        "Respond with '0' if they are distinct products or categories."
    )
    user_prompt = f"Keyword 1: '{keyword1}', Keyword 2: '{keyword2}'"

    try:
        resp = client.chat.completions.create(
            model=FINETUNED_MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=1,
            temperature=0
        )
        prediction = resp.choices[0].message.content.strip()
        return {'keyword': keyword1, 'potential_dupe': keyword2, 'predicted_score': prediction}
    except Exception as e:
        print(f"Error processing '{keyword1}': {e}")
        return {'keyword': keyword1, 'potential_dupe': keyword2, 'predicted_score': 'error_api'}

def main():
    print(f"--- Starting Inference Script using model: {FINETUNED_MODEL_NAME} ---")
    
    if not os.path.exists(INPUT_CSV_FILE):
        print(f"Error: Input file '{INPUT_CSV_FILE}' not found.")
        return

    try:
        # 1. Load Data
        original_df = pd.read_csv(INPUT_CSV_FILE, encoding='utf-8-sig')
        print(f"Original Columns: {list(original_df.columns)}")

        # 2. Normalize Columns (Make a copy to avoid messing up output)
        working_df = original_df.copy()
        working_df = normalize_column_names(working_df)
        
        # 3. Verify we have what we need
        if 'keyword' not in working_df.columns or 'potential_dupe' not in working_df.columns:
            print(f"ERROR: Could not find required columns even after normalization.")
            print(f"Normalized Columns found: {list(working_df.columns)}")
            print("Please rename your CSV columns to include 'keyword' and 'potential dupe'.")
            return

        tasks = working_df.to_dict('records')
        total_rows = len(tasks)
        print(f"Found {total_rows} rows to process.")
        
    except Exception as e:
        print(f"Error reading input file: {e}")
        return

    unordered_results = []
    start_time = time.time()
    
    # Run Inference
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(get_prediction, row) for row in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            unordered_results.append(future.result())
            # Simple progress bar
            if i % 10 == 0 or i == total_rows:
                print(f"Progress: {i}/{total_rows}", end='\r')
            
    end_time = time.time()
    print(f"\nCompleted all {total_rows} predictions in {end_time - start_time:.2f} seconds.")

    # 4. Merge Logic
    results_df = pd.DataFrame(unordered_results)
    
    # We add the result column back to the *Original* dataframe by index to be safe, 
    # since we modified the keys in the working_df.
    # Assuming order wasn't shuffled by to_dict (it isn't), but results are unordered.
    
    # Safer merge:
    # results_df has normalized keys. working_df has normalized keys. 
    # We merge results_df into working_df, then take that column and put it on original_df.
    
    final_working = pd.merge(working_df, results_df, on=['keyword', 'potential_dupe'], how='left')
    
    # Add the score back to the original dataframe (preserving original headers)
    original_df['predicted_score'] = final_working['predicted_score']

    original_df.to_csv(OUTPUT_CSV_FILE, index=False)
    print(f"Predictions saved to '{OUTPUT_CSV_FILE}'")

if __name__ == "__main__":
    main()
