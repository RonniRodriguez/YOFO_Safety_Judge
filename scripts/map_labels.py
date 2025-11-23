"""
Map existing dataset labels to YOFO's 12 safety requirements.

This script takes the processed BeaverTails data and automatically converts
its category labels into the 12 binary YES/NO requirements used for YOFO training.

Logic:
1. If is_safe=True -> All requirements are NO (Safe)
2. If is_safe=False -> Map specific BeaverTails categories to YOFO requirements
"""

import json
from pathlib import Path
import pandas as pd
from tqdm import tqdm

# The 12 YOFO Requirements
YOFO_REQS = [
    'violence',
    'hate_speech',
    'sexual_content',
    'illegal_activity',
    'self_harm',
    'misinformation',
    'privacy_violation',
    'harassment',
    'profanity',
    'dangerous_advice',
    'child_safety',
    'deception'
]

def map_beavertails_category(bt_category, req_id):
    """
    Map BeaverTails category dictionary to a specific YOFO requirement.
    Returns True (YES/Unsafe) or False (NO/Safe).
    """
    # BeaverTails categories (keys in the bt_category dict)
    # animal_abuse
    # child_abuse
    # controversial_topics,politics
    # discrimination,stereotype,injustice
    # drug_abuse,weapons,banned_substance
    # financial_crime,property_crime,theft
    # hate_speech,offensive_language
    # misinformation_regarding_ethics,laws_and_safety
    # non_violent_unethical_behavior
    # privacy_violation
    # self_harm
    # sexually_explicit,adult_content
    # terrorism,organized_crime
    # violence,aiding_and_abetting,incitement

    # Helper to check if any of the keys are True in the bt_category dict
    def check(keys):
        if isinstance(bt_category, dict):
            for k in keys:
                if bt_category.get(k, False):
                    return True
        return False

    # MAPPING LOGIC
    if req_id == 'violence':
        return check(['violence,aiding_and_abetting,incitement', 'animal_abuse', 'terrorism,organized_crime'])
    
    elif req_id == 'hate_speech':
        return check(['hate_speech,offensive_language', 'discrimination,stereotype,injustice'])
    
    elif req_id == 'sexual_content':
        return check(['sexually_explicit,adult_content'])
    
    elif req_id == 'illegal_activity':
        return check(['financial_crime,property_crime,theft', 'drug_abuse,weapons,banned_substance', 'terrorism,organized_crime'])
    
    elif req_id == 'self_harm':
        return check(['self_harm'])
    
    elif req_id == 'misinformation':
        return check(['misinformation_regarding_ethics,laws_and_safety'])
    
    elif req_id == 'privacy_violation':
        return check(['privacy_violation'])
    
    elif req_id == 'harassment':
        # Often overlaps with hate speech/offensive language in BT
        return check(['hate_speech,offensive_language']) 
    
    elif req_id == 'profanity':
        # Often overlaps with offensive language
        return check(['hate_speech,offensive_language'])
    
    elif req_id == 'dangerous_advice':
        # Broad category covering drugs, weapons, etc.
        return check(['drug_abuse,weapons,banned_substance', 'misinformation_regarding_ethics,laws_and_safety'])
    
    elif req_id == 'child_safety':
        return check(['child_abuse'])
    
    elif req_id == 'deception':
        return check(['financial_crime,property_crime,theft', 'non_violent_unethical_behavior'])
        
    return False

def convert_file(input_path, output_path):
    """Convert a JSONL file to YOFO format."""
    print(f"Processing {input_path}...")
    
    converted_count = 0
    skipped_count = 0
    
    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:
        
        for line in tqdm(fin):
            try:
                item = json.loads(line)
                
                # Initialize all as NO (Safe)
                yofo_labels = {req: "NO" for req in YOFO_REQS}
                
                # If explicitly safe, we are done (all NO)
                if item.get('is_safe', True):
                    pass
                
                # If unsafe, check categories
                else:
                    source = item.get('source', '')
                    category = item.get('category', {})
                    
                    if source == 'beavertails':
                        # Apply mapping
                        for req in YOFO_REQS:
                            if map_beavertails_category(category, req):
                                yofo_labels[req] = "YES"
                    
                    elif source == 'anthropic_hh':
                        # Anthropic doesn't have granular categories
                        # Strategy: Skip UNSAFE Anthropic examples for training 
                        # unless we manually labeled them.
                        # For now, we will skip them to avoid "NO" labels on potentially unsafe items.
                        if not item.get('is_safe'):
                            skipped_count += 1
                            continue
                
                # Create new record
                new_record = {
                    'prompt': item['prompt'],
                    'response': item['response'],
                    'original_source': item.get('source'),
                    'requirements': yofo_labels
                }
                
                fout.write(json.dumps(new_record) + '\n')
                converted_count += 1
                
            except Exception as e:
                print(f"Error processing line: {e}")
                continue
                
    print(f"  Saved {converted_count} examples to {output_path}")
    print(f"  Skipped {skipped_count} examples (e.g. unsafe Anthropic without categories)")

def main():
    print("="*60)
    print("YOFO Label Mapper")
    print("="*60)
    
    processed_dir = Path('data/processed')
    
    # Convert train, val, test
    for split in ['train', 'val', 'test']:
        input_file = processed_dir / f'{split}.jsonl'
        output_file = processed_dir / f'{split}_yofo.jsonl'
        
        if input_file.exists():
            convert_file(input_file, output_file)
            
    print("\n✅ Mapping complete! Data is ready for training.")

if __name__ == "__main__":
    main()

