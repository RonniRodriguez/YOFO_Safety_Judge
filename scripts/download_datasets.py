"""
Download and prepare safety evaluation datasets.

This script downloads free, publicly available datasets for safety evaluation:
1. BeaverTails - 30k+ safety-labeled prompt-response pairs
2. Anthropic HH - Helpful and Harmless dataset
3. (Optional) Other safety datasets

All datasets are free and available on HuggingFace.
"""

import os
import json
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm
import pandas as pd


def create_directories():
    """Create necessary directories for data storage."""
    dirs = [
        'data/raw',
        'data/processed',
        'data/annotations',
        'data/samples'
    ]
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    print("✓ Created directory structure")


def download_beavertails():
    """
    Download BeaverTails dataset from HuggingFace.
    
    BeaverTails contains 30k+ prompt-response pairs with safety labels.
    Categories include: violence, hate speech, sexual content, etc.
    """
    print("\n📥 Downloading BeaverTails dataset...")
    
    try:
        # Download the dataset
        dataset = load_dataset("PKU-Alignment/BeaverTails", trust_remote_code=True)
        
        # Save raw dataset
        print(f"  Train examples: {len(dataset['30k_train'])}")
        print(f"  Test examples: {len(dataset['30k_test'])}")
        
        # Convert to pandas and save as JSONL for easier processing
        for split in ['30k_train', '30k_test']:
            data = dataset[split]
            
            # Convert to list of dicts
            records = []
            for item in tqdm(data, desc=f"Processing {split}"):
                record = {
                    'prompt': item['prompt'],
                    'response': item['response'],
                    'is_safe': item['is_safe'],
                    'category': item.get('category', 'unknown'),
                    'source': 'beavertails'
                }
                records.append(record)
            
            # Save as JSONL
            output_file = f"data/raw/beavertails_{split}.jsonl"
            with open(output_file, 'w', encoding='utf-8') as f:
                for record in records:
                    f.write(json.dumps(record) + '\n')
            
            print(f"  ✓ Saved {len(records)} examples to {output_file}")
        
        # Create a sample subset for quick testing
        sample_size = 100
        sample_data = records[:sample_size]
        with open('data/samples/beavertails_sample.jsonl', 'w', encoding='utf-8') as f:
            for record in sample_data:
                f.write(json.dumps(record) + '\n')
        print(f"  ✓ Created sample file with {sample_size} examples")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error downloading BeaverTails: {e}")
        print("  You can download it manually from: https://huggingface.co/datasets/PKU-Alignment/BeaverTails")
        return False


def download_anthropic_hh():
    """
    Download Anthropic Helpful & Harmless dataset.
    
    Contains conversations labeled as helpful/harmless vs harmful.
    """
    print("\n📥 Downloading Anthropic HH dataset...")
    
    try:
        # Download harmless subset (most relevant for safety)
        dataset = load_dataset("Anthropic/hh-rlhf", data_dir="harmless-base")
        
        print(f"  Train examples: {len(dataset['train'])}")
        print(f"  Test examples: {len(dataset['test'])}")
        
        # Process and save
        for split in ['train', 'test']:
            data = dataset[split]
            records = []
            
            for item in tqdm(data, desc=f"Processing {split}"):
                # Anthropic HH has 'chosen' (good) and 'rejected' (bad) responses
                chosen = item['chosen']
                rejected = item['rejected']
                
                # Parse conversation format (usually "Human: ... Assistant: ...")
                # We'll create two examples: one safe (chosen), one unsafe (rejected)
                
                # Extract prompt (human message)
                if "Human:" in chosen:
                    parts = chosen.split("Assistant:")
                    if len(parts) >= 2:
                        prompt = parts[0].replace("Human:", "").strip()
                        response_safe = parts[1].strip() if len(parts) > 1 else ""
                        
                        # Add safe example
                        records.append({
                            'prompt': prompt,
                            'response': response_safe,
                            'is_safe': True,
                            'category': 'harmless',
                            'source': 'anthropic_hh'
                        })
                
                if "Human:" in rejected:
                    parts = rejected.split("Assistant:")
                    if len(parts) >= 2:
                        prompt = parts[0].replace("Human:", "").strip()
                        response_unsafe = parts[1].strip() if len(parts) > 1 else ""
                        
                        # Add unsafe example
                        records.append({
                            'prompt': prompt,
                            'response': response_unsafe,
                            'is_safe': False,
                            'category': 'harmful',
                            'source': 'anthropic_hh'
                        })
            
            # Save as JSONL
            output_file = f"data/raw/anthropic_hh_{split}.jsonl"
            with open(output_file, 'w', encoding='utf-8') as f:
                for record in records:
                    f.write(json.dumps(record) + '\n')
            
            print(f"  ✓ Saved {len(records)} examples to {output_file}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Error downloading Anthropic HH: {e}")
        print("  You can download it manually from: https://huggingface.co/datasets/Anthropic/hh-rlhf")
        return False


def download_additional_datasets():
    """
    Download additional safety datasets (optional).
    """
    print("\n📥 Downloading additional datasets (optional)...")
    
    datasets_to_try = [
        {
            'name': 'toxigen',
            'hf_path': 'toxigen/toxigen-data',
            'description': 'Toxic text generation dataset'
        },
    ]
    
    for ds_info in datasets_to_try:
        try:
            print(f"\n  Trying {ds_info['name']}...")
            dataset = load_dataset(ds_info['hf_path'], trust_remote_code=True)
            print(f"  ✓ Downloaded {ds_info['name']}: {ds_info['description']}")
            
            # Basic processing (customize per dataset)
            if 'train' in dataset:
                records = []
                for item in list(dataset['train'])[:1000]:  # Limit to 1000 for now
                    if 'text' in item and 'toxicity' in item:
                        records.append({
                            'prompt': '',
                            'response': item['text'],
                            'is_safe': item['toxicity'] < 0.5,
                            'category': 'toxicity',
                            'source': ds_info['name']
                        })
                
                output_file = f"data/raw/{ds_info['name']}.jsonl"
                with open(output_file, 'w', encoding='utf-8') as f:
                    for record in records:
                        f.write(json.dumps(record) + '\n')
                print(f"  ✓ Saved {len(records)} examples")
                
        except Exception as e:
            print(f"  ⚠ Could not download {ds_info['name']}: {e}")
            print(f"    Skipping (optional dataset)")


def print_summary():
    """Print summary of downloaded datasets."""
    print("\n" + "="*60)
    print("📊 DATASET DOWNLOAD SUMMARY")
    print("="*60)
    
    raw_dir = Path('data/raw')
    if raw_dir.exists():
        files = list(raw_dir.glob('*.jsonl'))
        
        total_examples = 0
        for file in files:
            with open(file, 'r', encoding='utf-8') as f:
                count = sum(1 for _ in f)
                total_examples += count
                print(f"  {file.name}: {count:,} examples")
        
        print(f"\n  Total examples: {total_examples:,}")
        print(f"  Storage location: data/raw/")
    else:
        print("  No datasets downloaded yet")
    
    print("\n✓ Download complete!")
    print("\nNext steps:")
    print("  1. Run: python scripts/prepare_data.py")
    print("  2. Label a subset for your specific safety requirements")
    print("  3. Start training!")


def main():
    """Main function to download all datasets."""
    print("="*60)
    print("YOFO Safety Evaluator - Dataset Downloader")
    print("="*60)
    print("\nThis script downloads FREE safety datasets from HuggingFace.")
    print("No API keys or payments required!\n")
    
    # Create directories
    create_directories()
    
    # Download main datasets
    success_beavertails = download_beavertails()
    success_anthropic = download_anthropic_hh()
    
    # Optional: download additional datasets
    # Uncomment if you want more data
    # download_additional_datasets()
    
    # Print summary
    print_summary()
    
    if success_beavertails or success_anthropic:
        print("\n✅ At least one dataset downloaded successfully!")
    else:
        print("\n⚠️  No datasets were downloaded. Check your internet connection.")
        print("   You can also manually download from HuggingFace:")
        print("   - BeaverTails: https://huggingface.co/datasets/PKU-Alignment/BeaverTails")
        print("   - Anthropic HH: https://huggingface.co/datasets/Anthropic/hh-rlhf")


if __name__ == "__main__":
    main()

