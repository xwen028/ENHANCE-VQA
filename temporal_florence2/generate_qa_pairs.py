#!/usr/bin/env python3
"""
Generate Temporal Q&A Pairs for Duke Dataset
Creates 4 temporal questions per video (540 total for 132 videos + 12 static)

Temporal Questions (Dynamic, require video-level analysis):
1. Vocal cord movement assessment
2. Glottic closure dynamics
3. Laryngomalacia dynamics  
4. Secretion pooling/clearing

Usage:
    python generate_qa_pairs.py \
        --metadata_csv /path/to/duke_labels_full.csv \
        --output_json /path/to/temporal_qa_pairs.json
"""

import pandas as pd
import json
import argparse
from pathlib import Path
from typing import List, Dict


# Temporal question templates (4 types)
TEMPORAL_QUESTIONS = {
    'vocal_cord_movement': {
        'question': "Is vocal cord movement normal?",
        'attribute': 'vocal_fold_immobile',
        'answer_map': {
            0: "Yes, normal movement",
            1: "No, vocal fold is immobile"
        },
        'answer_short': {
            0: "normal movement",
            1: "immobile"
        }
    },
    'glottic_closure': {
        'question': "Do vocal cords close completely during phonation?",
        'attribute': 'glottic_insufficiency',
        'answer_map': {
            0: "Yes, complete closure",
            1: "No, incomplete closure"
        },
        'answer_short': {
            0: "complete closure",
            1: "incomplete closure"
        }
    },
    'laryngomalacia': {
        'question': "Is there supraglottic collapse during inspiration?",
        'attribute': 'laryngomalacia',
        'answer_map': {
            0: "No",
            1: "Yes"
        },
        'answer_short': {
            0: "no collapse",
            1: "supraglottic collapse present"
        }
    },
    'secretions': {
        'question': "Are secretions pooling or clearing?",
        'attribute': 'secretions',
        'answer_map': {
            0: "Clearing",
            1: "Pooling"
        },
        'answer_short': {
            0: "clearing",
            1: "pooling"
        }
    }
}


def generate_temporal_qa_for_video(row: pd.Series) -> List[Dict]:
    """
    Generate 4 temporal Q&A pairs for a single video.
    
    Args:
        row: DataFrame row containing video metadata and binary attributes
    
    Returns:
        List of Q&A dictionaries
    """
    video_id = Path(row['File Name']).stem
    qa_pairs = []
    
    for q_type, q_info in TEMPORAL_QUESTIONS.items():
        attribute = q_info['attribute']
        attribute_value = int(row[attribute])
        
        qa_pair = {
            'video_id': video_id,
            'question_type': 'temporal',
            'temporal_category': q_type,
            'question': q_info['question'],
            'answer': q_info['answer_map'][attribute_value],
            'answer_short': q_info['answer_short'][attribute_value],
            'ground_truth_attribute': attribute,
            'ground_truth_value': attribute_value,
            'metadata': {
                'grade': row['Grade'],
                'label': int(row['Label']),
                'disorder': row['Disorder'],
                'remarks': row['Remarks']
            }
        }
        
        qa_pairs.append(qa_pair)
    
    return qa_pairs


def generate_static_qa_for_video(row: pd.Series) -> List[Dict]:
    """
    Generate static (single-frame) Q&A pairs for a video.
    These are for comparison with temporal questions.
    
    Args:
        row: DataFrame row containing video metadata
    
    Returns:
        List of Q&A dictionaries
    """
    video_id = Path(row['File Name']).stem
    qa_pairs = []
    
    # Binary presence questions (can be answered from any frame)
    static_questions = [
        {
            'attribute': 'blood',
            'question': 'Is there evidence of blood?',
            'positive': 'Yes',
            'negative': 'No'
        },
        {
            'attribute': 'vocal_granulomas',
            'question': 'Is there evidence of vocal granulomas?',
            'positive': 'Yes',
            'negative': 'No'
        },
        {
            'attribute': 'subglottic_mass',
            'question': 'Is there a subglottic mass present?',
            'positive': 'Yes',
            'negative': 'No'
        }
    ]
    
    for sq in static_questions:
        attribute_value = int(row[sq['attribute']])
        
        qa_pair = {
            'video_id': video_id,
            'question_type': 'static',
            'temporal_category': None,
            'question': sq['question'],
            'answer': sq['positive'] if attribute_value == 1 else sq['negative'],
            'answer_short': 'yes' if attribute_value == 1 else 'no',
            'ground_truth_attribute': sq['attribute'],
            'ground_truth_value': attribute_value,
            'metadata': {
                'grade': row['Grade'],
                'label': int(row['Label']),
                'disorder': row['Disorder'],
                'remarks': row['Remarks']
            }
        }
        
        qa_pairs.append(qa_pair)
    
    return qa_pairs


def generate_all_qa_pairs(metadata_csv: str, include_static: bool = False) -> Dict:
    """
    Generate all Q&A pairs for the Duke dataset.
    
    Args:
        metadata_csv: Path to duke_labels_full.csv
        include_static: Whether to include static Q&A pairs
    
    Returns:
        Dictionary containing all Q&A pairs and statistics
    """
    # Load metadata
    df = pd.read_csv(metadata_csv)
    
    print(f"Loaded metadata for {len(df)} videos")
    
    # Generate Q&A pairs
    all_qa_pairs = []
    
    for idx, row in df.iterrows():
        # Temporal questions (always included)
        temporal_qa = generate_temporal_qa_for_video(row)
        all_qa_pairs.extend(temporal_qa)
        
        # Static questions (optional)
        if include_static:
            static_qa = generate_static_qa_for_video(row)
            all_qa_pairs.extend(static_qa)
    
    # Calculate statistics
    temporal_count = sum(1 for qa in all_qa_pairs if qa['question_type'] == 'temporal')
    static_count = sum(1 for qa in all_qa_pairs if qa['question_type'] == 'static')
    
    # Distribution by temporal category
    temporal_distribution = {}
    for qa in all_qa_pairs:
        if qa['question_type'] == 'temporal':
            category = qa['temporal_category']
            temporal_distribution[category] = temporal_distribution.get(category, 0) + 1
    
    # Distribution by answer
    answer_distribution = {}
    for qa in all_qa_pairs:
        answer = qa['answer_short']
        answer_distribution[answer] = answer_distribution.get(answer, 0) + 1
    
    result = {
        'qa_pairs': all_qa_pairs,
        'statistics': {
            'total_qa_pairs': len(all_qa_pairs),
            'temporal_qa_pairs': temporal_count,
            'static_qa_pairs': static_count,
            'num_videos': len(df),
            'qa_per_video': len(all_qa_pairs) / len(df),
            'temporal_distribution': temporal_distribution,
            'answer_distribution': answer_distribution
        },
        'metadata': {
            'source_csv': metadata_csv,
            'num_videos': len(df),
            'temporal_categories': list(TEMPORAL_QUESTIONS.keys()),
            'include_static': include_static
        }
    }
    
    return result


def print_statistics(result: Dict):
    """Print Q&A generation statistics."""
    stats = result['statistics']
    
    print(f"\n{'='*70}")
    print(f"Q&A GENERATION COMPLETE")
    print(f"{'='*70}")
    print(f"Total Q&A pairs:       {stats['total_qa_pairs']}")
    print(f"  - Temporal:          {stats['temporal_qa_pairs']}")
    print(f"  - Static:            {stats['static_qa_pairs']}")
    print(f"Videos:                {stats['num_videos']}")
    print(f"Q&A per video:         {stats['qa_per_video']:.1f}")
    
    print(f"\nTemporal Distribution:")
    for category, count in stats['temporal_distribution'].items():
        print(f"  - {category:25s}: {count}")
    
    print(f"\nAnswer Distribution:")
    for answer, count in sorted(stats['answer_distribution'].items(), key=lambda x: -x[1]):
        percentage = (count / stats['total_qa_pairs']) * 100
        print(f"  - {answer:25s}: {count:4d} ({percentage:5.1f}%)")
    
    print(f"{'='*70}\n")


def print_examples(qa_pairs: List[Dict], n: int = 3):
    """Print example Q&A pairs."""
    print(f"\n{'='*70}")
    print(f"EXAMPLE Q&A PAIRS (showing first {n})")
    print(f"{'='*70}\n")
    
    for i, qa in enumerate(qa_pairs[:n], 1):
        print(f"Example {i}:")
        print(f"  Video ID:    {qa['video_id']}")
        print(f"  Type:        {qa['question_type']} ({qa['temporal_category']})")
        print(f"  Question:    {qa['question']}")
        print(f"  Answer:      {qa['answer']}")
        print(f"  Ground Truth: {qa['ground_truth_attribute']} = {qa['ground_truth_value']}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description='Generate temporal Q&A pairs for Duke dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
    python generate_qa_pairs.py \\
        --metadata_csv ~/temporal_florence2/data/metadata/duke_labels_full.csv \\
        --output_json ~/temporal_florence2/data/qa_pairs/temporal_qa.json \\
        --include_static
        """
    )
    
    parser.add_argument(
        '--metadata_csv',
        type=str,
        required=True,
        help='Path to duke_labels_full.csv'
    )
    
    parser.add_argument(
        '--output_json',
        type=str,
        required=True,
        help='Path to save generated Q&A pairs (JSON format)'
    )
    
    parser.add_argument(
        '--include_static',
        action='store_true',
        help='Include static (single-frame) Q&A pairs for comparison'
    )
    
    parser.add_argument(
        '--pretty',
        action='store_true',
        help='Pretty-print JSON output (easier to read but larger file)'
    )
    
    args = parser.parse_args()
    
    # Create output directory if needed
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Generate Q&A pairs
    result = generate_all_qa_pairs(args.metadata_csv, args.include_static)
    
    # Print statistics
    print_statistics(result)
    
    # Print examples
    print_examples(result['qa_pairs'], n=3)
    
    # Save to JSON
    with open(output_path, 'w') as f:
        if args.pretty:
            json.dump(result, f, indent=2)
        else:
            json.dump(result, f)
    
    print(f"✅ Q&A pairs saved to: {output_path}")
    print(f"   File size: {output_path.stat().st_size / 1024:.1f} KB\n")
    
    return 0


if __name__ == "__main__":
    exit(main())
