#!/usr/bin/env python3
"""
分析Florence-2预测结果，生成详细统计信息用于Word文档
"""

import json
import numpy as np
from collections import Counter, defaultdict
import re

def analyze_predictions(predictions_file):
    """分析predictions.jsonl文件"""
    
    predictions = []
    ground_truths = []
    questions = []
    
    print("Loading predictions...")
    with open(predictions_file, 'r') as f:
        for line in f:
            data = json.loads(line)
            predictions.append(data['prediction'])
            ground_truths.append(data['ground_truth'])
            questions.append(data['question'])
    
    print(f"Total samples: {len(predictions)}\n")
    
    # ========================================
    # 1. Question Analysis
    # ========================================
    print("=" * 70)
    print("QUESTION ANALYSIS")
    print("=" * 70)
    
    question_lengths = [len(q.split()) for q in questions]
    print(f"Question length (words):")
    print(f"  Mean: {np.mean(question_lengths):.1f}")
    print(f"  Median: {np.median(question_lengths):.1f}")
    print(f"  Std: {np.std(question_lengths):.1f}")
    print(f"  Min: {np.min(question_lengths)}")
    print(f"  Max: {np.max(question_lengths)}")
    
    # Question type distribution
    question_types = defaultdict(int)
    for q in questions:
        q_lower = q.lower().strip()
        if q_lower.startswith('what'):
            question_types['what'] += 1
        elif q_lower.startswith('where'):
            question_types['where'] += 1
        elif q_lower.startswith('is ') or q_lower.startswith('are '):
            question_types['yes/no'] += 1
        elif q_lower.startswith('how many'):
            question_types['counting'] += 1
        elif q_lower.startswith('which'):
            question_types['which'] += 1
        else:
            question_types['other'] += 1
    
    print(f"\nQuestion type distribution:")
    for qtype, count in sorted(question_types.items(), key=lambda x: -x[1]):
        pct = 100 * count / len(questions)
        print(f"  {qtype:12s}: {count:5d} ({pct:5.1f}%)")
    
    # ========================================
    # 2. Ground Truth Answer Analysis
    # ========================================
    print("\n" + "=" * 70)
    print("GROUND TRUTH ANSWER ANALYSIS")
    print("=" * 70)
    
    gt_lengths = [len(a.split()) for a in ground_truths]
    print(f"Answer length (words):")
    print(f"  Mean: {np.mean(gt_lengths):.1f}")
    print(f"  Median: {np.median(gt_lengths):.1f}")
    print(f"  Std: {np.std(gt_lengths):.1f}")
    print(f"  Min: {np.min(gt_lengths)}")
    print(f"  Max: {np.max(gt_lengths)}")
    
    # Length distribution
    length_bins = [1, 2, 3, 4, 5, 10, 20, 100]
    print(f"\nGround truth length distribution:")
    for i in range(len(length_bins)):
        if i == 0:
            mask = [l == length_bins[i] for l in gt_lengths]
            label = f"  {length_bins[i]} word"
        elif i == len(length_bins) - 1:
            mask = [l >= length_bins[i-1] and l < length_bins[i] for l in gt_lengths]
            label = f"  {length_bins[i-1]}-{length_bins[i]} words"
        else:
            mask = [l >= length_bins[i-1] and l < length_bins[i] for l in gt_lengths]
            label = f"  {length_bins[i-1]}-{length_bins[i]} words"
        
        count = sum(mask)
        pct = 100 * count / len(gt_lengths)
        print(f"{label:20s}: {count:5d} ({pct:5.1f}%)")
    
    # ========================================
    # 3. Prediction Analysis
    # ========================================
    print("\n" + "=" * 70)
    print("PREDICTION ANALYSIS")
    print("=" * 70)
    
    pred_lengths = [len(p.split()) for p in predictions]
    print(f"Prediction length (words):")
    print(f"  Mean: {np.mean(pred_lengths):.1f}")
    print(f"  Median: {np.median(pred_lengths):.1f}")
    print(f"  Std: {np.std(pred_lengths):.1f}")
    print(f"  Min: {np.min(pred_lengths)}")
    print(f"  Max: {np.max(pred_lengths)}")
    
    print(f"\nPrediction length distribution:")
    for i in range(len(length_bins)):
        if i == 0:
            mask = [l == length_bins[i] for l in pred_lengths]
            label = f"  {length_bins[i]} word"
        elif i == len(length_bins) - 1:
            mask = [l >= length_bins[i-1] and l < length_bins[i] for l in pred_lengths]
            label = f"  {length_bins[i-1]}-{length_bins[i]} words"
        else:
            mask = [l >= length_bins[i-1] and l < length_bins[i] for l in pred_lengths]
            label = f"  {length_bins[i-1]}-{length_bins[i]} words"
        
        count = sum(mask)
        pct = 100 * count / len(pred_lengths)
        print(f"{label:20s}: {count:5d} ({pct:5.1f}%)")
    
    # Verbose predictions (>10 words)
    verbose_predictions = [(i, p, g) for i, (p, g) in enumerate(zip(predictions, ground_truths)) 
                          if len(p.split()) > 10]
    print(f"\nVerbose predictions (>10 words): {len(verbose_predictions)} ({100*len(verbose_predictions)/len(predictions):.1f}%)")
    
    # ========================================
    # 4. Exact Match Analysis
    # ========================================
    print("\n" + "=" * 70)
    print("EXACT MATCH ANALYSIS")
    print("=" * 70)
    
    exact_matches = [p.strip().lower() == g.strip().lower() for p, g in zip(predictions, ground_truths)]
    em_rate = sum(exact_matches) / len(exact_matches)
    print(f"Overall exact match: {em_rate:.4f} ({sum(exact_matches)}/{len(exact_matches)})")
    
    # By question type
    print(f"\nExact match by question type:")
    for qtype in sorted(question_types.keys(), key=lambda x: -question_types[x]):
        qtype_mask = []
        for q in questions:
            q_lower = q.lower().strip()
            if qtype == 'what' and q_lower.startswith('what'):
                qtype_mask.append(True)
            elif qtype == 'where' and q_lower.startswith('where'):
                qtype_mask.append(True)
            elif qtype == 'yes/no' and (q_lower.startswith('is ') or q_lower.startswith('are ')):
                qtype_mask.append(True)
            elif qtype == 'counting' and q_lower.startswith('how many'):
                qtype_mask.append(True)
            elif qtype == 'which' and q_lower.startswith('which'):
                qtype_mask.append(True)
            elif qtype == 'other':
                if not any([q_lower.startswith(prefix) for prefix in ['what', 'where', 'is ', 'are ', 'how many', 'which']]):
                    qtype_mask.append(True)
                else:
                    qtype_mask.append(False)
            else:
                qtype_mask.append(False)
        
        qtype_em = [em for em, mask in zip(exact_matches, qtype_mask) if mask]
        if len(qtype_em) > 0:
            qtype_em_rate = sum(qtype_em) / len(qtype_em)
            print(f"  {qtype:12s}: {qtype_em_rate:.4f} ({sum(qtype_em)}/{len(qtype_em)})")
    
    # ========================================
    # 5. Semantic Match Analysis (sampled)
    # ========================================
    print("\n" + "=" * 70)
    print("SEMANTIC MATCH ANALYSIS (Sample)")
    print("=" * 70)
    
    # Find examples where exact match failed but answers are semantically similar
    semantic_matches = []
    for i, (p, g, em) in enumerate(zip(predictions, ground_truths, exact_matches)):
        if not em:
            p_lower = p.strip().lower()
            g_lower = g.strip().lower()
            
            # Simple semantic matching rules
            # Rule 1: Both contain "yes" or "no"
            if ('yes' in p_lower and 'yes' in g_lower) or ('no' in p_lower and 'no' in g_lower):
                semantic_matches.append((i, p, g, 'yes/no agreement'))
            # Rule 2: Key medical terms match
            elif any(term in p_lower and term in g_lower for term in ['polyp', 'ulcer', 'hemorrhoid', 'normal', 'colon', 'cecum']):
                semantic_matches.append((i, p, g, 'medical term match'))
    
    print(f"Potential semantic matches (failed exact match): {len(semantic_matches)}")
    print(f"Estimated semantic match gap: +{100*len(semantic_matches)/len(predictions):.1f}%")
    
    print(f"\nExample semantic matches (first 5):")
    for i, (idx, p, g, reason) in enumerate(semantic_matches[:5]):
        print(f"\n  Example {i+1} ({reason}):")
        print(f"    Ground truth: '{g}'")
        print(f"    Prediction:   '{p}'")
    
    # ========================================
    # 6. Failure Examples
    # ========================================
    print("\n" + "=" * 70)
    print("FAILURE EXAMPLES")
    print("=" * 70)
    
    failures = [(i, q, p, g) for i, (q, p, g, em) in enumerate(zip(questions, predictions, ground_truths, exact_matches)) if not em]
    
    print(f"Total failures: {len(failures)} ({100*len(failures)/len(predictions):.1f}%)")
    print(f"\nRandom failure examples (first 10):")
    
    np.random.seed(42)
    sample_failures = np.random.choice(len(failures), min(10, len(failures)), replace=False)
    
    for i in sample_failures:
        idx, q, p, g = failures[i]
        print(f"\n  Example {i+1}:")
        print(f"    Question:     '{q}'")
        print(f"    Ground truth: '{g}'")
        print(f"    Prediction:   '{p}'")
    
    # ========================================
    # 7. Save JSON Report
    # ========================================
    report = {
        'total_samples': len(predictions),
        'question_stats': {
            'mean_length': float(np.mean(question_lengths)),
            'median_length': float(np.median(question_lengths)),
            'std_length': float(np.std(question_lengths)),
            'type_distribution': dict(question_types)
        },
        'answer_stats': {
            'ground_truth': {
                'mean_length': float(np.mean(gt_lengths)),
                'median_length': float(np.median(gt_lengths)),
                'std_length': float(np.std(gt_lengths))
            },
            'prediction': {
                'mean_length': float(np.mean(pred_lengths)),
                'median_length': float(np.median(pred_lengths)),
                'std_length': float(np.std(pred_lengths))
            }
        },
        'exact_match': {
            'overall': float(em_rate),
            'total_correct': sum(exact_matches),
            'total_samples': len(exact_matches)
        },
        'verbose_predictions_count': len(verbose_predictions),
        'semantic_match_gap_estimate': len(semantic_matches)
    }
    
    with open('florence2_detailed_stats.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print("\n" + "=" * 70)
    print(f"✓ Saved detailed report: florence2_detailed_stats.json")
    print("=" * 70)

if __name__ == "__main__":
    analyze_predictions('./florence2_full_training/predictions.jsonl')
