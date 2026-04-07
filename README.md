# ENHANCE VQA Baselines

This repository documents the baseline Visual Question Answering (VQA) experiments and the standalone VQA module developed on the Duke Health laryngoscopy dataset as part of the ENHANCE project. The research goal is to develop a system that answers clinical questions about laryngoscopy videos with transparent reasoning, producing a structured answer and supporting evidence.

**Input:** Laryngoscopy video + Clinical question  
**Output:** Normal / Abnormal / Uncertain + supporting frame IDs + confidence



## Repository Structure

```
ENHANCE-VQA-Baselines/
│
├── README.md
│
├── papers/                                 # baseline reference papers (PDFs)
│   ├── sevila_self_chained_vlm.pdf
│   ├── surgicalgpt_lv_gpt.pdf
│   ├── querying_gi_endoscopy_florence2.pdf
│   └── medico2025_paligemma3b.pdf
│
├── docs/                           # Project documentation and analysis
│   ├── problem_formulation.pdf     # problem formulation slides
│   ├── vqa_progress_overview.pdf   # Progress overview presented to supervisors
│   ├── SeViLA Training Code Structure.pdf    # SeViLA code
│   ├── Baseline Model Analysis.docx  # Full baseline analysis
│   └── Baseline Model Analysis (concise version).docx  # 1-page-per-model summary
│
├── schema/                        # VQA module contracts
│   ├── question_templates.json    # fixed clinical question templates
│   ├── vqa_io_schema.json         # JSON Schema for input and output
│   ├── example_request.json       # batch request example
│   └── example_response.json      # batch response example
│
├── evaluation/                   # evaluation tooling
│   ├── generate_eval_split.py    # generates patient-level train/test split
│   ├── eval_metrics.py           # per-template accuracy and calibration metrics
│   └── eval_split.json           # generated split (run generate_eval_split.py)
│
├── data/
│   └── duke_labels_full.csv      # QA generation source (binary clinical labels)
│
├── baselines/
│   ├── Medico 2025 code base/    # PaliGemma-3B reproduction (Kvasir-VQA-x1)
│   ├── Querying GI code base/    # Florence-2 reproduction (Kvasir-VQA)
│   ├── SurgicalGPT code base/    # LV-GPT reproduction (Bangladesh NICRH)
│   ├── sevila_comprehensive/     # SeViLA full implementation on Duke data
│   ├── temporal_florence2/       # Florence-2 extended to video-level VQA
│   ├── Temporal PaliGemma-3B/    # PaliGemma-3B extended to video-level VQA
│   └── temporal_lvgpt_package/   # LV-GPT extended to video-level VQA

```



## VQA Module

The VQA module is a component that sits downstream of the main two-stream video classifier. It takes keyframes (and optionally ROI crops and classifier scores) and returns a short, structured answer in a fixed format. 

### Design Principles

- **Closed-world outputs only.** Every answer must be one of the fixed options defined in `schema/question_templates.json`. Open-ended medical chat is out of scope.
- **Strict format enforcement via prompting.** Answer format is enforced through the system prompt rather than model architecture. The VLM is kept mostly frozen; LoRA is applied only where necessary.
- **Answer schema:** `answer` (one of the fixed options) + `answer_label` (Normal / Abnormal / Uncertain) + `confidence` (0–1) + `supporting_frame_ids` + `reasoning` (≤ 300 characters).
- **Modular inputs.** Keyframes are required. ROI crops and upstream classifier scores are optional context; when provided, they are included in the prompt.



## Question Templates

Twelve fixed templates covering the clinically meaningful attributes present in the Duke dataset. Five are temporal (requiring motion assessment across multiple frames); seven are static (answerable from a representative keyframe).

| QID | Question | Type | GT Column(s) |
|-----|----------|------|--------------|
| Q01 | Is referral to a specialist recommended? | Static | `Label` |
| Q02 | Is vocal cord movement normal? | Temporal | `vocal_fold_immobile`, `paresis` |
| Q03 | Do the vocal cords close completely during phonation? | Temporal | `glottic_insufficiency` |
| Q04 | Is vocal cord movement symmetrical? | Temporal | `vocal_fold_immobile`, `paresis` |
| Q05 | Is there supraglottic collapse during inspiration? | Temporal | `laryngomalacia` |
| Q06 | Are secretions pooling or clearing? | Temporal | `secretions` |
| Q07 | Is leukoplakia present? | Static | `leukoplakia` |
| Q08 | Are vocal granulomas present? | Static | `vocal_granulomas` |
| Q09 | Is there a subglottic mass? | Static | `subglottic_mass` |
| Q10 | Is there supraglottic oedema? | Static | `supraglottic edema` |
| Q11 | Is blood visible in the larynx? | Static | `blood` |
| Q12 | What is the clinical severity grade? | Static | `Grade` |

Full template definitions including answer options, label maps, clinical rationale, and prompt hints are in [`schema/question_templates.json`](schema/question_templates.json).



## Input / Output Schema

The module accepts a single request (one patient, one question) or a batch request (one patient, all questions). Full JSON Schema definitions are in [`schema/vqa_io_schema.json`](schema/vqa_io_schema.json).

### Request (minimal)

```json
{
  "patient_id": "DUKE_0028",
  "video_id":   "8028",
  "qid":        "Q05",
  "keyframes": [
    {"frame_id": "f0010", "frame_path": "iframes/8028/frame_0010.png", "timestamp_sec": 1.2},
    {"frame_id": "f0047", "frame_path": "iframes/8028/frame_0047.png", "timestamp_sec": 5.9}
  ]
}
```

### Request (with optional context)

In addition to `keyframes`, a request may include:

- `roi_crops` — anatomically labelled crops from the classifier (e.g. `glottis`, `supraglottis`)
- `classifier_scores` — upstream binary probabilities for all 14 clinical attributes

See [`schema/example_request.json`](schema/example_request.json) for a full batch example.

### Response

```json
{
  "patient_id":          "DUKE_0028",
  "video_id":            "8028",
  "qid":                 "Q05",
  "question_text":       "Is there supraglottic collapse during inspiration?",
  "answer":              "Collapse present (laryngomalacia)",
  "answer_label":        "Abnormal",
  "confidence":          0.79,
  "supporting_frame_ids": ["f0010", "f0047"],
  "reasoning":           "Inward prolapse of the aryepiglottic folds is visible during inspiratory phases, consistent with laryngomalacia."
}
```

See [`schema/example_response.json`](schema/example_response.json) for a full batch example across all 12 questions.



## Evaluation

### Patient-Level Split

Generate the evaluation split before running any model:

```bash
python evaluation/generate_eval_split.py \
    --csv    data/duke_labels_full.csv \
    --output evaluation/eval_split.json \
    --seed   42
```

This stratifies by the binary `Label` (referral / no-referral) to maintain class balance, producing an 80/20 train/test split (~106 train, ~26 test videos). All 12 questions for a given patient appear entirely within one partition — no patient-level leakage.

### Running Metrics

Predictions should be saved as a newline-delimited JSON file (`predictions.jsonl`), one `VQAResponse` object per line. Then:

```bash
python evaluation/eval_metrics.py \
    --predictions  path/to/predictions.jsonl \
    --ground_truth data/duke_labels_full.csv \
    --split        evaluation/eval_split.json \
    --output       results/
```

Output: `results/eval_results.json` and `results/eval_results.csv`.

### Metrics Reported

| Metric | Description |
|--------|-------------|
| Exact Match Accuracy | Predicted answer string matches ground truth exactly |
| Label Accuracy | Coarse Normal / Abnormal match (abstracts away phrasing variants) |
| Average Confidence | Mean model confidence across predictions |
| ECE | Expected Calibration Error — confidence vs. accuracy alignment |
| Uncertain Rate | Fraction of predictions where the model returned "Uncertain" |

All metrics are reported per template (Q01–Q12) and aggregated overall.



## Baseline Models and Results

### Summary Table

| Model | Task Level | Output Type | Dataset | Notes |
|---|---|---|---|---|
| Florence-2 (Temporal) | Image (mid-frame) | Generative | Duke temporal | LoRA rank=16, frozen DaViT |
| LV-GPT (Temporal) | Video (16 I-frames) | Classification | Duke full | 73-class head, masked mean pooling |
| SeViLA (Forward Chain) | Video (k=4 keyframes) | Generative | Duke full | Frozen Localizer, trained Answerer Q-Former |
| PaliGemma-3B (Temporal) | Video (16 I-frames) | Generative | Duke temporal | QLoRA rank=8, temporal cross-attention |

> Semantic similarity metrics (METEOR, ROUGE-L, BLEU) and test set evaluation are pending for SeViLA and LV-GPT. The SeViLA figure reflects forward chain training only (frozen, untrained Localizer); reverse chain self-refinement is not yet run.

### Baseline Details

**SeViLA** decomposes video VQA into temporal localisation (Localizer scores all frames, selects k=4 keyframes) and generative QA (Answerer generates the answer from those keyframes). Trained on 924 QA pairs across 14 clinical attributes (Duke dataset). Forward chain training (fine-tuning Answerer Q-Former only) completed at 89.01% validation accuracy. Pending: test evaluation, semantic metrics, and frame extraction ablation (I-frame vs. uniform vs. adaptive vs. dense).

**Florence-2** applies LoRA (rank=16, α=32) to the language decoder of a frozen Florence-2 model, using a single mid-video frame per question. Trained on 420 temporal QA pairs. Overall exact match 83.33%; strongest on vocal cord movement (96.30%) and glottic closure (88.89%). Key limitation: single-frame processing cannot model motion dynamics.

**LV-GPT** extends SurgicalGPT to video by sampling 16 I-frames and aggregating with masked mean pooling. Frozen ResNet-50 + frozen GPT-2, with only the vision projection and 73-class MLP head trainable (1.4% of parameters). Test accuracy 48.20%; formulated as classification for cleaner evaluation on the small dataset.

**PaliGemma-3B** inserts a trainable temporal cross-attention module between the frozen SigLIP vision encoder and the Gemma-2B language backbone. QLoRA fine-tuning (4-bit, rank=8, α=16). Training on Duke temporal QA set ongoing.

### Paper Reproductions

| Folder | Original Paper | Original Dataset | Reproduced Metric |
|---|---|---|---|
| `Medico 2025 code base` | Medico 2025 / PaliGemma-3B | Kvasir-VQA-x1 (143,587 train) | BLEU 51.64%, ROUGE-L 71.47% |
| `Querying GI code base` | Querying GI / Florence-2 | Kvasir-VQA (52,964 train) | Exact Match 54.95%, ROUGE-L 64.35% |
| `SurgicalGPT code base` | SurgicalGPT / LV-GPT | Bangladesh NICRH laryngoscopy | Accuracy 71.43%, F1 63.37% |



## Dataset Overview

| Property | Value |
|---|---|
| Total videos | 132 |
| Format | MP4 (H.264, 480×480 px, 30 FPS) |
| Average duration | 10–15 seconds |
| Clinical attributes | 14 binary labels per video |
| I-frames extracted (FFmpeg) | 6349 total (avg. 48.1 per video) |

**Frame extraction (FFmpeg):**

```bash
# I-frames (key compression frames — used by Florence-2 and PaliGemma-3B)
ffmpeg -i input.mp4 -vf "select='eq(pict_type,I)'" -vsync vfr -q:v 2 frame_%04d.png

# Uniform sampling at 2 FPS (used by LV-GPT and SeViLA)
ffmpeg -i input.mp4 -vf fps=2 frame_%04d.png
```

**QA pair generation** is template-based from the binary attribute columns and free-text `Remarks` field in `duke_labels_full.csv`. Two generation strategies were used:

| Strategy | Videos | QA Pairs | Used by |
|---|---|---|---|
| Full (14 attributes + metadata) | 132 | 2120 | LV-GPT, SeViLA |
| Temporal-only (4 questions × 132) | 132 | 528 | Florence-2, PaliGemma-3B |



## Next Steps

1. Complete SeViLA test set evaluation; add METEOR / ROUGE-L / BLEU metrics
2. Complete PaliGemma-3B training and evaluate on the temporal test split
3. Run SeViLA frame extraction ablation (I-frame vs. uniform vs. adaptive vs. dense)
4. Implement SeViLA Reverse Chain (Localizer self-refinement with pseudo-labels)
5. Integrate VQA module with the two-stream classifier pipeline, passing classifier scores as optional context
6. Run full 12-template VQA evaluation on the 26-video test split and report per-template metrics



## References

1. Yu, J., et al. (2023). *Self-Chained Image-Language Model for Video Localization and Question Answering.* NeurIPS 2023.
2. Seenivasan, L., et al. (2023). *SurgicalGPT: End-to-End Language-Vision GPT for Visual Question Answering in Surgery.* MICCAI 2023.
3. Hicks, S. A., et al. (2025). *Medico 2025: Visual Question Answering for Gastrointestinal Imaging.* MediaEval 2025.
4. Thambawita, V., et al. (2024). *Querying GI Endoscopy Images: A VQA Approach.* ImageCLEFmed 2024.
