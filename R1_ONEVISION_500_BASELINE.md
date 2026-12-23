# R1-Onevision-7B: 500-Image Baseline Experiment

## Experiment configuration

- Model: Fancy-MLLM/R1-Onevision-7B
- Dataset: COCO val2014
- Number of images: 500
- Prompt: Please help me describe the image in detail.
- Maximum new tokens: 256
- Device: NVIDIA GPU (CUDA)
- Attention implementation: SDPA
- Activation intervention: Disabled (baseline)
- Evaluation: CHAIR

## CHAIR results

| Metric | Think captions | Answer captions |
|---|---:|---:|
| CHAIRs (%) | 37.40 | 27.20 |
| CHAIRi (%) | 9.59 | 7.61 |
| CHAIRi_object (%) | 10.26 | 9.43 |
| Recall (%) | 67.53 | 55.61 |
| Precision (%) | 81.73 | 83.87 |
| F1 (%) | 73.95 | 66.87 |
| Average length | 5.62 | 4.45 |

## Files

- Inference script: `generate_r1_onevision_chair.py`
- Image manifest: `coco_500_images.json`
- Raw generated captions: `r1_onevision_500_baseline.json`
- Detailed CHAIR output: `r1_onevision_500_chair_results.json`

Raw generated captions and detailed evaluation output are retained locally and are not required in Git.

## Status

500/500 images generated and evaluated successfully.

This is the baseline experiment. Activation-based experiments are pending.
