# Project Brief — FedShield

**Project:** FedShield — Privacy-Preserving Collaborative Fraud Intelligence for Emerging Threats in Digital Payments  
**Team:** 3-member BTech EDI project (`Person 1`: GPU/Data Science & Fraud Detection, `Person 2`: GPU/Federated Learning & Privacy, `Person 3`: CPU/Application & Integration)  
**Plan Reference:** `FedShield_Person1_Implementation_Plan.md`, `FedShield_Revised_Project_Proposal.docx`

## Core Research Question
Can privacy-preserving collaborative learning improve detection of **emerging fraud patterns** at banks with **no prior labelled exposure**, while maintaining detection of known fraud and limiting false alerts?

## Person 1 Scope (6 Stages — COMPLETE, Post-Audit Re-Verified)
1. **Stage 1 (COMPLETE):** Dataset design and generator (`dataset_v1`, 6 FedShield patterns, Contract B/C/D/E/J)
2. **Stage 2 (COMPLETE):** Features (`33` causal features), fraud labels (`label_mapping_v1`), chronological/bank splits, and validation (`dataset_v2`)
3. **Stage 3 (COMPLETE):** Baseline models (LR, RF, XGBoost) and shared federated-compatible PyTorch MLP (`MODEL_CONTRACT_v1`, `4,289` params, `0` buffers)
4. **Stage 4 (COMPLETE):** Emerging-fraud scenario protocol (`emerging_ato_v1`), bank exposure matrix, delayed-label simulation (`seeds 42, 43, 44`), Person 3 replay
5. **Stage 5 (COMPLETE):** Validation-only tuning (`Val_May`), multi-seed held-out `Test_Jun` evaluation, ablations, error anatomy, 5 SVG plots (`--ckks-json` hook)
6. **Stage 6 (COMPLETE):** CPU-compatible inference exports (`models_export/fraud_model_v1/`), 6/6 integration checks, reproducibility guide (`PERSON1_README.md`), SHA-256 manifest (`configs/artifact_manifest_v1.json`), paper sections (`docs/PAPER_PERSON1_SECTIONS.md`), and `--ckks-ckpt` hot-swap
