# VoxTriad
### A Multimodal Research Prototype for Parkinsonian Speech Screening

## Overview

VoxTriad is a browser-based research prototype that explores machine learning approaches for Parkinsonian speech screening. The project brings together three input modules: sustained-vowel acoustic analysis, read-passage analysis, and facial video analysis.

The system is designed to explore how speech and facial information can contribute to a preliminary screening-support workflow. Its acoustic analysis module is the primary implemented component, while the reading and video modules represent additional prototype workflows.

The experimental results presented in this repository relate exclusively to the acoustic classification component.

> **Research disclaimer:** VoxTriad is an academic research prototype. It is not a clinically validated diagnostic system and must not be used as a substitute for professional medical assessment.

---

## Problem Statement

Parkinson's disease can affect speech production, including vocal quality, pitch stability, loudness, and articulation. These changes have motivated research into speech-based computational approaches for preliminary screening.

VoxTriad explores the use of acoustic features and machine learning models to study patterns associated with Parkinsonian speech.

## Project Modules

### 1. Audio Analysis

Processes sustained-vowel recordings and extracts acoustic characteristics for machine learning-based classification. This is the primary component used in the reported experimental evaluation.

### 2. Reading Analysis

Explores speech and linguistic information obtained from read-passage inputs, with the aim of examining additional speech characteristics beyond sustained-vowel recordings.

### 3. Facial Video Analysis

Explores facial movement patterns through video-based input as an additional source of information for the broader research workflow.

The experimental evaluation described in this repository focuses on the acoustic classification component. Reading and video analysis are not included in the reported classifier results.

---

## Key Features

- Browser-based audio recording workflow
- Sustained-vowel acoustic analysis
- Acoustic feature extraction
- Machine learning-based classification
- Soft-voting ensemble classification
- Uncertainty estimation for screening-support outputs
- Separate reading and facial video prototype workflows
- Backend API integration
- Database and application data management

## System Workflow

The overall project concept follows this workflow:

1. Input collection through audio, reading, and video modules
2. Audio preprocessing
3. Acoustic feature extraction
4. Machine learning classification
5. Ensemble prediction
6. Uncertainty estimation
7. Screening-support output

The reported experimental evaluation covers the acoustic classification pathway rather than the complete multimodal workflow.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Frontend | HTML5, Tailwind CSS, JavaScript |
| Audio Processing | Web Audio API, WebRTC, MediaRecorder |
| Backend | Python, FastAPI |
| Machine Learning | Scikit-learn |
| Data Processing | NumPy, Pandas, Librosa |
| Database and Storage | Supabase, PostgreSQL, pgvector |
| AI-assisted Summarization | GroqCloud, Qwen |
| Development Tools | Git, GitHub |

---

## Machine Learning Approach

The evaluated acoustic classification component uses a soft-voting ensemble consisting of:

- Support Vector Classifier (SVC) with probability calibration
- Random Forest
- Gradient Boosting Classifier

The ensemble combines the probability outputs of its component classifiers to produce a prediction.

The acoustic benchmark evaluation uses Leave-One-Speaker-Out Cross-Validation (LOSO-CV) to separate speakers between training and testing folds.

## Experimental Evaluation

### Dataset

The acoustic evaluation uses the UCI Oxford Parkinson's voice dataset.

| Dataset characteristic | Value |
|---|---:|
| Total recordings | 195 |
| Parkinson's disease recordings | 147 |
| Healthy control recordings | 48 |
| Precomputed acoustic features | 22 |
| Evaluation method | Leave-One-Speaker-Out Cross-Validation |

### Reported Results

| Evaluation metric | Result |
|---|---:|
| Accuracy | 76.41% |
| Sensitivity | 89.80% |
| Specificity | 35.42% |
| Balanced Accuracy | 62.60% |
| ROC-AUC | 73.67% |

### Interpretation

The results show relatively high sensitivity but low specificity, indicating that the evaluated classifier identifies many Parkinson's disease recordings while also producing false positives among healthy controls.

The accuracy is close to the majority-class baseline of 75.38%. Recording-level statistical comparisons did not establish that the evaluated classifiers significantly outperformed this baseline.

These findings should therefore be interpreted cautiously. They represent an experimental benchmark result, not evidence of clinical effectiveness.

---

## Project Structure

```text
VoxTriad/
├── .vscode/
├── backend/
├── data/
├── frontend/
├── notebooks/
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
├── index.html
└── project_info.md
```

### Main Directories

- **backend/** – Backend application and processing components.
- **data/** – Dataset-related files.
- **frontend/** – Browser-based user interface.
- **notebooks/** – Experimental and analytical notebooks.
- **.env.example** – Example environment configuration.
- **project_info.md** – Additional project information.

---

## Getting Started

### Prerequisites

Before setting up the project, ensure that the required development tools are installed:

- Python
- Git
- A modern web browser
- The dependencies required by the backend and frontend components

### Installation

1. Clone the repository:

```bash
git clone https://github.com/Ash-coder18/VoxTriad.git
```

2. Enter the project directory:

```bash
cd VoxTriad
```

3. Review the backend dependency and configuration files.

4. Configure the required environment variables using `.env.example`. Do not publish API keys, passwords, or other secrets.

5. Follow the backend and frontend setup instructions corresponding to the dependency files in the repository.

> Detailed execution commands should be followed from the actual project configuration. Do not assume that the research benchmark and browser application use identical input-processing pipelines.

---

## Limitations

- The experimental evaluation focuses only on the acoustic classification component.
- The benchmark uses precomputed acoustic features rather than a complete end-to-end evaluation of the browser recording pipeline.
- The dataset is relatively small and imbalanced.
- The evaluated classifier has low specificity.
- The reported results do not establish significant improvement over the majority-class baseline.
- Reading and video workflows have not been included in the reported acoustic classifier evaluation.
- Independent validation on larger and more diverse datasets is required.

## Future Improvements

- Further develop the reading analysis workflow.
- Further develop facial video analysis.
- Integrate and evaluate multimodal predictions.
- Improve classification specificity.
- Investigate more robust uncertainty estimation.
- Evaluate performance using larger and independent datasets.
- Assess robustness across different recording environments.
- Conduct end-to-end evaluation using recordings processed directly by the application.

---

## Project Repository

**GitHub:** [Ash-coder18/VoxTriad](https://github.com/Ash-coder18/VoxTriad)

## License

This project is distributed under the license included in the repository. Refer to the [LICENSE](LICENSE) file for details.

## Disclaimer

VoxTriad is developed for academic research and educational purposes. It is not intended to diagnose, treat, or prevent Parkinson's disease. All screening-related outputs require appropriate professional interpretation and independent validation.
