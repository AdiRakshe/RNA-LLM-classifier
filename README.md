# RNA-LLM-Classifier

RNA Function Classification System - RNA Sequence Classification Using Vector Similarity Search with OpenAI Embeddings and Hot-Encoding.

## Table of Contents

- [Overview](#overview)
- [Visuals](#visuals)
- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [System Configuration](#system-configuration)
- [Dataset](#dataset)
- [Setup](#setup)
- [Usage](#usage)
- [API Specification](#api-specification)
- [Codebase Structure](#codebase-structure)
- [Embedding Method Comparison](#embedding-method-comparison)
- [Cluster Consistency Evaluation Criteria](#cluster-consistency-evaluation-criteria)
- [Troubleshooting](#troubleshooting)
- [Project Status](#project-status)
- [Contributing](#contributing)
- [License](#license)
- [References](#references)
- [Acknowledgments](#acknowledgments)

## Overview

**RNA-LLM-Classifier** is a system that takes RNA sequences and secondary structures (dot-bracket notation) as input, searches for similar sequences stored in the Pinecone vector database, and classifies RNA functional families.

The system can execute similarity searches using two different embedding methods and compare results:

1. **OpenAI Embeddings** (`text-embedding-3-small`, 1536 dimensions)
2. **Hot-Encoding** (Manual implementation, 1000 dimensions: 800-dimensional one-hot sequence + 200-dimensional structure information)

## Visuals

### System Demonstration

<img src="./image/UI_and_Functionality.gif">

Example of search execution using the Gradio interface. Shows RNA sequence and structure input with simultaneous search execution using both embedding methods.

## Architecture

<img src="./image/Architecture.jpg">

## Technology Stack

### Backend

- **Python 3.x**
- **Flask** - REST API framework
- **Flask-CORS** - Cross-Origin Resource Sharing support
- **OpenAI API** - `text-embedding-3-small` model
- **Pinecone** - Vector database (client library: `pinecone-python-client`)
- **NumPy** - Numerical computation and vector operations

### Frontend

- **Gradio** - Interactive web interface
- **Pandas** - DataFrame display
- **Matplotlib** - Cosine similarity visualisation

### Data Sources

- **Rfam Database** (https://rfam.org/)
- **bpRNA Database** (https://bprna.cgrb.oregonstate.edu/)

## System Configuration

### Main Modules

| Filename | Description |
|----------|-------------|
| `OpenAi_retrieval_v2.py` | Vector search module using OpenAI Embeddings |
| `hotencode_retrieval_v2.py` | Vector search module using Hot-Encoding method |
| `Flask_app` | REST API server (Flask). Calls both modules and returns normalised results |
| `Gradio` | Web-based interactive frontend. Calls Flask API and visualises results |
| `rfam_9Families_100Seq.jsonl` | Training dataset (899 records) |
| `rfam_9Families_testSet.jsonl` | Test dataset (450 records) |

## Dataset

### Training Set

- **File**: `rfam_9Families_100Seq.jsonl`
- **Record Count**: 899
- **Format**: JSONL (1 record per line)

### Test Set

- **File**: `rfam_9Families_testSet.jsonl`
- **Record Count**: 450
- **Format**: JSONL

### Data Structure Example

```json
{
    "rna_name": "bpRNA_RFAM_29879",
    "family_accession": "RF01705",
    "family_name": "Flavo-1 RNA",
    "sequence": "UUUUAGCCCUGAUAGCAGUGGAAAUCCUUUUCUUUUUUCCUUUAAAAAAGAAAAGAUUGCAACGAAUAGCAGGAAUAGCU",
    "structure": "........(((.((...((...((((..(((((..(((.....)))..))))).))))...))...)).)))........"
}
```
The family information for seqs of bpRNA is retrieved from Rfam for which code is included in data preparation folder
### Supported RNA Families

This dataset contains **9 types of Rfam families** (e.g., Flavo-1 RNA, etc.).

## Setup

### Prerequisites

- Python 3.8 or higher
- Pinecone account (API key required)
- OpenAI account (API key required)

### Installation Steps

1. **Clone the repository**

**SSH**
  ```bash
  git clone git@gitlab.com:datascience5722112/rna-llm-classifier.git
  cd rna-llm-classifier
```

**HTTPS**
  ```bash
  git clone https://gitlab.com/datascience5722112/rna-llm-classifier.git
  cd rna-llm-classifier
  ```

2. **Install dependencies**

```bash
pip install flask flask-cors openai pinecone-client numpy gradio requests pandas matplotlib
```

3. **Set environment variables**

Set the following environment variables:
Get your keys by logging to OpenAI and pinecone in their website

```bash
export PINECONE_API_KEY="our-pinecone-api-key"
export OPENAI_API_KEY="our-openai-api-key"
```

Alternatively, you can create and manage a `.env` file.

4. **Prepare Pinecone indexes**
Create pinecone embeddings using the code given in each folder, to convert the structure info into embeddings 
and insert to pinecone. Code available under openai and onehot embedding folders
Embeddings/OneHot/hotencode_upsert_pinecone.py
Embeddings/OpenAI/create_openai_embeddings_upsert_pinecone.py.py


The following two indexes are required:

- **rna-openai-embed** (dimension=1536, metric='cosine')
- **rna-hotencode** (dimension=1000, metric='cosine')

## Usage

### 1. Start Flask API Server
cd Frontend/app
```bash
python Flask_app
```

The API server will start at `http://127.0.0.1:5001` by default.

### 2. Start Gradio Frontend

Run in a separate terminal:

Frontend/app
```bash
python Gradio
```

The Gradio interface will automatically open in your browser (typically at `http://127.0.0.1:7860`).

### 3. Command-Line Testing (Optional)

Each search module can be tested individually:

```bash
# Test OpenAI Embeddings search
python OpenAi_retrieval_v2.py

# Test Hot-Encoding search
python hotencode_retrieval_v2.py
```

## API Specification

### Base URL

```
http://127.0.0.1:5001
```

### Endpoints

#### 1. Health Check

```http
GET /health
```

**Response**:

```json
{
    "status": "ok"
}
```

#### 2. RNA Sequence Search

```http
POST /retrieve
Content-Type: application/json
```

**Request Body**:

```json
{
    "sequence": "UUUUAGCCCUGAUAGCAGUGGAAAUCCUUUUCUUUUUUCCUUUAAAAAAGAAAAGAUUGCAACGAAUAGCAGGAAUAGCU",
    "structure": "........(((.((...((...((((..(((((..(((.....)))..))))).))))...))...)).)))........",
    "top_k": 20,
    "model": "both"
}
```

**Parameters**:

- `sequence`: RNA sequence (ACGU)
- `structure`: Secondary structure (dot-bracket notation)
- `top_k`: Number of similar sequences to return (default: 20)
- `model`: Model to use (`both` | `openai` | `hot`, default: `both`)

**Response Example (model="both")**:

```json
{
    "openai": {
        "dataset_origin": "Training Dataset",
        "true_family": "Flavo-1 RNA",
        "predicted_family": null,
        "avg_cosine": 0.99234,
        "variance": 0.000123,
        "std_dev": 0.011091,
        "cluster_consistency": "Very Tight Cluster",
        "family_match_summary": "18/20 (90.0%)",
        "results": [
            {
                "rank": 1,
                "id": "rna_001",
                "family": "Flavo-1 RNA",
                "cosine_score": 0.9987,
                "cosine_similarity_percent": 99.87,
                "sequence": "...",
                "structure": "..."
            }
        ]
    },
    "hot": {
        ...
    }
}
```

#### 3. Get Random Sample

```http
GET /random/{which}
```

**Parameters**:

- `which`: `train` or `test`

**Response**:

```json
{
    "sequence": "UUUUAGCCCUGAUAGCAGUGGAAAUCCUUUUCUUUUUUCCUUUAAAAAAGAAAAGAUUGCAACGAAUAGCAGGAAUAGCU",
    "structure": "........(((.((...((...((((..(((((..(((.....)))..))))).))))...))...)).)))........",
    "family": "Flavo-1 RNA"
}
```

## Codebase Structure

### `OpenAi_retrieval_v2.py`

**Role**: Embeds RNA sequence + structure as text using OpenAI's `text-embedding-3-small` model and performs similarity search with Pinecone.

**Main Functions**:

- `canonical_seq(s)`: Sequence normalisation (T→U conversion, uppercase)
- `canonical_struct(s)`: Structure normalisation (whitespace removal)
- `make_text_input(seq, struct)`: Generates text in `"Sequence: {seq} | Structure: {struct}"` format
- `query_text(seq, struct, true_family, top_k)`: Main search function. Generates embedding with OpenAI API → Pinecone search → Statistics calculation → Result return

**Pinecone Configuration**:

- Index name: `rna-openai-embed`
- Vector dimension: 1536
- Distance metric: cosine

### `hotencode_retrieval_v2.py`

**Role**: Vectorises RNA sequence + structure using manually implemented Hot-Encoding method and performs similarity search with Pinecone.

**Embedding Details**:

- **Sequence Part** (800 dimensions): Maximum 200 bases in 4-dimensional one-hot representation (`A=[1,0,0,0], U=[0,1,0,0], G=[0,0,1,0], C=[0,0,0,1]`)
- **Structure Part** (200 dimensions): Converts dot-bracket notation to pair information and scales (`-1`=unpaired, `[0,1]`=paired position)
- **L2 Normalisation**: Final 1000-dimensional vector is L2 normalised

**Main Functions**:

- `one_hot_sequence(seq)`: Converts sequence to one-hot vector (800 dimensions)
- `structure_to_pairs(struct)`: Extracts pair information from structure
- `encode_structure(struct)`: Vectorises structure numerically (200 dimensions)
- `build_embedding(seq, struct)`: Combines sequence + structure and performs L2 normalisation (1000 dimensions)
- `query_text(seq, struct, true_family, top_k)`: Main search function

**Pinecone Configuration**:

- Index name: `rna-hotencode`
- Vector dimension: 1000
- Distance metric: cosine

### `Flask_app`

**Role**: REST API server. Calls both search modules, normalises results, and returns in unified format.

**Main Features**:

- `/retrieve` endpoint: Input validation → Model selection → Search execution → Result normalisation
- Statistics recalculation (`_compute_stats_and_cluster`): Mean, variance, standard deviation, cluster consistency label
- Result normalisation (`_norm_block`, `_norm_match`): Converts outputs from different modules to unified format

**Cluster Consistency Label Criteria**:

| Label | Mean Cosine (μ) | Standard Deviation (σ) | Variance (σ²) |
|-------|-----------------|------------------------|---------------|
| Very Tight | > 0.985 | < 0.03 | < 0.001 |
| Moderately Tight | 0.95–0.985 | 0.03–0.07 | 0.001–0.005 |
| Diverse | 0.90–0.95 | 0.07–0.14 | 0.005–0.02 |
| Loose | < 0.90 | > 0.14 | > 0.02 |

### `Gradio`

**Role**: Web-based interactive frontend. Calls Flask API and visualises search results in tables and graphs.

**Main Features**:

- RNA sequence and structure input interface
- Model selection (`Both` | `OpenAI only` | `Hot-Encode only`)
- Random sample retrieval buttons (training/test set)
- Parallel display of search results (OpenAI vs Hot-Encode)
- Cosine similarity bar graph display
- Cluster consistency reference table display

**Main Functions**:

- `run_query(seq, struct, k, model_choice)`: Flask API call → Result parsing → UI update
- `plot_cosine_chart(results, title)`: Generates similarity graph with Matplotlib
- `_build_info_markdown(block_title, data)`: Displays statistics in Markdown
- `_results_to_df(results)`: Converts search results to Pandas DataFrame

## Embedding Method Comparison

| Feature | OpenAI Embeddings | Hot-Encoding |
|---------|-------------------|--------------|
| **Vector Dimension** | 1536 | 1000 (800 + 200) |
| **Generation Method** | OpenAI API (`text-embedding-3-small`) | Manual implementation (one-hot + structure information) |
| **Input Format** | Text (`"Sequence: ... \| Structure: ..."`) | Numerical vector (sequence + structure) |
| **Computational Cost** | High (requires API call) | Low (local computation) |
| **Semantic Understanding** | High (language model-based) | Low (structural representation only) |
| **Reproducibility** | API-dependent | Fully reproducible |
| **Application Scope** | General-purpose | RNA-specific |

## Cluster Consistency Evaluation Criteria

Cluster quality is evaluated based on the similarity variance among Top-K sequences in the search results using the following criteria:

| Cluster Level | Mean Cosine (μ) | Standard Deviation (σ) | Variance (σ²) | Description |
|---------------|-----------------|------------------------|---------------|-------------|
| **Very Tight** | > 0.985 | < 0.03 | < 0.001 | Extremely homogeneous cluster, high reliability |
| **Moderately Tight** | 0.95–0.985 | 0.03–0.07 | 0.001–0.005 | Similar with minor variance |
| **Diverse** | 0.90–0.95 | 0.07–0.14 | 0.005–0.02 | Mixed but related |
| **Loose** | < 0.90 | > 0.14 | > 0.02 | Scattered, uncertain search results |

## Troubleshooting

### 1. Pinecone Connection Error

- Verify that the environment variable `PINECONE_API_KEY` is correctly set
- Check that the index exists in the Pinecone console

### 2. OpenAI API Error

- Verify that the environment variable `OPENAI_API_KEY` is correctly set
- Check API quota/rate limits

### 3. Flask CORS Error

- Verify that `flask-cors` is installed
- Check browser console for detailed CORS error messages

### 4. Gradio Won't Start

- Verify that port 7860 is not in use by another process
- Check that the `gradio` package is up to date (`pip install --upgrade gradio`)

## Project Status

**Current Status**: Core functionality completed - Infrastructure development planned

### Implemented Components

The RNA Function Classifier application consists of the following components:

- **REST API Backend** (Flask)
- **Gradio Frontend Interface**
- **Pinecone Vector Database** - High-performance storage and similarity search for RNA sequence embeddings
- **Machine Learning Models** - RNA sequence function classification
- **Inference Engine** - Provides model inference via API
- **Local Development Environment** - Development and execution environment established

### System Architecture Features

The system is designed so that users can input RNA sequences through the Gradio interface and obtain classification results and predictions from machine learning models by calling the REST API. The Pinecone database provides a high-performance storage option for RNA sequence embeddings to perform efficient similarity searches and feature extraction essential to the classification process.

### Current Limitations

#### Deployment Environment

- **Local Environment Only**: Currently, the application can only run in local development environments or on-premises servers
- **Cloud Deployment Not Implemented**: Deployment to cloud services such as AWS ECS/EKS is incomplete
- **Scalability Limitations**: No automatic scaling functionality in response to traffic fluctuations
- **Lack of High Availability**: No geographic redundancy for disaster recovery
- **Manual Infrastructure Management**: Manual adjustments required for infrastructure maintenance and downtime response

#### CI/CD Pipeline

- **GitLab CI/CD Pipeline Not Built**: No automated build and deployment system
- **Manual Deployment**: All builds, tests, and deployments are performed manually
- **Quality Inconsistency**: Lack of consistent quality assurance across environments
- **No Automated Testing**: Delayed detection of regression issues due to lack of automated testing in the deployment pipeline
- **Extended Deployment Time**: Increased time cost due to manual processes

#### Containerisation

- **Docker Containerisation Not Implemented**: Complete implementation not possible at this time due to project schedule and resource constraints
- **Dependency Management Challenges**: "It works on my machine" problem unresolved
- **Environment Standardisation**: Standardisation and portability improvement of deployment environments not achieved
- **Developer Onboarding**: Barriers to new developer participation in development, staging, and production environments

### Development Priorities

Due to project schedule and resource constraints, team activities have focused on:

- Building foundational features
- Implementing machine learning models
- Achieving RNA classification accuracy
- Establishing local execution environment

### Next Year's Student Project Proposal

The following feature implementations are proposed as **next year's student projects**:

#### Proposal Details

**1. Docker Containerisation**

- Implement complete containerisation
- Standardise dependencies
- Improve environment portability
- Resolve "it works on my machine" problem

**2. CI/CD Pipeline Development**

- Build GitLab CI/CD pipeline
- Automated build, test, and deployment
- Ensure consistent quality assurance across environments
- Implement automated testing

**3. Cloud Deployment**

- Implement deployment to AWS ECS/EKS
- Implement automatic scaling functionality
- Realise high availability and disaster recovery
- Utilise managed infrastructure

#### Expected Outcomes

Through this project, students can acquire practical knowledge in:

- Modern DevOps practices
- Cloud-native application development
- Container orchestration
- CI/CD automation
- Infrastructure as Code (IaC)

## Contributing

This project was built through collaboration among multiple developers. The main contributors to each phase are as follows:

### Development Phase Contributions

#### Data Parse (`feature-data-parse`)

- **Addy** - Implementation of data extraction and integration scripts, creation of JSON test and training datasets

#### Embeddings (`feature-embeddings`)

- **Addy, Denys** - Vector database setup, implementation of embedding generation and testing functionality

#### Retrieval (`feature-retrieval`)

- **Addy, Cathy** - Implementation of OpenAI search logic and Hot-Encoding search logic

#### Frontend (`feature-frontend-flask-gradio`)

- **Sompong, Addy, Tung, Cathy** - Flask Backend API, Gradio UI interface, RNA demonstration system development

## License

This project was developed as an academic project of **RMIT University**.

### Usage Restrictions

- This project is **not open source**
- Access and contributions are restricted to **project personnel only**
- Unauthorised reproduction, distribution, and commercial use are prohibited

### Rights

All rights to this project belong to RMIT University and the project contributors.

### Contact

For questions about access to or use of the project, please contact the project administrator.

## References

- [OpenAI API Documentation](https://platform.openai.com/docs/guides/embeddings)
- [Pinecone Documentation](https://docs.pinecone.io/docs/indexes)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [Gradio Documentation](https://www.gradio.app/docs/)
- [Rfam Database](https://rfam.org/)
- [bpRNA Database](https://bprna.cgrb.oregonstate.edu/)
- [NumPy Documentation](https://numpy.org/doc/stable/)

## Acknowledgments

In developing this project, we utilised the following resources:

- **ChatGPT-5**: Troubleshooting,frontend format adjustments
- **Rfam Database & bpRNA Database**: Provision of RNA family data
- **OpenAI & Pinecone**: Technical infrastructure provision
