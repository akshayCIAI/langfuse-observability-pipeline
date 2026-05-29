# Langfuse + Azure OpenAI Integration POC

A comprehensive proof-of-concept demonstrating LLM observability and experiment tracking using Langfuse with Azure OpenAI. This project showcases key Langfuse features including tracing, prompt management, scoring, and dataset experimentation.

## 🎯 Overview

This POC demonstrates how to integrate Langfuse observability into Azure OpenAI applications, covering:

- **Automatic Tracing**: Decorator-based observation of LLM calls
- **RAG Pipeline**: Retrieval-Augmented Generation with manual trace management
- **Prompt Management**: Versioned prompt templates with variable interpolation
- **Multi-dimensional Scoring**: Numeric, categorical, and boolean evaluations
- **Dataset Experiments**: Systematic benchmarking with custom evaluators

## 🏗️ Architecture & Workflow

```mermaid
graph TB
    subgraph "Setup & Configuration"
        A[Load Environment Variables] --> B[Initialize Langfuse Client]
        B --> C[Initialize Azure OpenAI Client]
    end
    
    subgraph "Part 1: Decorator-Based Tracing"
        D[story_pipeline] -->|@observe| E[write_story]
        E -->|@observe| F[llm_chat]
        F --> G[Azure OpenAI API]
        G --> H[Langfuse Generation Span]
    end
    
    subgraph "Part 2: RAG Pipeline"
        I[User Question] --> J[retrieve]
        J -->|Search KB| K[Context Docs]
        K --> L[rag_pipeline]
        L --> M[llm_chat with Context]
        M --> N[Azure OpenAI]
        N --> O[Traced Answer]
    end
    
    subgraph "Part 3: Prompt Management"
        P[Create Prompt Template] --> Q[Upload to Langfuse]
        Q --> R[Fetch Production Version]
        R --> S[Compile with Variables]
        S --> T[llm_chat with Managed Prompt]
    end
    
    subgraph "Part 4: Scoring System"
        U[Trace Execution] --> V[Attach Numeric Scores]
        U --> W[Attach Categorical Scores]
        U --> X[Attach Boolean Scores]
        U --> Y[Inline Span Scoring]
    end
    
    subgraph "Part 5: Dataset Experiments"
        Z[Create Dataset] --> AA[Add Dataset Items]
        AA --> AB[Define Task Function]
        AB --> AC[Define Evaluators]
        AC --> AD[Run Experiment]
        AD --> AE[Calculate Metrics]
        AE --> AF[Store Results in Langfuse]
    end
    
    C --> D
    C --> I
    C --> P
    C --> U
    C --> Z
    
    H --> AG[Langfuse Dashboard]
    O --> AG
    T --> AG
    V --> AG
    W --> AG
    X --> AG
    Y --> AG
    AF --> AG
    
    style AG fill:#4CAF50,stroke:#333,stroke-width:3px,color:#fff
    style A fill:#2196F3,stroke:#333,stroke-width:2px,color:#fff
    style G fill:#FF9800,stroke:#333,stroke-width:2px,color:#fff
    style N fill:#FF9800,stroke:#333,stroke-width:2px,color:#fff
```

## 📋 Prerequisites

- Python 3.8+
- Azure OpenAI account with API access
- Langfuse account (cloud or self-hosted)
- Environment variables configured

## 🚀 Setup

### 1. Clone and Navigate

```bash
cd langfuse_explore
```

### 2. Install Dependencies

```bash
pip install langfuse openai python-dotenv
```

### 3. Configure Environment

Create a `.env` file in the `langfuse_explore` directory:

```env
# Langfuse Configuration
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com

# Azure OpenAI Configuration
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-azure-api-key
AZURE_OPENAI_DEPLOYMENT=your-deployment-name
AZURE_OPENAI_API_VERSION=2024-12-01-preview
```

## 🎮 Usage

Run the complete demonstration:

```bash
python langfuse_azure_pipeline.py
```

### Output Overview

The script will execute five demonstration parts:

1. **Decorator Tracing**: Simple story generation with automatic spans
2. **RAG Pipeline**: Context-aware question answering with retrieval
3. **Prompt Management**: Template-based prompt with variable substitution
4. **Scoring**: Multiple evaluation metrics (groundedness, feedback, correctness)
5. **Dataset Experiments**: Batch evaluation on capital cities dataset

## 📊 Key Features Demonstrated

### 1. Automatic Tracing with Decorators

```python
@observe()
def write_story(topic: str) -> str:
    return llm_chat(...)
```

Creates nested trace hierarchies automatically.

### 2. RAG with Context Retrieval

```python
def rag_pipeline(question: str) -> str:
    context = retrieve(question)
    return llm_chat([...], name="rag-answer")
```

Traces retrieval and generation as separate spans.

### 3. Versioned Prompt Management

```python
prompt = langfuse.get_prompt("support-agent", type="chat")
compiled = prompt.compile(tone="friendly", company="Acme")
```

Centralized prompt templates with version control.

### 4. Multi-Dimensional Scoring

- **Numeric**: Groundedness, accuracy scores
- **Categorical**: User feedback labels
- **Boolean**: Resolution flags
- **Inline**: Real-time span scoring

### 5. Dataset Experimentation

```python
result = dataset.run_experiment(
    name="capitals-baseline-azure",
    task=capital_task,
    evaluators=[accuracy, conciseness],
    run_evaluators=[mean_accuracy],
)
```

Systematic evaluation with custom metrics.

## 📁 Project Structure

```
langfuse_explore/
├── .env                          # Environment configuration (not in git)
├── .venv/                        # Virtual environment
└── langfuse_azure_pipeline.py   # Main demonstration script
```

## 🔍 Viewing Results

After running the script, view your results in the Langfuse dashboard:

- **Traces**: Navigate to Traces tab to see nested spans for each execution
- **Prompts**: View versioned prompt templates in Prompts section
- **Scores**: Check evaluation metrics attached to traces
- **Datasets**: Review experiment results and metrics in Datasets

Dashboard URL: Check console output for your Langfuse instance URL

## 🧪 Key Concepts

### Traces & Spans

- **Trace**: Complete execution flow (e.g., entire RAG pipeline)
- **Span**: Individual operation within a trace (e.g., retrieval step)
- **Generation**: LLM API call with token usage tracking

### Evaluation Types

| Type | Use Case | Example |
|------|----------|---------|
| **NUMERIC** | Scores, metrics | Accuracy: 0.0-1.0 |
| **CATEGORICAL** | Labels, classes | Sentiment: positive/negative |
| **BOOLEAN** | Binary flags | Resolved: true/false |

### Prompt Versioning

- Label-based retrieval (`production`, `staging`)
- Variable interpolation with `{{placeholder}}`
- Config storage (model, temperature, etc.)

## 🛠️ Customization

### Add Custom Evaluators

```python
def custom_evaluator(*, output, expected_output, **kwargs):
    return Evaluation(
        name="custom_metric",
        value=your_scoring_logic(output, expected_output),
        comment="Description of what this measures"
    )
```

### Extend Knowledge Base

Modify the `_KB` dictionary in the RAG section to add more context:

```python
_KB = {
    "refund": "Your refund policy...",
    "warranty": "Your warranty terms...",
    "shipping": "Your shipping information...",
}
```

## 📝 Best Practices

1. **Always use `@observe()` decorators** for automatic tracing
2. **Capture trace IDs** immediately after generation for scoring
3. **Use meaningful span names** for dashboard clarity
4. **Call `langfuse.flush()`** before script termination
5. **Store sensitive keys** in `.env`, never in code

## 🔒 Security Notes

- Never commit `.env` file to version control
- Rotate API keys regularly
- Use appropriate Azure RBAC permissions
- Review Langfuse access controls

## 📚 Resources

- [Langfuse Documentation](https://langfuse.com/docs)
- [Azure OpenAI Service](https://azure.microsoft.com/en-us/products/ai-services/openai-service)
- [Langfuse Python SDK](https://langfuse.com/docs/sdk/python)
- [Langfuse Prompt Management](https://langfuse.com/docs/prompts)

## 🤝 Contributing

This is a POC project. For production use:

- Add error handling and retry logic
- Implement async execution for better performance
- Add comprehensive logging
- Create unit and integration tests
- Implement proper secrets management

## 📄 License

This POC is for demonstration purposes. Adjust licensing as needed for your organization.

---

**Last Updated**: May 2026  
**Status**: Proof of Concept  
**Maintainer**: Your Team
