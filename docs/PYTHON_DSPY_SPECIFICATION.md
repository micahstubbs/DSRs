# Python DSPy - Formal Specification

**Version Reference:** DSPy 2.6+ / 3.1.0
**Date:** 2026-02-10
**Status:** Reference Document (describes the original Python implementation)

---

## 1. Introduction

### 1.1 Purpose

DSPy (Declarative Self-improving Python) is a framework for programming -- not prompting -- language models. It allows iterative building of modular AI systems and offers algorithms for optimizing their prompts and weights, whether building simple classifiers, sophisticated RAG pipelines, or Agent loops.

### 1.2 Core Philosophy

DSPy separates the *flow* of a program (defined by modules) from the *parameters* of each step (LM prompts and weights). This separation enables systematic optimization rather than manual prompt engineering.

### 1.3 Four Pillars

1. **Language Models (LMs)**: Configurable LM backends
2. **Signatures & Modules**: Declarative input/output specifications and composable prompting strategies
3. **Optimizers (Teleprompters)**: LM-driven algorithms that tune prompts and/or weights
4. **Assertions & Refinement**: Computational constraints for self-refining pipelines

---

## 2. Language Model Configuration

### 2.1 LM Setup

```python
import dspy

# Configure a language model
lm = dspy.LM('openai/gpt-4o-mini', temperature=0.7)
dspy.configure(lm=lm)

# Or use local models
lm = dspy.LM('ollama_chat/llama3', api_base='http://localhost:11434')
```

### 2.2 Supported Providers

- **OpenAI**: GPT-4, GPT-4o, GPT-4o-mini, o1, o3, etc.
- **Anthropic**: Claude 3/3.5/4 family
- **Google**: Gemini Pro, Flash
- **Cohere**: Command family
- **Groq**: LLaMA, Mixtral accelerated inference
- **Together AI**: Open-source model hosting
- **Anyscale**: Scalable LM serving
- **Ollama**: Local model inference
- **vLLM**: High-throughput local serving
- **Databricks**: Enterprise LM serving
- **NVIDIA NIM**: NVIDIA inference microservices
- **AWS Bedrock**: AWS-hosted models
- **Azure OpenAI**: Azure-hosted OpenAI models
- **HuggingFace**: Transformers and TGI
- Any LiteLLM-compatible provider

### 2.3 LM Features

- **Caching**: Automatic disk-based caching of LM responses
- **Cache bypass**: `rollout_id` parameter and `temperature=1.0` for fresh responses
- **Cache configuration**: `dspy.configure_cache()` for custom cache settings
- **Token tracking**: `dspy.configure(track_usage=True)` for usage monitoring
- **Streaming**: `dspy.streamify()` for streaming responses
- **Async**: `dspy.asyncify()` for async execution
- **Multi-LM**: Different LMs for different modules via context managers

---

## 3. Signatures

### 3.1 Definition

Signatures define the input/output behavior of a module. They specify *what* the module should do, not *how*.

### 3.2 Inline Signatures

```python
# Short-form: "input -> output"
classify = dspy.Predict("sentence -> sentiment: bool")

# With descriptions
summarize = dspy.Predict("document: str -> summary: str")
```

### 3.3 Class-based Signatures

```python
class BasicQA(dspy.Signature):
    """Answer questions with short factual answers."""

    question: str = dspy.InputField(desc="a question to answer")
    answer: str = dspy.OutputField(desc="a short factual answer")
```

### 3.4 Field Types

- `dspy.InputField(desc=..., prefix=..., format=...)`: Marks an input field
- `dspy.OutputField(desc=..., prefix=..., format=...)`: Marks an output field

### 3.5 Supported Types

- `str`: String (default)
- `int`, `float`: Numeric
- `bool`: Boolean
- `list[T]`: Lists
- `dict[str, T]`: Dictionaries
- `Literal["a", "b", "c"]`: Constrained choices
- Custom Pydantic models: Complex structured output
- `dspy.Image`: Multimodal image input

### 3.6 Signature Features

- **Docstrings as instructions**: Class docstring becomes the task instruction
- **Field descriptions**: `desc` parameter provides LM context
- **Field prefixes**: Custom prefixes for prompt rendering
- **Constraints**: Via Pydantic validators or field metadata

---

## 4. Modules

### 4.1 Core Prediction Modules

#### 4.1.1 dspy.Predict

Basic predictor. Handles the key forms of learning (storing instructions, demonstrations, and LM weight updates).

```python
predict = dspy.Predict(BasicQA)
result = predict(question="What is the capital of France?")
print(result.answer)
```

**Learnable parameters**: Instructions, demonstrations (few-shot examples).

#### 4.1.2 dspy.ChainOfThought

Teaches the LM to think step-by-step before committing to the response. Automatically adds a `reasoning` output field.

```python
cot = dspy.ChainOfThought(BasicQA)
result = cot(question="What is 2+2?")
print(result.reasoning)  # Step-by-step reasoning
print(result.answer)     # Final answer
```

#### 4.1.3 dspy.ProgramOfThought

Teaches the LM to output executable code, whose execution results dictate the response. Useful for mathematical and computational problems.

```python
pot = dspy.ProgramOfThought(MathSignature)
result = pot(question="What is the 10th Fibonacci number?")
```

#### 4.1.4 dspy.ReAct

An agent module that can use tools to implement the given signature. Implements the Reasoning + Acting paradigm.

```python
react = dspy.ReAct(QASignature, tools=[search_tool, calculator_tool])
result = react(question="What is the population of the largest city in Japan?")
```

#### 4.1.5 dspy.MultiChainComparison

Compares multiple outputs from ChainOfThought to produce a final prediction.

```python
mcc = dspy.MultiChainComparison(BasicQA, M=3)
```

#### 4.1.6 dspy.Retrieve

Retrieval module for connecting to retrieval models and vector databases.

```python
retrieve = dspy.Retrieve(k=3)
passages = retrieve(query="What is machine learning?").passages
```

**Supported retrieval backends**:
- ColBERTv2
- Pinecone
- Weaviate
- Chroma
- Qdrant
- Milvus
- Faiss
- Snowflake Cortex
- Custom retrieval models

#### 4.1.7 dspy.CodeAct

Code-based action module that executes custom functions.

```python
act = dspy.CodeAct("n -> factorial", tools=[factorial_fn])
```

#### 4.1.8 dspy.RLM (Recursive Language Model)

Explores large contexts through a sandboxed Python REPL with recursive sub-LLM calls. For contexts too large to fit in a single prompt.

#### 4.1.9 dspy.Reasoning

Captures native reasoning from reasoning-capable models (e.g., o1, o3).

### 4.2 Composition & Refinement Modules

#### 4.2.1 dspy.Parallel

Concurrent execution of multiple modules or multiple calls to the same module.

```python
parallel = dspy.Parallel(num_threads=4)
results = parallel(
    [dspy.Predict(QA)] * 4,
    [{"question": q} for q in questions]
)
```

#### 4.2.2 dspy.BestOfN

Generates multiple predictions and selects the best one based on an evaluation metric.

```python
best = dspy.BestOfN(module=cot, N=5, metric=my_metric)
result = best(question="...")
```

#### 4.2.3 dspy.Refine

Runs a module up to N times, generating feedback after each attempt and using it as hints for subsequent runs.

```python
refined = dspy.Refine(
    module=cot,
    N=3,
    reward_fn=my_metric
)
result = refined(question="...")
```

#### 4.2.4 dspy.Ensemble

Ensembles a set of DSPy programs, using the full set or randomly sampling a subset.

```python
ensemble = dspy.Ensemble(programs=[prog1, prog2, prog3], reduce_fn=majority_vote)
```

### 4.3 Module Composition

Modules can be composed into larger programs (similar to PyTorch `nn.Module`):

```python
class RAG(dspy.Module):
    def __init__(self, num_passages=3):
        self.retrieve = dspy.Retrieve(k=num_passages)
        self.generate = dspy.ChainOfThought(GenerateAnswer)

    def forward(self, question):
        context = self.retrieve(question).passages
        return self.generate(context=context, question=question)
```

### 4.4 Module Features

- **Learnable parameters**: Prompts, demonstrations, and LM weights
- **Save/Load**: `module.save(path)` / `module.load(path)` (JSON or cloudpickle)
- **Named predictors**: `module.named_predictors()` for introspection
- **Parameter access**: `module.parameters()` for optimization
- **Deep copy**: For creating independent module copies during optimization

---

## 5. Optimizers (Teleprompters)

### 5.1 Optimizer Interface

```python
optimizer = dspy.SomeOptimizer(metric=my_metric, **config)
optimized_program = optimizer.compile(program, trainset=train_data)
```

### 5.2 Few-Shot Example Optimizers

#### 5.2.1 LabeledFewShot

Constructs few-shot examples from provided labeled data.

```python
optimizer = dspy.LabeledFewShot(k=8)
optimized = optimizer.compile(program, trainset=train_data)
```

#### 5.2.2 BootstrapFewShot

Generates execution traces and keeps successful ones as demonstrations.

```python
optimizer = dspy.BootstrapFewShot(
    metric=my_metric,
    max_bootstrapped_demos=4,
    max_labeled_demos=4,
    max_rounds=1
)
optimized = optimizer.compile(program, trainset=train_data)
```

#### 5.2.3 BootstrapFewShotWithRandomSearch (BootstrapRS)

Applies BootstrapFewShot multiple times with random search over generated demonstrations.

```python
optimizer = dspy.BootstrapFewShotWithRandomSearch(
    metric=my_metric,
    max_bootstrapped_demos=4,
    num_candidate_programs=16,
    num_threads=6
)
optimized = optimizer.compile(program, trainset=train_data)
```

#### 5.2.4 BootstrapFewShotWithOptuna

Uses Bayesian optimization via Optuna to select optimal demonstration sets.

```python
optimizer = dspy.BootstrapFewShotWithOptuna(
    metric=my_metric,
    max_bootstrapped_demos=4,
    num_candidate_programs=25
)
optimized = optimizer.compile(program, trainset=train_data)
```

#### 5.2.5 KNNFewShot

Uses nearest-neighbor demonstrations as the trainset for bootstrapping.

```python
optimizer = dspy.KNNFewShot(k=3, trainset=train_data)
optimized = optimizer.compile(program, trainset=train_data)
```

### 5.3 Instruction Optimizers

#### 5.3.1 COPRO

Generates and refines instructions using coordinate ascent (hill-climbing).

```python
optimizer = dspy.COPRO(
    metric=my_metric,
    breadth=10,
    depth=3
)
optimized = optimizer.compile(program, trainset=train_data)
```

#### 5.3.2 MIPROv2

Advanced optimizer that jointly optimizes instructions and few-shot examples using Bayesian Optimization.

```python
optimizer = dspy.MIPROv2(
    metric=my_metric,
    auto="medium",  # "light", "medium", or "heavy"
    num_candidates=10,
    num_trials=20
)
optimized = optimizer.compile(program, trainset=train_data)
```

**Features**:
- Bootstraps few-shot example candidates
- Proposes instructions grounded in task dynamics
- Uses Bayesian Optimization for optimal combinations
- Auto-configuration for easy use

#### 5.3.3 SIMBA (Stochastic Introspective Mini-Batch Ascent)

Uses stochastic mini-batch sampling to identify challenging examples, then applies LLM introspection to generate improvement rules.

```python
optimizer = dspy.SIMBA(
    metric=my_metric,
    max_steps=10,
    batch_size=50
)
optimized = optimizer.compile(program, trainset=train_data)
```

#### 5.3.4 GEPA (Genetic-Pareto Optimization)

Reflective optimizer that adaptively evolves textual components using genetic algorithms and Pareto optimization. Supports text feedback for guided optimization.

```python
optimizer = dspy.GEPA(
    metric=my_metric,
    num_generations=5,
    population_size=10
)
optimized = optimizer.compile(program, trainset=train_data)
```

**Features**:
- Multi-objective optimization via Pareto frontier
- Text feedback integration for guided evolution
- Reflective introspection for failure analysis
- Sample-efficient optimization

### 5.4 Fine-Tuning & RL Optimizers

#### 5.4.1 BootstrapFinetune

Distills a prompt-based program into weight updates (fine-tuning).

```python
optimizer = dspy.BootstrapFinetune(metric=my_metric)
optimized = optimizer.compile(program, trainset=train_data)
```

#### 5.4.2 BetterTogether

Composes multiple optimizers for iterative improvement.

```python
optimizer = dspy.BetterTogether(
    optimizers=[dspy.MIPROv2, dspy.BootstrapFinetune],
    metric=my_metric
)
optimized = optimizer.compile(program, trainset=train_data)
```

---

## 6. Evaluation

### 6.1 Metrics

Metrics are functions that score predictions:

```python
# Simple boolean metric
def validate_answer(example, pred, trace=None):
    return example.answer.lower() == pred.answer.lower()

# Numeric metric
def answer_quality(example, pred, trace=None):
    return compute_f1(example.answer, pred.answer)

# LLM-as-judge metric
class AnswerQuality(dspy.Signature):
    """Judge the quality of an answer."""
    question: str = dspy.InputField()
    answer: str = dspy.InputField()
    quality: float = dspy.OutputField()
```

### 6.2 Built-in Metrics

- `dspy.evaluate.SemanticF1`: Semantic F1 score for RAG evaluation
- Custom LLM-as-judge metrics via signatures

### 6.3 Evaluate Class

```python
evaluator = dspy.Evaluate(
    devset=dev_data,
    metric=my_metric,
    num_threads=4,
    display_progress=True,
    display_table=5
)
score = evaluator(program)
```

---

## 7. Assertions & Constraints (Legacy)

### 7.1 dspy.Assert (Legacy)

Hard constraint that triggers backtracking on failure:

```python
dspy.Assert(
    len(pred.answer) < 100,
    "Answer must be under 100 characters"
)
```

### 7.2 dspy.Suggest (Legacy)

Soft constraint that provides feedback without failing:

```python
dspy.Suggest(
    is_factual(pred.answer),
    "Answer should be factually correct"
)
```

### 7.3 Modern Replacement

In DSPy 2.6+, `dspy.Refine` and `dspy.BestOfN` replace the assertion mechanism with more composable patterns.

---

## 8. Adapters

### 8.1 Purpose

Adapters map signatures to prompts. They control how input/output fields are rendered in the LM prompt.

### 8.2 Available Adapters

- **ChatAdapter** (default): Standard chat-based prompt formatting
- **JSONAdapter**: JSON-structured prompts and outputs
- **XMLAdapter**: XML-structured prompts and outputs

### 8.3 Custom Adapters

Users can implement custom adapters for specialized prompt formats.

---

## 9. Data Handling

### 9.1 Examples

```python
# Create examples
example = dspy.Example(question="What is ML?", answer="Machine Learning")

# Set input keys
example = example.with_inputs("question")
```

### 9.2 Dataset Loading

- Built-in support for HuggingFace datasets
- JSON/JSONL file loading
- CSV loading
- Custom dataset classes

---

## 10. Retrieval Models

### 10.1 Built-in RM Integrations

| Retrieval Model | Description |
|----------------|-------------|
| ColBERTv2 | Neural retrieval model |
| Pinecone | Vector database |
| Weaviate | Vector search engine |
| Chroma | Embedding database |
| Qdrant | Vector similarity search |
| Milvus | Vector database |
| Faiss | Facebook AI Similarity Search |
| Snowflake Cortex | Snowflake's AI service |
| You.com | Web search API |
| Databricks | Databricks vector search |
| Neo4j | Graph database retrieval |
| Custom | Any retrieval backend via interface |

### 10.2 Retriever Interface

```python
class MyRetriever(dspy.Retrieve):
    def forward(self, query: str, k: int = None) -> list[str]:
        # Custom retrieval logic
        pass
```

---

## 11. Streaming & Async

### 11.1 Streaming

```python
program = dspy.streamify(my_program)
for chunk in program(question="..."):
    print(chunk, end="")
```

### 11.2 Async Execution

```python
async_program = dspy.asyncify(my_program)
result = await async_program(question="...")
```

---

## 12. Saving & Loading

### 12.1 JSON Format

```python
# Save optimized program
program.save("optimized_program.json")

# Load
loaded_program = MyProgram()
loaded_program.load("optimized_program.json")
```

### 12.2 Pickle Format

```python
import cloudpickle
with open("program.pkl", "wb") as f:
    cloudpickle.dump(program, f)
```

---

## 13. Multimodal Support

### 13.1 Image Input

```python
class ImageQA(dspy.Signature):
    image: dspy.Image = dspy.InputField()
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()

qa = dspy.Predict(ImageQA)
result = qa(image=dspy.Image.from_url("..."), question="What is in this image?")
```

---

## 14. Advanced Features

### 14.1 Context Managers

```python
# Use different LMs for different parts
with dspy.context(lm=gpt4):
    result = expensive_module(...)

with dspy.context(lm=gpt3):
    result = cheap_module(...)
```

### 14.2 Thread Safety

DSPy supports concurrent execution with thread-safe settings via context variables.

### 14.3 Logging & Debugging

- Built-in logging for LM calls
- Trace inspection for debugging pipelines
- `dspy.inspect_history(n=1)` for viewing recent LM interactions

### 14.4 Token Usage Tracking

```python
dspy.configure(track_usage=True)
# ... run program ...
usage = dspy.get_usage()
```

---

## 15. Ecosystem & Integrations

### 15.1 Framework Integrations

- **LangChain**: Interoperability via adapters
- **LlamaIndex**: Retrieval integration
- **Weights & Biases**: Experiment tracking
- **MLflow**: Model management

### 15.2 Deployment

- REST API serving
- Batch processing
- Cloud deployment (AWS, GCP, Azure)

---

*End of specification.*
