# InsightRAG AI
### Explainable Document Intelligence Platform using RAG and LIME
Explore real use : https://insightai-explainable-document-system.streamlit.app/

InsightRAG AI is a domain-agnostic AI-powered document question-answering system that allows users to upload PDF documents, ask natural-language questions, and receive context-aware answers grounded in the uploaded content.

The system combines Retrieval-Augmented Generation (RAG), Google Gemini, semantic search, and LIME-based explainability to make document interaction more intelligent and interpretable.

## 🚀 Features

- **PDF Document Processing:** Upload and extract text from PDF documents.
- **Retrieval-Augmented Generation (RAG):** Generate answers using relevant passages retrieved from the uploaded document.
- **Semantic Search:** Retrieve contextually relevant document chunks using Sentence Transformers and cosine similarity.
- **LLM Integration:** Generate natural-language answers using the Google Gemini API.
- **Explainable AI (XAI):** Use LIME to estimate word-level influence on semantic similarity between the user query and generated answer.
- **Evidence Retrieval:** Display relevant source passages with PDF page numbers.
- **Interactive Dashboard:** Explore answers, retrieved evidence, and explanation visualizations through Streamlit.
- **Downloadable Results:** Export generated answers and LIME word weights.

## 🧠 System Architecture

```mermaid
flowchart TD
    A[Upload PDF Document] --> B[Extract PDF Text]
    B --> C[Text Chunking]
    C --> D[Sentence Transformer Embeddings]
    E[User Question] --> F[Query Embedding]
    D --> G[Cosine Similarity Search]
    F --> G
    G --> H[Retrieve Relevant Chunks]
    H --> I[Gemini LLM]
    E --> I
    I --> J[Context-Grounded Answer]
    J --> K[LIME Explanation]
    K --> L[Explainability Visualization]
    J --> M[Streamlit Dashboard]
    H --> M
    L --> M
```

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Google Gemini API | LLM-based answer generation |
| Sentence Transformers | Semantic embeddings |
| LangChain Text Splitters | PDF text chunking |
| PyPDF | PDF text extraction |
| LIME | Word-level similarity explainability |
| NumPy | Numerical operations |
| Matplotlib | Visualization |
| Scikit-learn | ML utilities |

## ⚙️ How It Works

1. The user uploads a PDF document.
2. The application extracts text from the PDF.
3. The extracted text is divided into smaller overlapping chunks.
4. Sentence Transformers generate embeddings for the chunks.
5. The user's question is embedded into the same semantic space.
6. Cosine similarity is used to retrieve the most relevant chunks.
7. The retrieved passages are provided as context to the Gemini model.
8. Gemini generates a document-grounded response.
9. LIME estimates the influence of response words on semantic similarity with the query.
10. The application displays the answer, retrieved evidence, and explanation visualization.

## 📂 Project Structure

```text
InsightRAG-AI/
│
├── app.py
├── requirements.txt
├── README.md
│
└── src/
    ├── __init__.py
    ├── rag_pipeline.py
    ├── gemini_model.py
    └── lime_explainer.py
```

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/GirishDewangan06/insightAI--explanable-document-system.git
```

### 2. Navigate to the Project Directory

```bash
cd insightAI--explanable-document-system
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Gemini API Key

Obtain a Gemini API key from Google AI Studio.

Windows PowerShell:

```powershell
$env:GEMINI_API_KEY="your_actual_api_key"
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔐 API Key Security

- Never commit API keys to GitHub.
- Store the Gemini API key as an environment variable during local development.
- For Streamlit Community Cloud deployment, configure `GEMINI_API_KEY` under App Settings → Secrets.

## 📊 Explainability

InsightRAG AI integrates LIME to estimate which words in the generated answer influence its semantic similarity to the user's question.

Positive LIME weights indicate increased similarity, while negative weights indicate decreased similarity under LIME's perturbation-based analysis.

**Note:** These explanations represent semantic similarity influence. They are not calibrated confidence scores, factual correctness measurements, or direct explanations of the Gemini model's internal reasoning.

## 🌐 Deployment

The application can be deployed using Streamlit Community Cloud.

Deployment guide: [Streamlit Community Cloud](https://streamlit.io/cloud)

## 🎯 Use Cases

InsightRAG AI is designed to work with different PDF document types, including:

- Academic research papers
- Educational notes and textbooks
- Legal and policy documents
- Technical documentation
- Business reports
- Tax and regulatory documents

GST documents may be used as sample inputs during testing, but the system is not limited to GST.

## 🔮 Future Improvements

- RAG evaluation using metrics such as faithfulness, answer relevancy, context precision, and context recall.
- Integration with RAGAS or DeepEval.
- Support for multiple PDF documents.
- Improved source citations in generated answers.
- Retrieval evaluation with Precision@K and Recall@K.
- Chat history and conversational memory.
- Advanced document parsing for tables and scanned PDFs.

## 👨‍💻 Author

**Girish Dewangan**

---

⭐ If you find this project interesting, feel free to explore the repository and contribute.
