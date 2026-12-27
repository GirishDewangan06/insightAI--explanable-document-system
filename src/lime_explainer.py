
import numpy as np
from sentence_transformers import util
from lime.lime_text import LimeTextExplainer


def explain_similarity(query, response, embedder):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not isinstance(response, str) or not response.strip():
        raise ValueError("Response must be a non-empty string.")

    if embedder is None:
        raise ValueError("Embedding model is not available.")

    query_embedding = embedder.encode(
        query.strip(),
        convert_to_tensor=True,
        show_progress_bar=False
    )

    explainer = LimeTextExplainer(
        class_names=["Less similar", "More similar"]
    )

    def predict(texts):
        texts = [
            text if isinstance(text, str) else str(text)
            for text in texts
        ]

        embeddings = embedder.encode(
            texts,
            convert_to_tensor=True,
            batch_size=32,
            show_progress_bar=False
        )

        similarities = util.cos_sim(
            query_embedding,
            embeddings
        )[0].cpu().numpy()

        similarities = np.clip(similarities, 0.001, 0.999)

        probabilities = np.column_stack(
            (1 - similarities, similarities)
        )

        return probabilities

    explanation = explainer.explain_instance(
        response.strip(),
        predict,
        num_features=10,
        num_samples=500
    )

    return explanation
