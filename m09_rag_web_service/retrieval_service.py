import math
from embedding_service import create_embedding, prepare_question_for_embedding

WEIGHTS = {"name": 0.3, "career": 0.4, "full": 0.3}

def cosine_similarity(vector_a, vector_b):
    if len(vector_a) != len(vector_b):
        raise ValueError("임베딩 차원이 다릅니다.")
    dot = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

def retrieve_docs_by_embedding(client, doc_index, question, top_k):
    question_embedding = create_embedding(client, prepare_question_for_embedding(question))
    results = []
    for item in doc_index:
        scores = {}
        for perspective in WEIGHTS:
            scores[perspective] = cosine_similarity(question_embedding, item["embeddings"][perspective])
        similarity = sum(scores[key] * WEIGHTS[key] for key in WEIGHTS)
        results.append({"similarity": similarity, "scores": scores, "document": item["document"]})
    results.sort(key=lambda result: result["similarity"], reverse=True)
    for item in results[:top_k]:
        print(item["document"]["title"], {k: round(v, 3) for k, v in item["scores"].items()}, "종합:", round(item["similarity"], 3))
    return results[:top_k]

def filter_results_by_similarity(retrieval_results, min_similarity):
    return [result for result in retrieval_results if result["similarity"] >= min_similarity]
