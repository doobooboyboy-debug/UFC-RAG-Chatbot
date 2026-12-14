import json
from google.genai import types
from config import EMBEDDING_DIMENSION, EMBEDDING_MODEL_NAME, EMD_PATH

INDEX_VERSION = 2

def prepare_question_for_embedding(question):
    return f"task: question answering | query: {question}"

def prepare_document_for_embedding(document):
    # 세 가지 관점으로 문서를 나눈다.
    return {
        "name": f"선수 이름: {document['title']} ({document['english_name']})",
        "career": f"{document['title']} | {document['category']} | {document['style']} | {document['content']}",
        "full": json.dumps(document, ensure_ascii=False)
    }

def create_embedding(client, text):
    result = client.models.embed_content(
        model=EMBEDDING_MODEL_NAME, contents=text,
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSION)
    )
    return result.embeddings[0].values

def create_document_index(client, docs):
    doc_index = []
    for i, doc in enumerate(docs, 1):
        print(f"임베딩 생성 {i}/{len(docs)}: {doc['title']}")
        vectors = {}
        for perspective, text in prepare_document_for_embedding(doc).items():
            vectors[perspective] = create_embedding(client, text)
        doc_index.append({"document": doc, "embeddings": vectors})
    return doc_index

def save_document_index(doc_index):
    data = {"version": INDEX_VERSION, "embedding_model": EMBEDDING_MODEL_NAME,
            "embedding_dimension": EMBEDDING_DIMENSION, "item": doc_index}
    EMD_PATH.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print("임베딩 저장:", EMD_PATH)

def load_saved_index():
    return json.loads(EMD_PATH.read_text(encoding="utf-8"))

def load_or_create_doc_index(client, docs):
    if EMD_PATH.exists():
        data = load_saved_index()
        if (data.get("version") == INDEX_VERSION
            and data.get("embedding_model") == EMBEDDING_MODEL_NAME
            and data.get("embedding_dimension") == EMBEDDING_DIMENSION
            and [item["document"] for item in data["item"]] == docs):
            print("저장된 임베딩 사용")
            return data["item"]
    doc_index = create_document_index(client, docs)
    save_document_index(doc_index)
    return doc_index
