from rag_engine.processing.section_detector import detect_sections
from rag_engine.processing.paragraph_processor import (
    build_paragraph_documents
)


# Simulated Markdown pages for testing.
pages = [
    {
        "text": """
# 8. Aortic stenosis

Aortic stenosis is a progressive disease
characterized by narrowing of the aortic valve.

## 8.1. Diagnosis

Echocardiography is the key examination
for assessing aortic stenosis.

| Parameter | Value |
|-----------|-------|
| Vmax      | 4.0 m/s |

## 8.2. Treatment

Treatment depends on symptoms and disease severity.
""",
        "metadata": {
            "source": "ESC_2025_Valvular_Heart_Disease.pdf",
            "pdf_page": 36
        }
    }
]

# Step 1: Detect sections and create blocks.
blocks = detect_sections(pages)

print("Total detected blocks:", len(blocks))

# Step 2: Build paragraph documents.
documents = build_paragraph_documents(blocks)

print("Total paragraph documents:", len(documents))
print(
    "Unique IDs:",
    len(set(doc["id"] for doc in documents))
)

# Step 3: Display documents.
for index, doc in enumerate(documents, start=1):

    print(f"\n========== DOCUMENT {index} ==========")
    print("ID:", doc["id"])
    print("CONTENT:")
    print(doc["content"])
    print("METADATA:")
    print(doc["metadata"])
