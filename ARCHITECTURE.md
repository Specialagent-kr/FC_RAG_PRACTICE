# 시스템 아키텍처

RAG 기반 AI 용어 검색 챗봇의 전체 기술 구조.

---

## 1. 전체 시스템 흐름

```mermaid
flowchart TD
    User["사용자\n(브라우저)"]
    UI["public/index.html\nVanilla JS"]
    API["FastAPI 서버\nmain.py\n:8000"]

    subgraph RAG["RAG 파이프라인 (src/)"]
        direction TB
        Engine["rag_engine.py\n멀티 네임스페이스 병렬 검색"]
        Gemini["gemini_client.py\n번역 + 답변 생성"]
        Pinecone["pinecone_client.py\n검색 실행"]
    end

    subgraph PineconeDB["Pinecone Vector DB"]
        direction LR
        NS1["korean-terms\n858 chunks"]
        NS2["technical-guides\n617 chunks"]
        NS3["business-reports\n77 chunks"]
    end

    GeminiAPI["Google Gemini API\ngemini-2.5-flash"]

    User -->|"자연어 질문"| UI
    UI -->|"POST /api/search"| API
    API --> Engine
    Engine -->|"병렬 검색"| Pinecone
    Pinecone -->|"Hybrid Search\n+ BGE Reranking"| NS1 & NS2 & NS3
    NS1 & NS2 & NS3 -->|"관련 청크 반환"| Pinecone
    Pinecone --> Engine
    Engine -->|"컨텍스트 + 질문"| Gemini
    Gemini <-->|"번역 / 답변 생성"| GeminiAPI
    Gemini -->|"한국어 답변"| Engine
    Engine -->|"결과 + 답변"| API
    API -->|"JSON 응답"| UI
    UI -->|"결과 렌더링"| User
```

---

## 2. 데이터 파이프라인

```mermaid
flowchart LR
    subgraph Input["입력"]
        PDF["PDF 파일 7개\ndata/raw/\n638,550자"]
    end

    subgraph Pipeline["데이터 처리"]
        Parse["01_parse.py\nPyMuPDF\n페이지별 텍스트 추출"]
        Chunk["02_chunk.py\nLangChain\nRecursiveCharacterTextSplitter"]
        Upload["03_upload.py\nIntegrated Embedding\nllama-text-embed-v2"]
        Hybrid["04_reindex_hybrid.py\nBM25 IDF 계산\nDense + Sparse 업로드"]
    end

    subgraph Storage["저장소"]
        Parsed["data/parsed/\n파싱 JSON"]
        Chunked["data/chunked/\n청크 JSON\n1,619개"]
        DenseIdx["Pinecone Dense Index\nai-terminology-rag\ncosine metric"]
        HybridIdx["Pinecone Hybrid Index\nai-terminology-rag-hybrid\ndotproduct metric"]
    end

    PDF --> Parse --> Parsed
    Parsed --> Chunk --> Chunked
    Chunked --> Upload --> DenseIdx
    Chunked --> Hybrid --> HybridIdx
```

### 청킹 전략

```mermaid
flowchart TD
    File["PDF 파일명"]
    Check1{파일명에\n'용어'/'glossary'\n포함?}
    Check2{파일명에\n'guide'/'agent'\n포함?}
    Check3{파일명에\n'report'/'trend'\n포함?}

    KT["korean-terms\n400 tokens / overlap 150"]
    TG["technical-guides\n750 tokens / overlap 150"]
    BR["business-reports\n1,000 tokens / overlap 200"]
    DEF["default\n750 tokens / overlap 150"]

    File --> Check1
    Check1 -->|Yes| KT
    Check1 -->|No| Check2
    Check2 -->|Yes| TG
    Check2 -->|No| Check3
    Check3 -->|Yes| BR
    Check3 -->|No| DEF
```

---

## 3. 검색 아키텍처 (Hybrid Search)

```mermaid
flowchart TD
    Query["사용자 쿼리"]

    subgraph Translate["번역 (gemini_client.py)"]
        Lang{영문\n쿼리?}
        Trans["Gemini 번역\n→ 한국어"]
        Keep["원문 유지"]
    end

    subgraph HybridSearch["하이브리드 검색 (pinecone_client.py)"]
        direction LR
        Dense["Dense 벡터\nllama-text-embed-v2\n(Pinecone inference API)"]
        Sparse["BM25 Sparse 벡터\n17,943 토큰 어휘\nk1=1.5, b=0.75"]
        Alpha["Alpha 가중치 적용\nalpha=0.7 (dense)\n1-alpha=0.3 (sparse)"]
        DotProd["Dotproduct 검색\ntop_k=20"]
    end

    Rerank["BGE Reranking\nbge-reranker-v2-m3\ntop_n=5 per namespace"]

    subgraph MultiNS["멀티 네임스페이스 병렬 (rag_engine.py)"]
        NS1P["korean-terms"]
        NS2P["technical-guides"]
        NS3P["business-reports"]
    end

    Merge["결과 병합\n점수순 정렬\n중복 제거 (앞 200자 fingerprint)\ntop_n=10"]

    Query --> Lang
    Lang -->|Yes| Trans --> Alpha
    Lang -->|No| Keep --> Alpha
    Alpha --> Dense & Sparse
    Dense & Sparse --> DotProd
    DotProd --> NS1P & NS2P & NS3P
    NS1P & NS2P & NS3P --> Rerank
    Rerank --> Merge
```

---

## 4. 답변 생성 파이프라인

```mermaid
sequenceDiagram
    participant Client as 클라이언트
    participant API as FastAPI
    participant Engine as rag_engine
    participant Pinecone as Pinecone DB
    participant Gemini as Gemini API

    Client->>API: POST /api/search { query, namespace, top_k }
    API->>Engine: rag_query(query)

    Engine->>Gemini: translate_to_korean(query)
    Gemini-->>Engine: 번역된 쿼리

    par 병렬 네임스페이스 검색
        Engine->>Pinecone: search(korean-terms)
        Engine->>Pinecone: search(technical-guides)
        Engine->>Pinecone: search(business-reports)
    end
    Pinecone-->>Engine: 각 네임스페이스 결과 (BGE 리랭킹 포함)

    Engine->>Engine: 병합 + 중복 제거 + top_n=10

    Engine->>Gemini: generate_answer(query, contexts[:5])
    Note over Gemini: run_in_executor (동기->비동기)
    Gemini-->>Engine: 한국어 답변 (3~5문장)

    Engine-->>API: { results, answer, stats }
    API-->>Client: JSON 응답
```

---

## 5. 평가 아키텍처

```mermaid
flowchart TD
    subgraph RAGAS["RAGAS 평가 (test_search.py)"]
        RF["Faithfulness\n0.9895"]
        RA["Answer Relevancy\n0.6596"]
        RC["Context Precision\n0.6342"]
        RAvg["평균: 0.7611\nGood"]
        RF & RA & RC --> RAvg
    end

    subgraph EvalAgent["Eval Agent (05_rag_eval_agent.py)"]
        ERecall["Recall@5\n0.6250"]
        EPrec["Precision@5\n0.8400"]
        EMRR["MRR\n0.8400"]
        EFaith["Faithfulness\n1.0000"]
        EAR["Answer Relevancy\n0.3667"]
        EAvg["종합: 0.7079\nFair"]
        ERecall & EPrec & EMRR & EFaith & EAR --> EAvg
    end

    PDFs["PDF 7개\n1,619 청크"]
    PineconeDB2["Pinecone\nHybrid Index"]
    GeminiJudge["Gemini\nLLM-as-Judge"]

    PDFs --> PineconeDB2
    PineconeDB2 --> RAGAS & EvalAgent
    GeminiJudge --> RF & RA & RC
    GeminiJudge --> EFaith & EAR
```

---

## 6. 파일 의존성

```mermaid
graph TD
    Config["src/config.py\n환경변수 + 상수"]

    PdfParser["src/pdf_parser.py"]
    Chunker["src/chunker.py"]
    PineconeClient["src/pinecone_client.py\nBM25 + Dense + Hybrid"]
    GeminiClient["src/gemini_client.py\n번역 + 답변"]
    RagEngine["src/rag_engine.py\n멀티 NS 검색"]
    Main["main.py\nFastAPI"]

    S01["scripts/01_parse.py"]
    S02["scripts/02_chunk.py"]
    S03["scripts/03_upload.py"]
    S04["scripts/04_reindex_hybrid.py"]
    S05["scripts/05_rag_eval_agent.py"]

    Config --> PdfParser & Chunker & PineconeClient & GeminiClient & RagEngine
    PdfParser --> S01
    Chunker --> S02
    PineconeClient --> S03 & S04
    PineconeClient --> RagEngine
    GeminiClient --> RagEngine
    RagEngine --> Main & S05
```

---

## 핵심 설계 결정

| 결정 | 선택 | 이유 |
|------|------|------|
| 임베딩 | Pinecone integrated (`llama-text-embed-v2`) | 업로드와 검색을 단일 API로 처리, 별도 임베딩 서버 불필요 |
| 검색 방식 | Hybrid (dense + BM25 sparse) | 의미 검색 + 키워드 정확도 동시 확보 |
| 리랭킹 | BGE-reranker-v2-m3 | Pinecone inference API 내장, 추가 인프라 불필요 |
| LLM 동기화 | ThreadPoolExecutor + run_in_executor | google-generativeai SDK가 동기 전용, FastAPI async와 충돌 방지 |
| 네임스페이스 분리 | 3개 NS 병렬 검색 후 병합 | 문서 유형별 청킹 전략 차별화 + 검색 범위 전체 커버 |
| 중복 제거 | 앞 200자 fingerprint | 동일 청크가 여러 NS에서 반환될 때 중복 제거 |
