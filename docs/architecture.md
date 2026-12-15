# Application architecture

The selected v1.3.1 application processes one PDF at a time. Text and page images serve different roles. Search can use either representation. B1's reader sees the selected images and, where available, a short filing-specific fiscal note. The agent can request additional images and text.

```mermaid
flowchart TD
    PDF["Upload or select PDF"] --> DOC["Validate, hash and open PDF"]
    DOC --> TXT["Native page text or English OCR"]
    TXT --> CACHE["Page text cache by content and policy"]
    CACHE --> BM["BM25 keyword index"]
    CACHE --> FY["Filing-specific fiscal note"]
    DOC --> IDX["Optional visual indexing of rendered pages"]
    IDX --> EMB["ColQwen2 page embeddings"]
    Q["Question"] --> SEARCH["Rank pages"]
    BM --> SEARCH
    EMB --> SEARCH
    SEARCH --> TOP["Top four pages"]
    TOP --> B1["B1 · one image-reading call"]
    TOP --> AG["Agent · bounded tool loop"]
    FY --> B1
    FY --> AG
    AG --> TOOLS["Search, read, zoom, extract text, calculate"]
    TOOLS --> AG
    B1 --> CHECK["Check structured reply, citations and grounding"]
    AG --> CHECK
    CACHE --> CHECK
    CHECK --> UI["Answer or abstention, cited PDF pages and trace"]
```

**Opening and indexing.** B1App validates size and page count. Uploaded filenames supply display names. File content identifies the stored PDF. Pages with little usable native text or an unreadable text layer go through OCR. Up to four spawned workers respect the CPU quota. An atomic page-text cache includes the PDF digest, extraction policy and renderer version. A separate visual store checks the document and encoder condition. Building visual embeddings for a new filing has a cold cost. Search uses ColQwen2 MaxSim when the compatible index and query representation are available, otherwise BM25 reports the fallback reason. [Implementation](../src/visualdoc/app.py) · [Visual index](../src/visualdoc/visual_index.py)

**Reading and verification.** B1 ranks once, renders the top pages, checks the request budget and requests a structured answer. The optional agent starts from the same four pages and chooses its own next tool or finish action. Its limits include eight model calls, twelve distinct page images and a 45-second episode deadline. Calculation checks link operands to page evidence before evaluating a restricted expression. They do not establish which fiscal period the user meant. The UI shows citations, grounding checks and page images. A text match can fail for a correct visual answer. A valid citation can accompany an incorrect one. [B1 pipeline](../src/visualdoc/pipeline.py) · [Agent](../src/visualdoc/agent.py) · [Calculator](../src/visualdoc/calculator.py)

**Serving.** Streamlit wraps B1App. Histories are per document within a browser session. The readers answer each question independently. The optional conversation layer ([conversation.py](../src/visualdoc/conversation.py), product-facing, not evaluated) works around them without changing them. For a follow-up, one text call rewrites the message into a standalone question; the reader never sees earlier replies. After a verified answer, one text call words it as a reply. The reply is shown only if every figure and scale word in it occurs in the verified answer, the quotes found on their pages, the cited pages' text or the calculation; it keeps at least one figure of the answer, cites only cited pages ([p. N]) and contains no link. Otherwise the verified answer is shown as given. These checks catch invented numbers, not a correct number attached to the wrong year or a reversed direction. Both calls are charged to the same ledger; successful ones are cached. A failed rewrite falls back to the message as typed. Offline, neither runs. The process shares model resources, a spend ledger and disk caches. Offline and paid B1 replies use separate files. The application records retrieval and model identity, request budgets and timing. Use the demo in a trusted, access-controlled session with documents suitable for local storage. [User guide](application.md)

**Research boundary.** Early notebooks rebuild individual retrieval and reader operations and measure them on saved inputs. Later financial evaluations run version-pinned application code. The historical E8 B1 request-and-reply baseline, the newer Onyxia application and the v1.4.0 calculator candidate have separate provenance. The v1.3.1 demo and the consolidation comparison must resolve different calculator implementations. [Version records](../experiments/specs/app_v1.3.1.json) · [Reproduction](reproducibility.md)
