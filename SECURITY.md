# Security and data handling

API keys belong in a local `.env` file. `.env.example` contains placeholders only. If a key is exposed, revoke it with its provider and replace it locally.

Indexing and retrieval run locally. Answer generation sends the question and selected document passages, filenames and page metadata to the configured Gemini API. Only use documents you are authorized to process through that service.

Never load untrusted pickle checkpoints or indexes. Benchmark checkpoint files are generated locally, not distributed in this repository. Run document processing with normal user privileges. PDF text and generated answers are untrusted content; the application does not provide a sandbox for document instructions or a factual-citation verifier.
