# Learning Roadmap and Capability Boundaries

## Implemented modules

- AI Foundations and core Artificial Intelligence concepts courses.
- Python fundamentals examples with expected outputs (no arbitrary execution).
- Six mathematics foundations topics plus live NumPy operations.
- Supervised linear regression and logistic classification, plus unsupervised k-means.
- Deep-learning XOR MLP, tiny 4×4 CNN, vanilla RNN, gated LSTM and GRU sequence classification plus compact autoencoder training with backpropagation/backpropagation through time.
- Conceptual ANN, CNN, RNN, LSTM, GRU, autoencoder, GAN and diffusion architecture explorer.
- Transformer processing pipeline, regex and corpus-trained byte-level BPE tokenizers, attention demonstration, causal masking and sinusoidal positions.
- Encoder-only, decoder-only and encoder-decoder architecture visualizer.
- PPMI + SVD embeddings from a supplied corpus.
- Word-level bigram baseline plus a trainable one-block character-level Transformer language model with learned embeddings, causal self-attention, backpropagation and autoregressive generation.\n- Toy one-dimensional GAN trained adversarially against a synthetic Gaussian distribution, with generator/discriminator loss traces.\n- DDPM-style forward noising visualizer plus a trained one-dimensional noise-prediction MLP and toy reverse sampler; no image denoiser is provided.
- TF-IDF RAG baseline plus Gemini semantic embeddings, cosine retrieval and source-grounded Gemini answer generation.
- Authenticated, per-user persistent SQLite vector store with exact cosine search, upsert and delete APIs.
- Labelled RAG retrieval evaluation using Precision@k, Recall@k, Mean Reciprocal Rank and Hit Rate.
- Deterministic safe agent simulator plus optional Gemini function-calling agent restricted to three allowlisted local tools and a maximum of three tool rounds.
- 28-question assessment bank and SQLite lesson progress.
- Optional Gemini tutor.
- Username/password accounts with salted PBKDF2 hashes, signed expiring bearer tokens, and per-user lesson progress (guest progress retained).
- Docker Compose self-hosting baseline with Nginx frontend/API proxy, configurable persistent SQLite path and named data volume; both images are built in CI.

## Explicitly not implemented yet

These are future capabilities, not hidden or implied features:

1. A pretrained GPT/LLM model with large-scale pretrained weights and production-quality text generation; the current Tiny GPT is trained from scratch on a small user corpus.
2. GPT-compatible pretrained tokenizer (including exact GPT-2/tiktoken vocabulary and merge ranks) and pretrained token embeddings.
3. Training or fine-tuning larger transformer models.
4. Pretrained Word2Vec, GloVe, FastText and sentence-transformer comparison.
5. Production-scale approximate-nearest-neighbour vector database integrations such as FAISS, Chroma or Pinecone, plus embedding caching. The current SQLite exact-search store is for small educational collections.
6. Automated RAG factuality and citation precision/recall evaluation. Retrieval ranking metrics are now available for a single labelled query; aggregate benchmark datasets and automated evaluation remain future work.
7. A more capable autonomous LLM agent with durable task memory, multi-step planning, carefully reviewed external integrations and human approval. The current Gemini tool agent is bounded to three local tools and three rounds.
8. Isolated Python execution with process, memory, time, filesystem and network restrictions.
9. Numerical training labs for image GANs and image-scale diffusion models; the forward diffusion process is visualized, but no denoiser is trained. A compact four-feature autoencoder now trains on a synthetic correlated dataset; larger denoising and image autoencoders remain future work. A tiny CNN, vanilla RNN, LSTM and GRU now train on synthetic teaching tasks; general image datasets, deeper CNNs and larger sequence datasets remain future work.
10. Managed production database, public deployment automation, monitoring, distributed rate limiting, abuse protection, backup/restore drills and full authorization review for all private resources. Docker Compose self-hosting and a basic in-process limiter are implemented, but they are not a substitute for these production controls.

## Quality gates

A feature is considered complete only when:

- It has a real implementation rather than a placeholder.
- Input validation and failure handling are included.
- Relevant backend tests are added.
- The frontend production build passes.
- Its educational limitations are stated accurately.
- The pull request is merged into `main` only after checks pass.
