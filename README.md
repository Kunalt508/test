#  AI Voice Interview Assistant
##  Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Browser (Client-Side)                    │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  Voice Input Stream → Text Transcript                        │
│         ↓                                                     │
│  ┌──────────────────┐          ┌────────────────────┐       │
│  │  MiniLM Encoder  │          │     T5-small       │       │
│  │                  │          │                    │       │
│  │                  │          │                    │       │
│  │  • Topic detect  │          │  • Abstractive     │       │
│  │  • Embeddings    │          │    summarization  │       │
│  └─────┬────────────┘          └─────────┬──────────┘       │
│        ↓                                  ↓                  │
│  ┌──────────────┐              ┌──────────────────┐         │
│  │ Pause Detect │              │  Summary Display │         │
│  │   + Fillers  │              │                  │         │
│  └──────────────┘              └──────────────────┘         │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```
##  Project Structure

```
voice-interview-ai/
├── index.html                  # Main UI
├── style.css                   # Styling
├── app.js                      # Application orchestration
├── js/
│   ├── embedder.js            # MiniLM encoder (topic detection)
│   ├── summarizer.js          # DistilBART-CNN (abstractive summarization)
│   └── utils.js               # Utilities (split, fillers, pause)
├── models/
│   ├── encoder/               # MiniLM models
│   │   ├── model_quantized.onnx
│   │   ├── tokenizer.json
│   │   └── config.json
│   └── summarizer/            # T5-small models
│       ├── encoder_model_quantized.onnx
│       ├── decoder_model_quantized.onnx
│       ├── tokenizer.json
│       └── config.json
├── model_preparation.ipynb    # Colab notebook for model prep
└── README.md                  # This file
```

## How It Works

### Summarization Pipeline

1. **Text Accumulation**: Interview transcript grows in real-time
2. **Sentence Splitting**: Text divided into sentences
3. **Tokenization**: Text converted to token IDs using T5 tokenizer (with "summarize: " prefix)
4. **Encoder Pass**: Input tokens → encoder hidden states (context)
5. **Decoder Generation**: Autoregressive decoding with greedy search
6. **Detokenization**: Token IDs → human-readable summary
7. **Display**: Abstractive summary with compression stats

### Filler Insertion

1. **Pause Detection**: Monitor 1.2s silence in token stream
2. **Topic Classification**: Analyze recent sentence using MiniLM embeddings
3. **Semantic Matching**: Classify into 6 topic categories
4. **Phrase Selection**: Choose contextual filler from topic-specific library
5. **Display**: Show filler in UI with topic label


