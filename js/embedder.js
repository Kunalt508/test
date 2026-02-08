/**
 * MiniLM Sentence Embedder
 * For topic classification and filler detection
 */

let session = null;
let tokenizer = null;

/**
 * Load tokenizer from tokenizer.json
 */
async function loadTokenizer(tokenizerPath) {
    try {
        const response = await fetch(tokenizerPath);
        const tokenizerData = await response.json();
        
        // Extract vocab
        const vocab = tokenizerData.model.vocab;
        
        console.log(`✓ Tokenizer loaded with ${Object.keys(vocab).length} tokens`);
        
        return { vocab, tokenizerData };
    } catch (error) {
        console.error('Failed to load tokenizer:', error);
        throw error;
    }
}

/**
 * Tokenize text using WordPiece algorithm (simplified)
 */
function tokenize(text, vocab) {
    const cleaned = text.toLowerCase().trim();
    const words = cleaned.split(/\s+/);
    
    const tokens = [101]; // [CLS] token
    
    for (const word of words) {
        // Try exact match
        if (vocab[word]) {
            tokens.push(vocab[word]);
        } else {
            // Try with ## prefix for subwords
            let found = false;
            for (let i = word.length; i > 0; i--) {
                const subword = word.substring(0, i);
                if (vocab[subword]) {
                    tokens.push(vocab[subword]);
                    // Try to tokenize rest
                    const rest = word.substring(i);
                    if (rest && vocab[`##${rest}`]) {
                        tokens.push(vocab[`##${rest}`]);
                    }
                    found = true;
                    break;
                }
            }
            
            // Fallback: character-level or UNK
            if (!found) {
                for (const char of word) {
                    const tokenId = vocab[char] || vocab['[UNK]'] || 100;
                    tokens.push(tokenId);
                }
            }
        }
    }
    
    tokens.push(102); // [SEP] token
    
    return tokens;
}

/**
 * Mean pooling with attention mask
 */
function meanPooling(output, attentionMask, embeddingDim) {
    const embedding = new Array(embeddingDim).fill(0);
    let count = 0;
    
    const batchSize = 1;
    const seqLen = attentionMask.length;
    
    for (let i = 0; i < seqLen; i++) {
        if (attentionMask[i] === 1) {
            for (let j = 0; j < embeddingDim; j++) {
                embedding[j] += output.data[i * embeddingDim + j];
            }
            count++;
        }
    }
    
    // Average (with safety check for division by zero)
    if (count > 0) {
        for (let j = 0; j < embeddingDim; j++) {
            embedding[j] /= count;
        }
    } else {
        console.warn('No valid tokens for pooling, returning zero vector');
    }
    
    return embedding;
}

/**
 * Normalize embedding vector
 */
function normalize(embedding) {
    const norm = Math.sqrt(embedding.reduce((sum, val) => sum + val * val, 0));
    return embedding.map(val => val / norm);
}

/**
 * Load the ONNX model for embeddings
 */
export async function loadEmbedder(modelPath = 'models/encoder') {
    try {
        const startTime = performance.now();
        
        console.log('Loading MiniLM embedder...');
        
        // Load quantized model
        const quantizedPath = `${modelPath}/model_quantized.onnx`;
        
        session = await ort.InferenceSession.create(quantizedPath, {
            executionProviders: ['wasm'],
            graphOptimizationLevel: 'all',
            enableCpuMemArena: true,
            enableMemPattern: true
        });
        
        console.log('✓ Model loaded');
        
        // Load tokenizer
        const tokenizerPath = `${modelPath}/tokenizer.json`;
        tokenizer = await loadTokenizer(tokenizerPath);
        
        console.log('✓ Tokenizer loaded');
        
        const loadTime = performance.now() - startTime;
        console.log(`✓ MiniLM loaded in ${loadTime.toFixed(0)}ms`);
        
        return loadTime;
        
    } catch (error) {
        console.error('Failed to load embedder:', error);
        throw error;
    }
}

/**
 * Embed a single sentence
 */
export async function embedSentence(sentence) {
    if (!session || !tokenizer) {
        throw new Error('Embedder not loaded');
    }
    
    const startTime = performance.now();
    
    // Tokenize
    const tokens = tokenize(sentence, tokenizer.vocab);
    
    // Prepare inputs
    const maxLen = 128;
    const inputIds = new Array(maxLen).fill(0);
    const attentionMask = new Array(maxLen).fill(0);
    const tokenTypeIds = new Array(maxLen).fill(0);
    
    for (let i = 0; i < Math.min(tokens.length, maxLen); i++) {
        inputIds[i] = tokens[i];
        attentionMask[i] = 1;
    }
    
    // Create tensors
    const feeds = {
        input_ids: new ort.Tensor('int64', 
            BigInt64Array.from(inputIds.map(x => BigInt(x))), 
            [1, maxLen]
        ),
        attention_mask: new ort.Tensor('int64', 
            BigInt64Array.from(attentionMask.map(x => BigInt(x))), 
            [1, maxLen]
        ),
        token_type_ids: new ort.Tensor('int64', 
            BigInt64Array.from(tokenTypeIds.map(x => BigInt(x))), 
            [1, maxLen]
        )
    };
    
    // Run inference
    const results = await session.run(feeds);
    const output = results[session.outputNames[0]];
    
    // Mean pooling
    const embeddingDim = 384;
    const embedding = meanPooling(output, attentionMask, embeddingDim);
    
    // Normalize
    const normalizedEmbedding = normalize(embedding);
    
    const inferenceTime = performance.now() - startTime;
    
    return {
        embedding: normalizedEmbedding,
        time: inferenceTime
    };
}

/**
 * Embed multiple sentences (batch processing)
 */
export async function embed(sentences) {
    const embeddings = [];
    let totalTime = 0;
    
    for (const sentence of sentences) {
        const result = await embedSentence(sentence);
        embeddings.push(result.embedding);
        totalTime += result.time;
    }
    
    return {
        embeddings,
        avgTime: totalTime / sentences.length,
        totalTime
    };
}

/**
 * Calculate cosine similarity between two embeddings
 */
export function cosineSimilarity(a, b) {
    let dotProduct = 0;
    for (let i = 0; i < a.length; i++) {
        dotProduct += a[i] * b[i];
    }
    return dotProduct; // Assumes normalized embeddings
}

/**
 * Check if embedder is ready
 */
export function isEmbedderReady() {
    return session !== null && tokenizer !== null;
}
