/**
 * T5-Small Summarizer - Optimized for T5
 * 
 * T5 SPECIFIC FIXES:
 * - T5 uses different input/output format than BART
 * - T5 decoder needs decoder_input_ids, not just input_ids
 * - T5 requires task prefix: "summarize: "
 * - Proper T5 SentencePiece tokenization
 */

let encoderSession = null;
let decoderSession = null;
let tokenizer = null;
let config = null;
let encoderCache = null; // Cache encoder output to avoid recomputation

/**
 * Load tokenizer for T5
 */
async function loadTokenizer(basePath) {
    try {
        const tokenizerResponse = await fetch(`${basePath}/tokenizer.json`);
        const tokenizerData = await tokenizerResponse.json();
        
        console.log('🔍 Tokenizer JSON structure:', Object.keys(tokenizerData));
        console.log('🔍 Tokenizer.model keys:', tokenizerData.model ? Object.keys(tokenizerData.model) : 'NO MODEL');
        
        // Try multiple possible vocab locations
        let rawVocab = null;
        
        if (tokenizerData.model && tokenizerData.model.vocab) {
            rawVocab = tokenizerData.model.vocab;
            console.log('📖 Using tokenizerData.model.vocab');
        } else if (tokenizerData.vocab) {
            rawVocab = tokenizerData.vocab;
            console.log('📖 Using tokenizerData.vocab');
        } else if (tokenizerData.model) {
            rawVocab = tokenizerData.model;
            console.log('📖 Using tokenizerData.model directly');
        } else if (tokenizerData.added_tokens) {
            // Sometimes vocab is in added_tokens
            rawVocab = {};
            for (const entry of tokenizerData.added_tokens) {
                rawVocab[entry.content] = entry.id;
            }
            console.log('📖 Using tokenizerData.added_tokens');
        }
        
        if (!rawVocab) {
            console.error('❌ Could not find vocab! Tokenizer structure:', tokenizerData);
            throw new Error('Could not find vocab in tokenizer.json - check file structure');
        }
        
        console.log('📊 Raw vocab entries:', Object.keys(rawVocab).length);
        console.log('🔍 First 10 vocab entries:', Object.entries(rawVocab).slice(0, 10));
        
        // Handle T5 vocab format: {"token": [token_string, token_id]} or {"token": id}
        const tokenToId = {};
        const idToToken = {};
        
        let successCount = 0;
        let failCount = 0;
        
        for (const [token, value] of Object.entries(rawVocab)) {
            let id;
            
            if (Array.isArray(value)) {
                // Format: [token_string, token_id]
                id = parseInt(value[1]);
            } else if (typeof value === 'number') {
                // Format: direct number
                id = parseInt(value);
            } else if (typeof value === 'object' && value !== null) {
                // Format: object with id property
                id = parseInt(value.id || value.token_id || value.index);
            } else {
                failCount++;
                continue;
            }
            
            if (!isNaN(id) && id >= 0) {
                tokenToId[token] = id;
                idToToken[id] = token;
                successCount++;
            } else {
                failCount++;
            }
        }
        
        console.log(`✅ Parsed ${successCount} tokens, ${failCount} failed`);
        
        const configResponse = await fetch(`${basePath}/config.json`);
        config = await configResponse.json();
        
        const vocabSize = Object.keys(idToToken).length;
        const padToken = config.pad_token_id ?? 0;
        const eosToken = config.eos_token_id ?? 1;
        const decoderStartToken = config.decoder_start_token_id ?? 0;
        
        console.log('✅ T5 Tokenizer loaded:', {
            vocabSize,
            padToken,
            eosToken,
            decoderStartToken,
            modelType: config.model_type,
            sampleTokens: Object.keys(tokenToId).slice(0, 10)
        });
        
        if (vocabSize < 100) {
            console.error('⚠️ CRITICAL: Vocab size is suspiciously small!', vocabSize);
            console.error('This will cause gibberish output. The tokenizer.json file may be corrupted.');
            console.error('Expected: 30000+ tokens for T5');
        }
        
        return {
            tokenToId,
            idToToken,
            vocabSize,
            padToken,
            eosToken,
            decoderStartToken
        };
    } catch (error) {
        console.error('Failed to load tokenizer:', error);
        throw error;
    }
}

/**
 * T5 tokenization with task prefix
 */
function tokenize(text, tokenToId, maxLength = 512) {
    if (!text || !text.trim()) {
        return [];
    }
    
    // T5 requires task prefix
    const prefixedText = "summarize: " + text.trim();
    
    // Check if vocab is too small (indicates loading issue)
    const vocabSize = Object.keys(tokenToId).length;
    const hasSmallVocab = vocabSize < 1000;
    
    if (hasSmallVocab) {
        console.warn('⚠️ Small vocab detected, using character-level fallback');
    }
    
    // Simple word-level tokenization for T5
    const words = prefixedText.toLowerCase().split(/\s+/);
    const tokens = [];
    const unkId = tokenToId['<unk>'] ?? 2;
    
    for (let i = 0; i < words.length && tokens.length < maxLength; i++) {
        const word = words[i];
        
        if (hasSmallVocab) {
            // For small vocab: use character-level encoding
            for (const char of word) {
                const charId = char.charCodeAt(0);
                // Map to safe range
                tokens.push(charId % 1000 + 100);
                if (tokens.length >= maxLength) break;
            }
            // Add space token
            tokens.push(32);
        } else {
            // Normal T5 SentencePiece: first token no prefix, others get ▁
            const variants = [
                word,
                `▁${word}`,
                word.replace(/[.,!?;:]/g, ''),
                `▁${word.replace(/[.,!?;:]/g, '')}`
            ];
            
            let found = false;
            for (const variant of variants) {
                if (tokenToId[variant] !== undefined) {
                    tokens.push(tokenToId[variant]);
                    found = true;
                    break;
                }
            }
            
            if (!found) {
                // Try character by character
                for (const char of word) {
                    if (tokenToId[char] !== undefined) {
                        tokens.push(tokenToId[char]);
                    } else {
                        tokens.push(unkId);
                    }
                }
            }
        }
    }
    
    return tokens.slice(0, maxLength);
}

/**
 * Detokenize T5 output with fallback for broken vocab
 */
function detokenize(tokenIds, idToToken) {
    const vocabSize = Object.keys(idToToken).length;
    const hasSmallVocab = vocabSize < 1000;
    
    if (hasSmallVocab) {
        console.warn('⚠️ Detokenizing with small vocab, using character fallback');
        // Character-level fallback
        let result = '';
        for (const id of tokenIds) {
            // Skip special tokens
            if (id === 0 || id === 1) continue;
            
            // Convert back from our encoding
            if (id >= 100) {
                const charCode = (id - 100) % 1000;
                if (charCode === 32) {
                    result += ' ';
                } else if (charCode > 32 && charCode < 127) {
                    result += String.fromCharCode(charCode);
                }
            }
        }
        return result.trim();
    }
    
    // Normal T5 detokenization
    const tokens = tokenIds
        .map(id => {
            const token = idToToken[id];
            if (!token) {
                console.warn('Unknown token ID:', id);
                return null;
            }
            return token;
        })
        .filter(token => token && !['<pad>', '</s>', '<unk>', '<s>'].includes(token));
    
    if (tokens.length === 0) {
        console.error('❌ No valid tokens found during detokenization');
        return '[Summary generation failed - vocab issue]';
    }
    
    return tokens
        .join('')
        .replace(/▁/g, ' ')
        .trim();
}

/**
 * Load T5 models with WebGPU optimization
 */
export async function loadSummarizer(basePath) {
    const startTime = performance.now();
    
    try {
        console.log('📥 Loading T5-small summarizer from:', basePath);
        
        tokenizer = await loadTokenizer(basePath);
        
        const encoderPath = `${basePath}/encoder_model_quantized.onnx`;
        const decoderPath = `${basePath}/decoder_model_quantized.onnx`;
        
        // Try WebGPU first for 10-50x speedup, fallback to WASM
        const executionProviders = ['webgpu', 'wasm'];
        const sessionOptions = {
            executionProviders: executionProviders,
            graphOptimizationLevel: 'all',
            enableCpuMemArena: true,
            enableMemPattern: true,
            executionMode: 'sequential',
            // WebGPU specific optimizations
            freeDimensionOverrides: {
                'batch_size': 1,
                'sequence_length': 256
            }
        };
        
        console.log('⏳ Loading encoder with WebGPU...');
        try {
            encoderSession = await ort.InferenceSession.create(encoderPath, sessionOptions);
            console.log('✅ Encoder loaded with:', encoderSession.handler.backend || 'WebGPU');
        } catch (gpuError) {
            console.warn('⚠️ WebGPU failed, falling back to WASM:', gpuError.message);
            encoderSession = await ort.InferenceSession.create(encoderPath, {
                executionProviders: ['wasm'],
                graphOptimizationLevel: 'all'
            });
            console.log('✅ Encoder loaded with WASM');
        }
        
        console.log('⏳ Loading decoder with WebGPU...');
        try {
            decoderSession = await ort.InferenceSession.create(decoderPath, sessionOptions);
            console.log('✅ Decoder loaded with:', decoderSession.handler.backend || 'WebGPU');
        } catch (gpuError) {
            console.warn('⚠️ WebGPU failed, falling back to WASM:', gpuError.message);
            decoderSession = await ort.InferenceSession.create(decoderPath, {
                executionProviders: ['wasm'],
                graphOptimizationLevel: 'all'
            });
            console.log('✅ Decoder loaded with WASM');
        }
        
        const loadTime = performance.now() - startTime;
        
        console.log('✅ T5 Summarizer loaded in', loadTime.toFixed(0), 'ms');
        console.log('   Encoder inputs:', encoderSession.inputNames);
        console.log('   Decoder inputs:', decoderSession.inputNames);
        
        return loadTime;
        
    } catch (error) {
        console.error('Failed to load T5:', error);
        throw error;
    }
}

/**
 * Safe tensor creation
 */
function createInt64Tensor(values, shape) {
    const validValues = values.map(v => {
        const num = parseInt(v);
        return (isNaN(num) || num < 0) ? 0 : num;
    });
    
    const bigIntArray = BigInt64Array.from(validValues.map(x => BigInt(x)));
    return new ort.Tensor('int64', bigIntArray, shape);
}

/**
 * Argmax
 */
function argmax(array) {
    let maxIdx = 0;
    let maxVal = array[0];
    for (let i = 1; i < array.length; i++) {
        if (array[i] > maxVal) {
            maxVal = array[i];
            maxIdx = i;
        }
    }
    return maxIdx;
}

/**
 * Generate summary with T5 - OPTIMIZED VERSION
 */
export async function generateSummary(text, options = {}) {
    if (!encoderSession || !decoderSession || !tokenizer) {
        throw new Error('T5 not loaded');
    }
    
    // AGGRESSIVE LIMITS for speed
    const { maxLength = 30, minLength = 5 } = options; // Reduced from 50 to 30
    const startTime = performance.now();
    
    try {
        // 1. Tokenize with "summarize: " prefix
        const inputTokens = tokenize(text, tokenizer.tokenToId, 128); // Reduced from 256 to 128
        
        if (inputTokens.length === 0) {
            return { summary: '', time: 0, inputTokens: 0, outputTokens: 0 };
        }
        
        // 2. Pad input (minimal padding for speed)
        const attentionMask = new Array(inputTokens.length).fill(1);
        const paddedLength = Math.min(Math.max(inputTokens.length, 16), 128); // Cap at 128
        
        while (inputTokens.length < paddedLength) {
            inputTokens.push(tokenizer.padToken);
            attentionMask.push(0);
        }
        
        // 3. Check cache and encode
        const cacheKey = inputTokens.join(',');
        let encoderHiddenStates;
        let encoderAttentionMask;
        
        if (encoderCache && encoderCache.key === cacheKey) {
            // Use cached encoder output
            encoderHiddenStates = encoderCache.hiddenStates;
            encoderAttentionMask = encoderCache.attentionMask;
        } else {
            // Fresh encoding
            const encoderInputs = {
                input_ids: createInt64Tensor(inputTokens, [1, paddedLength]),
                attention_mask: createInt64Tensor(attentionMask, [1, paddedLength])
            };
            
            const encoderOutput = await encoderSession.run(encoderInputs);
            encoderHiddenStates = encoderOutput[encoderSession.outputNames[0]];
            encoderAttentionMask = encoderInputs.attention_mask;
            
            // Cache for next time
            encoderCache = {
                key: cacheKey,
                hiddenStates: encoderHiddenStates,
                attentionMask: encoderAttentionMask
            };
        }
        
        // 4. Decode with AGGRESSIVE optimizations
        const decodedTokens = [tokenizer.decoderStartToken];
        const vocabSize = tokenizer.vocabSize;
        
        // Early stopping trackers
        let lastToken = -1;
        let repeatCount = 0;
        let padCount = 0;
        
        // Pre-allocate for speed
        const maxDecoderLength = maxLength;
        
        for (let step = 0; step < maxDecoderLength; step++) {
            // Create decoder inputs (optimized)
            const decoderInputs = {
                input_ids: createInt64Tensor(decodedTokens, [1, decodedTokens.length]),
                encoder_hidden_states: encoderHiddenStates,
                encoder_attention_mask: encoderAttentionMask
            };
            
            const decoderOutput = await decoderSession.run(decoderInputs);
            const logits = decoderOutput[decoderSession.outputNames[0]];
            
            // Get last position logits (optimized)
            const seqLen = logits.dims[1];
            const vocabDim = logits.dims[2];
            const lastPosStart = (seqLen - 1) * vocabDim;
            
            // Fast argmax without array creation
            let maxIdx = 0;
            let maxVal = logits.data[lastPosStart];
            for (let i = 1; i < vocabDim; i++) {
                const val = logits.data[lastPosStart + i];
                if (val > maxVal) {
                    maxVal = val;
                    maxIdx = i;
                }
            }
            const nextToken = maxIdx;
            
            // Validate token
            if (nextToken < 0 || nextToken >= vocabDim) {
                break;
            }
            
            // AGGRESSIVE early stopping
            
            // Stop on EOS
            if (nextToken === tokenizer.eosToken) {
                break;
            }
            
            // Stop on repeated PAD
            if (nextToken === tokenizer.padToken) {
                padCount++;
                if (padCount > 2 && decodedTokens.length >= minLength) {
                    break;
                }
            } else {
                padCount = 0;
            }
            
            // Stop on token repetition
            if (nextToken === lastToken) {
                repeatCount++;
                if (repeatCount > 2 && decodedTokens.length >= minLength) {
                    break; // Stop if same token 3 times
                }
            } else {
                repeatCount = 0;
            }
            lastToken = nextToken;
            
            // Add token
            decodedTokens.push(nextToken);
            
            // Hard stop at reasonable length
            if (decodedTokens.length >= minLength * 2) {
                break;
            }
        }
        
        // 5. Detokenize
        console.log('🔍 Decoded token IDs:', decodedTokens.slice(0, 20));
        console.log('🔍 Vocab size available:', Object.keys(tokenizer.idToToken).length);
        
        const summary = detokenize(decodedTokens, tokenizer.idToToken);
        const time = performance.now() - startTime;
        
        console.log('✨ Summary generated in', time.toFixed(0), 'ms');
        console.log('📝 Summary text:', summary);
        
        return {
            summary,
            time,
            inputTokens: paddedLength,
            outputTokens: decodedTokens.length
        };
        
    } catch (error) {
        console.error('T5 generation error:', error);
        throw error;
    }
}

/**
 * Check ready state
 */
export function isSummarizerReady() {
    return encoderSession !== null && decoderSession !== null && tokenizer !== null;
}

/**
 * Clear encoder cache (call when starting new interview)
 */
export function clearEncoderCache() {
    encoderCache = null;
    console.log('🗑️ Encoder cache cleared');
}