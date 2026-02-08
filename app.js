/**
 * AI Voice Interview Assistant - Main Application
 * Orchestrates embedder, summarizer, and UI interactions
 */

import { loadEmbedder, embedSentence, isEmbedderReady } from './js/embedder.js';
import { loadSummarizer, generateSummary, isSummarizerReady, clearEncoderCache } from './js/summarizer.js';
import { splitSentences, classifyTopic, getFillerPhrase, PauseDetector } from './js/utils.js';

// Application state
let transcript = '';
let summaryUpdateInterval = null;
let pauseDetector = null;
let fillerCount = 0;
let isPaused = false;

// Sample interview data for simulation
const sampleInterviewData = [
    "I completed my PhD in Computer Science from Stanford in 2018.",
    "My research focused on neural machine translation and sequence-to-sequence models.",
    "After graduation, I joined Google Brain as a research scientist.",
    "There I worked on improving transformer architectures for multilingual translation.",
    "We achieved state-of-the-art results on WMT benchmarks, reducing training time by 40%.",
    "The main challenge was handling low-resource languages with limited parallel data.",
    "We developed a novel curriculum learning approach that helped significantly.",
    "In 2020, I moved to a startup focused on deploying NLP models at scale.",
    "We built a real-time inference system handling 10,000 requests per second.",
    "The architecture used model quantization and knowledge distillation to reduce latency.",
    "We optimized the pipeline to achieve 50ms P99 latency for production traffic.",
    "One major issue was maintaining model accuracy while reducing model size.",
    "We experimented with various compression techniques including pruning and INT8 quantization.",
    "The final system deployed models that were 4x smaller with only 2% accuracy drop.",
    "Currently I'm interested in making AI more accessible through browser-based inference."
];

/**
 * Initialize the application
 */
async function initApp() {
    updateStatus('Loading models...', 'loading');
    
    try {
        // Load encoder (MiniLM)
        console.log('Loading encoder...');
        const encoderTime = await loadEmbedder('models/encoder');
        console.log(`Encoder loaded in ${encoderTime.toFixed(0)}ms`);
        
        // Load summarizer (T5-small)
        console.log('Loading summarizer...');
        const summarizerTime = await loadSummarizer('models/summarizer');
        console.log(`Summarizer loaded in ${summarizerTime.toFixed(0)}ms`);
        
        // Update UI
        const totalTime = encoderTime + summarizerTime;
        document.getElementById('load-time').textContent = `${totalTime.toFixed(0)}ms`;
        document.getElementById('model-size').textContent = '~82MB';
        
        updateStatus('Ready', 'ready');
        
        // Enable start button
        document.getElementById('start-btn').disabled = false;
        
        console.log('✅ Application ready!');
        
    } catch (error) {
        console.error('Failed to initialize:', error);
        updateStatus('Error: ' + error.message, 'error');
    }
}

/**
 * Update status display
 */
function updateStatus(message, state) {
    const statusEl = document.getElementById('status');
    statusEl.textContent = message;
    statusEl.className = 'metric-value status-' + state;
}

/**
 * Start interview simulation
 */
function startInterview() {
    transcript = '';
    fillerCount = 0;
    
    // Clear encoder cache for fresh start
    clearEncoderCache();
    
    // Clear UI
    document.getElementById('transcript').textContent = '';
    document.getElementById('summary').innerHTML = '<div class="empty-state">Summary will appear here...</div>';
    document.getElementById('filler-display').textContent = 'Waiting for pause...';
    document.getElementById('filler-topic').textContent = 'Topic: None';
    document.getElementById('filler-count').textContent = 'Count: 0';
    
    // Setup pause detector
    pauseDetector = new PauseDetector(1200, handlePause);
    
    // Start simulating interview
    updateStatus('Interview in progress...', 'active');
    simulateInterview();
    
    // Start summary updates - more aggressive for faster feedback
    summaryUpdateInterval = setInterval(updateSummary, 3000); // Every 3 seconds
    
    // Update button
    const btn = document.getElementById('start-btn');
    btn.textContent = 'Interview Running...';
    btn.disabled = true;
}

/**
 * Simulate interview with sample data
 */
function simulateInterview() {
    let index = 0;
    
    const addNextSentence = async () => {
        if (index >= sampleInterviewData.length) {
            // Interview finished - generate final summary
            clearInterval(summaryUpdateInterval);
            updateStatus('Interview Complete', 'ready');
            
            // Generate final summary immediately
            await updateSummary();
            
            document.getElementById('start-btn').textContent = 'Start New Interview';
            document.getElementById('start-btn').disabled = false;
            return;
        }
        
        if (isPaused) {
            setTimeout(addNextSentence, 500);
            return;
        }
        
        // Add sentence to transcript
        const sentence = sampleInterviewData[index];
        transcript += (transcript ? ' ' : '') + sentence;
        
        // Update UI
        displayTranscript();
        
        // Trigger pause detector
        pauseDetector.onToken();
        
        // Update sentence count
        const sentences = splitSentences(transcript);
        document.getElementById('sentence-count').textContent = sentences.length;
        
        index++;
        
        // Schedule next sentence
        const delay = 1500 + Math.random() * 2000;
        setTimeout(addNextSentence, delay);
    };
    
    addNextSentence();
}

/**
 * Display transcript with highlighting
 */
function displayTranscript() {
    const transcriptEl = document.getElementById('transcript');
    const sentences = splitSentences(transcript);
    
    transcriptEl.innerHTML = sentences
        .map((s, i) => `<div class="sentence sentence-${i % 2 === 0 ? 'even' : 'odd'}">${s}</div>`)
        .join('');
    
    // Auto-scroll
    transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

/**
 * Update summary using T5
 */
async function updateSummary() {
    if (!transcript || transcript.length < 50) {
        return;
    }
    
    if (!isSummarizerReady()) {
        return;
    }
    
    try {
        // Show loading state
        const summaryEl = document.getElementById('summary');
        const currentContent = summaryEl.innerHTML;
        
        // Only show loading if this is the first summary
        if (currentContent.includes('empty-state')) {
            summaryEl.innerHTML = '<div class="empty-state">Generating summary...</div>';
        }
        
        const startTime = performance.now();
        
        // Generate summary with optimized parameters
        const result = await generateSummary(transcript, {
            maxLength: 30,  // Reduced for speed
            minLength: 5
        });
        
        // Update UI
        if (result.summary && result.summary.trim()) {
            const compressionRatio = ((1 - result.summary.length / transcript.length) * 100).toFixed(1);
            
            summaryEl.innerHTML = `
                <div class="summary-text">${result.summary}</div>
                <div class="summary-meta">
                    <span>📊 Compression: ${compressionRatio}%</span>
                    <span>⏱️ Time: ${result.time.toFixed(0)}ms</span>
                    <span>🔢 Tokens: ${result.outputTokens}</span>
                </div>
            `;
        }
        
        // Update metrics
        document.getElementById('summary-time').textContent = `${result.time.toFixed(0)}ms`;
        
    } catch (error) {
        console.error('Summary generation error:', error);
        // Show error in summary area
        const summaryEl = document.getElementById('summary');
        summaryEl.innerHTML = `<div class="empty-state" style="color: #ff6b6b;">Error generating summary. Please try again.</div>`;
    }
}

/**
 * Handle pause detection
 */
async function handlePause() {
    if (!transcript || transcript.length < 20) {
        return;
    }
    
    try {
        // Get last sentence
        const sentences = splitSentences(transcript);
        if (sentences.length === 0) return;
        
        const lastSentence = sentences[sentences.length - 1];
        
        // Classify topic
        const topic = classifyTopic(lastSentence);
        
        // Get filler phrase
        const filler = getFillerPhrase(topic);
        
        // Update UI
        fillerCount++;
        document.getElementById('filler-display').textContent = filler;
        document.getElementById('filler-topic').textContent = `Topic: ${topic}`;
        document.getElementById('filler-count').textContent = `Count: ${fillerCount}`;
        
        // Embed sentence for verification (optional - just for metrics)
        if (isEmbedderReady()) {
            const embedResult = await embedSentence(lastSentence);
            document.getElementById('embed-time').textContent = `${embedResult.time.toFixed(0)}ms`;
        }
        
    } catch (error) {
        console.error('Pause handling error:', error);
    }
}

/**
 * Clear transcript
 */
function clearTranscript() {
    transcript = '';
    document.getElementById('transcript').textContent = '';
    document.getElementById('summary').innerHTML = '<div class="empty-state">Summary will appear here...</div>';
    document.getElementById('sentence-count').textContent = '0';
}

/**
 * Toggle pause
 */
function togglePause() {
    isPaused = !isPaused;
    const btn = document.getElementById('pause-btn');
    
    if (isPaused) {
        btn.textContent = '▶️';
        btn.title = 'Resume';
        if (pauseDetector) pauseDetector.pause();
    } else {
        btn.textContent = '⏸️';
        btn.title = 'Pause';
        if (pauseDetector) pauseDetector.resume();
    }
}

/**
 * Event listeners
 */
document.addEventListener('DOMContentLoaded', () => {
    // Initialize app
    initApp();
    
    // Button handlers
    document.getElementById('start-btn').addEventListener('click', startInterview);
    document.getElementById('clear-btn').addEventListener('click', clearTranscript);
    document.getElementById('pause-btn').addEventListener('click', togglePause);
});