/**
 * Sentence splitting utility
 */
export function splitSentences(text) {
    if (!text || text.trim().length === 0) {
        return [];
    }
    
    // Split on period, exclamation, question mark
    const sentences = text
        .replace(/([.!?])\s+/g, '$1|')
        .split('|')
        .map(s => s.trim())
        .filter(s => s.length > 15); // Filter very short fragments
    
    return sentences;
}

/**
 * Topic classification based on content
 */
export function classifyTopic(sentence) {
    const lower = sentence.toLowerCase();
    
    // Experience-related
    if (lower.match(/\b(experience|worked|years|phd|research|background|career|degree|university|project)\b/)) {
        return 'experience';
    }
    
    // Technical/Deployment
    if (lower.match(/\b(deploy|production|system|server|cloud|scale|architecture|api|database)\b/)) {
        return 'deployment';
    }
    
    // Performance/Optimization
    if (lower.match(/\b(performance|latency|optimization|optimize|fast|speed|efficient|reduced|improved)\b/)) {
        return 'performance';
    }
    
    // ML/AI specific
    if (lower.match(/\b(model|training|inference|accuracy|dataset|algorithm|neural|learning|ai|ml)\b/)) {
        return 'ml_ai';
    }
    
    // Challenges/Problems
    if (lower.match(/\b(challenge|problem|issue|difficulty|struggled|overcome|solved)\b/)) {
        return 'challenges';
    }
    
    return 'general';
}

/**
 * Filler phrases mapped by topic
 */
const fillerPhrases = {
    experience: [
        "That's impressive background...",
        "Interesting experience...",
        "I see, tell me more about that...",
        "Quite a journey you've had...",
        "Valuable experience..."
    ],
    deployment: [
        "Got it, that's a solid approach...",
        "Makes sense from an architecture standpoint...",
        "I understand the deployment strategy...",
        "That's a scalable solution...",
        "Interesting technical choice..."
    ],
    performance: [
        "Nice optimization work...",
        "That's a significant improvement...",
        "Good performance gains there...",
        "Impressive metrics...",
        "Smart optimization strategy..."
    ],
    ml_ai: [
        "Interesting model architecture...",
        "That's a solid ML approach...",
        "Good training strategy...",
        "Impressive results...",
        "Innovative application of AI..."
    ],
    challenges: [
        "How did you approach that challenge?",
        "Interesting problem to solve...",
        "That must have been challenging...",
        "Good problem-solving approach...",
        "How did you overcome that?"
    ],
    general: [
        "I see...",
        "Mm-hmm...",
        "Right...",
        "Interesting...",
        "Continue...",
        "Tell me more..."
    ]
};

/**
 * Get contextual filler phrase
 */
export function getFillerPhrase(topic) {
    const phrases = fillerPhrases[topic] || fillerPhrases.general;
    const randomIndex = Math.floor(Math.random() * phrases.length);
    return phrases[randomIndex];
}

/**
 * Pause detector class
 */
export class PauseDetector {
    constructor(pauseThresholdMs = 1200, onPauseCallback) {
        this.pauseThreshold = pauseThresholdMs;
        this.onPauseCallback = onPauseCallback;
        this.lastTokenTime = null;
        this.pauseTimer = null;
        this.isPaused = false;
    }
    
    /**
     * Call when new token/text received
     */
    onToken() {
        this.lastTokenTime = Date.now();
        
        // Clear existing timer
        if (this.pauseTimer) {
            clearTimeout(this.pauseTimer);
        }
        
        // Set new timer
        if (!this.isPaused) {
            this.pauseTimer = setTimeout(() => {
                this.triggerPause();
            }, this.pauseThreshold);
        }
    }
    
    /**
     * Trigger pause callback
     */
    triggerPause() {
        if (this.onPauseCallback && !this.isPaused) {
            this.onPauseCallback();
        }
    }
    
    /**
     * Pause detection
     */
    pause() {
        this.isPaused = true;
        if (this.pauseTimer) {
            clearTimeout(this.pauseTimer);
        }
    }
    
    /**
     * Resume detection
     */
    resume() {
        this.isPaused = false;
    }
    
    /**
     * Reset detector
     */
    reset() {
        if (this.pauseTimer) {
            clearTimeout(this.pauseTimer);
        }
        this.lastTokenTime = null;
        this.isPaused = false;
    }
}
