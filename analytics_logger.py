"""
Analytics Logger for Chat Bot Interactions

This module handles logging, storing, and analyzing chat interactions for insights.
"""

import json
import sqlite3
import time
from datetime import datetime
from typing import List, Optional, Dict, Any
from pathlib import Path
import re
from analytics_models import (
    ChatAnalytics, SOPDomain, SentimentType, InteractionType,
    AnalyticsAggregation, DashboardMetrics, AnalyticsQuery
)

class AnalyticsLogger:
    """Handles logging and storage of chat analytics"""
    
    def __init__(self, db_path: str = "analytics.db"):
        self.db_path = db_path
        self.init_database()
        
        # Domain keywords for classification
        self.domain_keywords = {
            SOPDomain.HR: [
                "employee", "hiring", "recruitment", "performance", "leave", "vacation",
                "benefits", "payroll", "training", "onboarding", "termination", "hr",
                "human resources", "personnel", "staff", "workplace", "policy"
            ],
            SOPDomain.FINANCE: [
                "budget", "accounting", "invoice", "expense", "payment", "financial",
                "cost", "revenue", "profit", "finance", "money", "billing", "accounts",
                "procurement", "purchase", "vendor"
            ],
            SOPDomain.IT: [
                "computer", "software", "hardware", "network", "system", "technical",
                "it", "technology", "server", "database", "security", "password",
                "email", "internet", "application", "backup"
            ],
            SOPDomain.LEGAL: [
                "legal", "compliance", "contract", "agreement", "risk", "regulation",
                "law", "audit", "liability", "intellectual property", "copyright",
                "trademark", "privacy", "gdpr", "terms"
            ],
            SOPDomain.GRANTS: [
                "grant", "funding", "proposal", "application", "donor", "foundation",
                "award", "reporting", "compliance", "budget", "timeline", "deliverable"
            ],
            SOPDomain.COMMUNICATIONS: [
                "communication", "marketing", "public relations", "media", "branding",
                "messaging", "social media", "newsletter", "announcement", "press"
            ],
            SOPDomain.NEW_BUSINESS: [
                "business development", "sales", "client", "customer", "opportunity",
                "proposal", "partnership", "growth", "market", "strategy"
            ]
        }
        
        # Sentiment keywords
        self.sentiment_keywords = {
            SentimentType.POSITIVE: ["good", "great", "excellent", "helpful", "clear", "understand"],
            SentimentType.NEGATIVE: ["bad", "terrible", "unhelpful", "unclear", "confused", "frustrated"],
            SentimentType.CONFUSED: ["don't understand", "unclear", "confusing", "what does", "how do"],
            SentimentType.FRUSTRATED: ["annoying", "frustrated", "difficult", "hard", "complicated"]
        }

    def init_database(self):
        """Initialize SQLite database for analytics storage"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS chat_analytics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                user_query TEXT NOT NULL,
                user_query_length INTEGER,
                interaction_type TEXT,
                bot_response TEXT NOT NULL,
                bot_response_length INTEGER,
                sources_found TEXT,
                response_time_ms REAL,
                sop_domain TEXT,
                confidence_score REAL,
                sentiment TEXT,
                sentiment_score REAL,
                keywords_extracted TEXT,
                entities_found TEXT,
                is_answered_satisfactorily INTEGER,
                requires_escalation INTEGER,
                question_number_in_session INTEGER,
                previous_context TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_session_id ON chat_analytics(session_id)
        ''')
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_timestamp ON chat_analytics(timestamp)
        ''')
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_sop_domain ON chat_analytics(sop_domain)
        ''')
        
        conn.commit()
        conn.close()

    def classify_domain(self, query: str) -> tuple[SOPDomain, float]:
        """Classify query into SOP domain with confidence score"""
        query_lower = query.lower()
        domain_scores = {}
        
        for domain, keywords in self.domain_keywords.items():
            score = 0
            for keyword in keywords:
                if keyword in query_lower:
                    score += 1
            
            if score > 0:
                # Normalize score by keyword count
                domain_scores[domain] = score / len(keywords)
        
        if not domain_scores:
            return SOPDomain.UNKNOWN, 0.0
        
        best_domain = max(domain_scores, key=domain_scores.get)
        confidence = domain_scores[best_domain]
        
        return best_domain, confidence

    def analyze_sentiment(self, text: str) -> tuple[SentimentType, float]:
        """Analyze sentiment of text"""
        text_lower = text.lower()
        sentiment_scores = {}
        
        for sentiment, keywords in self.sentiment_keywords.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            if score > 0:
                sentiment_scores[sentiment] = score
        
        if not sentiment_scores:
            return SentimentType.NEUTRAL, 0.0
        
        best_sentiment = max(sentiment_scores, key=sentiment_scores.get)
        
        # Convert to -1 to 1 scale
        if best_sentiment == SentimentType.POSITIVE:
            score = 0.7
        elif best_sentiment == SentimentType.NEGATIVE:
            score = -0.7
        elif best_sentiment in [SentimentType.CONFUSED, SentimentType.FRUSTRATED]:
            score = -0.5
        else:
            score = 0.0
            
        return best_sentiment, score

    def extract_keywords(self, text: str) -> List[str]:
        """Extract important keywords from text"""
        # Simple keyword extraction - remove common words and extract meaningful terms
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'my', 'your', 'his', 'her', 'its', 'our', 'their', 'this', 'that', 'these', 'those'}
        
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        keywords = [word for word in words if word not in stop_words]
        
        # Return most frequent keywords (up to 10)
        word_freq = {}
        for word in keywords:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        return sorted(word_freq.keys(), key=lambda x: word_freq[x], reverse=True)[:10]

    def determine_interaction_type(self, query: str, is_first_in_session: bool) -> InteractionType:
        """Determine the type of user interaction"""
        query_lower = query.lower()
        
        if is_first_in_session:
            return InteractionType.QUESTION
        
        clarification_indicators = ['what do you mean', 'can you explain', 'i don\'t understand', 'clarify', 'elaborate']
        if any(indicator in query_lower for indicator in clarification_indicators):
            return InteractionType.CLARIFICATION
        
        followup_indicators = ['also', 'additionally', 'what about', 'and', 'furthermore']
        if any(indicator in query_lower for indicator in followup_indicators):
            return InteractionType.FOLLOW_UP
        
        feedback_indicators = ['thank you', 'thanks', 'helpful', 'not helpful', 'good', 'bad']
        if any(indicator in query_lower for indicator in feedback_indicators):
            return InteractionType.FEEDBACK
        
        return InteractionType.QUESTION

    def log_interaction(self, 
                       session_id: str,
                       user_query: str,
                       bot_response: str,
                       sources: List[str] = None,
                       response_time_ms: float = None,
                       question_number: int = 1,
                       previous_context: str = None) -> ChatAnalytics:
        """Log a chat interaction and analyze it"""
        
        start_time = time.time()
        
        # Classify and analyze
        domain, confidence = self.classify_domain(user_query)
        sentiment, sentiment_score = self.analyze_sentiment(user_query + " " + bot_response)
        keywords = self.extract_keywords(user_query)
        interaction_type = self.determine_interaction_type(user_query, question_number == 1)
        
        # Check if response seems satisfactory
        is_satisfactory = None
        if "I apologize" in bot_response or "couldn't find" in bot_response:
            is_satisfactory = False
        elif len(bot_response) > 100 and confidence > 0.3:
            is_satisfactory = True
        
        # Determine if escalation might be needed
        requires_escalation = (
            confidence < 0.2 or 
            sentiment in [SentimentType.FRUSTRATED, SentimentType.NEGATIVE] or
            is_satisfactory is False
        )
        
        # Create analytics object
        analytics = ChatAnalytics(
            session_id=session_id,
            user_query=user_query,
            user_query_length=len(user_query),
            interaction_type=interaction_type,
            bot_response=bot_response,
            bot_response_length=len(bot_response),
            sources_found=sources or [],
            response_time_ms=response_time_ms,
            sop_domain=domain,
            confidence_score=confidence,
            sentiment=sentiment,
            sentiment_score=sentiment_score,
            keywords_extracted=keywords,
            entities_found=[],  # Could be enhanced with NER
            is_answered_satisfactorily=is_satisfactory,
            requires_escalation=requires_escalation,
            question_number_in_session=question_number,
            previous_context=previous_context
        )
        
        # Store in database
        self._store_analytics(analytics)
        
        processing_time = (time.time() - start_time) * 1000
        print(f"📊 Analytics logged in {processing_time:.2f}ms - Domain: {domain.value}, Confidence: {confidence:.2f}")
        
        return analytics

    def _store_analytics(self, analytics: ChatAnalytics):
        """Store analytics in database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO chat_analytics (
                session_id, timestamp, user_query, user_query_length, interaction_type,
                bot_response, bot_response_length, sources_found, response_time_ms,
                sop_domain, confidence_score, sentiment, sentiment_score,
                keywords_extracted, entities_found, is_answered_satisfactorily,
                requires_escalation, question_number_in_session, previous_context
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            analytics.session_id,
            analytics.timestamp.isoformat(),
            analytics.user_query,
            analytics.user_query_length,
            analytics.interaction_type.value,
            analytics.bot_response,
            analytics.bot_response_length,
            json.dumps(analytics.sources_found),
            analytics.response_time_ms,
            analytics.sop_domain.value,
            analytics.confidence_score,
            analytics.sentiment.value,
            analytics.sentiment_score,
            json.dumps(analytics.keywords_extracted),
            json.dumps(analytics.entities_found),
            analytics.is_answered_satisfactorily,
            analytics.requires_escalation,
            analytics.question_number_in_session,
            analytics.previous_context
        ))
        
        conn.commit()
        conn.close()

    def get_session_context(self, session_id: str) -> Dict[str, Any]:
        """Get context for a session (question count, previous queries, etc.)"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT COUNT(*), MAX(question_number_in_session)
            FROM chat_analytics 
            WHERE session_id = ?
        ''', (session_id,))
        
        result = cursor.fetchone()
        conn.close()
        
        return {
            "total_questions": result[0] if result[0] else 0,
            "last_question_number": result[1] if result[1] else 0
        }

# Global analytics logger instance
analytics_logger = AnalyticsLogger()