"""
Analytics Data Models for Chat Bot Analysis

This module defines the data structures for storing and analyzing chat interactions.
"""

from datetime import datetime
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum

class SOPDomain(str, Enum):
    """Standard Operating Procedure domains based on available documents"""
    HR = "Human Resources"
    FINANCE = "Finance and Accounting"
    IT = "IT"
    LEGAL = "Legal, Risk and Compliance"
    GRANTS = "Grants Management"
    COMMUNICATIONS = "Strategic Communications"
    DOMAINS_SERVICES = "Domains - Service Lines"
    NEW_BUSINESS = "New Business"
    GENERAL = "General"
    UNKNOWN = "Unknown"

class SentimentType(str, Enum):
    """Sentiment analysis results"""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    CONFUSED = "confused"
    FRUSTRATED = "frustrated"

class InteractionType(str, Enum):
    """Types of user interactions"""
    QUESTION = "question"
    FOLLOW_UP = "follow_up"
    CLARIFICATION = "clarification"
    FEEDBACK = "feedback"

class ChatAnalytics(BaseModel):
    """Main analytics model for chat interactions"""
    id: Optional[str] = None
    session_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # User interaction data
    user_query: str
    user_query_length: int
    interaction_type: InteractionType
    
    # Bot response data
    bot_response: str
    bot_response_length: int
    sources_found: List[str] = []
    response_time_ms: Optional[float] = None
    
    # Classification and analysis
    sop_domain: SOPDomain
    confidence_score: float = Field(ge=0.0, le=1.0)
    sentiment: SentimentType
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    
    # Context and patterns
    keywords_extracted: List[str] = []
    entities_found: List[str] = []
    is_answered_satisfactorily: Optional[bool] = None
    requires_escalation: bool = False
    
    # Session context
    question_number_in_session: int = 1
    previous_context: Optional[str] = None

class AnalyticsAggregation(BaseModel):
    """Aggregated analytics for dashboard display"""
    total_interactions: int
    date_range: Dict[str, datetime]
    
    # Domain distribution
    domain_distribution: Dict[SOPDomain, int]
    domain_confidence_avg: Dict[SOPDomain, float]
    
    # Sentiment analysis
    sentiment_distribution: Dict[SentimentType, int]
    average_sentiment_score: float
    
    # Common patterns
    most_common_keywords: List[Dict[str, Any]]
    frequent_question_patterns: List[Dict[str, Any]]
    
    # Performance metrics
    average_response_time: float
    satisfaction_rate: Optional[float] = None
    escalation_rate: float
    
    # Problematic areas
    low_confidence_domains: List[Dict[str, Any]]
    negative_sentiment_topics: List[Dict[str, Any]]
    unanswered_question_patterns: List[str]

class DashboardMetrics(BaseModel):
    """Metrics specifically for dashboard visualization"""
    # Time-based metrics
    daily_interaction_counts: Dict[str, int]
    hourly_interaction_patterns: Dict[str, int]
    
    # Domain-specific insights
    domain_satisfaction_scores: Dict[SOPDomain, float]
    domain_question_complexity: Dict[SOPDomain, float]
    domain_escalation_rates: Dict[SOPDomain, float]
    
    # Employee concerns analysis
    top_concern_areas: List[Dict[str, Any]]
    emerging_issues: List[Dict[str, Any]]
    knowledge_gaps: List[Dict[str, Any]]
    
    # Trends
    sentiment_trends: Dict[str, List[float]]
    domain_usage_trends: Dict[str, List[int]]
    
class AnalyticsQuery(BaseModel):
    """Query parameters for analytics retrieval"""
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    domains: Optional[List[SOPDomain]] = None
    sentiment_filter: Optional[List[SentimentType]] = None
    min_confidence: Optional[float] = None
    session_ids: Optional[List[str]] = None
    limit: Optional[int] = 100
    offset: Optional[int] = 0