"""
Analytics API endpoints for chat bot analysis

This module provides REST API endpoints for retrieving and analyzing chat data.
"""

import sqlite3
import json
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from collections import defaultdict, Counter
from analytics_models import (
    AnalyticsQuery, AnalyticsAggregation, DashboardMetrics, 
    SOPDomain, SentimentType, ChatAnalytics
)

class AnalyticsAPI:
    """API for analytics data retrieval and aggregation"""
    
    def __init__(self, db_path: str = "analytics.db"):
        self.db_path = db_path

    def get_raw_analytics(self, query: AnalyticsQuery) -> List[Dict[str, Any]]:
        """Get raw analytics data based on query parameters"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row 
        cursor = conn.cursor()
        
        # Build SQL query
        sql = "SELECT * FROM chat_analytics WHERE 1=1"
        params = []
        
        if query.start_date:
            sql += " AND timestamp >= ?"
            params.append(query.start_date.isoformat())
        
        if query.end_date:
            sql += " AND timestamp <= ?"
            params.append(query.end_date.isoformat())
        
        if query.domains:
            domain_placeholders = ",".join("?" * len(query.domains))
            sql += f" AND sop_domain IN ({domain_placeholders})"
            params.extend([d.value for d in query.domains])
        
        if query.sentiment_filter:
            sentiment_placeholders = ",".join("?" * len(query.sentiment_filter))
            sql += f" AND sentiment IN ({sentiment_placeholders})"
            params.extend([s.value for s in query.sentiment_filter])
        
        if query.min_confidence:
            sql += " AND confidence_score >= ?"
            params.append(query.min_confidence)
        
        if query.session_ids:
            session_placeholders = ",".join("?" * len(query.session_ids))
            sql += f" AND session_id IN ({session_placeholders})"
            params.extend(query.session_ids)
        
        sql += " ORDER BY timestamp DESC"
        
        if query.limit:
            sql += " LIMIT ?"
            params.append(query.limit)
        
        if query.offset:
            sql += " OFFSET ?"
            params.append(query.offset)
        
        cursor.execute(sql, params)
        rows = cursor.fetchall()
        conn.close()
        
        # Convert to list of dictionaries
        return [dict(row) for row in rows]

    def get_aggregated_analytics(self, query: AnalyticsQuery) -> AnalyticsAggregation:
        """Get aggregated analytics data"""
        raw_data = self.get_raw_analytics(query)
        
        if not raw_data:
            return AnalyticsAggregation(
                total_interactions=0,
                date_range={"start": datetime.now(), "end": datetime.now()},
                domain_distribution={},
                domain_confidence_avg={},
                sentiment_distribution={},
                average_sentiment_score=0.0,
                most_common_keywords=[],
                frequent_question_patterns=[],
                average_response_time=0.0,
                escalation_rate=0.0,
                low_confidence_domains=[],
                negative_sentiment_topics=[],
                unanswered_question_patterns=[]
            )
        
        # Calculate aggregations
        total_interactions = len(raw_data)
        
        # Date range
        timestamps = [datetime.fromisoformat(row['timestamp']) for row in raw_data]
        date_range = {"start": min(timestamps), "end": max(timestamps)}
        
        # Domain distribution and confidence
        domain_counts = Counter(row['sop_domain'] for row in raw_data)
        domain_distribution = {SOPDomain(k): v for k, v in domain_counts.items()}
        
        domain_confidence = defaultdict(list)
        for row in raw_data:
            domain_confidence[row['sop_domain']].append(row['confidence_score'])
        
        domain_confidence_avg = {
            SOPDomain(k): sum(v) / len(v) for k, v in domain_confidence.items()
        }
        
        # Sentiment distribution
        sentiment_counts = Counter(row['sentiment'] for row in raw_data)
        sentiment_distribution = {SentimentType(k): v for k, v in sentiment_counts.items()}
        
        # Average sentiment score
        sentiment_scores = [row['sentiment_score'] for row in raw_data if row['sentiment_score'] is not None]
        average_sentiment_score = sum(sentiment_scores) / len(sentiment_scores) if sentiment_scores else 0.0
        
        # Keywords analysis
        all_keywords = []
        for row in raw_data:
            if row['keywords_extracted']:
                keywords = json.loads(row['keywords_extracted'])
                all_keywords.extend(keywords)
        
        keyword_counts = Counter(all_keywords)
        most_common_keywords = [
            {"keyword": k, "count": v, "percentage": (v / total_interactions) * 100}
            for k, v in keyword_counts.most_common(20)
        ]
        
        # Response time
        response_times = [row['response_time_ms'] for row in raw_data if row['response_time_ms'] is not None]
        average_response_time = sum(response_times) / len(response_times) if response_times else 0.0
        
        # Escalation rate
        escalations = sum(1 for row in raw_data if row['requires_escalation'])
        escalation_rate = (escalations / total_interactions) * 100 if total_interactions > 0 else 0.0
        
        # Low confidence domains
        low_confidence_domains = [
            {"domain": domain.value, "avg_confidence": conf, "count": domain_distribution[domain]}
            for domain, conf in domain_confidence_avg.items()
            if conf < 0.3
        ]
        
        # Negative sentiment topics
        negative_data = [row for row in raw_data if row['sentiment'] in ['negative', 'frustrated']]
        negative_keywords = []
        for row in negative_data:
            if row['keywords_extracted']:
                keywords = json.loads(row['keywords_extracted'])
                negative_keywords.extend(keywords)
        
        negative_keyword_counts = Counter(negative_keywords)
        negative_sentiment_topics = [
            {"topic": k, "count": v, "percentage": (v / len(negative_data)) * 100}
            for k, v in negative_keyword_counts.most_common(10)
        ] if negative_data else []
        
        return AnalyticsAggregation(
            total_interactions=total_interactions,
            date_range=date_range,
            domain_distribution=domain_distribution,
            domain_confidence_avg=domain_confidence_avg,
            sentiment_distribution=sentiment_distribution,
            average_sentiment_score=average_sentiment_score,
            most_common_keywords=most_common_keywords,
            frequent_question_patterns=[],  # Could be enhanced with pattern analysis
            average_response_time=average_response_time,
            escalation_rate=escalation_rate,
            low_confidence_domains=low_confidence_domains,
            negative_sentiment_topics=negative_sentiment_topics,
            unanswered_question_patterns=[]  # Could be enhanced
        )

    def get_dashboard_metrics(self, days: int = 30) -> DashboardMetrics:
        """Get metrics specifically formatted for dashboard display"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        query = AnalyticsQuery(start_date=start_date, end_date=end_date)
        raw_data = self.get_raw_analytics(query)
        
        if not raw_data:
            return DashboardMetrics(
                daily_interaction_counts={},
                hourly_interaction_patterns={},
                domain_satisfaction_scores={},
                domain_question_complexity={},
                domain_escalation_rates={},
                top_concern_areas=[],
                emerging_issues=[],
                knowledge_gaps=[],
                sentiment_trends={},
                domain_usage_trends={}
            )
        
        # Daily interaction counts
        daily_counts = defaultdict(int)
        for row in raw_data:
            date = datetime.fromisoformat(row['timestamp']).date().isoformat()
            daily_counts[date] += 1
        
        # Hourly patterns
        hourly_counts = defaultdict(int)
        for row in raw_data:
            hour = datetime.fromisoformat(row['timestamp']).hour
            hourly_counts[str(hour)] += 1
        
        # Domain-specific metrics
        domain_data = defaultdict(list)
        for row in raw_data:
            domain_data[row['sop_domain']].append(row)
        
        domain_satisfaction_scores = {}
        domain_question_complexity = {}
        domain_escalation_rates = {}
        
        for domain, data in domain_data.items():
            # Satisfaction (based on sentiment and response quality)
            satisfaction_scores = []
            for row in data:
                if row['is_answered_satisfactorily'] is not None:
                    satisfaction_scores.append(1 if row['is_answered_satisfactorily'] else 0)
            
            domain_satisfaction_scores[SOPDomain(domain)] = (
                sum(satisfaction_scores) / len(satisfaction_scores) * 100 
                if satisfaction_scores else 50.0
            )
            
            # Question complexity (based on query length and confidence)
            complexities = [
                row['user_query_length'] * (1 - row['confidence_score']) 
                for row in data if row['confidence_score'] is not None
            ]
            domain_question_complexity[SOPDomain(domain)] = (
                sum(complexities) / len(complexities) if complexities else 0.0
            )
            
            # Escalation rates
            escalations = sum(1 for row in data if row['requires_escalation'])
            domain_escalation_rates[SOPDomain(domain)] = (
                (escalations / len(data)) * 100 if data else 0.0
            )
        
        # Top concern areas (domains with high escalation or low satisfaction)
        concern_areas = []
        for domain in SOPDomain:
            if domain in domain_escalation_rates and domain in domain_satisfaction_scores:
                escalation_rate = domain_escalation_rates[domain]
                satisfaction = domain_satisfaction_scores[domain]
                
                if escalation_rate > 20 or satisfaction < 60:
                    concern_areas.append({
                        "domain": domain.value,
                        "escalation_rate": escalation_rate,
                        "satisfaction_score": satisfaction,
                        "concern_level": "high" if escalation_rate > 30 or satisfaction < 40 else "medium"
                    })
        
        # Sort by concern level
        concern_areas.sort(key=lambda x: (x["escalation_rate"], -x["satisfaction_score"]), reverse=True)
        
        # Knowledge gaps (low confidence + high volume)
        knowledge_gaps = []
        for domain, data in domain_data.items():
            avg_confidence = sum(row['confidence_score'] for row in data if row['confidence_score']) / len(data)
            if avg_confidence < 0.4 and len(data) > 5:  # Low confidence, high volume
                keywords = []
                for row in data:
                    if row['keywords_extracted']:
                        keywords.extend(json.loads(row['keywords_extracted']))
                
                top_keywords = [k for k, v in Counter(keywords).most_common(5)]
                
                knowledge_gaps.append({
                    "domain": domain,
                    "confidence": avg_confidence,
                    "question_count": len(data),
                    "common_topics": top_keywords
                })
        
        return DashboardMetrics(
            daily_interaction_counts=dict(daily_counts),
            hourly_interaction_patterns=dict(hourly_counts),
            domain_satisfaction_scores=domain_satisfaction_scores,
            domain_question_complexity=domain_question_complexity,
            domain_escalation_rates=domain_escalation_rates,
            top_concern_areas=concern_areas[:10],
            emerging_issues=[],  # Could be enhanced with trend analysis
            knowledge_gaps=knowledge_gaps,
            sentiment_trends={},  # Could be enhanced with time-series analysis
            domain_usage_trends={}  # Could be enhanced with time-series analysis
        )

    def get_employee_insights(self, days: int = 30) -> Dict[str, Any]:
        """Get specific insights about employee concerns and knowledge gaps"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        query = AnalyticsQuery(start_date=start_date, end_date=end_date)
        raw_data = self.get_raw_analytics(query)
        
        # Analyze by domain
        domain_insights = {}
        domain_data = defaultdict(list)
        
        for row in raw_data:
            domain_data[row['sop_domain']].append(row)
        
        for domain, data in domain_data.items():
            # Common questions/keywords
            all_keywords = []
            unanswered_questions = []
            
            for row in data:
                if row['keywords_extracted']:
                    all_keywords.extend(json.loads(row['keywords_extracted']))
                
                if not row['is_answered_satisfactorily']:
                    unanswered_questions.append(row['user_query'])
            
            keyword_freq = Counter(all_keywords)
            
            domain_insights[domain] = {
                "total_questions": len(data),
                "average_confidence": sum(row['confidence_score'] for row in data if row['confidence_score']) / len(data) if data else 0,
                "escalation_rate": sum(1 for row in data if row['requires_escalation']) / len(data) * 100 if data else 0,
                "common_topics": [{"topic": k, "frequency": v} for k, v in keyword_freq.most_common(10)],
                "problematic_questions": unanswered_questions[:5],
                "average_sentiment": sum(row['sentiment_score'] for row in data if row['sentiment_score']) / len(data) if data else 0
            }
        
        return {
            "analysis_period": {"start": start_date.isoformat(), "end": end_date.isoformat()},
            "total_interactions": len(raw_data),
            "domain_insights": domain_insights,
            "overall_trends": {
                "most_problematic_domains": sorted(
                    domain_insights.items(),
                    key=lambda x: (x[1]["escalation_rate"], -x[1]["average_confidence"]),
                    reverse=True
                )[:5],
                "knowledge_gap_indicators": [
                    domain for domain, data in domain_insights.items()
                    if data["average_confidence"] < 0.3 and data["total_questions"] > 3
                ]
            }
        }

# Global analytics API instance
analytics_api = AnalyticsAPI()