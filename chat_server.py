from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime, timedelta
import uuid
import os
import sys
import logging
import time

# Suppress ChromaDB telemetry warnings
logging.getLogger("chromadb.telemetry.posthog").setLevel(logging.ERROR)

# Add the backend directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Try to import the existing RAG functionality
try:
    from query_data import query_rag
    HAS_RAG = True
    print(" RAG functionality imported successfully")
except ImportError as e:
    print(f"  Could not import RAG functionality: {e}")
    print(" Using mock responses instead")
    HAS_RAG = False

# Import analytics logger
try:
    from analytics_logger import analytics_logger
    from analytics_api import analytics_api
    from analytics_models import AnalyticsQuery, SOPDomain, SentimentType
    HAS_ANALYTICS = True
    print("Analytics logging enabled")
except ImportError as e:
    print(f" Analytics logging disabled: {e}")
    HAS_ANALYTICS = False

app = FastAPI(title="RAG Chat API", description="API for RAG-based chat interface")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],  # React dev server and Vite
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    query: str
    sessionId: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    sessionId: str
    sources: Optional[List[str]] = None

# Store sessions in memory (in production, use a database)
sessions = {}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy", 
        "rag_available": HAS_RAG,
        "message": "RAG Chat API is running"
    }

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    start_time = time.time()
    
    # Generate session ID if not provided
    session_id = request.sessionId or str(uuid.uuid4())
    
    # Initialize session if new
    if session_id not in sessions:
        sessions[session_id] = []
    
    # Get session context for analytics
    question_number = len(sessions[session_id]) // 2 + 1  # Each interaction adds user + assistant message
    previous_context = None
    if sessions[session_id]:
        previous_context = sessions[session_id][-1].get("content", "")
    
    # Add user message to session
    sessions[session_id].append({
        "role": "user",
        "content": request.query
    })

    try:
        if HAS_RAG:
            # Use the actual RAG function
            print(f"🔍 Processing query with RAG: {request.query}")
            response_text = query_rag(request.query)
            sources = ["Document-based response"]  # You could extract sources from your RAG implementation
        else:
            # Mock response when RAG is not available
            response_text = f"""I understand you're asking about: "{request.query}"

This is a demo response from the backend server. Your RAG system would normally:
1. Search through your document database
2. Find relevant context
3. Generate a response based on that context

To enable full RAG functionality, make sure your document database is set up and the query_data.py module is working correctly."""
            sources = ["Demo response"]
            
    except Exception as e:
        print(f" Error processing query: {e}")
        response_text = f"I apologize, but I encountered an error while processing your question: {str(e)}"
        sources = ["Error response"]
    
    # Calculate response time
    response_time_ms = (time.time() - start_time) * 1000
    
    # Log analytics if available
    if HAS_ANALYTICS:
        try:
            analytics_logger.log_interaction(
                session_id=session_id,
                user_query=request.query,
                bot_response=response_text,
                sources=sources,
                response_time_ms=response_time_ms,
                question_number=question_number,
                previous_context=previous_context
            )
        except Exception as e:
            print(f"  Analytics logging failed: {e}")
    
    # Add assistant response to session
    sessions[session_id].append({
        "role": "assistant", 
        "content": response_text
    })
    
    return ChatResponse(
        response=response_text,
        sessionId=session_id,
        sources=sources
    )

@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    """Get chat history for a specific session"""
    return {"session_id": session_id, "messages": sessions.get(session_id, [])}

@app.get("/sessions")
async def list_sessions():
    """List all active sessions"""
    return {"sessions": list(sessions.keys())}

# Analytics endpoints
@app.get("/analytics/dashboard")
async def get_dashboard_analytics(days: int = Query(30, description="Number of days to analyze")):
    """Get dashboard analytics for the specified time period"""
    if not HAS_ANALYTICS:
        return {"error": "Analytics not available", "message": "Analytics system is not properly configured"}
    
    try:
        metrics = analytics_api.get_dashboard_metrics(days=days)
        return metrics
    except Exception as e:
        return {"error": f"Failed to retrieve dashboard analytics: {str(e)}"}

@app.get("/analytics/insights")
async def get_employee_insights(days: int = Query(30, description="Number of days to analyze")):
    """Get insights about employee concerns and knowledge gaps"""
    if not HAS_ANALYTICS:
        return {"error": "Analytics not available", "message": "Analytics system is not properly configured"}
    
    try:
        insights = analytics_api.get_employee_insights(days=days)
        return insights
    except Exception as e:
        return {"error": f"Failed to retrieve employee insights: {str(e)}"}

@app.get("/analytics/aggregated")
async def get_aggregated_analytics(
    days: int = Query(30, description="Number of days to analyze"),
    domains: Optional[List[str]] = Query(None, description="Filter by SOP domains"),
    min_confidence: Optional[float] = Query(None, description="Minimum confidence score")
):
    """Get aggregated analytics data"""
    if not HAS_ANALYTICS:
        return {"error": "Analytics not available", "message": "Analytics system is not properly configured"}
    
    try:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Convert domain strings to SOPDomain enums if provided
        domain_enums = None
        if domains:
            try:
                domain_enums = [SOPDomain(d) for d in domains]
            except ValueError as e:
                return {"error": f"Invalid domain: {str(e)}"}
        
        query = AnalyticsQuery(
            start_date=start_date,
            end_date=end_date,
            domains=domain_enums,
            min_confidence=min_confidence
        )
        
        aggregated = analytics_api.get_aggregated_analytics(query)
        return aggregated
    except Exception as e:
        return {"error": f"Failed to retrieve aggregated analytics: {str(e)}"}

@app.get("/analytics/raw")
async def get_raw_analytics(
    days: int = Query(7, description="Number of days to analyze"),
    limit: int = Query(100, description="Maximum number of records"),
    offset: int = Query(0, description="Number of records to skip"),
    session_id: Optional[str] = Query(None, description="Filter by session ID")
):
    """Get raw analytics data"""
    if not HAS_ANALYTICS:
        return {"error": "Analytics not available", "message": "Analytics system is not properly configured"}
    
    try:
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        query = AnalyticsQuery(
            start_date=start_date,
            end_date=end_date,
            limit=limit,
            offset=offset,
            session_ids=[session_id] if session_id else None
        )
        
        raw_data = analytics_api.get_raw_analytics(query)
        return {"data": raw_data, "count": len(raw_data)}
    except Exception as e:
        return {"error": f"Failed to retrieve raw analytics: {str(e)}"}

@app.get("/analytics/domains")
async def get_available_domains():
    """Get list of available SOP domains for filtering"""
    domains = [{"value": domain.value, "name": domain.value} for domain in SOPDomain]
    return {"domains": domains}

if __name__ == "__main__":
    import uvicorn
    print(" Starting RAG Chat API server...")
    print(" Chat interface will be available at: http://localhost:3000")
    print(" API docs available at: http://localhost:8000/docs")
    uvicorn.run("chat_server:app", host="0.0.0.0", port=8000, reload=True)