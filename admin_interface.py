# enhanced_admin_interface.py - Professional Admin Dashboard for Text-Based Complaints
import sqlite3
import json
from datetime import datetime, timedelta
from fastapi import FastAPI, Request, Form, Depends, Query
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from typing import Optional, List, Dict
import os
import csv
from io import StringIO
import re

class EnhancedComplaintManager:
    def __init__(self, db_path: str = "complaints.db"):
        self.db_path = db_path
        self.init_admin_database()
    
    def init_admin_database(self):
        """Initialize enhanced admin database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Enhanced complaints table (matches the main system)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS complaints (
                id TEXT PRIMARY KEY,
                call_sid TEXT,
                user_name TEXT,
                phone_number TEXT,
                language TEXT,
                department TEXT,
                department_name TEXT,
                complaint_type TEXT,
                complaint_type_name TEXT,
                complaint_text TEXT,
                original_transcript TEXT,
                conversation_log TEXT,
                status TEXT DEFAULT 'pending',
                priority TEXT DEFAULT 'normal',
                sentiment_score REAL,
                confidence_score REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Conversation logs table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversation_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                call_sid TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                speaker TEXT,
                message TEXT,
                language TEXT,
                confidence REAL,
                intent TEXT
            )
        ''')
        
        # Admin users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS admin_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                department TEXT,
                role TEXT DEFAULT 'viewer',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Status updates table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS complaint_status_updates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_id TEXT,
                old_status TEXT,
                new_status TEXT,
                updated_by TEXT,
                update_note TEXT,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (complaint_id) REFERENCES complaints (id)
            )
        ''')
        
        # Create default admin user
        cursor.execute('''
            INSERT OR IGNORE INTO admin_users (username, password_hash, department, role)
            VALUES ('admin', 'admin123', 'all', 'admin')
        ''')
        
        conn.commit()
        conn.close()
    
    def get_enhanced_statistics(self, department: str = None, days: int = 30) -> Dict:
        """Get enhanced statistics with AI insights"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Base query with filters
        date_filter = "WHERE created_at >= date('now', '-{} days')".format(days)
        if department and department != 'all':
            date_filter += f" AND department = '{department}'"
        
        # Total complaints
        cursor.execute(f"SELECT COUNT(*) FROM complaints {date_filter}")
        total_complaints = cursor.fetchone()[0]
        
        # Status breakdown
        cursor.execute(f"""
            SELECT status, COUNT(*) FROM complaints {date_filter}
            GROUP BY status
        """)
        status_breakdown = dict(cursor.fetchall())
        
        # Department breakdown
        cursor.execute(f"""
            SELECT department_name, COUNT(*) FROM complaints {date_filter}
            GROUP BY department_name
            ORDER BY COUNT(*) DESC
        """)
        dept_breakdown = dict(cursor.fetchall())
        
        # Language breakdown
        cursor.execute(f"""
            SELECT language, COUNT(*) FROM complaints {date_filter}
            GROUP BY language
        """)
        language_breakdown = dict(cursor.fetchall())
        
        # Confidence score analysis
        cursor.execute(f"""
            SELECT 
                AVG(confidence_score) as avg_confidence,
                COUNT(CASE WHEN confidence_score >= 0.8 THEN 1 END) as high_confidence,
                COUNT(CASE WHEN confidence_score < 0.5 THEN 1 END) as low_confidence
            FROM complaints {date_filter}
        """)
        confidence_stats = cursor.fetchone()
        
        # Daily complaints trend
        cursor.execute(f"""
            SELECT DATE(created_at) as complaint_date, COUNT(*) 
            FROM complaints 
            WHERE created_at >= date('now', '-7 days')
            GROUP BY DATE(created_at)
            ORDER BY complaint_date
        """)
        daily_stats = dict(cursor.fetchall())
        
        # Priority breakdown
        cursor.execute(f"""
            SELECT priority, COUNT(*) FROM complaints {date_filter}
            GROUP BY priority
        """)
        priority_breakdown = dict(cursor.fetchall())
        
        # Avg resolution time for resolved complaints
        cursor.execute(f"""
            SELECT AVG(
                julianday(updated_at) - julianday(created_at)
            ) as avg_resolution_days
            FROM complaints 
            WHERE status = 'resolved' AND created_at >= date('now', '-{days} days')
        """)
        avg_resolution = cursor.fetchone()[0] or 0
        
        conn.close()
        
        return {
            'total_complaints': total_complaints,
            'status_breakdown': status_breakdown,
            'department_breakdown': dept_breakdown,
            'language_breakdown': language_breakdown,
            'daily_statistics': daily_stats,
            'priority_breakdown': priority_breakdown,
            'confidence_stats': {
                'average': round(confidence_stats[0] or 0, 2),
                'high_confidence': confidence_stats[1],
                'low_confidence': confidence_stats[2]
            },
            'avg_resolution_days': round(avg_resolution, 1)
        }
    
    def get_complaints_with_search(self, 
                                  status: str = None,
                                  department: str = None,
                                  language: str = None,
                                  search_text: str = None,
                                  priority: str = None,
                                  limit: int = 50,
                                  offset: int = 0) -> List[Dict]:
        """Get complaints with advanced search and filtering"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Build query with filters
        where_clauses = []
        params = []
        
        if status:
            where_clauses.append("status = ?")
            params.append(status)
        
        if department and department != 'all':
            where_clauses.append("department = ?")
            params.append(department)
        
        if language:
            where_clauses.append("language = ?")
            params.append(language)
        
        if priority:
            where_clauses.append("priority = ?")
            params.append(priority)
        
        if search_text:
            where_clauses.append(
                "(complaint_text LIKE ? OR user_name LIKE ? OR original_transcript LIKE ?)"
            )
            search_param = f"%{search_text}%"
            params.extend([search_param, search_param, search_param])
        
        where_clause = "WHERE " + " AND ".join(where_clauses) if where_clauses else ""
        
        query = f"""
            SELECT id, user_name, phone_number, department_name, language,
                   complaint_type_name, status, priority, confidence_score,
                   created_at, updated_at,
                   SUBSTR(complaint_text, 1, 100) as complaint_preview
            FROM complaints 
            {where_clause}
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
        """
        
        params.extend([limit, offset])
        cursor.execute(query, params)
        
        columns = [desc[0] for desc in cursor.description]
        complaints = [dict(zip(columns, row)) for row in cursor.fetchall()]
        
        conn.close()
        return complaints
    
    def get_complaint_details_enhanced(self, complaint_id: str) -> Optional[Dict]:
        """Get enhanced complaint details with conversation"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get complaint details
        cursor.execute("SELECT * FROM complaints WHERE id = ?", (complaint_id,))
        result = cursor.fetchone()
        
        if not result:
            conn.close()
            return None
        
        columns = [desc[0] for desc in cursor.description]
        complaint = dict(zip(columns, result))
        
        # Get conversation history
        cursor.execute("""
            SELECT timestamp, speaker, message, language, confidence, intent
            FROM conversation_logs
            WHERE call_sid = ?
            ORDER BY timestamp ASC
        """, (complaint.get('call_sid', ''),))
        
        conversation_history = []
        for row in cursor.fetchall():
            conversation_history.append({
                'timestamp': row[0],
                'speaker': row[1],
                'message': row[2],
                'language': row[3],
                'confidence': row[4],
                'intent': row[5]
            })
        
        complaint['conversation_history'] = conversation_history
        
        # Parse conversation log if available
        if complaint.get('conversation_log'):
            try:
                complaint['parsed_conversation'] = json.loads(complaint['conversation_log'])
            except:
                complaint['parsed_conversation'] = []
        
        # Get status history
        cursor.execute("""
            SELECT old_status, new_status, updated_by, update_note, updated_at
            FROM complaint_status_updates
            WHERE complaint_id = ?
            ORDER BY updated_at DESC
        """, (complaint_id,))
        
        status_history = []
        for row in cursor.fetchall():
            status_history.append({
                'old_status': row[0],
                'new_status': row[1],
                'updated_by': row[2],
                'update_note': row[3],
                'updated_at': row[4]
            })
        
        complaint['status_history'] = status_history
        
        conn.close()
        return complaint
    
    def update_complaint_status(self, complaint_id: str, new_status: str, 
                              admin_user: str, note: str = None) -> bool:
        """Update complaint status with audit trail"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get current status
        cursor.execute("SELECT status FROM complaints WHERE id = ?", (complaint_id,))
        result = cursor.fetchone()
        if not result:
            conn.close()
            return False
        
        old_status = result[0]
        
        # Update complaint status
        cursor.execute("""
            UPDATE complaints 
            SET status = ?, updated_at = CURRENT_TIMESTAMP 
            WHERE id = ?
        """, (new_status, complaint_id))
        
        # Add status update record
        cursor.execute("""
            INSERT INTO complaint_status_updates 
            (complaint_id, old_status, new_status, updated_by, update_note)
            VALUES (?, ?, ?, ?, ?)
        """, (complaint_id, old_status, new_status, admin_user, note))
        
        conn.commit()
        conn.close()
        return True
    
    def update_complaint_priority(self, complaint_id: str, new_priority: str, 
                                admin_user: str) -> bool:
        """Update complaint priority"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE complaints 
            SET priority = ?, updated_at = CURRENT_TIMESTAMP 
            WHERE id = ?
        """, (new_priority, complaint_id))
        
        success = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return success
    
    def export_complaints_enhanced(self, filters: Dict = None) -> str:
        """Export enhanced complaints to CSV"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Build query with filters
        where_clauses = []
        params = []
        
        if filters:
            if filters.get('department') and filters['department'] != 'all':
                where_clauses.append("department = ?")
                params.append(filters['department'])
            if filters.get('status'):
                where_clauses.append("status = ?")
                params.append(filters['status'])
            if filters.get('language'):
                where_clauses.append("language = ?")
                params.append(filters['language'])
        
        where_clause = "WHERE " + " AND ".join(where_clauses) if where_clauses else ""
        
        query = f"""
            SELECT id, user_name, phone_number, language, department_name,
                   complaint_type_name, complaint_text, status, priority,
                   confidence_score, created_at, updated_at
            FROM complaints {where_clause} 
            ORDER BY created_at DESC
        """
        
        cursor.execute(query, params)
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        
        # Create CSV content
        output = StringIO()
        writer = csv.writer(output)
        writer.writerow(columns)
        writer.writerows(rows)
        csv_content = output.getvalue()
        
        # Save to file
        filename = f"enhanced_complaints_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = os.path.join("exports", filename)
        os.makedirs("exports", exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(csv_content)
        
        conn.close()
        return filepath

# Create enhanced admin app
admin_app = FastAPI(title="Enhanced Government Complaint Management System")
complaint_manager = EnhancedComplaintManager()

@admin_app.get("/", response_class=HTMLResponse)
async def enhanced_dashboard(request: Request):
    """Enhanced admin dashboard with AI insights"""
    stats = complaint_manager.get_enhanced_statistics()
    recent_complaints = complaint_manager.get_complaints_with_search(limit=10)
    
    return HTMLResponse(f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Enhanced Government Complaint Management System</title>
        <style>
            body {{
                font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
                margin: 0;
                padding: 0;
                background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
                color: #333;
            }}
            .header {{
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 30px 20px;
                text-align: center;
                box-shadow: 0 4px 20px rgba(0,0,0,0.1);
            }}
            .header h1 {{
                margin: 0;
                font-size: 2.5em;
                font-weight: 600;
            }}
            .subtitle {{
                margin: 10px 0 0 0;
                opacity: 0.9;
                font-size: 1.1em;
            }}
            .container {{
                max-width: 1400px;
                margin: 0 auto;
                padding: 30px 20px;
            }}
            .nav-menu {{
                background: white;
                padding: 20px;
                border-radius: 15px;
                margin: 20px 0;
                text-align: center;
                box-shadow: 0 4px 20px rgba(0,0,0,0.1);
            }}
            .nav-link {{
                margin: 0 20px;
                text-decoration: none;
                color: #667eea;
                font-weight: 600;
                padding: 10px 20px;
                border-radius: 8px;
                transition: all 0.3s ease;
            }}
            .nav-link:hover {{
                background: #667eea;
                color: white;
            }}
            .stats-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
                gap: 25px;
                margin: 30px 0;
            }}
            .stat-card {{
                background: white;
                padding: 25px;
                border-radius: 15px;
                box-shadow: 0 4px 20px rgba(0,0,0,0.1);
                text-align: center;
                transition: transform 0.3s ease;
            }}
            .stat-card:hover {{
                transform: translateY(-5px);
            }}
            .stat-number {{
                font-size: 2.8em;
                font-weight: bold;
                color: #667eea;
                margin-bottom: 10px;
            }}
            .stat-label {{
                font-size: 1.1em;
                color: #666;
                margin-bottom: 5px;
            }}
            .stat-detail {{
                color: #888;
                font-size: 0.9em;
            }}
            .insights-section {{
                background: white;
                border-radius: 15px;
                padding: 25px;
                margin: 30px 0;
                box-shadow: 0 4px 20px rgba(0,0,0,0.1);
            }}
            .section-title {{
                font-size: 1.5em;
                color: #333;
                margin-bottom: 20px;
                border-bottom: 3px solid #667eea;
                padding-bottom: 10px;
            }}
            .complaints-table {{
                background: white;
                border-radius: 15px;
                box-shadow: 0 4px 20px rgba(0,0,0,0.1);
                overflow: hidden;
                margin: 30px 0;
            }}
            .table-header {{
                background: #667eea;
                color: white;
                padding: 20px;
                font-weight: 600;
                font-size: 1.2em;
            }}
            .table-row {{
                display: grid;
                grid-template-columns: 2fr 1fr 1fr 1fr 1fr 1fr 1fr 2fr;
                gap: 15px;
                padding: 20px;
                border-bottom: 1px solid #eee;
                align-items: center;
                transition: background 0.3s ease;
            }}
            .table-row:hover {{
                background: #f8f9fa;
            }}
            .table-header-row {{
                background: #f8f9fa;
                font-weight: 600;
                color: #333;
            }}
            .status-badge {{
                padding: 8px 15px;
                border-radius: 20px;
                color: white;
                font-size: 0.9em;
                text-align: center;
                font-weight: 600;
            }}
            .status-pending {{ background: linear-gradient(45deg, #ffc107, #fd7e14); }}
            .status-in-progress {{ background: linear-gradient(45deg, #007bff, #0056b3); }}
            .status-resolved {{ background: linear-gradient(45deg, #28a745, #20c997); }}
            .status-rejected {{ background: linear-gradient(45deg, #dc3545, #c82333); }}
            .priority-high {{ color: #dc3545; font-weight: bold; }}
            .priority-normal {{ color: #28a745; }}
            .priority-low {{ color: #6c757d; }}
            .action-btn {{
                background: linear-gradient(45deg, #667eea, #764ba2);
                color: white;
                border: none;
                padding: 10px 18px;
                border-radius: 8px;
                cursor: pointer;
                text-decoration: none;
                display: inline-block;
                text-align: center;
                font-weight: 600;
                transition: all 0.3s ease;
                margin: 2px;
            }}
            .action-btn:hover {{
                transform: translateY(-2px);
                box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
            }}
            .confidence-bar {{
                width: 100%;
                height: 8px;
                background: #e9ecef;
                border-radius: 4px;
                overflow: hidden;
            }}
            .confidence-fill {{
                height: 100%;
                transition: width 0.3s ease;
            }}
            .confidence-high {{ background: linear-gradient(45deg, #28a745, #20c997); }}
            .confidence-medium {{ background: linear-gradient(45deg, #ffc107, #fd7e14); }}
            .confidence-low {{ background: linear-gradient(45deg, #dc3545, #c82333); }}
            .language-tag {{
                background: #6c757d;
                color: white;
                padding: 4px 8px;
                border-radius: 12px;
                font-size: 0.8em;
                font-weight: 600;
            }}
            .hindi {{ background: #ff6b35; }}
            .english {{ background: #4ecdc4; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🏛️ Enhanced Government Complaint Management</h1>
            <div class="subtitle">AI-Powered Professional Complaint Processing System</div>
            <div class="subtitle">उन्नत सरकारी शिकायत प्रबंधन प्रणाली</div>
        </div>
        
        <div class="container">
            <div class="nav-menu">
                <a href="/" class="nav-link">🏠 Dashboard</a>
                <a href="/complaints" class="nav-link">📋 All Complaints</a>
                <a href="/search" class="nav-link">🔍 Advanced Search</a>
                <a href="/analytics" class="nav-link">📊 Analytics</a>
                <a href="/export" class="nav-link">📤 Export Data</a>
            </div>
            
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="stat-number">{stats['total_complaints']}</div>
                    <div class="stat-label">Total Complaints</div>
                    <div class="stat-detail">Last 30 days</div>
                </div>
                
                <div class="stat-card">
                    <div class="stat-number">{stats['status_breakdown'].get('pending', 0)}</div>
                    <div class="stat-label">Pending</div>
                    <div class="stat-detail">Needs immediate attention</div>
                </div>
                
                <div class="stat-card">
                    <div class="stat-number">{stats['status_breakdown'].get('in-progress', 0)}</div>
                    <div class="stat-label">In Progress</div>
                    <div class="stat-detail">Being processed</div>
                </div>
                
                <div class="stat-card">
                    <div class="stat-number">{stats['status_breakdown'].get('resolved', 0)}</div>
                    <div class="stat-label">Resolved</div>
                    <div class="stat-detail">Successfully completed</div>
                </div>
                
                <div class="stat-card">
                    <div class="stat-number">{stats['confidence_stats']['average']}</div>
                    <div class="stat-label">Avg Confidence</div>
                    <div class="stat-detail">AI Recognition Quality</div>
                </div>
                
                <div class="stat-card">
                    <div class="stat-number">{stats['avg_resolution_days']}</div>
                    <div class="stat-label">Avg Resolution</div>
                    <div class="stat-detail">Days to resolve</div>
                </div>
            </div>
            
            <div class="insights-section">
                <div class="section-title">📈 AI Insights & Analytics</div>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px;">
                    <div>
                        <h4>Language Distribution:</h4>
                        {'<br>'.join([f"{lang.title()}: {count} complaints" for lang, count in stats['language_breakdown'].items()])}
                    </div>
                    <div>
                        <h4>Department Performance:</h4>
                        {'<br>'.join([f"{dept}: {count} complaints" for dept, count in list(stats['department_breakdown'].items())[:5]])}
                    </div>
                    <div>
                        <h4>Recognition Quality:</h4>
                        High Confidence: {stats['confidence_stats']['high_confidence']} complaints<br>
                        Low Confidence: {stats['confidence_stats']['low_confidence']} complaints<br>
                        Needs Review: {stats['confidence_stats']['low_confidence']} cases
                    </div>
                </div>
            </div>
            
            <div class="complaints-table">
                <div class="table-header">Recent Complaints - Enhanced View</div>
                <div class="table-row table-header-row">
                    <div>Complainant Details</div>
                    <div>Department</div>
                    <div>Language</div>
                    <div>Status</div>
                    <div>Priority</div>
                    <div>Confidence</div>
                    <div>Date</div>
                    <div>Actions</div>
                </div>
                
                {''.join([f'''
                <div class="table-row">
                    <div>
                        <strong>{complaint['user_name']}</strong><br>
                        <small>{complaint['phone_number']}</small><br>
                        <small style="color: #666;">{complaint['complaint_preview']}...</small>
                    </div>
                    <div><strong>{complaint['department_name']}</strong></div>
                    <div><span class="language-tag {complaint['language']}">{complaint['language'].title()}</span></div>
                    <div><span class="status-badge status-{complaint['status']}">{complaint['status'].replace('-', ' ').title()}</span></div>
                    <div><span class="priority-{complaint['priority']}">{complaint['priority'].title()}</span></div>
                    <div>
                        <div class="confidence-bar">
                            <div class="confidence-fill confidence-{'high' if (complaint['confidence_score'] or 0) >= 0.7 else 'medium' if (complaint['confidence_score'] or 0) >= 0.5 else 'low'}" 
                                 style="width: {int((complaint['confidence_score'] or 0) * 100)}%"></div>
                        </div>
                        <small>{int((complaint['confidence_score'] or 0) * 100)}%</small>
                    </div>
                    <div><small>{complaint['created_at'][:16]}</small></div>
                    <div>
                        <a href="/complaint/{complaint['id']}" class="action-btn">View Details</a>
                    </div>
                </div>
                ''' for complaint in recent_complaints])}
            </div>
            
            <div style="text-align: center; margin: 40px 0; color: #666;">
                <p>🤖 Enhanced with AI-powered speech recognition and text processing</p>
                <p>Professional Government Service Management System</p>
            </div>
        </div>
    </body>
    </html>
    """)

@admin_app.get("/complaints", response_class=HTMLResponse)
async def enhanced_complaints_list(request: Request,
                                  status: str = Query(None),
                                  department: str = Query(None),
                                  language: str = Query(None),
                                  search: str = Query(None),
                                  priority: str = Query(None),
                                  page: int = Query(1)):
    """Enhanced complaints list with advanced filtering"""
    limit = 20
    offset = (page - 1) * limit
    
    complaints = complaint_manager.get_complaints_with_search(
        status=status,
        department=department,
        language=language,
        search_text=search,
        priority=priority,
        limit=limit,
        offset=offset
    )
    
    # Enhanced filter controls
    filter_html = f"""
    <div style="background: white; padding: 25px; border-radius: 15px; margin: 20px 0; box-shadow: 0 4px 20px rgba(0,0,0,0.1);">
        <h3 style="margin-bottom: 20px; color: #333;">🔍 Advanced Filters & Search</h3>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-bottom: 15px;">
            <select name="status" onchange="applyFilters()" style="padding: 10px; border-radius: 8px; border: 2px solid #e9ecef;">
                <option value="">All Status</option>
                <option value="pending" {'selected' if status == 'pending' else ''}>Pending</option>
                <option value="in-progress" {'selected' if status == 'in-progress' else ''}>In Progress</option>
                <option value="resolved" {'selected' if status == 'resolved' else ''}>Resolved</option>
                <option value="rejected" {'selected' if status == 'rejected' else ''}>Rejected</option>
            </select>
            
            <select name="department" onchange="applyFilters()" style="padding: 10px; border-radius: 8px; border: 2px solid #e9ecef;">
                <option value="">All Departments</option>
                <option value="pwd" {'selected' if department == 'pwd' else ''}>Public Works</option>
                <option value="water" {'selected' if department == 'water' else ''}>Water Supply</option>
                <option value="electricity" {'selected' if department == 'electricity' else ''}>Electricity</option>
                <option value="transport" {'selected' if department == 'transport' else ''}>Transport</option>
                <option value="health" {'selected' if department == 'health' else ''}>Health</option>
                <option value="education" {'selected' if department == 'education' else ''}>Education</option>
                <option value="police" {'selected' if department == 'police' else ''}>Police</option>
                <option value="municipal" {'selected' if department == 'municipal' else ''}>Municipal</option>
            </select>
            
            <select name="language" onchange="applyFilters()" style="padding: 10px; border-radius: 8px; border: 2px solid #e9ecef;">
                <option value="">All Languages</option>
                <option value="hindi" {'selected' if language == 'hindi' else ''}>Hindi</option>
                <option value="english" {'selected' if language == 'english' else ''}>English</option>
            </select>
            
            <select name="priority" onchange="applyFilters()" style="padding: 10px; border-radius: 8px; border: 2px solid #e9ecef;">
                <option value="">All Priorities</option>
                <option value="high" {'selected' if priority == 'high' else ''}>High Priority</option>
                <option value="normal" {'selected' if priority == 'normal' else ''}>Normal Priority</option>
                <option value="low" {'selected' if priority == 'low' else ''}>Low Priority</option>
            </select>
        </div>
        
        <div style="display: flex; gap: 10px; align-items: center;">
            <input type="text" name="search" value="{search or ''}" placeholder="Search complaints, names, or descriptions..." 
                   style="flex: 1; padding: 10px; border-radius: 8px; border: 2px solid #e9ecef;" onkeypress="handleSearch(event)">
            <button onclick="searchComplaints()" class="action-btn">Search</button>
            <button onclick="clearFilters()" class="action-btn" style="background: #6c757d;">Clear All</button>
        </div>
    </div>
    """
    
    # Enhanced complaints display
    complaints_html = ''.join([f'''
    <div class="complaint-row enhanced-row" style="display: grid; grid-template-columns: 2fr 1fr 1fr 1fr 1fr 1fr 1fr 2fr; gap: 15px; padding: 20px; border-bottom: 1px solid #eee; align-items: center;">
        <div>
            <strong style="color: #333;">{c['user_name']}</strong><br>
            <small style="color: #666;">{c['phone_number']}</small><br>
            <div style="margin-top: 5px; background: #f8f9fa; padding: 8px; border-radius: 6px; font-size: 0.9em;">
                "{c['complaint_preview']}..."
            </div>
        </div>
        <div><strong>{c['department_name']}</strong></div>
        <div><span class="language-tag {c['language']}">{c['language'].title()}</span></div>
        <div><span class="status-badge status-{c['status']}">{c['status'].replace('-', ' ').title()}</span></div>
        <div><span class="priority-{c['priority']}">{c['priority'].title()}</span></div>
        <div>
            <div class="confidence-bar">
                <div class="confidence-fill confidence-{'high' if (c['confidence_score'] or 0) >= 0.7 else 'medium' if (c['confidence_score'] or 0) >= 0.5 else 'low'}" 
                     style="width: {int((c['confidence_score'] or 0) * 100)}%"></div>
            </div>
            <small>{int((c['confidence_score'] or 0) * 100)}%</small>
        </div>
        <div><small>{c['created_at'][:16]}</small></div>
        <div>
            <a href="/complaint/{c['id']}" class="action-btn">View</a>
            <button onclick="updateStatus('{c['id']}')" class="action-btn" style="background: #28a745;">Update</button>
            <button onclick="updatePriority('{c['id']}')" class="action-btn" style="background: #ffc107; color: #333;">Priority</button>
        </div>
    </div>
    ''' for c in complaints])
    
    return HTMLResponse(f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Enhanced Complaints Management</title>
        <style>
            {get_enhanced_styles()}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>📋 Enhanced Complaints Management</h1>
            <div class="subtitle">AI-Powered Text-Based Complaint Processing</div>
        </div>
        
        <div class="container">
            {filter_html}
            
            <div class="complaints-container" style="background: white; border-radius: 15px; margin: 20px 0; box-shadow: 0 4px 20px rgba(0,0,0,0.1);">
                <div style="background: #667eea; color: white; padding: 20px; font-weight: 600; display: grid; grid-template-columns: 2fr 1fr 1fr 1fr 1fr 1fr 1fr 2fr; gap: 15px;">
                    <div>Complainant & Details</div>
                    <div>Department</div>
                    <div>Language</div>
                    <div>Status</div>
                    <div>Priority</div>
                    <div>AI Confidence</div>
                    <div>Date</div>
                    <div>Actions</div>
                </div>
                
                {complaints_html}
            </div>
            
            <div style="text-align: center; margin: 30px 0;">
                <a href="?page={max(1, page-1)}" class="action-btn">⬅ Previous</a>
                <span style="margin: 0 20px; font-weight: 600;">Page {page}</span>
                <a href="?page={page+1}" class="action-btn">Next ➡</a>
            </div>
        </div>
        
        <script>
            {get_enhanced_scripts()}
        </script>
    </body>
    </html>
    """)

def get_enhanced_styles():
    """Get enhanced CSS styles"""
    return """
        body { font-family: 'Segoe UI', system-ui, sans-serif; margin: 0; background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); }
        .container { max-width: 1400px; margin: 0 auto; padding: 20px; }
        .header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; text-align: center; }
        .header h1 { margin: 0; font-size: 2.5em; }
        .subtitle { margin: 10px 0 0 0; opacity: 0.9; }
        .action-btn { background: linear-gradient(45deg, #667eea, #764ba2); color: white; border: none; padding: 10px 15px; border-radius: 8px; cursor: pointer; margin: 2px; transition: all 0.3s ease; }
        .action-btn:hover { transform: translateY(-2px); box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4); }
        .status-badge { padding: 8px 15px; border-radius: 20px; color: white; font-size: 0.9em; text-align: center; font-weight: 600; }
        .status-pending { background: linear-gradient(45deg, #ffc107, #fd7e14); }
        .status-in-progress { background: linear-gradient(45deg, #007bff, #0056b3); }
        .status-resolved { background: linear-gradient(45deg, #28a745, #20c997); }
        .status-rejected { background: linear-gradient(45deg, #dc3545, #c82333); }
        .priority-high { color: #dc3545; font-weight: bold; }
        .priority-normal { color: #28a745; }
        .priority-low { color: #6c757d; }
        .confidence-bar { width: 100%; height: 8px; background: #e9ecef; border-radius: 4px; overflow: hidden; }
        .confidence-fill { height: 100%; transition: width 0.3s ease; }
        .confidence-high { background: linear-gradient(45deg, #28a745, #20c997); }
        .confidence-medium { background: linear-gradient(45deg, #ffc107, #fd7e14); }
        .confidence-low { background: linear-gradient(45deg, #dc3545, #c82333); }
        .language-tag { background: #6c757d; color: white; padding: 4px 8px; border-radius: 12px; font-size: 0.8em; font-weight: 600; }
        .hindi { background: #ff6b35; }
        .english { background: #4ecdc4; }
    """

def get_enhanced_scripts():
    """Get enhanced JavaScript functions"""
    return """
        function applyFilters() {
            const status = document.querySelector('select[name="status"]').value;
            const department = document.querySelector('select[name="department"]').value;
            const language = document.querySelector('select[name="language"]').value;
            const priority = document.querySelector('select[name="priority"]').value;
            const search = document.querySelector('input[name="search"]').value;
            
            let url = '/complaints?';
            if (status) url += 'status=' + status + '&';
            if (department) url += 'department=' + department + '&';
            if (language) url += 'language=' + language + '&';
            if (priority) url += 'priority=' + priority + '&';
            if (search) url += 'search=' + encodeURIComponent(search) + '&';
            
            window.location.href = url;
        }
        
        function clearFilters() {
            window.location.href = '/complaints';
        }
        
        function searchComplaints() {
            applyFilters();
        }
        
        function handleSearch(event) {
            if (event.key === 'Enter') {
                searchComplaints();
            }
        }
        
        function updateStatus(complaintId) {
            const newStatus = prompt('Enter new status (pending/in-progress/resolved/rejected):');
            const note = newStatus ? prompt('Add a note (optional):') : null;
            
            if (newStatus) {
                fetch('/api/complaint/' + complaintId + '/status', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        status: newStatus, 
                        admin: 'admin',
                        note: note
                    })
                })
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        alert('Status updated successfully!');
                        location.reload();
                    } else {
                        alert('Error: ' + data.error);
                    }
                });
            }
        }
        
        function updatePriority(complaintId) {
            const newPriority = prompt('Enter priority (high/normal/low):');
            if (newPriority && ['high', 'normal', 'low'].includes(newPriority.toLowerCase())) {
                fetch('/api/complaint/' + complaintId + '/priority', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        priority: newPriority.toLowerCase(),
                        admin: 'admin'
                    })
                })
                .then(response => response.json())
                .then(data => {
                    if (data.success) {
                        alert('Priority updated successfully!');
                        location.reload();
                    } else {
                        alert('Error: ' + data.error);
                    }
                });
            }
        }
    """

@admin_app.get("/complaint/{complaint_id}")
async def enhanced_complaint_details(complaint_id: str, request: Request):
    """Enhanced complaint details with conversation view"""
    complaint = complaint_manager.get_complaint_details_enhanced(complaint_id)
    
    if not complaint:
        return HTMLResponse("<h1>Complaint not found</h1>", status_code=404)
    
    # Format conversation history
    conversation_html = ""
    if complaint.get('conversation_history'):
        conversation_html = '<div style="background: #f8f9fa; padding: 20px; border-radius: 10px; margin: 20px 0;">'
        conversation_html += '<h3>🗣️ Conversation History (Real-time AI Processing)</h3>'
        for turn in complaint['conversation_history']:
            speaker_class = "system" if turn['speaker'] == 'system' else "user"
            conversation_html += f'''
            <div style="margin: 15px 0; padding: 15px; background: {'#e3f2fd' if speaker_class == 'system' else '#f3e5f5'}; border-radius: 8px; border-left: 4px solid {'#2196f3' if speaker_class == 'system' else '#9c27b0'};">
                <strong>{'🤖 System' if speaker_class == 'system' else '👤 User'}</strong>
                <small style="color: #666; margin-left: 10px;">{turn['timestamp'][:19]}</small>
                {f"<span style='margin-left: 10px; padding: 2px 6px; background: #666; color: white; border-radius: 10px; font-size: 0.8em;'>{turn['language']}</span>" if turn.get('language') else ""}
                <div style="margin-top: 8px;">{turn['message']}</div>
                {f"<small style='color: #666;'>Intent: {turn['intent']}</small>" if turn.get('intent') else ""}
            </div>
            '''
        conversation_html += '</div>'
    
    # Format status history
    history_html = ''.join([f'''
    <div style="padding: 15px; border-left: 4px solid #667eea; margin: 15px 0; background: #f8f9fa; border-radius: 8px;">
        <strong style="color: #667eea;">{h['new_status'].upper()}</strong> 
        <small style="color: #666;">(from {h['old_status']})</small>
        <br>By: {h['updated_by']} at {h['updated_at']}
        {f"<br><em>Note: {h['update_note']}</em>" if h['update_note'] else ""}
    </div>
    ''' for h in complaint['status_history']])
    
    return HTMLResponse(f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Enhanced Complaint Details - {complaint_id}</title>
        <style>
            {get_enhanced_styles()}
            .detail-section {{ background: white; padding: 25px; border-radius: 15px; margin: 20px 0; box-shadow: 0 4px 20px rgba(0,0,0,0.1); }}
            .field {{ margin: 15px 0; }}
            .label {{ font-weight: 600; color: #333; margin-bottom: 5px; }}
            .value {{ color: #666; background: #f8f9fa; padding: 10px; border-radius: 8px; }}
            .confidence-indicator {{ display: inline-block; padding: 5px 10px; border-radius: 15px; color: white; font-weight: 600; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>📋 Enhanced Complaint Details</h1>
            <div class="subtitle">Complaint ID: {complaint['id']}</div>
            <div class="subtitle">AI-Processed with {complaint.get('confidence_score', 0):.1%} Confidence</div>
        </div>
        
        <div class="container">
            <div style="text-align: center; margin: 20px 0;">
                <a href="/complaints" class="action-btn">⬅ Back to List</a>
                <a href="/" class="action-btn">🏠 Dashboard</a>
            </div>
            
            <div class="detail-section">
                <h2>👤 Contact Information</h2>
                <div class="field">
                    <div class="label">Name:</div>
                    <div class="value">{complaint['user_name']}</div>
                </div>
                <div class="field">
                    <div class="label">Phone Number:</div>
                    <div class="value">{complaint['phone_number']}</div>
                </div>
                <div class="field">
                    <div class="label">Preferred Language:</div>
                    <div class="value">
                        <span class="language-tag {complaint['language']}">{complaint['language'].title()}</span>
                    </div>
                </div>
            </div>
            
            <div class="detail-section">
                <h2>🏛️ Complaint Information</h2>
                <div class="field">
                    <div class="label">Department:</div>
                    <div class="value">{complaint['department_name']}</div>
                </div>
                <div class="field">
                    <div class="label">Complaint Type:</div>
                    <div class="value">{complaint.get('complaint_type_name', 'General Complaint')}</div>
                </div>
                <div class="field">
                    <div class="label">Current Status:</div>
                    <div class="value">
                        <span class="status-badge status-{complaint['status']}">{complaint['status'].replace('-', ' ').upper()}</span>
                    </div>
                </div>
                <div class="field">
                    <div class="label">Priority Level:</div>
                    <div class="value">
                        <span class="priority-{complaint['priority']}" style="font-weight: 600; font-size: 1.1em;">{complaint['priority'].title()} Priority</span>
                    </div>
                </div>
            </div>
            
            <div class="detail-section">
                <h2>🤖 AI Processing Results</h2>
                <div class="field">
                    <div class="label">Recognition Confidence:</div>
                    <div class="value">
                        <div class="confidence-bar" style="width: 200px; display: inline-block; margin-right: 15px;">
                            <div class="confidence-fill confidence-{'high' if (complaint.get('confidence_score', 0)) >= 0.7 else 'medium' if (complaint.get('confidence_score', 0)) >= 0.5 else 'low'}" 
                                 style="width: {int((complaint.get('confidence_score', 0)) * 100)}%"></div>
                        </div>
                        <span class="confidence-indicator confidence-{'high' if (complaint.get('confidence_score', 0)) >= 0.7 else 'medium' if (complaint.get('confidence_score', 0)) >= 0.5 else 'low'}"
                              style="background: {'#28a745' if (complaint.get('confidence_score', 0)) >= 0.7 else '#ffc107' if (complaint.get('confidence_score', 0)) >= 0.5 else '#dc3545'};">
                            {(complaint.get('confidence_score', 0) * 100):.1f}%
                        </span>
                    </div>
                </div>
                <div class="field">
                    <div class="label">Processed Complaint Text:</div>
                    <div class="value" style="white-space: pre-wrap; line-height: 1.6;">{complaint['complaint_text']}</div>
                </div>
                {f'''
                <div class="field">
                    <div class="label">Original Transcript:</div>
                    <div class="value" style="background: #fff3cd; border-left: 4px solid #ffc107; white-space: pre-wrap; line-height: 1.6;">{complaint['original_transcript']}</div>
                </div>
                ''' if complaint.get('original_transcript') and complaint['original_transcript'] != complaint['complaint_text'] else ''}
            </div>
            
            {conversation_html}
            
            <div class="detail-section">
                <h2>🕒 Timeline & Updates</h2>
                <div class="field">
                    <div class="label">Created:</div>
                    <div class="value">{complaint['created_at']}</div>
                </div>
                <div class="field">
                    <div class="label">Last Updated:</div>
                    <div class="value">{complaint['updated_at']}</div>
                </div>
                <div class="field">
                    <div class="label">Status History:</div>
                    <div style="margin-top: 15px;">
                        {history_html if history_html else '<p style="color: #666; font-style: italic;">No status updates yet.</p>'}
                    </div>
                </div>
            </div>
            
            <div class="detail-section" style="text-align: center;">
                <h2>⚡ Quick Actions</h2>
                <button onclick="updateStatus('pending')" class="action-btn" style="background: #ffc107; color: #333;">Mark Pending</button>
                <button onclick="updateStatus('in-progress')" class="action-btn" style="background: #007bff;">Mark In Progress</button>
                <button onclick="updateStatus('resolved')" class="action-btn" style="background: #28a745;">Mark Resolved</button>
                <button onclick="updateStatus('rejected')" class="action-btn" style="background: #dc3545;">Mark Rejected</button>
                
                <br><br>
                <button onclick="updatePriority('high')" class="action-btn" style="background: #dc3545;">High Priority</button>
                <button onclick="updatePriority('normal')" class="action-btn" style="background: #28a745;">Normal Priority</button>
                <button onclick="updatePriority('low')" class="action-btn" style="background: #6c757d;">Low Priority</button>
            </div>
        </div>
        
        <script>
            function updateStatus(newStatus) {{
                const note = prompt(`Updating status to "${{newStatus}}". Add a note (optional):`);
                if (note !== null) {{
                    fetch('/api/complaint/{complaint['id']}/status', {{
                        method: 'POST',
                        headers: {{'Content-Type': 'application/json'}},
                        body: JSON.stringify({{
                            status: newStatus, 
                            admin: 'admin',
                            note: note
                        }})
                    }})
                    .then(response => response.json())
                    .then(data => {{
                        if (data.success) {{
                            alert('Status updated successfully!');
                            location.reload();
                        }} else {{
                            alert('Error: ' + data.error);
                        }}
                    }});
                }}
            }}
            
            function updatePriority(newPriority) {{
                if (confirm(`Set priority to "${{newPriority}}"?`)) {{
                    fetch('/api/complaint/{complaint['id']}/priority', {{
                        method: 'POST',
                        headers: {{'Content-Type': 'application/json'}},
                        body: JSON.stringify({{
                            priority: newPriority,
                            admin: 'admin'
                        }})
                    }})
                    .then(response => response.json())
                    .then(data => {{
                        if (data.success) {{
                            alert('Priority updated successfully!');
                            location.reload();
                        }} else {{
                            alert('Error: ' + data.error);
                        }}
                    }});
                }}
            }}
        </script>
    </body>
    </html>
    """)

# API endpoints for the enhanced system
@admin_app.post("/api/complaint/{complaint_id}/status")
async def update_status_api(complaint_id: str, request: Request):
    """Enhanced status update API"""
    data = await request.json()
    
    success = complaint_manager.update_complaint_status(
        complaint_id=complaint_id,
        new_status=data['status'],
        admin_user=data.get('admin', 'system'),
        note=data.get('note')
    )
    
    return JSONResponse({
        'success': success,
        'error': 'Complaint not found' if not success else None
    })

@admin_app.post("/api/complaint/{complaint_id}/priority")
async def update_priority_api(complaint_id: str, request: Request):
    """Update complaint priority API"""
    data = await request.json()
    
    success = complaint_manager.update_complaint_priority(
        complaint_id=complaint_id,
        new_priority=data['priority'],
        admin_user=data.get('admin', 'system')
    )
    
    return JSONResponse({
        'success': success,
        'error': 'Complaint not found' if not success else None
    })

@admin_app.get("/export")
async def export_enhanced_data(department: str = None, status: str = None, language: str = None):
    """Enhanced data export"""
    filters = {}
    if department:
        filters['department'] = department
    if status:
        filters['status'] = status
    if language:
        filters['language'] = language
    
    filepath = complaint_manager.export_complaints_enhanced(filters)
    
    return JSONResponse({
        'success': True,
        'file_path': filepath,
        'download_url': f'/download/{os.path.basename(filepath)}',
        'message': 'Enhanced complaint data exported successfully'
    })

if __name__ == "__main__":
    import uvicorn
    print("🏛️ Enhanced Government Complaint Management Dashboard")
    print("🤖 AI-Powered Text-Based Complaint Processing")
    print("📊 Professional Admin Interface with Real-time Insights")
    print("🔗 Access at: http://localhost:8001")
    uvicorn.run(admin_app, host="0.0.0.0", port=8001)